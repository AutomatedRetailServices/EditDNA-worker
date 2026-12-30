import AVFoundation
import CryptoKit
import Foundation
import Photos
import SwiftUI

// MARK: - Selly Editor opens at once (PO 23 Dec: "manda a una pantalla en vez de abrir el editor de una vez")

/// The draft the server makes for a video that goes to Edit as it is (cutsell_worker/clone_job.build_clone_draft with
/// no clones and no captions): one clip with the whole video. Made here with the same ids, so the edits done before
/// the server has it still fit. Pure functions (unit-tested).
enum LocalDraft {
    static let name = "My video"

    /// cutsell_worker/source_identity.stable_source_id
    static func sourceID(projectID: String, name: String = LocalDraft.name) -> String {
        let hash = SHA256.hash(data: Data("\(projectID)|0|\(name)".utf8)).map { String(format: "%02x", $0) }.joined()
        return "src_" + hash.prefix(20)
    }

    static func snapshot(projectID: String, userID: String, uri: String, file: URL, duration: Double) -> DraftSnapshot {
        let source = JSONValue.string(sourceID(projectID: projectID)), length = JSONValue.number(duration), empty = JSONValue.array([])
        let clip: [String: JSONValue] = [
            "clip_id": .string("clone-001"), "source_asset_id": source, "source_order": .number(0), "start": .number(0), "end": length,
            "text": .string(""), "caption_text": .string(""), "words": empty, "semantic_role": .string("OTHER"), "selected": .bool(true),
            "audio_muted": .bool(false), "audio_volume": .number(1), "word_indices": empty,
        ]
        let draft: [String: JSONValue] = [
            "schema_version": .string("cutsell.v1"), "project_id": .string(projectID), "strategy": .string("mixed"),
            "selected": .array([.object(clip)]), "alternates": empty, "discarded": empty, "diagnostics": .object([:]),
            "captions_enabled": .bool(false), "caption_preset": .string("classic"), "text_overlays": empty, "media_overlays": empty,
            "lost_atom_materiality_by_provenance_id": .object([:]), "caption_font": .string("montserrat"),
            "caption_x": .number(0.5), "caption_y": .number(0.758), "caption_scale": .number(1),
        ]
        return DraftSnapshot(projectID: projectID, userID: userID, revision: 0, draft: .object(draft), sources: [.object([
            "source_asset_id": source, "original_name": .string(name), "source_order": .number(0), "duration_sec": length,
            "uri": .string(uri), "playback_url": .string(file.absoluteString),
        ])])
    }

    /// Voiceover: her other clips after the first one, each its own source (`broll_sources`, the same way "Add a video"
    /// puts one in the editor), all with their sound off so only her voice is heard.
    @MainActor
    static func adding(_ clips: [(id: String, uri: String, name: String, duration: Double)], to base: DraftSnapshot) -> DraftSnapshot {
        guard var object = base.draft.objectValue else { return base }
        for clip in clips {
            DraftEditorViewModel.insertBroll(&object, id: clip.id, source: [
                "source_asset_id": .string("src_\(clip.id)"), "original_name": .string(clip.name),
                "uri": .string(clip.uri), "duration_sec": .number(clip.duration),
            ], length: clip.duration, at: .infinity)
        }
        object["video_volume"] = .number(0)
        return DraftSnapshot(projectID: base.projectID, userID: base.userID, revision: base.revision, draft: .object(object), sources: base.sources)
    }

    /// Her edits (`local`, made from `base`) on top of the server's draft: only what she changed; everything else is
    /// the server's. The clips never run past the length the server measured.
    static func merge(local: JSONValue, base: JSONValue, server: JSONValue) -> JSONValue {
        guard let mine = local.objectValue, let start = base.objectValue, var out = server.objectValue else { return server }
        for key in Set(mine.keys).union(start.keys) where mine[key] != start[key] { out[key] = mine[key] }
        if mine["selected"] != start["selected"],
           let length = server["selected"]?.arrayValue?.compactMap(\.objectValue).compactMap({ $0["end"]?.doubleValue }).max(),
           let clips = out["selected"]?.arrayValue {
            out["selected"] = .array(clips.map { clip in
                guard var object = clip.objectValue, object["source_asset_id"] == start["selected"]?.arrayValue?.first?.objectValue?["source_asset_id"],
                      let end = object["end"]?.doubleValue, end > length else { return clip }
                object["end"] = .number(length)
                return .object(object)
            })
        }
        return .object(out)
    }
}

/// Opens a video in the editor straight from the phone; it uploads behind, and what she edited meanwhile is saved on
/// the server as soon as the project is ready there.
@MainActor
final class LocalFirst: ObservableObject {
    static let shared = LocalFirst()

    struct Status: Equatable {
        var fraction = 0.0
        /// The connection failed: it tries again by itself.
        var waiting = false
        /// It cannot go on by itself.
        var failed = false
    }

    private struct Entry {
        /// What the server will make (one clip): her edits are compared with it.
        let base: DraftSnapshot
        /// What the editor opens (Voiceover: with all her clips).
        let opened: DraftSnapshot
        let file: URL
        /// Voiceover: the clips after the first one.
        var others: [URL] = []
        let duration: Double
        let session: CutSellSession
        /// Kept while there is something to save, also when she leaves the editor.
        var model: DraftEditorViewModel?
    }

    @Published private(set) var statuses: [String: Status] = [:]
    private var entries: [String: Entry] = [:]

    /// Selly Editor (LocalEdits): the editor open now, if any.
    private let phoneModels = NSMapTable<NSString, DraftEditorViewModel>.strongToWeakObjects()
    private var goingOnline: Set<String> = []

    func snapshot(_ projectID: String) -> DraftSnapshot? { entries[projectID]?.opened ?? LocalEdits.snapshot(projectID) }
    func model(_ projectID: String) -> DraftEditorViewModel? {
        entries[projectID]?.model ?? phoneModels.object(forKey: projectID as NSString)
    }
    func isOpen(_ projectID: String) -> Bool { entries[projectID] != nil || LocalEdits.has(projectID) }
    func attach(_ model: DraftEditorViewModel) {
        if entries[model.project.projectID] != nil { entries[model.project.projectID]?.model = model; return }
        phoneModels.setObject(model, forKey: model.project.projectID as NSString)
    }

    /// Selly Editor: the video from Photos stays on this iPhone. The server only gets the project's name (so it is in
    /// Edits); no video is uploaded and the engine does nothing (PO 30 Dec).
    func open(_ asset: PHAsset, appState: AppState, say: @escaping @MainActor (String) -> Void) async throws -> Project {
        guard let session = appState.session else { throw UploadFlowError.notSignedIn }
        let began = Date()
        let video = try await GalleryExport.export(asset, name: nil, progress: { part in
            Task { @MainActor in say("Downloading from iCloud · \(Int(part * 100)) %") }
        })
        say("Opening the editor…")
        let measured = (try? await AVURLAsset(url: video.url).load(.duration).seconds) ?? 0
        let duration = ((measured.isFinite && measured > 0 ? measured : video.duration) * 1000).rounded() / 1000
        let project: Project
        do {
            project = try await Retry.run("project") { try await appState.createProject(title: CreateFlowView.cutTitle([video])) }
        } catch {
            try? FileManager.default.removeItem(at: video.url)
            throw error
        }
        let id = project.projectID
        let suffix = video.url.pathExtension.isEmpty ? "mov" : video.url.pathExtension.lowercased()
        guard let uri = LocalEdits.keep(video.url, projectID: id, name: "video.\(suffix)", move: true),
              let file = LocalEdits.url(forURI: uri) else {
            try? FileManager.default.removeItem(at: video.url)
            try? await appState.deleteProject(project)
            throw UploadFlowError.phoneIsFull
        }
        let base = LocalDraft.snapshot(projectID: id, userID: session.userID, uri: uri, file: file, duration: duration)
        guard LocalEdits.save(.init(projectID: id, userID: session.userID, uri: uri, duration: duration, draft: base.draft)) else {
            LocalEdits.remove(id)
            try? await appState.deleteProject(project)
            throw UploadFlowError.phoneIsFull
        }
        CutSellDiagnostics.log("phone_editor_open", ["seconds": String(format: "%.1f", Date().timeIntervalSince(began))])
        Task { if let image = await CutTracker.firstFrame(of: file) { ThumbnailStore.shared.save(image, for: id) } }
        return project
    }

    // MARK: A video of this iPhone goes online, only when she asks for something made on the server

    func goOnline(_ projectID: String) {
        guard LocalEdits.has(projectID), !goingOnline.contains(projectID), let model = model(projectID) else { return }
        goingOnline.insert(projectID)
        statuses[projectID] = Status()
        Task {
            defer { goingOnline.remove(projectID) }
            guard await AIConsentCenter.shared.ensure() else { statuses[projectID] = nil; return }
            await publish(projectID, model: model)
        }
    }

    private func publish(_ id: String, model: DraftEditorViewModel) async {
        guard let record = LocalEdits.load(id), let main = LocalEdits.url(forURI: record.uri) else { statuses[id]?.failed = true; return }
        let session = model.session
        let time = BackgroundTime("cutsell-phone-editor")
        time.begin()
        ActiveUploads.shared.insert(id)
        defer { time.end(); ActiveUploads.shared.remove(id) }
        var online: [String: String] = [:]
        do {
            let clips = LocalEdits.refs(in: model.snapshot?.draft ?? .null).compactMap { SourceVideoCache.localURL(forURI: $0) }
            let sizes = ([main] + clips).map { Double(((try? FileManager.default.attributesOfItem(atPath: $0.path))?[.size] as? NSNumber)?.int64Value ?? 1) }
            online[record.uri] = try await send(record.uri, id: id, session: session) { part in
                Task { @MainActor in LocalFirst.shared.uploaded(id, Self.whole(sizes, sent: 0, part: part)) }
            }
            let body = CutSubmitter.CloneJobBody(
                project_id: id, user_id: session.userID,
                background: .init(uri: online[record.uri] ?? "", original_name: LocalDraft.name, duration_sec: record.duration), clones: [], captions: false)
            struct Answer: Decodable { let job_id: String }
            let job = try await persist(id) {
                let answer: Answer = try await APIClient.shared.request("/v1/clones/jobs", method: "POST", body: body, timeout: 30)
                return answer.job_id
            }
            try await waitForDraft(id, job: job, session: session)
            let base = LocalDraft.snapshot(projectID: id, userID: session.userID, uri: record.uri, file: main, duration: record.duration)
            // What she adds meanwhile goes up too: again until nothing in the draft is only on this iPhone.
            var sent = 1
            while true {
                for uri in LocalEdits.refs(in: model.snapshot?.draft ?? .null).sorted() where online[uri] == nil {
                    let index = min(sent, sizes.count - 1)
                    online[uri] = try await send(uri, id: id, session: session) { part in
                        Task { @MainActor in LocalFirst.shared.uploaded(id, Self.whole(sizes, sent: index, part: part)) }
                    }
                    sent += 1
                }
                if await model.goLive(base: base.draft, online: online) { break }
                try await Task.sleep(nanoseconds: 2_000_000_000)
            }
            for (phone, uri) in online {
                if let file = LocalEdits.url(forURI: phone) { await SourceVideoCache.shared.store(fileURL: file, uri: uri) }
            }
            LocalEdits.remove(id)
            statuses[id] = nil
            AppStateBridge.markReady?(id)
            try? await AppStateBridge.refreshProjects?()
            CutSellDiagnostics.log("phone_editor_online", ["files": String(online.count)])
            await model.load()
        } catch {
            CutSellDiagnostics.log("phone_editor_online_failed", Retry.fields(error))
            statuses[id]?.waiting = false
            statuses[id]?.failed = true
        }
    }

    /// One file of the draft to the server, by what it is (its name says it); returns its address there.
    private func send(_ uri: String, id: String, session: CutSellSession, progress: @escaping @Sendable (Double) -> Void) async throws -> String {
        let name = LocalEdits.name(ofURI: uri)
        if name.hasPrefix("voice_") {
            guard let file = VoiceOverStore.url(for: uri) else { throw UploadError.emptyFile }
            let asset = try await persist(id) { try await VoiceOverImportManager.shared.importAudio(fileURL: file, projectID: id, session: session) }
            VoiceOverStore.save(file, assetID: asset.assetID)
            return asset.assetID
        }
        if name.hasPrefix("overlay_") || name.hasPrefix("background_") {
            let kept = OverlayMediaStore.localURL(forURI: uri)
            guard let file = kept ?? LocalEdits.url(forURI: uri) else { throw UploadError.emptyFile }
            let sent = try await persist(id) { try await OverlayUploadManager.shared.upload(fileURL: file, projectID: id, session: session) }
            if let kept { OverlayMediaStore.link(uri: sent.uri, fileName: kept.lastPathComponent) }
            return sent.uri
        }
        guard let file = LocalEdits.url(forURI: uri) else { throw UploadError.emptyFile }
        let answer = try await persist(id) {
            try await MultipartUploadManager.shared.upload(fileURL: file, projectID: id, session: session,
                                                           contentType: EditorMediaInfo.contentType(for: file), progress: progress)
        }
        await MultipartUploadManager.shared.finished(fileURL: file, projectID: id)
        return answer.sourceURI
    }

    /// Voiceover: several clips, in her order.
    func open(_ assets: [PHAsset], voiceover: Bool, appState: AppState, say: @escaping @MainActor (String) -> Void) async throws -> Project {
        guard let session = appState.session else { throw UploadFlowError.notSignedIn }
        guard await AIConsentCenter.shared.ensure() else { throw AIConsentError.declined }
        let began = Date()
        var videos: [(video: LocalVideo, duration: Double)] = []
        for asset in assets {
            let video = try await GalleryExport.export(asset, name: nil, progress: { part in
                Task { @MainActor in say("Downloading from iCloud · \(Int(part * 100)) %") }
            })
            say("Opening the editor…")
            let measured = (try? await AVURLAsset(url: video.url).load(.duration).seconds) ?? 0
            videos.append((video, ((measured.isFinite && measured > 0 ? measured : video.duration) * 1000).rounded() / 1000))
        }
        guard let (video, duration) = videos.first else { throw UploadFlowError.notSignedIn }
        let project = try await Retry.run("project") { try await appState.createProject(title: CreateFlowView.cutTitle(videos.map(\.video))) }
        let id = project.projectID
        ActiveUploads.shared.insert(id)
        let start: MultipartStartResponse
        var others: [(id: String, uri: String, name: String, duration: Double)] = []
        do {
            start = try await MultipartUploadManager.shared.begin(fileURL: video.url, projectID: id, session: session, contentType: "video/quicktime")
            for (other, length) in videos.dropFirst() {
                let begun = try await MultipartUploadManager.shared.begin(fileURL: other.url, projectID: id, session: session, contentType: "video/quicktime")
                await SourceVideoCache.shared.store(fileURL: other.url, uri: begun.sourceURI)
                others.append(("broll_\(UUID().uuidString.prefix(8).lowercased())", begun.sourceURI, other.url.lastPathComponent, length))
            }
        } catch {
            ActiveUploads.shared.remove(id)
            throw error
        }
        await SourceVideoCache.shared.store(fileURL: video.url, uri: start.sourceURI)
        let base = LocalDraft.snapshot(projectID: id, userID: session.userID, uri: start.sourceURI, file: video.url, duration: duration)
        if voiceover { VoiceoverProjects.add(id) }
        entries[id] = Entry(base: base, opened: voiceover ? LocalDraft.adding(others, to: base) : base,
                            file: video.url, others: videos.dropFirst().map(\.video.url), duration: duration, session: session)
        statuses[id] = Status()
        CutSellDiagnostics.log("local_editor_open", ["seconds": String(format: "%.1f", Date().timeIntervalSince(began)),
                                                     "clips": String(videos.count), "voiceover": voiceover ? "yes" : "no"])
        Task { if let image = await CutTracker.firstFrame(of: video.url) { ThumbnailStore.shared.save(image, for: id) } }
        Task { await send(id) }
        return project
    }

    func retry(_ projectID: String) {
        guard statuses[projectID]?.failed == true else { return }
        if LocalEdits.has(projectID) { goOnline(projectID); return }
        statuses[projectID] = Status()
        Task { await send(projectID) }
    }

    /// Upload → the project on the server → her edits. Every step tries again by itself while CutSell is open.
    private func send(_ id: String) async {
        guard let entry = entries[id] else { return }
        let time = BackgroundTime("cutsell-local-editor")
        time.begin()
        defer { time.end() }
        do {
            let files = [entry.file] + entry.others
            let sizes = files.map { Double(((try? FileManager.default.attributesOfItem(atPath: $0.path))?[.size] as? NSNumber)?.int64Value ?? 1) }
            var uri = ""
            for (index, file) in files.enumerated() {
                let sent = try await persist(id) {
                    try await MultipartUploadManager.shared.upload(
                        fileURL: file, projectID: id, session: entry.session, contentType: "video/quicktime",
                        progress: { part in Task { @MainActor in LocalFirst.shared.uploaded(id, Self.whole(sizes, sent: index, part: part)) } }).sourceURI
                }
                if index == 0 { uri = sent }
            }
            let body = CutSubmitter.CloneJobBody(
                project_id: id, user_id: entry.session.userID,
                background: .init(uri: uri, original_name: LocalDraft.name, duration_sec: entry.duration), clones: [], captions: false)
            struct Answer: Decodable { let job_id: String }
            let job = try await persist(id) {
                let answer: Answer = try await APIClient.shared.request("/v1/clones/jobs", method: "POST", body: body, timeout: 30)
                return answer.job_id
            }
            try await waitForDraft(id, job: job, session: entry.session)
            if let model = entries[id]?.model {
                try await persist(id) { if await model.goLive(base: entry.base.draft) == false { throw URLError(.notConnectedToInternet) } }
            }
            let model = entries[id]?.model
            entries[id] = nil
            statuses[id] = nil
            ActiveUploads.shared.remove(id)
            for file in files { await MultipartUploadManager.shared.finished(fileURL: file, projectID: id) }
            AppStateBridge.markReady?(id)
            try? await AppStateBridge.refreshProjects?()
            CutSellDiagnostics.log("local_editor_saved", [:])
            await model?.load()
        } catch {
            CutSellDiagnostics.log("local_editor_failed", Retry.fields(error))
            statuses[id]?.waiting = false
            statuses[id]?.failed = true
        }
    }

    /// How much of all her clips is up: `sent` whole files and a part of the next one.
    nonisolated static func whole(_ sizes: [Double], sent: Int, part: Double) -> Double {
        let total = sizes.reduce(0, +)
        guard total > 0, sizes.indices.contains(sent) else { return 0 }
        return min(1, (sizes.prefix(sent).reduce(0, +) + sizes[sent] * max(0, min(1, part))) / total)
    }

    private func uploaded(_ id: String, _ part: Double) {
        // Whole steps only: nothing on screen changes for less.
        let value = (part * 100).rounded() / 100
        if statuses[id]?.fraction != value || statuses[id]?.waiting == true { statuses[id]?.fraction = value; statuses[id]?.waiting = false }
    }

    /// `step` until it works; stops only when trying again cannot help (the file is gone, the server refuses it).
    @discardableResult
    private func persist<T>(_ id: String, _ step: () async throws -> T) async throws -> T {
        var wait: UInt64 = 3
        while true {
            do {
                let value = try await step()
                statuses[id]?.waiting = false
                return value
            } catch {
                let kept = entries[id]?.file ?? LocalEdits.load(id).flatMap { LocalEdits.url(forURI: $0.uri) }
                guard Retry.retriable(error), !(error is CancellationError), let file = kept,
                      FileManager.default.fileExists(atPath: file.path) else { throw error }
                statuses[id]?.waiting = true
                try await Task.sleep(nanoseconds: wait * 1_000_000_000)
                wait = min(30, wait * 2)
            }
        }
    }

    private func waitForDraft(_ id: String, job: String, session: CutSellSession) async throws {
        while true {
            if let status: JobStatus = try? await APIClient.shared.request("/v1/jobs/\(job)") {
                if status.state == "finished" { return }
                if ["failed", "canceled"].contains(status.state) { throw APIError.http(422, status.error ?? "job failed") }
            } else {
                let ready: DraftSnapshot? = try? await APIClient.shared.request(
                    "/v1/projects/\(id)/draft", query: [URLQueryItem(name: "user_id", value: session.userID)])
                if ready != nil { return }
            }
            try await Task.sleep(nanoseconds: 1_500_000_000)
        }
    }
}

/// "Saving your video · 40 %" over the editor while the video goes up.
struct LocalFirstBanner: View {
    let projectID: String
    @ObservedObject private var local = LocalFirst.shared

    static func text(_ status: LocalFirst.Status) -> String {
        if status.failed { return "Your video wasn’t saved. Tap to try again." }
        if status.waiting { return "No connection. Keep CutSell open; we keep trying." }
        return "Saving your video · \(Int(status.fraction * 100)) %"
    }

    var body: some View {
        if let status = local.statuses[projectID] {
            Button { local.retry(projectID) } label: {
                Text(L10n.tr(Self.text(status))).font(CS.jakarta(12, .semibold)).foregroundStyle(.white).monospacedDigit()
                    .lineLimit(2).multilineTextAlignment(.center)
                    .padding(.horizontal, 12).padding(.vertical, 7)
                    .background(Capsule().fill(Color(fixed: 0x0B1020, opacity: 0.72)))
            }
            .buttonStyle(.plain)
            .allowsHitTesting(status.failed)
            .frame(maxWidth: 210)
            .accessibilityIdentifier("localEditorSaving")
        }
    }
}
