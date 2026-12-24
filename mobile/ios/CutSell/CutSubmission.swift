import Foundation
import UIKit

/// Uploads the chosen videos and starts the AI cut. This is the same pipeline the app always used
/// (prepare → create project → save a resumable record → multipart upload → /v1/flow-b/jobs);
/// it only moved here so the camera, the gallery and "resume upload" all share one copy.
@MainActor
final class CutSubmitter: ObservableObject {
    @Published private(set) var progress = 0.0
    @Published private(set) var statusText = ""
    @Published private(set) var isSubmitting = false
    /// The server job of the last cut started (for the Processing screen).
    @Published private(set) var lastJobID: String?
    /// Build 19: the step shown on the Processing screen with ITS real % ("Downloading from iCloud",
    /// "Preparing your video", "Uploading your video"…); nil percent = no % for that step.
    @Published private(set) var stageTitle = "Getting your video ready"
    @Published private(set) var stagePercent: Int?
    /// Last time anything moved (a byte, a step, a retry): the 90 s stall watch reads it.
    private(set) var lastActivity = Date()
    /// The last error a retry saw, in plain words (shown if the upload stalls).
    private(set) var lastError: String?
    /// The project of the cut being sent (a stalled upload is resumed into it).
    private(set) var currentProjectID: String?

    /// Clears the previous cut's progress before a new one starts.
    func reset() {
        progress = 0
        statusText = ""
        lastJobID = nil
        stageTitle = "Getting your video ready"
        stagePercent = nil
        lastError = nil
        currentProjectID = nil
        loggedTenths = [:]
        touch()
    }

    /// Clon in layers (CloneSubmission.swift) sets these through here (they stay read-only outside this file).
    func isSubmittingClone(_ on: Bool) { isSubmitting = on; if on { progress = 0 } }
    func setCloneProgress(_ value: Double) { progress = min(1, max(0, value)) }
    func markCloneProject(_ id: String) { currentProjectID = id }

    func touch() {
        lastActivity = Date()
        if stalled != nil {
            stalled = nil
            CutSellDiagnostics.log("upload_moving_again", [:])
        }
    }

    /// Build 21: "No data sent for 90 seconds…" while the upload keeps trying (nothing is
    /// cancelled); nil again as soon as a byte moves.
    @Published private(set) var stalled: String?
    func markStalled(_ detail: String) { stalled = detail }
    func clearStalled() { stalled = nil }

    /// "Try again" on a paused upload: restarts only the parts in flight.
    func restartStuckParts() {
        CutSellDiagnostics.log("upload_try_again", ["step": stageTitle])
        MultipartUploadManager.restartStuckParts()
        touch()
    }

    /// Build 24: the Edits · Processing row of the cut being sent now (its state follows each step).
    var queueItem: UUID?
    /// Build 26: set while the videos of one Bulk send are submitted ({"bulk_size": "3", "bulk_id": …}). Sent in each
    /// source's metadata so the server caches the cut engine's fixed instructions for that send only.
    var bulkTag: [String: String]?
    /// 23 Oct (PO): what she is promoting ("What are you promoting?"), sent in each source's metadata and used to place
    /// the new project in that product right away. nil = Detect for me / not asked.
    var promoting: PromotingChoice.Pick?
    /// Green screen mode (6 Dec): kept for the new project; the editor puts it in the draft when it opens.
    var greenScreen: GreenScreenChoice.Pick?

    /// The Bulk tag + the chosen brand / product.
    private var tags: [String: String]? {
        guard let promoting else { return bulkTag }
        return (bulkTag ?? [:]).merging(promoting.metadata) { own, _ in own }
    }

    /// Source metadata: the Bulk tag and the Photos album name (a free brand / product hint). nil when empty.
    static func metadata(_ bulk: [String: String]?, album: String?) -> [String: String]? {
        var out = bulk ?? [:]
        if let album, !album.isEmpty { out["album_hint"] = album }
        return out.isEmpty ? nil : out
    }

    /// One step and its real % (0...1), shown as it is.
    func stage(_ title: String, _ fraction: Double? = nil) {
        let percent = fraction.map { Int((min(1, max(0, $0)) * 100).rounded(.down)) }
        if title != stageTitle || percent != stagePercent {
            stageTitle = title
            stagePercent = percent
            touch()
            let serverSide = title.contains("Cutting your video") || title.contains("Starting your cut")
            ProcessingQueue.shared.update(queueItem, state: serverSide ? .processing(0) : .uploading(percent ?? 0))
        }
    }

    /// Diagnostics: one event per 10 % of a step (the report keeps the last 50 events).
    private var loggedTenths: [String: Int] = [:]
    func logStep(_ event: String, _ fraction: Double) {
        let tenth = Int((min(1, max(0, fraction)) * 10).rounded(.down))
        guard tenth > (loggedTenths[event] ?? -1) else { return }
        loggedTenths[event] = tenth
        CutSellDiagnostics.log(event, ["percent": String(tenth * 10)])
    }

    /// A retry happened (the work is alive; the screen keeps the step).
    func retried(_ error: String) {
        lastError = error
        touch()
    }

    /// Shows a step that happens before uploading (e.g. copying from Photos).
    func announce(_ text: String) {
        statusText = text
        stage(text.replacingOccurrences(of: "…", with: ""))
    }

    /// Mode names stored in resumable uploads (`PendingCutRecord.mode`); unchanged.
    static let singleMode = "Single clip"
    static let multipleMode = "Multiple clips"

    /// Starts one cut from `videos` (one video, or several combined in order).
    /// Returns the project id. `progressRange` lets several cuts in a row share one progress bar.
    @discardableResult
    func submit(
        videos selected: [LocalVideo],
        title: String?,
        mode: String,
        audioOverlap: Bool,
        autoZoom: Bool = true,
        resumeProjectID: String?,
        appState: AppState,
        progressRange: ClosedRange<Double> = 0...1,
        label: String = ""
    ) async throws -> String {
        guard let session = appState.session else {
            CutSellDiagnostics.log("upload_failed", Retry.fields(UploadFlowError.notSignedIn, ["step": "start"]))
            throw UploadFlowError.notSignedIn
        }
        // Nothing is uploaded or processed before the AI notice is agreed to (once).
        guard await AIConsentCenter.shared.ensure() else { throw AIConsentError.declined }
        isSubmitting = true
        // Build 21: extra time from iOS when the creator leaves CutSell mid-upload, so every part is
        // handed to the background upload service (which then keeps sending with the app closed).
        let backgroundTime = BackgroundTime()
        backgroundTime.begin()
        // Build 22: fresh time from iOS once every part is on R2, for "complete" and the start of the
        // processing (on 18 Oct iOS suspended CutSell right after "complete" was sent: the cut never started).
        let finishing = BackgroundTime("cutsell-finish")
        if let resumeProjectID { ActiveUploads.shared.insert(resumeProjectID) }
        defer { isSubmitting = false; backgroundTime.end(); finishing.end() }
        let span = progressRange.upperBound - progressRange.lowerBound
        func report(_ value: Double) { progress = progressRange.lowerBound + span * min(1, max(0, value)) }
        func say(_ text: String) { statusText = label.isEmpty ? text : "\(label) · \(text)" }
        report(0)
        var transientPreparedFiles: [URL] = []
        var pendingSaved = resumeProjectID != nil
        var createdProjectID = resumeProjectID
        defer { if let id = createdProjectID { ActiveUploads.shared.remove(id) } }

        do {
            var uploadVideos: [LocalVideo]
            // PO 28 Oct (speed): with "audio first", a 4K / heavy video no longer waits to be made lighter
            // before its cut starts: the voice goes first, the lighter copy is made in the background.
            var voiceFirst = false
            if resumeProjectID == nil { voiceFirst = await ServerCapabilities.audioFirst() }
            var deferred: Set<Int> = []
            if resumeProjectID != nil {
                uploadVideos = selected
                say("Resuming upload…")
            } else {
                var preparedVideos: [LocalVideo] = []
                for (index, video) in selected.enumerated() {
                    // iCloud light: the original is still downloading; it is uploaded as it is.
                    if video.cloudAssetID != nil { preparedVideos.append(video); continue }
                    // A B-roll photo is uploaded as it is (a JPEG).
                    if video.isPhoto { preparedVideos.append(video); continue }
                    if voiceFirst, await VideoPreparation.shared.needsLighterCopy(fileURL: video.url) {
                        deferred.insert(index)
                        preparedVideos.append(video)
                        CutSellDiagnostics.log("prepare_deferred", ["source_order": String(index)])
                        continue
                    }
                    say("Preparing \(index + 1) of \(selected.count)…")
                    let title = selected.count > 1 ? "Preparing video \(index + 1) of \(selected.count)" : "Preparing your video"
                    stage(title)
                    let prepared = try await VideoPreparation.shared.prepare(
                        fileURL: video.url,
                        contentType: video.contentType
                    ) { [weak self] fraction in
                        Task { @MainActor in
                            self?.stage(title, fraction)
                            self?.logStep("prepare_progress", fraction)
                        }
                    }
                    if prepared.wasTranscoded { transientPreparedFiles.append(prepared.url) }
                    // Keeps the album hint and the B-roll / voice tags (build 79 lost them here).
                    preparedVideos.append(video.movedTo(prepared.url, contentType: prepared.contentType))
                }
                uploadVideos = preparedVideos
            }

            let projectID: String
            if let resumeProjectID {
                projectID = resumeProjectID
            } else {
                say("Creating project…")
                stage("Creating your project")
                let createStarted = Date()
                let cleanTitle = title?.trimmingCharacters(in: .whitespacesAndNewlines)
                let project = try await Retry.run("project", onRetry: { [weak self] _, error in
                    self?.retried(Retry.short(error))
                }) {
                    try await appState.createProject(title: (cleanTitle?.isEmpty ?? true) ? nil : cleanTitle)
                }
                CutSellDiagnostics.log("project_created", ["seconds": String(format: "%.1f", Date().timeIntervalSince(createStarted))])
                createdProjectID = project.projectID
                PromotingChoice.place(projectID: project.projectID, pick: promoting, session: session)
                GreenScreenChoice.place(projectID: project.projectID, pick: greenScreen)
                OriginalLinks.noteProject(project.projectID, photosID: uploadVideos.first.flatMap {
                    $0.cloudAssetID ?? OriginalLinks.photosID(forFile: $0.url)
                })
                ActiveUploads.shared.insert(project.projectID)
                currentProjectID = project.projectID
                projectID = project.projectID
                let pending = PendingCutRecord(
                    projectID: projectID,
                    title: project.title,
                    mode: mode,
                    audioOverlap: audioOverlap,
                    autoZoom: autoZoom,
                    videos: uploadVideos.map {
                        PendingCutVideo(
                            filePath: $0.url.path,
                            name: $0.name,
                            duration: $0.duration,
                            contentType: $0.contentType,
                            cloudAssetID: $0.cloudAssetID,
                            expectedBytes: $0.expectedBytes,
                            clipTags: $0.clipTags.isEmpty ? nil : $0.clipTags,
                            albumHint: $0.albumHint
                        )
                    }.enumerated().map { index, item in
                        var item = item
                        if deferred.contains(index) { item.prepareBeforeUpload = true }
                        return item
                    },
                    createdAt: Date()
                )
                await PendingCutStore.shared.save(pending)
                pendingSaved = true
                transientPreparedFiles.removeAll()
            }

            currentProjectID = projectID
            // Build 23 (audio first): the cut starts from the voice (a few hundred KB) while the full
            // video uploads in the background; an older server keeps the whole-video flow below.
            if resumeProjectID == nil, voiceFirst,
               let jobID = try await startFromVoice(projectID: projectID, session: session, videos: uploadVideos,
                                                    audioOverlap: audioOverlap, autoZoom: autoZoom, reserved: deferred) {
                lastJobID = jobID
                report(1)
                try? await appState.refreshProjects()
                return projectID
            }
            // The whole-video flow uploads the lighter copies: the ones deferred above are made now.
            for index in deferred.sorted() {
                let video = uploadVideos[index]
                let title = uploadVideos.count > 1 ? "Preparing video \(index + 1) of \(uploadVideos.count)" : "Preparing your video"
                stage(title)
                let prepared = try await VideoPreparation.shared.prepare(fileURL: video.url, contentType: video.contentType) { [weak self] fraction in
                    Task { @MainActor in self?.stage(title, fraction) }
                }
                if prepared.wasTranscoded { transientPreparedFiles.append(prepared.url) }
                uploadVideos[index] = video.movedTo(prepared.url, contentType: prepared.contentType)
            }
            // The whole-video flow needs every original on the iPhone (iCloud light falls back here).
            for (index, video) in uploadVideos.enumerated() where video.cloudAssetID != nil
                && !FileManager.default.fileExists(atPath: video.url.path) {
                let title = uploadVideos.count > 1 ? "Clip \(index + 1) of \(uploadVideos.count) · Downloading from iCloud" : "Downloading from iCloud"
                stage(title, 0)
                try await GalleryExport.downloadOriginal(assetID: video.cloudAssetID ?? "", to: video.url) { [weak self] fraction in
                    Task { @MainActor in self?.stage(title, fraction) }
                }
            }
            var sources: [SourceInput] = []
            for (index, video) in uploadVideos.enumerated() {
                say("Uploading \(index + 1) of \(uploadVideos.count)…")
                // Build 22: "Clip 2 of 3 · Uploading 40 %" (each clip its own upload).
                let uploadTitle = uploadVideos.count > 1 ? "Clip \(index + 1) of \(uploadVideos.count) · Uploading" : "Uploading your video"
                stage(uploadTitle, 0)
                let base = Double(index) / Double(uploadVideos.count)
                // D-133: bounded, diagnostics-only upload-timing log around
                // the EXISTING multipart upload call -- no networking change.
                let uploadStartedAt = Date()
                let fileMB = ((try? FileManager.default.attributesOfItem(atPath: video.url.path))?[.size] as? NSNumber)?.int64Value ?? 0
                CutSellDiagnostics.log("upload_started", [
                    "source_order": String(index),
                    "of": String(uploadVideos.count),
                    "content_type": video.contentType,
                    "mb": String(fileMB / 1_048_576),
                ])
                // Build 22: each clip is its own upload; when one fails it is tried again on its own (up to
                // 3 times, sending only the parts R2 does not have yet) -- the other clips are not touched.
                var clipAttempt = 1
                var clipResult: MultipartCompleteResponse?
                while clipResult == nil {
                    do {
                        clipResult = try await MultipartUploadManager.shared.upload(
                            fileURL: video.url,
                            projectID: projectID,
                            session: session,
                            contentType: video.contentType,
                            onRetry: { [weak self] error in Task { @MainActor in self?.retried(error) } },
                            onPartsUploaded: { Task { @MainActor in finishing.begin() } },
                            clipOrder: index,
                            progress: { [weak self] partProgress in
                                let overall = base + partProgress / Double(uploadVideos.count)
                                let lower = progressRange.lowerBound
                                Task { @MainActor in
                                    self?.progress = lower + span * min(1, max(0, overall))
                                    // Called only when more bytes went out: that is activity for the 90 s watch.
                                    self?.touch()
                                    self?.stage(uploadTitle, partProgress)
                                    self?.logStep(uploadVideos.count > 1 ? "upload_progress_clip\(index + 1)" : "upload_progress", partProgress)
                                }
                            }
                        )
                    } catch {
                        if error is CancellationError || Task.isCancelled || clipAttempt >= 3 || !Self.clipRetriable(error) {
                            CutSellDiagnostics.log("clip_upload_failed", Retry.fields(error, ["source_order": String(index),
                                                                                              "attempts": String(clipAttempt)]))
                            throw error
                        }
                        CutSellDiagnostics.log("clip_upload_retry", Retry.fields(error, ["source_order": String(index),
                                                                                         "attempt": String(clipAttempt)]))
                        retried(Retry.short(error))
                        clipAttempt += 1
                        try await Task.sleep(nanoseconds: 3_000_000_000)
                    }
                }
                guard let result = clipResult else { throw UploadError.incompleteUpload }
                // Keep this file on the phone for the editor's preview (no download later).
                await SourceVideoCache.shared.store(fileURL: video.url, uri: result.sourceURI)
                CutSellDiagnostics.log("upload_completed", [
                    "source_order": String(index),
                    "elapsed_s": String(format: "%.2f", Date().timeIntervalSince(uploadStartedAt)),
                ])
                sources.append(SourceInput(
                    originalName: video.url.lastPathComponent,
                    uri: result.sourceURI,
                    sourceOrder: index,
                    durationSec: video.duration,
                    metadata: ClipMark.sourceMetadata(Self.metadata(tags, album: video.albumHint), tags: video.clipTags)
                ))
            }

            say("Starting AI edit…")
            stage("Starting your cut")
            let jobID = try await Self.startJob(projectID: projectID, session: session, sources: sources,
                                                audioOverlap: audioOverlap, autoZoom: autoZoom,
                                                onRetry: { [weak self] error in self?.retried(error) },
                                                onWaiting: { [weak self] in self?.waitingForSlot() })
            lastJobID = jobID
            for video in uploadVideos { await MultipartUploadManager.shared.finished(fileURL: video.url, projectID: projectID) }
            await PendingCutStore.shared.remove(projectID: projectID, deleteLocalFiles: true)
            report(1)
            try? await appState.refreshProjects()
            return projectID
        } catch {
            CutSellDiagnostics.log("upload_failed", Retry.fields(error, ["reason": Retry.short(error), "step": stageTitle]))
            if !pendingSaved {
                for url in transientPreparedFiles { try? FileManager.default.removeItem(at: url) }
            }
            throw CutSubmitError(underlying: error, savedForResume: pendingSaved, projectID: pendingSaved ? createdProjectID : nil)
        }
    }
}

extension CutSubmitter {
    /// Build 23: voice of every clip → upload (small) → the cut starts → the videos go on uploading in
    /// the background (BackgroundVideoUploads). nil = a clip has no sound track (the whole-video flow
    /// is used instead). Every step is timed in Diagnostics.
    func startFromVoice(projectID: String, session: CutSellSession, videos: [LocalVideo], audioOverlap: Bool,
                        autoZoom: Bool, reserved: Set<Int> = []) async throws -> String? {
        let count = videos.count
        func clip(_ index: Int, _ text: String) -> String { count > 1 ? "Clip \(index + 1) of \(count) · \(text)" : text }
        var voices: [URL?] = []
        let extractStarted = Date()
        for (index, video) in videos.enumerated() {
            // B-roll shots (videos and photos) go over the voice: no voice of their own to extract or send.
            if video.isBroll { voices.append(nil); continue }
            stage(clip(index, "Preparing…"), 0)
            do {
                var voice = try await AudioExtractor.extractWithPeak(from: video.previewURL ?? video.url) { [weak self] fraction in
                    Task { @MainActor in self?.stage(clip(index, "Preparing…"), fraction) }
                }
                // 30 Oct (production): a gallery video's voice came out silent and the server found "no speech".
                // Silent from the small copy -> try the original; still silent -> the whole-video flow (the
                // server takes the sound from the video itself).
                if voice.peak < AudioExtractor.quietPeak, let preview = video.previewURL, preview != video.url,
                   FileManager.default.fileExists(atPath: video.url.path),
                   let original = try? await AudioExtractor.extractWithPeak(from: video.url) {
                    try? FileManager.default.removeItem(at: voice.url)
                    voice = original
                }
                if voice.peak < AudioExtractor.quietPeak {
                    try? FileManager.default.removeItem(at: voice.url)
                    for url in voices.compactMap({ $0 }) { try? FileManager.default.removeItem(at: url) }
                    CutSellDiagnostics.log("audio_first_skipped", ["reason": "quiet", "peak": String(format: "%.4f", voice.peak),
                                                                   "source_order": String(index)])
                    return nil
                }
                voices.append(voice.url)
            } catch AudioExtractor.Failure.noAudioTrack {
                CutSellDiagnostics.log("audio_first_skipped", ["reason": "no_audio_track", "source_order": String(index)])
                return nil
            }
        }
        CutSellDiagnostics.log("stage_timing", ["stage": "audio_extract", "seconds": String(format: "%.1f", Date().timeIntervalSince(extractStarted))])
        var starts: [MultipartStartResponse] = []
        for (index, video) in videos.enumerated() {
            // A video made lighter later only reserves its place now (its copy uploads there).
            var size = video.expectedBytes
            if reserved.contains(index),
               let bytes = ((try? FileManager.default.attributesOfItem(atPath: video.url.path))?[.size] as? NSNumber)?.int64Value {
                size = VideoPreparation.reservationBytes(bytes)
            }
            let start = try await MultipartUploadManager.shared.begin(fileURL: video.url, projectID: projectID, session: session,
                                                                      contentType: video.contentType, knownSize: size)
            // The editor plays the iPhone's own copy (the small iCloud copy until the original is here):
            // no download, even before the upload ends.
            await SourceVideoCache.shared.store(fileURL: video.previewURL ?? video.url, uri: start.sourceURI)
            starts.append(start)
        }
        let voiceStarted = Date()
        var sources: [SourceInput] = []
        for (index, video) in videos.enumerated() {
            var base = Self.metadata(tags, album: video.albumHint) ?? [:]
            if let voice = voices[index] {
                stage(clip(index, "Uploading audio…"), Double(index) / Double(count))
                let voiceURI = try await VoiceUpload.upload(fileURL: voice, projectID: projectID, session: session, order: index)
                try? FileManager.default.removeItem(at: voice)
                base["audio_uri"] = voiceURI
            }
            sources.append(SourceInput(originalName: video.url.lastPathComponent, uri: starts[index].sourceURI,
                                       sourceOrder: index, durationSec: video.duration,
                                       metadata: ClipMark.sourceMetadata(base.isEmpty ? nil : base, tags: video.clipTags)))
        }
        CutSellDiagnostics.log("stage_timing", ["stage": "audio_upload", "seconds": String(format: "%.1f", Date().timeIntervalSince(voiceStarted))])
        stage("Cutting your video…")
        let jobID = try await Self.startJob(projectID: projectID, session: session, sources: sources,
                                            audioOverlap: audioOverlap, autoZoom: autoZoom,
                                            onRetry: { [weak self] error in self?.retried(error) },
                                            onWaiting: { [weak self] in self?.waitingForSlot() })
        await PendingCutStore.shared.markStarted(projectID: projectID, jobID: jobID)
        if let record = await PendingCutStore.shared.record(projectID: projectID) {
            BackgroundVideoUploads.shared.start(record: record, session: session)
        }
        CutSellDiagnostics.log("audio_first_started", ["clips": String(count), "job_id": jobID])
        return jobID
    }

    /// A clip upload worth trying again on its own (a refused request -- 4xx -- would only fail again).
    nonisolated static func clipRetriable(_ error: Error) -> Bool {
        if error is AIConsentError || error is UploadFlowError { return false }
        if case UploadError.emptyFile = error { return false }
        return Retry.retriable(error)
    }

    /// How often a Queued video asks again for room (the server suggests 60 s).
    nonisolated static let slotRetrySeconds: UInt64 = 60

    /// The cut is waiting for room on the server: Queued, never an error.
    func waitingForSlot() {
        stageTitle = "Queued · it starts by itself when there's room"
        stagePercent = nil
        lastError = nil
        touch()
        ProcessingQueue.shared.update(queueItem, state: .queued)
    }

    /// Starts the AI cut on the server for sources already on R2. Logs processing_started, then
    /// job_submitted or job_submit_failed with the real code and message.
    static func startJob(projectID: String, session: CutSellSession, sources: [SourceInput], audioOverlap: Bool,
                         autoZoom: Bool, onRetry: ((String) -> Void)? = nil,
                         onWaiting: (() -> Void)? = nil) async throws -> String {
        struct Body: Encodable {
            let project_id: String
            let user_id: String
            let sources: [SourceInput]
            let language_hint: String?
            let audio_overlap: Bool
            /// Same choice under its canonical name (the API reads either).
            let dialogue_overlap_enabled: Bool
            let auto_zoom_enabled: Bool
        }
        CutSellDiagnostics.log("processing_started", ["sources": String(sources.count)])
        // 23 Oct (PO): "busy" (429: the user already has as many cuts being made as allowed) is never an error:
        // the video waits as Queued and is sent again by itself every minute until there is room.
        var waitingSince: Date?
        while true {
            do {
                let response: FlowBSubmitResponse = try await Retry.run("start cut", onRetry: { _, error in
                    if case APIError.http(429, let detail) = error, detail.contains("processing_concurrency_limit") { return }
                    onRetry?(Retry.short(error))
                }) {
                    if FakeBusy.take() { throw APIError.http(429, "processing_concurrency_limit") }
                    return try await APIClient.shared.request(
                    "/v1/flow-b/jobs",
                    method: "POST",
                    body: Body(project_id: projectID, user_id: session.userID, sources: sources, language_hint: nil,
                               audio_overlap: audioOverlap, dialogue_overlap_enabled: audioOverlap, auto_zoom_enabled: autoZoom),
                    timeout: 30
                ) }
                if let since = waitingSince {
                    CutSellDiagnostics.log("job_slot_free", ["waited_s": String(format: "%.0f", Date().timeIntervalSince(since))])
                }
                CutSellDiagnostics.log("job_submitted", ["job_id": response.jobID])
                return response.jobID
            } catch APIError.http(429, let detail) where detail.contains("processing_concurrency_limit") {
                // Only "busy" waits; another 429 (e.g. the plan's monthly minutes are used up) is shown as before.
                if waitingSince == nil {
                    waitingSince = Date()
                    CutSellDiagnostics.log("job_waiting_for_slot", [:])
                    onWaiting?()
                }
                try await Task.sleep(nanoseconds: FakeBusy.waitSeconds(Self.slotRetrySeconds) * 1_000_000_000)
            } catch {
                CutSellDiagnostics.log("job_submit_failed", Retry.fields(error))
                throw error
            }
        }
    }
}

/// Build 22: projects whose upload is running in this process right now (the finisher never starts a
/// second copy of the same upload).
@MainActor
final class ActiveUploads {
    static let shared = ActiveUploads()
    private(set) var ids: Set<String> = []
    func insert(_ id: String) { ids.insert(id) }
    func remove(_ id: String) { ids.remove(id) }
    func contains(_ id: String) -> Bool { ids.contains(id) }
}

/// A failed submission. `savedForResume` tells whether the upload record was already saved
/// (Edits then offers "Resume upload"); the message is the original error's.
struct CutSubmitError: LocalizedError {
    let underlying: Error
    let savedForResume: Bool
    /// The project created before the failure (its upload can be resumed with "Try again").
    var projectID: String? = nil

    var errorDescription: String? { underlying.localizedDescription }
}


/// Simulator probe only: `-CutSellFakeBusy N` answers "busy" (429) to the first N cut starts, and
/// `-CutSellSlotWait S` asks again after S seconds, to check the Queued path without loading the server.
enum FakeBusy {
    nonisolated(unsafe) private static var left: Int = {
        let args = ProcessInfo.processInfo.arguments
        guard let i = args.firstIndex(of: "-CutSellFakeBusy"), i + 1 < args.count else { return 0 }
        return Int(args[i + 1]) ?? 0
    }()
    private static let lock = NSLock()

    nonisolated static func take() -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard left > 0 else { return false }
        left -= 1
        return true
    }

    nonisolated static func waitSeconds(_ normal: UInt64) -> UInt64 {
        let args = ProcessInfo.processInfo.arguments
        guard let i = args.firstIndex(of: "-CutSellSlotWait"), i + 1 < args.count, let s = UInt64(args[i + 1]) else { return normal }
        return s
    }
}
