import AVFoundation
import ImageIO
import PhotosUI
import SwiftUI
import UIKit

// MARK: - Green screen mode
//
// 6 Dec 2026 (PO): her photo behind her, cut out on the iPhone (GreenScreen in MatchMotor.swift): free.
// v3, 8 Dec (PO; Figma 3221:2 camera, 3223:2 / 3223:60 editor, 3226:2 Export): the camera opens straight from
// Create with; she picks a photo or a VIDEO there and sees herself on it live; her video goes straight to Edit
// (no Clean Cut, no captions); in Edit the "Green screen" button changes the background and she moves herself with
// her fingers. No colours any more (old drafts with a colour still draw).

enum GreenScreenChoice {
    struct Pick: Codable, Equatable {
        /// "photo" (a .jpg on this iPhone, in `folder`), "video" (a .mov / .mp4 there) or "color" (RRGGBB, old).
        var kind: String
        var file: String?
        var color: String?
        var name: String
        /// A video's first frame (.jpg in `folder`) and its length, for the tiles.
        var thumb: String? = nil
        var seconds: Double? = nil
        /// The camera's BG sound (a video's own sound under hers) and Edge (a crisper outline).
        var sound: Bool? = nil
        var sharpEdge: Bool? = nil

        var localURL: URL? { file.map { GreenScreenChoice.folder.appendingPathComponent($0) } }
        var thumbURL: URL? { thumb.map { GreenScreenChoice.folder.appendingPathComponent($0) } }
        var isVideo: Bool { kind == "video" }

        /// The same background (the switches aside).
        func same(_ other: Pick?) -> Bool { other.map { $0.kind == kind && $0.file == file && $0.color == color } ?? false }
    }

    /// 24 Dec (PO): the camera always opens on plain green, never on the last photo or video she used.
    static let plainGreen = Pick(kind: "color", file: nil, color: "00B140", name: "Green")

    /// The pick of the Green screen flow being opened now; captured by each job when it is made.
    nonisolated(unsafe) static var current: Pick?

    static let folder: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let url = base.appendingPathComponent("GreenScreen", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    // MARK: Her backgrounds (newest first): photos and videos

    private static let libraryKey = "greenscreen.library.v1"

    static var library: [Pick] {
        get {
            guard let data = UserDefaults.standard.data(forKey: libraryKey),
                  let list = try? JSONDecoder().decode([Pick].self, from: data) else { return [] }
            return list.filter { $0.localURL.map { FileManager.default.fileExists(atPath: $0.path) } ?? false }
        }
        set {
            let photos = newValue.filter { $0.kind == "photo" }.prefix(12)
            let videos = newValue.filter { $0.kind == "video" }.prefix(12)
            let kept = newValue.filter { pick in photos.contains(pick) || videos.contains(pick) }
            UserDefaults.standard.set(try? JSONEncoder().encode(kept), forKey: libraryKey)
        }
    }

    static var photos: [Pick] { library.filter { $0.kind == "photo" } }
    static var videos: [Pick] { library.filter { $0.kind == "video" } }

    /// Saves her photo as a .jpg (max 1920 px, the server only accepts .jpg backgrounds) and adds it first.
    /// 8 Dec (PO: "muy lento"): ImageIO makes the small copy straight from the file (no full-size decode), off the
    /// main thread.
    @discardableResult
    static func addPhoto(_ data: Data, name: String) async -> Pick? {
        let file = "bg_\(UUID().uuidString.prefix(8)).jpg"
        let target = folder.appendingPathComponent(file)
        let ok = await Task.detached(priority: .userInitiated) { () -> Bool in
            guard let source = CGImageSourceCreateWithData(data as CFData, nil),
                  let small = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                      kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                      kCGImageSourceThumbnailMaxPixelSize: 1920] as CFDictionary),
                  let jpg = UIImage(cgImage: small).jpegData(compressionQuality: 0.85) else { return false }
            return (try? jpg.write(to: target)) != nil
        }.value
        guard ok else { return nil }
        let pick = Pick(kind: "photo", file: file, color: nil, name: name)
        library = [pick] + library
        return pick
    }

    /// Keeps a light copy of her video (max 1280 px, up to 60 s: it only plays behind her, so it uploads and plays
    /// fast -- PO 8 Dec "muy lento"), its first frame and its length; adds it first.
    @discardableResult
    static func addVideo(_ url: URL, name: String) async -> Pick? {
        let id = UUID().uuidString.prefix(8)
        let file = "bgv_\(id).mp4", thumb = "bgv_\(id).jpg"
        let destination = folder.appendingPathComponent(file)
        try? FileManager.default.removeItem(at: destination)
        let original = AVURLAsset(url: url)
        guard let seconds = try? await original.load(.duration).seconds, seconds > 0.1,
              (try? await original.loadTracks(withMediaType: .video).first) != nil else { return nil }
        var kept = false
        if let session = AVAssetExportSession(asset: original, presetName: AVAssetExportPreset1280x720) {
            session.outputURL = destination
            session.outputFileType = .mp4
            session.shouldOptimizeForNetworkUse = true
            session.timeRange = CMTimeRange(start: .zero, duration: CMTime(seconds: min(seconds, 60), preferredTimescale: 600))
            await withCheckedContinuation { done in session.exportAsynchronously { done.resume() } }
            kept = session.status == .completed
        }
        if !kept {   // the light copy failed: keep hers as it is
            try? FileManager.default.removeItem(at: destination)
            guard (try? FileManager.default.copyItem(at: url, to: destination)) != nil else { return nil }
        }
        try? FileManager.default.removeItem(at: url)
        let asset = AVURLAsset(url: destination)
        let length = (try? await asset.load(.duration).seconds) ?? seconds
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 400, height: 400)
        if let frame = try? await generator.image(at: CMTime(seconds: min(0.2, length / 2), preferredTimescale: 600)).image,
           let jpg = UIImage(cgImage: frame).jpegData(compressionQuality: 0.8) {
            try? jpg.write(to: folder.appendingPathComponent(thumb))
        }
        let pick = Pick(kind: "video", file: file, color: nil, name: name, thumb: thumb, seconds: length)
        library = [pick] + library
        return pick
    }

    static func resized(_ image: UIImage, longSide: CGFloat) -> UIImage {
        let size = image.size
        let scale = min(1, longSide / max(size.width, size.height, 1))
        let target = CGSize(width: (size.width * scale).rounded(), height: (size.height * scale).rounded())
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        return UIGraphicsImageRenderer(size: target, format: format).image { _ in image.draw(in: CGRect(origin: .zero, size: target)) }
    }

    /// "▶ 0:12" on a video tile.
    static func clock(_ seconds: Double?) -> String {
        let s = Int((seconds ?? 0).rounded())
        return "▶ \(s / 60):" + String(format: "%02d", s % 60)
    }

    // MARK: Pending per project (set when the project is made, used when the editor opens it)

    private static let pendingKey = "greenscreen.pending.v1"

    static var pending: [String: Pick] {
        get {
            guard let data = UserDefaults.standard.data(forKey: pendingKey),
                  let map = try? JSONDecoder().decode([String: Pick].self, from: data) else { return [:] }
            return map
        }
        set { UserDefaults.standard.set(try? JSONEncoder().encode(newValue), forKey: pendingKey) }
    }

    static func place(projectID: String, pick: Pick?) {
        guard let pick else { return }
        pending[projectID] = pick
        CutSellDiagnostics.log("greenscreen_picked", ["kind": pick.kind])
    }

    // MARK: Projects made in Green screen v3 (straight to Edit, no captions, Export → post or B-roll)

    private static let projectsKey = "greenscreen.v3.projects"

    static func markProject(_ id: String) {
        var ids = UserDefaults.standard.stringArray(forKey: projectsKey) ?? []
        guard !ids.contains(id) else { return }
        ids.append(id)
        UserDefaults.standard.set(Array(ids.suffix(300)), forKey: projectsKey)
    }

    static func isProject(_ id: String) -> Bool {
        (UserDefaults.standard.stringArray(forKey: projectsKey) ?? []).contains(id)
    }

    /// The draft value for a colour, or for a photo / video already uploaded to the project (`uri`).
    static func draftValue(_ pick: Pick, uri: String? = nil) -> JSONValue? {
        var value: [String: JSONValue]
        if pick.kind == "color", let hex = pick.color {
            value = ["kind": .string("color"), "color": .string(hex)]
        } else if pick.kind == "video" {
            guard let uri, [".mp4", ".mov", ".m4v"].contains(where: uri.lowercased().hasSuffix) else { return nil }
            value = ["kind": .string("video"), "uri": .string(uri), "media_id": .string(pick.name),
                     "sound": .bool(pick.sound == true)]
        } else {
            guard let uri, uri.lowercased().hasSuffix(".jpg") || uri.lowercased().hasSuffix(".jpeg") else { return nil }
            value = ["kind": .string("photo"), "uri": .string(uri), "media_id": .string(pick.name)]
        }
        if pick.sharpEdge == true { value["edge"] = .string("sharp") }
        return .object(value)
    }
}

extension DraftEditorViewModel {
    /// Puts `pick` behind her in this cut (uploads the photo / video to the project first), keeping where she was
    /// moved. Returns false when it failed.
    @discardableResult
    func applyGreenScreen(_ pick: GreenScreenChoice.Pick) async -> Bool {
        var uri: String?
        if pick.kind == "photo" || pick.kind == "video" {
            guard let local = pick.localURL else { return false }
            if onPhone {
                uri = LocalEdits.keep(local, projectID: project.projectID,
                                      name: "background_\(UUID().uuidString.prefix(8)).\(local.pathExtension.lowercased())")
                guard uri != nil else { return false }
            } else { do {
                uri = try await OverlayUploadManager.shared.upload(fileURL: local, projectID: project.projectID,
                                                                   session: session).uri
            } catch {
                CutSellDiagnostics.log("greenscreen_upload_failed", Retry.fields(error, ["kind": pick.kind]))
                return false
            } }
            if let uri {
                if pick.kind == "video" {
                    BackdropVideoStore.shared.put(uri: uri, file: local)      // the preview plays it right away
                } else if let image = CIImage(contentsOf: local, options: [.applyOrientationProperty: true]) {
                    BackgroundStore.shared.put(uri: uri, image: image)
                }
            }
        }
        guard case .object(var value)? = GreenScreenChoice.draftValue(pick, uri: uri) else { return false }
        let person = greenScreenPerson
        if !person.isIdentity { value["person"] = person.json }
        if pick.sharpEdge == nil, displayDraft?["background"]?["edge"]?.stringValue == "sharp" { value["edge"] = .string("sharp") }
        if pick.sound == nil, pick.kind == "video", displayDraft?["background"]?["sound"]?.boolValue == true {
            value["sound"] = .bool(true)
        }
        await setDraftValue("background", .object(value))
        CutSellDiagnostics.log("greenscreen_applied", ["kind": pick.kind])
        return true
    }

    func removeGreenScreen() async {
        await setDraftValue("background", .null)
    }

    /// The first time the editor opens a cut made in Green screen mode: put the background she chose.
    func adoptPendingGreenScreen() async {
        let id = project.projectID
        guard let pick = GreenScreenChoice.pending[id], displayDraft != nil else { return }
        if hasGreenScreen { GreenScreenChoice.pending[id] = nil; return }
        if await applyGreenScreen(pick) { GreenScreenChoice.pending[id] = nil }
    }

    /// The uri of the photo / video behind her now (to show its tile as chosen).
    var greenScreenURI: String? { displayDraft?["background"]?["uri"]?.stringValue }
    var greenScreenKind: String? { displayDraft?["background"]?["kind"]?.stringValue }
}

// MARK: - The tiles (camera tray and editor panel): "+" Add, then her photos or videos

/// Figma 3221:2 / 3223:2: Add first, then her backgrounds; a video shows "▶ 0:12"; the chosen one has a blue ring.
struct GreenScreenTiles: View {
    let videos: Bool
    let items: [GreenScreenChoice.Pick]
    let chosen: GreenScreenChoice.Pick?
    var busy: GreenScreenChoice.Pick? = nil
    var size: CGFloat = 76
    var addLabel: String? = "Add"
    /// The camera has its own Upload button for this (PO 8 Dec), so its tray has no "+".
    var showAdd = true
    @Binding var adding: PhotosPickerItem?
    let onPick: (GreenScreenChoice.Pick) -> Void

    static let blue = Color(fixed: 0x1B46FA)

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(alignment: .top, spacing: 10) {
                if showAdd {
                PhotosPicker(selection: $adding, matching: videos ? .videos : .images, preferredItemEncoding: .current) {
                    VStack(spacing: 4) {
                        RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Color(fixed: 0xF3F5F9))
                            .overlay(Text("+").font(CS.jakarta(26, .semibold)).foregroundStyle(Color(fixed: 0x3A4152)))
                            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(Color(fixed: 0xE5E8F0), lineWidth: 1))
                            .frame(width: size, height: size)
                        if let addLabel {
                            Text(L10n.tr(addLabel)).font(CS.jakarta(11, .semibold)).foregroundStyle(Color(fixed: 0x3A4152))
                        }
                    }
                }
                .accessibilityIdentifier(videos ? "greenScreenAddVideo" : "greenScreenAddPhoto")
                }
                ForEach(items, id: \.file) { pick in
                    Button { onPick(pick) } label: { tile(pick) }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("greenScreenTile")
                }
            }
            .padding(.vertical, 2).padding(.horizontal, 1)
        }
    }

    private func tile(_ pick: GreenScreenChoice.Pick) -> some View {
        let on = pick.same(chosen)
        return ZStack(alignment: .bottomLeading) {
            Group {
                if let url = pick.isVideo ? pick.thumbURL : pick.localURL, let image = UIImage(contentsOfFile: url.path) {
                    Image(uiImage: image).resizable().scaledToFill()
                } else {
                    Color(fixed: 0xDDE3EE)
                }
            }
            .frame(width: size, height: size).clipped()
            if pick.isVideo {
                Text(verbatim: GreenScreenChoice.clock(pick.seconds)).font(CS.jakarta(10, .bold)).foregroundStyle(.white)
                    .padding(.horizontal, 6).frame(height: 18).background(Color.black.opacity(0.55), in: Capsule())
                    .padding(5)
            }
            if busy?.same(pick) == true {
                Color.black.opacity(0.35)
                ProgressView().tint(.white).frame(width: size, height: size)
            }
        }
        .frame(width: size, height: size)
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous)
            .stroke(on ? Self.blue : Color(fixed: 0xE5E8F0), lineWidth: on ? 2.5 : 1))
    }
}

/// Off | Photos | Videos (Figma: the blue pill on the chosen one).
struct GreenScreenTabs: View {
    enum Tab: Int, CaseIterable { case off, photos, videos }
    @Binding var tab: Tab
    var order: [Tab] = [.off, .photos, .videos]
    var height: CGFloat = 40

    var body: some View {
        HStack(spacing: 0) {
            ForEach(order, id: \.self) { item in
                Button { tab = item } label: {
                    Text(L10n.tr(Self.title(item))).font(CS.jakarta(13, .bold))
                        .foregroundStyle(tab == item ? .white : Color(fixed: 0x3A4152))
                        .frame(maxWidth: .infinity).frame(height: height - 8)
                        .background(tab == item ? GreenScreenTiles.blue : .clear, in: Capsule())
                }
                .buttonStyle(.plain).accessibilityIdentifier("greenScreenTab_\(Self.title(item))")
            }
        }
        .padding(4).frame(height: height)
        .background(Color(fixed: 0xEEF2F8), in: Capsule())
    }

    static func title(_ tab: Tab) -> String {
        switch tab {
        case .off: return "Off"
        case .photos: return "Photos"
        case .videos: return "Videos"
        }
    }
}

// MARK: - Editor panel "Green screen" (Figma 3223:2 / 3223:60)

struct GreenScreenPanelV3: View {
    @ObservedObject var model: DraftEditorViewModel
    let onClose: () -> Void

    @State private var tab: GreenScreenTabs.Tab
    @State private var photos = GreenScreenChoice.photos
    @State private var videos = GreenScreenChoice.videos
    @State private var adding: PhotosPickerItem?
    @State private var busy: GreenScreenChoice.Pick?
    @State private var failed = false
    @State private var drag: CGFloat = 0

    private static let ink = Color(fixed: 0x0B1020), gray = Color(fixed: 0x6B7385), blue = Color(fixed: 0x1B46FA)

    init(model: DraftEditorViewModel, onClose: @escaping () -> Void) {
        self.model = model
        self.onClose = onClose
        _tab = State(initialValue: model.greenScreenKind == "video" ? .videos : (model.hasGreenScreen ? .photos : .photos))
    }

    /// The tile of what is behind her now (matched by the file uploaded from this iPhone).
    private var chosen: GreenScreenChoice.Pick? {
        guard let uri = model.greenScreenURI else { return nil }
        let pool = model.greenScreenKind == "video" ? videos : photos
        return pool.first { pick in
            if pick.isVideo, let file = pick.localURL { return BackdropVideoStore.shared.file(for: uri) == file }
            return uri.hasSuffix(pick.file ?? "\u{0}") || UploadedBackgrounds.uri(for: pick) == uri
        }
    }

    private var moved: Bool { !model.greenScreenPerson.isIdentity }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Capsule().fill(Color(fixed: 0xCCD3E5)).frame(width: 40, height: 5)
                .frame(maxWidth: .infinity).padding(.top, 6)
            HStack(spacing: 8) {
                Text(L10n.tr("Green screen")).font(CS.jakarta(17, .heavy)).foregroundStyle(Self.ink)
                Spacer()
                Button {
                    Task { await model.setGreenScreenPerson(PersonPlacement()) }
                } label: {
                    Text(verbatim: "↺ " + L10n.tr("Reset")).font(CS.jakarta(14, .bold))
                        .foregroundStyle(moved ? Self.blue : Color(fixed: 0x99A1B3))
                        .frame(width: 92, height: 34)
                        .background(Color.white, in: Capsule())
                        .overlay(Capsule().stroke(moved ? Self.blue : Color(fixed: 0x99A1B3), lineWidth: 1.5))
                }
                .buttonStyle(.plain).disabled(!moved).accessibilityIdentifier("greenScreenReset")
                Button(action: onClose) {
                    Text(L10n.tr("Done")).font(CS.jakarta(14, .bold)).foregroundStyle(.white)
                        .frame(width: 90, height: 34).background(Self.blue, in: Capsule())
                }
                .buttonStyle(.plain).accessibilityIdentifier("greenScreenDone")
            }
            .padding(.top, 2)
            Text(L10n.tr("Touch yourself to move, size or turn · Swipe down to close"))
                .font(CS.jakarta(12, .medium)).foregroundStyle(Self.gray).lineLimit(1).minimumScaleFactor(0.8)
                .padding(.top, 6)
            GreenScreenTabs(tab: Binding(get: { tab }, set: { next in
                tab = next
                if next == .off { Task { await model.removeGreenScreen() } }
            }))
            .padding(.top, 12)
            if tab != .off {
                GreenScreenTiles(videos: tab == .videos, items: tab == .videos ? videos : photos, chosen: chosen,
                                 busy: busy, adding: $adding) { pick in apply(pick) }
                    .padding(.top, 12)
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 18).padding(.bottom, 12)
        .frame(maxWidth: .infinity, alignment: .topLeading).frame(height: 236)
        .background(Color.white, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 22, style: .continuous).stroke(Color(fixed: 0xE5E8F0), lineWidth: 1))
        .padding(.horizontal, 10)
        .offset(y: max(0, drag))
        .gesture(DragGesture(minimumDistance: 12).onChanged { drag = $0.translation.height }.onEnded { value in
            // Figma 3223:2: swipe down to close (Done does the same).
            if value.translation.height > 70 || value.predictedEndTranslation.height > 160 { onClose() }
            withAnimation(.easeOut(duration: 0.2)) { drag = 0 }
        })
        .onChange(of: adding) { _, item in
            guard let item else { return }
            Task {
                if tab == .videos {
                    if let imported = try? await item.loadTransferable(type: ImportedVideoFile.self),
                       let pick = await GreenScreenChoice.addVideo(imported.url, name: "Video \(videos.count + 1)") {
                        videos = GreenScreenChoice.videos
                        apply(pick)
                    }
                } else if let data = try? await item.loadTransferable(type: Data.self),
                          let pick = await GreenScreenChoice.addPhoto(data, name: "Photo \(photos.count + 1)") {
                    photos = GreenScreenChoice.photos
                    apply(pick)
                }
                adding = nil
            }
        }
        .alert(L10n.tr("Couldn't put this background"), isPresented: $failed) {
            Button(L10n.tr("OK"), role: .cancel) {}
        }
        .accessibilityIdentifier("greenScreenPanel")
    }

    private func apply(_ pick: GreenScreenChoice.Pick) {
        guard busy == nil, !pick.same(chosen) else { return }
        busy = pick
        Task {
            let ok = await model.applyGreenScreen(pick)
            if ok, let uri = model.greenScreenURI { UploadedBackgrounds.remember(pick, uri: uri) }
            busy = nil
            failed = !ok
        }
    }
}

/// Which of her backgrounds was uploaded to which project file (so its tile shows as chosen).
enum UploadedBackgrounds {
    nonisolated(unsafe) private static var map: [String: String] = [:]
    static func remember(_ pick: GreenScreenChoice.Pick, uri: String) { if let file = pick.file { map[file] = uri } }
    static func uri(for pick: GreenScreenChoice.Pick) -> String? { pick.file.flatMap { map[$0] } }
}

// MARK: - Touch yourself to move (Figma 3223:2 hint, 3223:60 while moving)

/// Over the preview while the Green screen panel is open: one finger drags her, two fingers pinch (size) and turn.
/// The preview follows her fingers live (GreenScreenLive); letting go saves it (one undo step).
struct GreenScreenGestureLayer: View {
    @ObservedObject var model: DraftEditorViewModel
    /// Redraws the paused preview's frame (the compositor reads where she is now).
    let redraw: () -> Void

    @State private var start: PersonPlacement?
    @State private var current: PersonPlacement?
    @State private var drag: CGSize = .zero
    @State private var pinch: CGFloat = 1
    @State private var turn: Angle = .zero
    @State private var hint = true

    var body: some View {
        GeometryReader { geo in
            let size = geo.size
            let shown = current ?? model.greenScreenPerson
            ZStack {
                Color.clear.contentShape(Rectangle())
                if current != nil {
                    selection(shown, in: size)
                } else if hint {
                    touchHint.position(x: size.width / 2 + CGFloat(shown.x) * size.width, y: size.height * 0.55 + CGFloat(shown.y) * size.height)
                }
                // Figma: "▶ Your video plays in a loop" (a video behind her) / "Drag · pinch · turn yourself" (moving).
                if current != nil || model.greenScreenKind == "video" {
                    Text(verbatim: current != nil ? L10n.tr("Drag · pinch · turn yourself") : "▶ " + L10n.tr("Your video plays in a loop"))
                        .font(CS.jakarta(11, .bold)).foregroundStyle(.white).lineLimit(1).minimumScaleFactor(0.6)
                        .padding(.horizontal, 12).frame(height: 24)
                        .background(Color(fixed: 0x0A1020, opacity: 0.75), in: Capsule())
                        .frame(maxHeight: .infinity, alignment: .top).padding(.top, 10)
                        .allowsHitTesting(false)
                }
            }
            .gesture(SimultaneousGesture(
                DragGesture(minimumDistance: 0).onChanged { value in
                    begin()
                    drag = value.translation
                    update(size)
                }.onEnded { _ in finish() },
                SimultaneousGesture(
                    MagnifyGesture().onChanged { value in begin(); pinch = value.magnification; update(size) }
                        .onEnded { _ in finish() },
                    RotateGesture().onChanged { value in begin(); turn = value.rotation; update(size) }
                        .onEnded { _ in finish() })))
        }
        .accessibilityIdentifier("greenScreenGestures")
    }

    /// "☝ Touch to move" on her (Figma 3223:2).
    private var touchHint: some View {
        VStack(spacing: 8) {
            Circle().fill(Color.white.opacity(0.35)).overlay(Circle().stroke(Color.white, lineWidth: 2))
                .overlay(Text(verbatim: "☝").font(.system(size: 26)))
                .frame(width: 56, height: 56)
            Text(L10n.tr("Touch to move")).font(CS.jakarta(12, .bold)).foregroundStyle(.white)
                .padding(.horizontal, 12).frame(height: 26)
                .background(Color(fixed: 0x0A1020, opacity: 0.75), in: Capsule())
        }
        .allowsHitTesting(false)
    }

    /// The blue box with corner handles and the turn knob (Figma 3223:60), around her as she is now.
    private func selection(_ p: PersonPlacement, in size: CGSize) -> some View {
        let w = size.width * 0.56 * CGFloat(p.scale), h = size.height * 0.75 * CGFloat(p.scale)
        return ZStack {
            Rectangle().stroke(Color.white, lineWidth: 1.5).frame(width: w, height: h)
            ForEach(0..<4, id: \.self) { i in
                Circle().fill(Color.white).overlay(Circle().stroke(GreenScreenTiles.blue, lineWidth: 1.5))
                    .frame(width: 10, height: 10)
                    .offset(x: (i % 2 == 0 ? -1 : 1) * w / 2, y: (i < 2 ? -1 : 1) * h / 2)
            }
            Circle().fill(GreenScreenTiles.blue).overlay(Circle().stroke(Color.white, lineWidth: 2))
                .frame(width: 16, height: 16).offset(y: -h / 2 - 22)
        }
        .rotationEffect(.degrees(p.rotation))
        .position(x: size.width / 2 + CGFloat(p.x) * size.width, y: size.height / 2 + CGFloat(p.y) * size.height)
        .allowsHitTesting(false)
    }

    private func begin() {
        if start == nil { start = model.greenScreenPerson; hint = false }
    }

    private func update(_ size: CGSize) {
        guard let start, size.width > 0, size.height > 0 else { return }
        var next = start
        next.x = start.x + Double(drag.width / size.width)
        next.y = start.y + Double(drag.height / size.height)
        next.scale = start.scale * Double(pinch)
        next.rotation = start.rotation + turn.degrees
        next = next.clamped()
        current = next
        GreenScreenLive.editor.person = next
        redraw()
    }

    private func finish() {
        guard let done = current else { start = nil; return }
        start = nil; drag = .zero; pinch = 1; turn = .zero
        // Shown there at once; the save goes on behind, so the next move can start right away.
        GreenScreenLive.editor.saved = done
        GreenScreenLive.editor.person = nil
        current = nil
        redraw()
        Task { await model.setGreenScreenPerson(done) }
    }
}

// MARK: - Export in Green screen mode (Figma 3226:2): post it, or keep it as B-roll

struct GreenScreenExportSheet: View {
    let onPost: () -> Void
    let onBroll: () -> Void
    let onClose: () -> Void

    private static let ink = Color(fixed: 0x0B1020), gray = Color(fixed: 0x6B7385), blue = Color(fixed: 0x1B46FA)

    var body: some View {
        ZStack(alignment: .bottom) {
            Color.black.opacity(0.4).ignoresSafeArea().onTapGesture(perform: onClose)
            VStack(alignment: .leading, spacing: 0) {
                Capsule().fill(Color(fixed: 0xD9DDE8)).frame(width: 40, height: 5).frame(maxWidth: .infinity).padding(.top, 10)
                Text(L10n.tr("What do you want to do?")).font(CS.jakarta(20, .bold)).foregroundStyle(Self.ink).padding(.top, 17)
                option(icon: "↑", title: "Export & post", detail: "TikTok, Instagram, Facebook and more", primary: true,
                       id: "greenScreenPost", action: onPost).padding(.top, 20)
                option(icon: "＋", title: "Save as B-roll", detail: "Saves to your Photos. Use it later in Clean Cut + B-roll",
                       primary: false, id: "greenScreenBroll", action: onBroll).padding(.top, 12)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 24)
            .frame(maxWidth: .infinity).frame(height: 330, alignment: .top)
            .background(Color.white, in: UnevenRoundedRectangle(topLeadingRadius: 28, topTrailingRadius: 28, style: .continuous))
            .gesture(DragGesture().onEnded { if $0.translation.height > 60 { onClose() } })
        }
        .ignoresSafeArea(edges: .bottom)
        .accessibilityIdentifier("greenScreenExport")
    }

    private func option(icon: String, title: String, detail: String, primary: Bool, id: String,
                        action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 18) {
                Text(verbatim: icon).font(CS.jakarta(26, .bold)).foregroundStyle(primary ? .white : Self.blue).frame(width: 26)
                VStack(alignment: .leading, spacing: 4) {
                    Text(L10n.tr(title)).font(CS.jakarta(17, .bold)).foregroundStyle(primary ? .white : Self.ink)
                    Text(L10n.tr(detail)).font(CS.jakarta(13, .medium))
                        .foregroundStyle(primary ? Color(fixed: 0xE0E8FF) : Self.gray)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 20).frame(maxWidth: .infinity).frame(height: 92)
            .background(primary ? Self.blue : Color(fixed: 0xF2F4FF), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
        }
        .buttonStyle(.plain).accessibilityIdentifier(id)
    }
}

/// "✓ Saved to your Photos · Use it as B-roll anytime in Clean Cut + B-roll" (Figma 3225:2).
struct GreenScreenSavedNotice: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(verbatim: "✓  " + L10n.tr("Saved to your Photos")).font(CS.jakarta(16, .bold)).foregroundStyle(.white)
            Text(L10n.tr("Use it as B-roll anytime in Clean Cut + B-roll")).font(CS.jakarta(12, .medium))
                .foregroundStyle(Color(fixed: 0xCCD6F2))
        }
        .padding(.horizontal, 18).frame(maxWidth: .infinity, alignment: .leading).frame(height: 64)
        .background(Color(fixed: 0x0A1020, opacity: 0.92), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .padding(.horizontal, 30)
        .accessibilityIdentifier("greenScreenSaved")
    }
}
