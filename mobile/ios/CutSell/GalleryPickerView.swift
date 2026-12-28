import AVFoundation
import Photos
import SwiftUI
import UIKit

/// How the chosen videos become cuts (Figma 03 Create gallery: 69:90, 473:77, 473:120).
enum CreateMode: String, CaseIterable, Hashable {
    case single, bulk, combine

    var title: String {
        switch self {
        case .single: return "Single"
        case .bulk: return "Bulk"
        case .combine: return "Combine"
        }
    }

    var helper: String {
        switch self {
        case .single: return "One video → one edit."
        case .bulk: return "Each video becomes a separate edit."
        case .combine: return "One edit in the order you selected."
        }
    }

    func selectedText(_ count: Int) -> String {
        let noun = self == .combine ? "clip" : "video"
        return "\(count) \(noun)\(count == 1 ? "" : "s") selected"
    }

    func ctaTitle(_ count: Int) -> String {
        switch self {
        case .single: return "Create 1 cut"
        case .bulk: return count == 1 ? "Create 1 cut" : "Create \(max(count, 0)) cuts"
        case .combine: return "Combine \(max(count, 0)) clips"
        }
    }
}

/// Reads the iPhone's video library (Photos) for the gallery grid.
@MainActor
final class GalleryLibrary: NSObject, ObservableObject, PHPhotoLibraryChangeObserver {
    @Published private(set) var status: PHAuthorizationStatus = PHPhotoLibrary.authorizationStatus(for: .readWrite)
    @Published private(set) var assets: [PHAsset] = []
    /// Flow v6, B-roll: photos too (a photo always goes as B-roll).
    var withPhotos = false
    let imageManager = PHCachingImageManager()
    private var observing = false

    func start() async {
        if status == .notDetermined {
            status = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
        }
        guard status == .authorized || status == .limited else { return }
        if !observing {
            PHPhotoLibrary.shared().register(self)
            observing = true
        }
        reload()
    }

    func requestAccess() async {
        status = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
        await start()
    }

    func reload() {
        let options = PHFetchOptions()
        options.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: false)]
        if withPhotos {
            options.predicate = NSPredicate(format: "mediaType == %d OR mediaType == %d",
                                            PHAssetMediaType.video.rawValue, PHAssetMediaType.image.rawValue)
        }
        let result = withPhotos ? PHAsset.fetchAssets(with: options) : PHAsset.fetchAssets(with: .video, options: options)
        var list: [PHAsset] = []
        list.reserveCapacity(result.count)
        result.enumerateObjects { asset, _, _ in list.append(asset) }
        assets = withPhotos ? BrollSaved.first(list, saved: BrollSaved.ids) { $0.localIdentifier } : list
    }

    nonisolated func photoLibraryDidChange(_ changeInstance: PHChange) {
        Task { @MainActor in
            self.status = PHPhotoLibrary.authorizationStatus(for: .readWrite)
            self.reload()
        }
    }

    func stop() {
        if observing {
            PHPhotoLibrary.shared().unregisterChangeObserver(self)
            observing = false
        }
    }
}

/// Copies a library video into the app so it can be uploaded (downloads it from iCloud if needed).
enum GalleryExport {
    enum Failure: Error {
        case unsupported
        case tooLarge(Int64)
        case unavailable
    }

    /// `name` nil = the video's own file name from Photos (shown on the Processing screen).
    /// `progress` (0...1) while the video downloads from iCloud (only called when it is not on the
    /// iPhone); `activity` on every step, so the upload screen knows the copy is alive.
    /// The user album that holds this video (not the system ones like Recents or Favorites): a free brand /
    /// product hint for the server. nil when it is in no album of hers.
    static func albumName(of asset: PHAsset) -> String? {
        let albums = PHAssetCollection.fetchAssetCollectionsContaining(asset, with: .album, options: nil)
        var name: String?
        albums.enumerateObjects { collection, _, stop in
            if let title = collection.localizedTitle?.trimmingCharacters(in: .whitespacesAndNewlines), !title.isEmpty {
                name = title
                stop.pointee = true
            }
        }
        return name.map { String($0.prefix(80)) }
    }

    static func export(_ asset: PHAsset, name: String?, progress: (@Sendable (Double) -> Void)? = nil,
                       copied: (@Sendable (Int64) -> Void)? = nil) async throws -> LocalVideo {
        let resources = PHAssetResource.assetResources(for: asset)
        // 23 Oct: the version she SEES in Photos. An edited video (a song added, a trim, a filter -- saved by Photos,
        // CapCut, Dreamina...) keeps its edits only in the edited render ("fullSizeVideo"); the original underneath
        // can be silent. Build 22 took the original to save bytes (72 -> 101 MB); a heavy file is made lighter anyway.
        let original = resources.first(where: { $0.type == .video })
        let edited = resources.first(where: { $0.type == .fullSizeVideo })
        guard let resource = edited ?? original else {
            throw Failure.unavailable
        }
        CutSellDiagnostics.log("asset_resource", ["used": edited != nil ? "edited" : "original",
                                                  "photos_edit": edited != nil ? "yes" : "no"])
        let ext = (resource.originalFilename as NSString).pathExtension.lowercased()
        guard CreateLimits.supportedExtensions.contains(ext) else { throw Failure.unsupported }
        let destination = try persistentMediaURL(extension: ext)
        let options = PHAssetResourceRequestOptions()
        options.isNetworkAccessAllowed = true
        if let progress {
            options.progressHandler = { value in progress(value) }
        }
        // Build 19: a video already on the iPhone reports no %, so the bytes written are watched
        // (the upload screen knows the copy is alive and shows the MB).
        let watcher = Task {
            var last: Int64 = -1
            while !Task.isCancelled {
                let size = ((try? FileManager.default.attributesOfItem(atPath: destination.path))?[.size] as? NSNumber)?.int64Value ?? 0
                if size != last { last = size; copied?(size) }
                try? await Task.sleep(nanoseconds: 700_000_000)
            }
        }
        defer { watcher.cancel() }
        do {
            try await PHAssetResourceManager.default().writeData(for: resource, toFile: destination, options: options)
        } catch {
            try? FileManager.default.removeItem(at: destination)
            CutSellDiagnostics.log("asset_export_failed", ["domain": (error as NSError).domain,
                                                           "code": String((error as NSError).code)])
            throw Failure.unavailable
        }
        let attributes = try FileManager.default.attributesOfItem(atPath: destination.path)
        let size = (attributes[.size] as? NSNumber)?.int64Value ?? 0
        guard !CreateLimits.sizeAndLengthLimitsOn || size <= CreateLimits.maxFileBytes else {
            try? FileManager.default.removeItem(at: destination)
            throw Failure.tooLarge(size)
        }
        let contentType: String
        switch ext {
        case "mp4": contentType = "video/mp4"
        case "m4v": contentType = "video/x-m4v"
        default: contentType = "video/quicktime"
        }
        OriginalLinks.note(file: destination, photosID: asset.localIdentifier)
        return LocalVideo(url: destination, name: name ?? resource.originalFilename, duration: asset.duration, contentType: contentType)
    }
}

extension GalleryExport {
    /// Build 23 ("iCloud light"): a video that is only in iCloud is not downloaded whole before the cut
    /// starts. A small fast copy (960x540) comes down in seconds: its voice starts the cut and the
    /// editor previews it. The ORIGINAL (byte for byte) downloads and uploads in the background.
    /// nil = not for this video (already on the iPhone, 4K, unknown size or format): the normal export.
    /// The file of the version she sees in Photos: the edited render when the video was edited, else the original.
    static func shown(_ asset: PHAsset) -> PHAssetResource? {
        let resources = PHAssetResource.assetResources(for: asset)
        return resources.first(where: { $0.type == .fullSizeVideo }) ?? resources.first(where: { $0.type == .video })
    }

    static func light(_ asset: PHAsset, progress: (@Sendable (Double) -> Void)? = nil) async throws -> LocalVideo? {
        let resources = PHAssetResource.assetResources(for: asset)
        // An edited video takes the normal path (its edited render, what she sees), never the original from iCloud.
        guard !resources.contains(where: { $0.type == .fullSizeVideo }) else { return nil }
        guard let original = resources.first(where: { $0.type == .video }) else { return nil }
        let ext = (original.originalFilename as NSString).pathExtension.lowercased()
        guard CreateLimits.supportedExtensions.contains(ext),
              max(asset.pixelWidth, asset.pixelHeight) < 3840, min(asset.pixelWidth, asset.pixelHeight) < 2160,
              let bytes = (original.value(forKey: "fileSize") as? NSNumber)?.int64Value, bytes > 0 else { return nil }
        if CreateLimits.sizeAndLengthLimitsOn && bytes > CreateLimits.maxFileBytes { throw Failure.tooLarge(bytes) }
        // 22 Oct: a heavy original (over ~14 Mb/s) is not uploaded byte for byte: it takes the normal path
        // (downloaded, then made lighter before upload). Uploaded as it was, a 6:39 video was 1.2 GB.
        guard !VideoPreparation.isHeavy(bytes: bytes, seconds: asset.duration) else { return nil }
        guard await isOnlyInCloud(asset) else { return nil }
        let started = Date()
        guard let preview = try? await fastCopy(asset, progress: progress) else { return nil }
        let previewBytes = ((try? FileManager.default.attributesOfItem(atPath: preview.path))?[.size] as? NSNumber)?.int64Value ?? 0
        CutSellDiagnostics.log("icloud_light", ["seconds": String(format: "%.1f", Date().timeIntervalSince(started)),
                                               "preview_mb": String(format: "%.1f", Double(previewBytes) / 1_048_576),
                                               "original_mb": String(bytes / 1_048_576)])
        let contentType: String
        switch ext {
        case "mp4": contentType = "video/mp4"
        case "m4v": contentType = "video/x-m4v"
        default: contentType = "video/quicktime"
        }
        let originalURL = try persistentMediaURL(extension: ext)
        OriginalLinks.note(file: originalURL, photosID: asset.localIdentifier)
        OriginalLinks.note(file: preview, photosID: asset.localIdentifier)
        return LocalVideo(url: originalURL, name: original.originalFilename, duration: asset.duration,
                          contentType: contentType, cloudAssetID: asset.localIdentifier, previewURL: preview, expectedBytes: bytes)
    }

    /// True when the original is not on this iPhone (asking Photos without network gives nothing).
    static func isOnlyInCloud(_ asset: PHAsset) async -> Bool {
        await withCheckedContinuation { continuation in
            let options = PHVideoRequestOptions()
            options.isNetworkAccessAllowed = false
            options.deliveryMode = .highQualityFormat
            options.version = .current
            PHImageManager.default().requestAVAsset(forVideo: asset, options: options) { avAsset, _, info in
                let inCloud = (info?[PHImageResultIsInCloudKey] as? Bool) ?? false
                continuation.resume(returning: avAsset == nil && inCloud)
            }
        }
    }

    /// A small 960x540 copy from iCloud (Photos' fast version), for the voice and the preview.
    static func fastCopy(_ asset: PHAsset, progress: (@Sendable (Double) -> Void)?) async throws -> URL {
        let options = PHVideoRequestOptions()
        options.isNetworkAccessAllowed = true
        options.deliveryMode = .fastFormat
        if let progress { options.progressHandler = { value, _, _, _ in progress(value * 0.7) } }
        let session: AVAssetExportSession = try await withCheckedThrowingContinuation { continuation in
            PHImageManager.default().requestExportSession(forVideo: asset, options: options,
                                                          exportPreset: AVAssetExportPreset960x540) { session, info in
                if let session { continuation.resume(returning: session) } else {
                    continuation.resume(throwing: (info?[PHImageErrorKey] as? Error) ?? Failure.unavailable)
                }
            }
        }
        let root = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("CutSell", isDirectory: true).appendingPathComponent("Previews", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let destination = root.appendingPathComponent("\(UUID().uuidString).mp4")
        session.outputURL = destination
        session.outputFileType = .mp4
        session.shouldOptimizeForNetworkUse = false
        let watcher = Task {
            while !Task.isCancelled {
                progress?(0.7 + 0.3 * Double(session.progress))
                try? await Task.sleep(nanoseconds: 300_000_000)
            }
        }
        defer { watcher.cancel() }
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            session.exportAsynchronously {
                if session.status == .completed { continuation.resume() } else {
                    continuation.resume(throwing: session.error ?? Failure.unavailable)
                }
            }
        }
        return destination
    }

    /// The original, byte for byte, into `destination` (background part of iCloud light).
    static func downloadOriginal(assetID: String, to destination: URL, progress: (@Sendable (Double) -> Void)? = nil) async throws {
        guard let asset = PHAsset.fetchAssets(withLocalIdentifiers: [assetID], options: nil).firstObject,
              let original = GalleryExport.shown(asset) else {
            throw Failure.unavailable
        }
        try? FileManager.default.removeItem(at: destination)
        let options = PHAssetResourceRequestOptions()
        options.isNetworkAccessAllowed = true
        if let progress { options.progressHandler = { progress($0) } }
        let started = Date()
        do {
            try await PHAssetResourceManager.default().writeData(for: original, toFile: destination, options: options)
        } catch {
            try? FileManager.default.removeItem(at: destination)
            CutSellDiagnostics.log("icloud_original_failed", ["domain": (error as NSError).domain, "code": String((error as NSError).code)])
            throw Failure.unavailable
        }
        CutSellDiagnostics.log("icloud_original_done", ["seconds": String(format: "%.1f", Date().timeIntervalSince(started))])
    }
}

/// Fixed content for the design screenshots (no photo library needed).
struct GalleryPreview {
    var durations: [Double]
    var mode: CreateMode
    var selected: [Int]
    var showStyle = false
    var showLimitedCard = false
    /// Flow v6: the one gallery (these ones marked B-roll).
    var flow = false
    var broll: Set<Int> = []
}

/// Flow v6: what "Your video" hands over from the gallery.
struct GalleryPick {
    var assets: [PHAsset]
    var brollIDs: Set<String>
    var soundIDs: Set<String>
    var keepOrder: Bool
    var style: StyleChoice
}

/// What happened after one tap opened a video (Selly Editor).
enum GalleryQuickResult { case opened, problem(CreateProblem), message(String) }

struct GalleryPickerView: View {
    let onCancel: () -> Void
    /// Called after "Choose your style": the mode, the videos in selection order, the style and the ids of the
    /// videos the user marked B-roll (PO 9 Nov 2026).
    let onCreate: (CreateMode, [PHAsset], StyleChoice, Set<String>) -> Void
    var preview: GalleryPreview?
    /// The mode chip tapped on the Home Hub.
    var initialMode: CreateMode = .single
    /// Mix: only pick clips for one section ("Add 2 clips"), up to `pickLimit`; no mode chips, no style sheet.
    var pickTitle: ((Int) -> String)? = nil
    var pickLimit: Int = 10
    /// The modes offered in the picker (Create: Single / Combine; Plan's Bulk: Bulk only).
    var allowedModes: [CreateMode] = CreateMode.allCases
    /// Batch and Plan · Multiple: at least 2 videos (one video is "Single").
    var minPick: Int = 1
    /// Flow v6 (PO 23 Dec): ONE gallery for one clip, several or B-roll. No modes; "Continue" opens "Your video", and
    /// its "Create video" calls this instead of `onCreate`.
    var onCreateVideo: ((GalleryPick) -> Void)? = nil
    /// Photos too (New video · B-roll).
    var withPhotos = false
    /// Batch and Plan has no B-roll (PO 23 Dec).
    var allowsBroll = true
    /// Selly Editor: one tap on a video opens it, no button.
    var onQuick: ((PHAsset, @escaping @MainActor (String) -> Void) async -> GalleryQuickResult)? = nil

    /// Voiceover: "Next" opens every picked clip in the editor, in her order.
    var onOpenMany: (([PHAsset], @escaping @MainActor (String) -> Void) async -> GalleryQuickResult)? = nil
    /// Another title than "Recents" (Voiceover).
    var heading = "Recents"
    /// The line under the grid with one-tap galleries, and what it says right after the tap.
    var quickHint = "Tap a video to open it in Selly Editor"
    var quickStart = "Opening the editor…"

    @StateObject private var library = GalleryLibrary()
    @State private var mode: CreateMode = .single
    @State private var selection: [String] = []
    /// Selected videos marked B-roll (one toggle per clip, on its tile). Not offered in Mix (pickTitle).
    @State private var brollIDs: Set<String> = []
    @State private var showingStyle = false
    @State private var quickText: String?
    @State private var quickMessage: String?
    /// Flow v6: "Your video" over the gallery (which keeps what was picked, for "+ Add" / "Change").
    @State private var showingVideo = false
    @State private var soundIDs: Set<String> = []
    @State private var keepOrder = true
    private var isFlow: Bool { onCreateVideo != nil || preview?.flow == true }
    private var brollCount: Int { selection.filter(brollIDs.contains).count }
    @State private var showingLimitedCard = false
    @State private var problem: CreateProblem?

    private var columns: [GridItem] { Array(repeating: GridItem(.flexible(), spacing: 6), count: 3) }

    var body: some View {
        ZStack {
            CS.background.ignoresSafeArea()
            switch preview != nil ? PHAuthorizationStatus.authorized : library.status {
            case .authorized, .limited:
                grid
            case .notDetermined:
                ProgressView().tint(.white)
            default:
                PermissionScreen(kind: .photos, deniedBefore: true, onClose: onCancel) {}
            }
            BottomSheetOverlay(isPresented: $showingStyle) {
                StyleSheetView(ctaTitle: mode.ctaTitle(selection.count)) { style in
                    showingStyle = false
                    let chosen = selection.compactMap { id in library.assets.first { $0.localIdentifier == id } }
                    onCreate(mode, chosen, style, brollIDs.intersection(selection))
                }
            }
            if showingVideo {
                YourVideoView(clips: yourClips, keepOrder: $keepOrder, corner: selection.count > 1 ? .add : .change,
                              onBack: { showingVideo = false }, onCorner: { showingVideo = false },
                              onCreate: { style in
                                  onCreateVideo?(GalleryPick(assets: chosen, brollIDs: brollIDs.intersection(selection),
                                                             soundIDs: soundIDs.intersection(selection), keepOrder: keepOrder, style: style))
                              })
                .transition(.move(edge: .trailing))
                .zIndex(3)
            }
            if showingLimitedCard {
                GalleryAccessCard(
                    onSelectMore: {
                        showingLimitedCard = false
                        if let root = UIApplication.shared.connectedScenes
                            .compactMap({ ($0 as? UIWindowScene)?.keyWindow?.rootViewController }).first {
                            var top = root
                            while let presented = top.presentedViewController { top = presented }
                            PHPhotoLibrary.shared().presentLimitedLibraryPicker(from: top)
                        }
                    },
                    onKeep: { showingLimitedCard = false }
                )
            }
        }
        .appColorScheme()
        .animation(.easeOut(duration: 0.25), value: showingVideo)
        .task {
            if let preview {
                mode = preview.mode
                selection = preview.selected.map { "preview-\($0)" }
                showingLimitedCard = preview.showLimitedCard
                brollIDs = Set(preview.broll.map { "preview-\($0)" })
                if preview.showStyle {
                    try? await Task.sleep(nanoseconds: 300_000_000)
                    showingStyle = true
                }
                return
            }
            mode = isFlow ? .combine : initialMode
            library.withPhotos = withPhotos
            await library.start()
            if library.status == .limited { showingLimitedCard = true }
        }
        // The mode chip that opened the gallery wins even if it arrives after the first render.
        .onChange(of: initialMode) { _, newMode in if selection.isEmpty, !isFlow { mode = newMode } }
        .onDisappear { library.stop() }
        .fullScreenCover(item: $problem) { current in
            CreateProblemView(
                problem: current,
                onBack: { problem = nil },
                onShowFormats: { problem = .supportedFormats },
                onRemoveClip: {
                    if !selection.isEmpty { selection.removeLast() }
                    problem = nil
                }
            )
        }
        .onChange(of: mode) { _, newMode in
            if newMode == .single, selection.count > 1 { selection = Array(selection.prefix(1)) }
        }
    }

    private var grid: some View {
        VStack(spacing: 0) {
            ZStack {
                Text(L10n.tr(heading))
                    .font(CS.inter(22, .semibold))
                    .foregroundStyle(Color.ink)
                HStack {
                    Button(action: onCancel) {
                        Image(systemName: "xmark")
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundStyle(Color.ink)
                            .frame(width: 44, height: 44)
                    }
                    .accessibilityLabel(L10n.tr("Close"))
                    Spacer()
                }
            }
            .padding(.horizontal, 10)
            .frame(height: 56)
            Rectangle().fill(CS.divider).frame(height: 1)
            // Build 18: with "Limited" access only the videos picked before show; say so, every time.
            if preview == nil, library.status == .limited { limitedBanner }

            if let preview {
                ScrollView {
                    LazyVGrid(columns: columns, spacing: 6) {
                        ForEach(Array(preview.durations.enumerated()), id: \.offset) { index, duration in
                            GalleryPreviewTile(index: index, duration: duration, badge: badge(forID: "preview-\(index)"))
                                .overlay(alignment: .bottomLeading) { brollChip("preview-\(index)") }
                        }
                    }
                    .padding(.horizontal, 4)
                    .padding(.top, 6)
                    .padding(.bottom, 12)
                }
            } else if library.assets.isEmpty {
                Spacer()
                Text(L10n.tr("No videos in your library yet."))
                    .font(CS.inter(14))
                    .foregroundStyle(CS.textSecondary)
                Spacer()
            } else {
                ScrollView {
                    LazyVGrid(columns: columns, spacing: 6) {
                        ForEach(library.assets, id: \.localIdentifier) { asset in
                            GalleryTile(
                                asset: asset,
                                manager: library.imageManager,
                                badge: badge(for: asset)
                            )
                            .onTapGesture { toggle(asset) }
                            .accessibilityIdentifier("galleryTile")
                            .overlay(alignment: .bottomLeading) { brollChip(asset.localIdentifier) }
                        }
                    }
                    .padding(.horizontal, 4)
                    .padding(.top, 6)
                    .padding(.bottom, 12)
                }
            }

            if onQuick != nil { quickPanel } else if isFlow { flowPanel } else { bottomPanel }
        }
        .alert(L10n.tr("CutSell"), isPresented: Binding(get: { quickMessage != nil }, set: { if !$0 { quickMessage = nil } })) {
            Button(L10n.tr("OK"), role: .cancel) {}
        } message: { Text(L10n.tr(quickMessage ?? "")) }
    }

    private var quickPanel: some View {
        HStack(spacing: 10) {
            if quickText != nil { ProgressView().tint(Color(fixed: 0x1B46FA)) }
            Text(L10n.tr(quickText ?? quickHint)).font(CS.jakarta(15.5, .bold))
                .foregroundStyle(Color(fixed: 0x0B1020)).monospacedDigit()
        }
        .frame(maxWidth: .infinity).frame(height: 64)
        .background {
            Rectangle().fill(.white).shadow(color: Color(fixed: 0x0B1020, opacity: 0.08), radius: 11, y: -8).ignoresSafeArea(edges: .bottom)
        }
        .accessibilityIdentifier("galleryQuick")
    }

    private func openQuick(_ asset: PHAsset, _ open: @escaping (PHAsset, @escaping @MainActor (String) -> Void) async -> GalleryQuickResult) {
        guard quickText == nil else { return }
        selection = [asset.localIdentifier]
        quickText = quickStart
        Task { @MainActor in
            let result = await open(asset, { quickText = $0 })
            quickText = nil
            switch result {
            case .opened: break
            case .problem(let value): problem = value; selection = []
            case .message(let text): quickMessage = text; selection = []
            }
        }
    }

    private func openMany(_ clips: [PHAsset]) {
        guard quickText == nil, let onOpenMany, !clips.isEmpty else { return }
        quickText = "Opening the editor…"
        Task { @MainActor in
            let result = await onOpenMany(clips, { quickText = $0 })
            quickText = nil
            switch result {                                  // what she picked stays picked
            case .opened: break
            case .problem(let value): problem = value
            case .message(let text): quickMessage = text
            }
        }
    }

    /// The picked clips, in the order they were tapped.
    private var chosen: [PHAsset] { selection.compactMap { id in library.assets.first { $0.localIdentifier == id } } }

    private var yourClips: Binding<[YourClip]> {
        Binding(get: {
            chosen.map { .asset($0, broll: brollIDs.contains($0.localIdentifier), keepsSound: soundIDs.contains($0.localIdentifier)) }
        }, set: { clips in
            selection = clips.map(\.id)
            soundIDs = Set(clips.filter(\.keepsSound).map(\.id))
            brollIDs.formIntersection(selection)
            if selection.isEmpty { showingVideo = false }
        })
    }

    /// Photos only go on top of a video where she talks.
    private var canContinue: Bool {
        !selection.isEmpty && (selection.count > brollCount || !selection.contains(where: isPhoto))
    }

    /// Flow v6: what is picked, how it works, Continue.
    private var flowPanel: some View {
        VStack(spacing: 0) {
            Text(L10n.tr(YourVideoRules.galleryTitle(talking: selection.count - brollCount, broll: brollCount)))
                .font(CS.jakarta(16.5, .bold)).foregroundStyle(Color(fixed: 0x0B1020)).padding(.top, 18)
                .accessibilityIdentifier("galleryPicked")
            Text(L10n.tr(selection.isEmpty || canContinue ? YourVideoRules.galleryHint(count: selection.count) : "Add a video where you talk"))
                .font(CS.jakarta(14, .regular)).foregroundStyle(Color(fixed: 0x5A6480)).padding(.top, 4)
            CreateBlueButton(title: "Continue", enabled: canContinue) { if !chosen.isEmpty { showingVideo = true } }
                .padding(.top, 16).padding(.bottom, 8)
                .accessibilityIdentifier("galleryContinue")
        }
        .padding(.horizontal, 18)
        .frame(maxWidth: .infinity)
        .background {
            Rectangle().fill(.white).shadow(color: Color(fixed: 0x0B1020, opacity: 0.08), radius: 11, y: -8).ignoresSafeArea(edges: .bottom)
        }
    }

    /// "Select more photos" and "Change permission" while the access is Limited.
    private var limitedBanner: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(L10n.tr("CutSell sees only the videos you picked."))
                .font(CS.inter(13, .medium)).foregroundStyle(Color.ink)
            HStack(spacing: 18) {
                Button(L10n.tr("Select more photos")) { presentLimitedPicker() }
                    .font(CS.inter(13, .semibold)).foregroundStyle(CS.cyan)
                    .accessibilityIdentifier("gallerySelectMore")
                Button(L10n.tr("Change permission")) {
                    if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                }
                .font(CS.inter(13, .semibold)).foregroundStyle(CS.cyan)
                .accessibilityIdentifier("galleryChangePermission")
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(hex: 0x0A1A36), in: RoundedRectangle(cornerRadius: 12))
        .padding(.horizontal, 8).padding(.top, 8)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("galleryLimitedBanner")
    }

    private func presentLimitedPicker() {
        if let root = UIApplication.shared.connectedScenes
            .compactMap({ ($0 as? UIWindowScene)?.keyWindow?.rootViewController }).first {
            var top = root
            while let presented = top.presentedViewController { top = presented }
            PHPhotoLibrary.shared().presentLimitedLibraryPicker(from: top)
        }
    }

    private var bottomPanel: some View {
        VStack(spacing: 0) {
            Text(L10n.tr(onOpenMany != nil ? "Tap your clips in the order you want." : mode.selectedText(selection.count)))
                .font(CS.inter(14))
                .foregroundStyle(CS.textCaption)
                .padding(.top, 16)
            if pickTitle == nil && allowedModes.count > 1 {
                SegmentedPill(options: allowedModes, selection: $mode) { $0.title }
                    .padding(.top, 14)
                    .accessibilityIdentifier("createModePicker")
            }
            if pickTitle == nil, allowedModes.count > 1 || mode == .bulk {
                Text(L10n.tr(mode.helper))          // Batch: "Each video becomes a separate edit."
                    .font(CS.inter(13))
                    .foregroundStyle(CS.textSecondary)
                    .padding(.top, allowedModes.count > 1 ? 14 : 4)
            }
            PrimaryButton(title: quickText ?? pickTitle?(selection.count) ?? mode.ctaTitle(max(selection.count, mode == .single ? 1 : selection.count)),
                          isEnabled: quickText == nil && selection.count >= max(1, minPick)) {
                if onOpenMany != nil {
                    openMany(chosen)
                } else if pickTitle != nil {
                    let chosen = selection.compactMap { id in library.assets.first { $0.localIdentifier == id } }
                    onCreate(mode, chosen, StyleChoice(), [])
                } else {
                    showingStyle = true
                }
            }
            .padding(.top, 14)
            .padding(.bottom, 6)
            .accessibilityIdentifier("galleryCreateButton")
        }
        .padding(.horizontal, 18)
        .frame(maxWidth: .infinity)
        .background(CS.panel.ignoresSafeArea(edges: .bottom))
    }

    private func badge(for asset: PHAsset) -> GalleryTile.Badge {
        badge(forID: asset.localIdentifier)
    }

    /// "B-roll" toggle on a selected clip's tile (product, hands, place): that clip is not cut for silence.
    @ViewBuilder
    private func brollChip(_ id: String) -> some View {
        if pickTitle == nil, allowsBroll, selection.contains(id) {
            let on = brollIDs.contains(id), photo = isPhoto(id)
            Button {
                guard !photo else { return }             // a photo has no voice: always B-roll
                if on { brollIDs.remove(id) } else { brollIDs.insert(id) }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: on ? "checkmark" : "film").font(.system(size: 10, weight: .bold))
                    Text(verbatim: "B-roll").font(CS.inter(11, .bold))
                }
                .foregroundStyle(on ? Color.white : Color(fixed: 0x0B1020))
                .padding(.horizontal, 8).frame(height: 24)
                .background(Capsule().fill(on ? Color(fixed: 0x1B46FA) : Color(fixed: 0xFFFFFF)))
                .overlay(Capsule().stroke(Color(fixed: 0xE6E9EF), lineWidth: on ? 0 : 1))
                .padding(6)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(L10n.tr("B-roll"))
            .accessibilityValue(on ? "On" : "Off")
            .accessibilityIdentifier("galleryBrollToggle")
        }
    }

    private func isPhoto(_ id: String) -> Bool {
        withPhotos && library.assets.first { $0.localIdentifier == id }?.mediaType == .image
    }

    private func badge(forID id: String) -> GalleryTile.Badge {
        guard let index = selection.firstIndex(of: id) else { return .none }
        return mode == .bulk ? .check : .number(index + 1)
    }

    private func toggle(_ asset: PHAsset) {
        if let onQuick { openQuick(asset, onQuick); return }
        guard quickText == nil else { return }               // Voiceover: opening
        let id = asset.localIdentifier
        if let index = selection.firstIndex(of: id) {
            selection.remove(at: index)
            brollIDs.remove(id)
            soundIDs.remove(id)
            return
        }
        if CreateLimits.sizeAndLengthLimitsOn, asset.duration > CreateLimits.maxDurationSeconds + 0.5 {
            problem = .tooLong(detail: CreateLimits.durationText(asset.duration))
            return
        }
        if mode == .single {
            selection = [id]
        } else if pickTitle != nil, selection.count >= pickLimit {
            return
        } else if asset.mediaType == .image {
            brollIDs.insert(id)
            selection.append(id)
        } else if selection.count - (isFlow ? brollCount : 0) >= CreateLimits.maxClips {
            problem = .clipLimit
        } else {
            selection.append(id)
        }
    }
}

/// A colored placeholder tile used only by the design screenshots.
struct GalleryPreviewTile: View {
    let index: Int
    let duration: Double
    let badge: GalleryTile.Badge

    private static let palette: [(UInt32, UInt32)] = [
        (0x2B4A5E, 0x1A2A3A), (0x4A2A55, 0x2A1A35), (0x1E2E5A, 0x3A2A6A), (0x22343E, 0x18242E),
        (0x2E5A2E, 0x1A3A1E), (0x5A2A45, 0x7A2A3A), (0x2A2A35, 0x1E1E28), (0x4A4A1E, 0x2E3A1E),
        (0x4A4A55, 0x2E2E38), (0x2A2E5A, 0x3A2245), (0x4A2A2E, 0x2E1A1E), (0x2E3A4A, 0x1E2834),
    ]

    var body: some View {
        let colors = Self.palette[index % Self.palette.count]
        return LinearGradient(colors: [Color(hex: colors.0), Color(hex: colors.1)], startPoint: .topLeading, endPoint: .bottomTrailing)
            .aspectRatio(1, contentMode: .fit)
            .overlay(GalleryTileChrome(duration: duration, badge: badge))
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay {
                if badge != .none {
                    RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(CS.selection, lineWidth: 2)
                }
            }
    }
}

/// Duration label and selection badge drawn on top of a gallery tile.
struct GalleryTileChrome: View {
    let duration: Double
    let badge: GalleryTile.Badge
    var isPhoto = false

    var body: some View {
        ZStack {
            Color.clear
            Text(isPhoto ? L10n.tr("PHOTO") : CreateLimits.durationText(duration))
                .font(CS.inter(12, .semibold))
                .foregroundStyle(.white)
                .shadow(color: .black.opacity(0.6), radius: 2)
                .padding(8)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing)
            Group {
                switch badge {
                case .none:
                    EmptyView()
                case .check:
                    circle { Image("IconCheck").resizable().frame(width: 14, height: 14) }
                case .number(let value):
                    circle { Text(L10n.tr("\(value)")).font(CS.inter(12, .semibold)).foregroundStyle(Color.ink) }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
        }
    }

    private func circle<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
        content()
            .frame(width: 24, height: 24)
            .background(Circle().fill(Color(hex: 0x0D9EFF)))
            .overlay(Circle().stroke(Color(hex: 0x1AF2FF), lineWidth: 1.5))
            .padding(6)
    }
}

struct GalleryTile: View {
    enum Badge: Equatable { case none, check, number(Int) }

    let asset: PHAsset
    let manager: PHCachingImageManager
    let badge: Badge
    @State private var image: UIImage?
    @Environment(\.displayScale) private var displayScale

    var body: some View {
        Color(hex: 0x1A2236)
            .aspectRatio(1, contentMode: .fit)
            .overlay {
                if let image {
                    Image(uiImage: image).resizable().scaledToFill()
                }
            }
            .overlay(GalleryTileChrome(duration: asset.duration, badge: badge, isPhoto: asset.mediaType == .image))
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay {
                if badge != .none {
                    RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(CS.selection, lineWidth: 2)
                }
            }
            .contentShape(Rectangle())
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(asset.mediaType == .image ? L10n.tr("Photo") : L10n.tr("Video, \(CreateLimits.durationText(asset.duration))"))
            .accessibilityAddTraits(badge == .none ? .isButton : [.isButton, .isSelected])
            .task(id: asset.localIdentifier) { await loadThumbnail() }
    }

    private func loadThumbnail() async {
        let side = 130 * displayScale
        let options = PHImageRequestOptions()
        options.deliveryMode = .opportunistic
        options.isNetworkAccessAllowed = true
        options.resizeMode = .fast
        for await picture in thumbnails(size: CGSize(width: side, height: side), options: options) {
            image = picture
        }
    }

    private func thumbnails(size: CGSize, options: PHImageRequestOptions) -> AsyncStream<UIImage> {
        AsyncStream { continuation in
            let id = manager.requestImage(for: asset, targetSize: size, contentMode: .aspectFill, options: options) { picture, info in
                if let picture { continuation.yield(picture) }
                let degraded = (info?[PHImageResultIsDegradedKey] as? Bool) ?? false
                if !degraded { continuation.finish() }
            }
            continuation.onTermination = { [manager] _ in manager.cancelImageRequest(id) }
        }
    }
}
