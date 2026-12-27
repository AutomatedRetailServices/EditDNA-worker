import Photos
import SwiftUI

// Single video and Batch (PO 27 Dec 2026): one screen; choosing videos and joining clips are pop-ups over it.

/// One video to make: a clip, or several joined into one ("Join clips").
struct BatchEntry: Identifiable {
    let id: UUID
    var clips: [YourClip]
    var product: PromotingChoice.Pick?

    init(clips: [YourClip], product: PromotingChoice.Pick? = nil) { id = UUID(); self.clips = clips; self.product = product }

    var joined: Bool { clips.count > 1 }
    var duration: Double { clips.reduce(0) { $0 + $1.duration } }
    var assets: [PHAsset] { clips.compactMap { if case .asset(let asset) = $0.source { return asset }; return nil } }
    var mode: CreateMode { joined ? .combine : .single }
}

/// The rules of both screens, without views (unit-tested).
enum BatchRules {
    static let most = CreateLimits.maxClips          // 10 videos in a Batch, 10 clips in one video

    /// Each video marked in the gallery is its own; never more than ten.
    static func adding(_ clips: [YourClip], to entries: [BatchEntry]) -> [BatchEntry] {
        Array((entries + clips.map { BatchEntry(clips: [$0]) }).prefix(most))
    }
    /// The clips joined: a new video, or the same one with its new order.
    static func joining(_ clips: [YourClip], entry id: UUID?, in entries: [BatchEntry]) -> [BatchEntry] {
        guard !clips.isEmpty else { return entries }
        if let id, let index = entries.firstIndex(where: { $0.id == id }) {
            var out = entries
            out[index].clips = clips
            return out
        }
        return Array((entries + [BatchEntry(clips: clips)]).prefix(most))
    }
    static func createTitle(_ count: Int) -> String { count == 0 ? "Create videos" : "Create \(count) video\(count == 1 ? "" : "s")" }

    /// What Home starts: one video goes the usual way (one or several clips); two or more, as a Batch.
    static func job(_ entries: [BatchEntry], style: StyleChoice) -> CreateJob? {
        let entries = entries.filter { !$0.assets.isEmpty }
        guard let first = entries.first else { return nil }
        var job = entries.count == 1 ? CreateJob(mode: first.mode, source: .library(first.assets), style: style)
                                     : CreateJob(mode: .bulk, source: .library(entries.compactMap(\.assets.first)), style: style)
        job.promoting = nil                        // each video brings its own product
        job.greenScreen = nil
        job.batch = entries
        job.planAfter = true
        return job
    }

    /// The whole Batch in one number: a third for the upload, the rest for the cut.
    static func percent(_ states: [ProcessingQueue.State]) -> Int {
        guard !states.isEmpty else { return 0 }
        let sum = states.reduce(0.0) { total, state in
            switch state {
            case .queued: return total
            case .uploading(let p): return total + Double(min(100, max(0, p))) * 0.3
            case .processing(let p): return total + 30 + Double(min(100, max(0, p))) * 0.7
            case .ready, .failed: return total + 100
            }
        }
        return Int(sum / Double(states.count))
    }
}

/// The Batch she is making: one only, the same from Plan's Batch card and from the bar's Batch button, kept while she looks
/// at another screen.
@MainActor
enum BatchDraft { static var entries: [BatchEntry] = [] }

struct PlanComposerView: View {
    let kind: NewVideoKind
    let onClose: () -> Void
    let onCreate: (CreateJob) -> Void
    /// The Batch tab (27 Dec): its title big, the bar under it, no way "back"; what she added stays when she changes tab.
    var tabBar: ((MainTab) -> Void)? = nil
    /// Design screenshots only.
    var sample: [BatchEntry]? = nil
    var startPop: Pop? = nil

    enum Pop: Equatable { case add, videos, clips(UUID?), join(UUID?) }

    @EnvironmentObject private var appState: AppState
    @State private var entries: [BatchEntry] = []
    @State private var style = StyleChoice.saved()
    @State private var pop: Pop?
    /// The clips being joined, in order.
    @State private var joining: [YourClip] = []
    @State private var askingProduct: UUID?
    @State private var leaving = false
    @StateObject private var player = YourVideoPlayer()

    private var batch: Bool { kind == .manyClips }
    private var keepsDraft: Bool { batch && sample == nil }

    var body: some View {
        VStack(spacing: 0) {
            if tabBar == nil {
                PlanTopBar(title: kind.batchTitle, onBack: back) { if batch { counter } }
            } else {
                HStack(alignment: .firstTextBaseline) {
                    WIScreenTitle(title: kind.batchTitle)
                    Spacer()
                    counter
                }
                .padding(.horizontal, 20).padding(.top, 14)
            }
            if entries.isEmpty { empty } else if batch { grid } else { solo }
            footer
        }
        .background(PlanLook.page.ignoresSafeArea())
        .safeAreaInset(edge: .bottom) { if let tabBar { CSTabBar(current: .batch, select: tabBar) } }
        .planPop(isPresented: pop != nil, onClose: { pop = nil }) { tallest in popContent(tallest) }
        .overlay {
            if let id = askingProduct {
                PromotingSheet(purpose: .record, onContinue: { pick in
                    if let i = entries.firstIndex(where: { $0.id == id }) { entries[i].product = pick }
                    askingProduct = nil
                }, onClose: { askingProduct = nil })
                .transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.2), value: askingProduct)
        .confirmationDialog(L10n.tr("Leave without creating?"), isPresented: $leaving, titleVisibility: .visible) {
            Button(L10n.tr("Leave"), role: .destructive, action: onClose)
            Button(L10n.tr("Stay"), role: .cancel) {}
        }
        .onAppear { if keepsDraft { entries = BatchDraft.entries } }
        .onChange(of: entries.map { "\($0.id)\($0.clips.map(\.id))\($0.product?.product ?? "")" }) { _, _ in
            if keepsDraft { BatchDraft.entries = entries }
        }
        .onAppear { if let sample, entries.isEmpty { entries = sample; joining = sample.first { $0.joined }?.clips ?? []; pop = startPop } }
        .onDisappear { player.stop() }
        .environment(\.colorScheme, .light)
        .preferredColorScheme(.light)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("planComposer")
    }

    private var counter: some View {
        Text(L10n.tr("\(entries.count) of \(BatchRules.most)")).font(CS.jakarta(14.5, .semibold)).foregroundStyle(PlanLook.soft)
            .monospacedDigit().accessibilityIdentifier("batchCount")
    }

    private func back() {
        player.stop()
        if entries.isEmpty || keepsDraft { onClose() } else { leaving = true }      // a Batch is kept for later
    }

    private func openAdd() {
        player.stop()
        pop = batch ? .add : .videos
    }

    // MARK: Nothing chosen yet

    private var empty: some View {
        VStack(spacing: 0) {
            Spacer(minLength: 0)
            NewVideoIcon(asset: kind.animation).frame(width: 190, height: 190)
            Text(L10n.tr(batch ? "Add your videos" : "Add your video")).font(CS.jakarta(23, .heavy)).tracking(-0.4).foregroundStyle(PlanLook.ink)
                .padding(.top, 6)
            Text(L10n.tr(batch ? "Up to 10, cut all at once" : "One video, cut clean")).font(CS.jakarta(15, .medium)).foregroundStyle(PlanLook.soft)
                .padding(.top, 6)
            Button(action: openAdd) {
                HStack(spacing: 8) {
                    Image(systemName: "plus").font(.system(size: 17, weight: .bold))
                    Text(L10n.tr("Add")).font(CS.jakarta(16, .bold))
                }
                .foregroundStyle(.white).frame(width: 150, height: 52).background(PlanLook.gradient, in: Capsule())
                .shadow(color: Color(fixed: 0x1B46FA, opacity: 0.25), radius: 9, y: 7)
            }
            .buttonStyle(BubblePress())
            .padding(.top, 20)
            .accessibilityIdentifier("composerAdd")
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, maxHeight: 440)
        .background(PlanLook.sky, in: RoundedRectangle(cornerRadius: 32, style: .continuous))
        .padding(.horizontal, 20).padding(.top, 18)
        .frame(maxHeight: .infinity, alignment: .top)
    }

    // MARK: Batch

    private var grid: some View {
        ScrollView {
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 10), count: 3), spacing: 18) {
                ForEach(entries) { entry in tile(entry) }
                if entries.count < BatchRules.most {
                    Button(action: openAdd) { PlanAddTile().frame(height: 158) }
                        .buttonStyle(BubblePress())
                        .frame(maxHeight: .infinity, alignment: .top)
                        .accessibilityIdentifier("composerAdd")
                }
            }
            .padding(.horizontal, 20).padding(.top, 26).padding(.bottom, 16)
        }
        .frame(maxHeight: .infinity)
    }

    private func tile(_ entry: BatchEntry) -> some View {
        VStack(spacing: 7) {
            ZStack(alignment: .top) {
                // Joined clips: the next ones peek out behind.
                if entry.clips.count > 2 { peek(entry.clips[2], inset: 14, up: 12, dark: 0.3) }
                if entry.clips.count > 1 { peek(entry.clips[1], inset: 8, up: 6, dark: 0.15) }
                PlanClipTile(clip: entry.clips[0], duration: entry.duration) { remove(entry) }
                    .overlay(alignment: .topLeading) {
                        if entry.joined {
                            Text(L10n.tr("\(entry.clips.count) clips")).font(CS.jakarta(11.5, .bold)).foregroundStyle(.white)
                                .padding(.horizontal, 9).frame(height: 24).background(PlanLook.blue, in: Capsule()).padding(8)
                        }
                    }
            }
            .frame(height: 158)
            .contentShape(Rectangle())
            .onTapGesture {
                guard entry.joined else { return }
                joining = entry.clips
                pop = .join(entry.id)
            }
            PlanProductChip(pick: entry.product) { askingProduct = entry.id }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("composerVideo")
    }

    private func peek(_ clip: YourClip, inset: CGFloat, up: CGFloat, dark: Double) -> some View {
        YourClipPicture(clip: clip).overlay(Color.black.opacity(dark)).frame(height: 40)
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .padding(.horizontal, inset).offset(y: -up)
    }

    private func remove(_ entry: BatchEntry) {
        player.stop()
        withAnimation(.easeOut(duration: 0.2)) { entries.removeAll { $0.id == entry.id } }
    }

    // MARK: Single video

    private var solo: some View {
        GeometryReader { geo in
            let height = min(396, max(180, geo.size.height - 90))
            VStack(spacing: 18) {
                ZStack {
                    if let clip = entries.first?.clips.first {
                        YourClipPicture(clip: clip)
                        if player.showing { PlayerLayerView(player: player.player, fill: true) }
                        if !player.playing {
                            Image(systemName: "play.fill").font(.system(size: 22, weight: .bold)).foregroundStyle(PlanLook.ink).offset(x: 2)
                                .frame(width: 58, height: 58).background(Circle().fill(.white.opacity(0.9)))
                        }
                    }
                }
                .frame(width: (height * 240 / 396).rounded(), height: height)
                .clipShape(RoundedRectangle(cornerRadius: 32, style: .continuous))
                .shadow(color: Color(fixed: 0x0D1433, opacity: 0.16), radius: 16, y: 12)
                .onTapGesture { if let clip = entries.first?.clips.first { player.toggle(clip) } }
                .overlay(alignment: .topTrailing) { PlanRemove(size: 34) { if let entry = entries.first { remove(entry) } }.padding(6) }
                .overlay(alignment: .bottomTrailing) { PlanLength(seconds: entries.first?.duration ?? 0).padding(12).allowsHitTesting(false) }
                PlanProductChip(pick: entries.first?.product, big: true) { player.stop(); askingProduct = entries.first?.id }
                    .frame(width: 200)
            }
            .frame(width: geo.size.width, height: geo.size.height)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("composerVideo")
    }

    // MARK: The two switches and Create

    private var footer: some View {
        VStack(spacing: 14) {
            HStack(spacing: 10) {
                PlanSwitchChip(icon: "waveform", title: "Overlap audio", isOn: $style.overlapAudio, id: "composerOverlap")
                PlanSwitchChip(icon: "plus.magnifyingglass", title: "Auto Zoom", isOn: $style.autoZoom, id: "composerZoom")
            }
            PlanPopButton(title: batch ? BatchRules.createTitle(entries.count) : "Create video", enabled: !entries.isEmpty, id: "composerCreate") {
                player.stop()
                style.save()
                guard let job = BatchRules.job(entries, style: style) else { return }
                CutSellDiagnostics.log("plan_create", ["videos": String(entries.count), "joined": String(entries.filter(\.joined).count)])
                if keepsDraft { entries = []; BatchDraft.entries = [] }
                onCreate(job)
            }
        }
        .padding(.horizontal, 20).padding(.top, 10).padding(.bottom, 10)
    }

    // MARK: The pop-ups

    @ViewBuilder private func popContent(_ tallest: CGFloat) -> some View {
        switch pop {
        case .add: addPop
        case .videos:
            PlanGalleryPop(title: batch ? "Pick your videos" : "Pick your video", limit: batch ? BatchRules.most - entries.count : 1,
                           used: Set(entries.flatMap(\.clips).map(\.id)), numbered: true, tallest: tallest, samples: sample != nil,
                           button: { count in batch ? (count == 0 ? "Add videos" : "Add \(count) video\(count == 1 ? "" : "s")") : "Add video" }) { clips in
                entries = batch ? BatchRules.adding(clips, to: entries) : clips.prefix(1).map { BatchEntry(clips: [$0], product: entries.first?.product) }
                pop = nil
            }
            .id("videos")
        case .clips(let id):
            PlanGalleryPop(title: "Pick your clips", limit: BatchRules.most - joining.count, used: Set(joining.map(\.id)), numbered: true,
                           tallest: tallest, samples: sample != nil,
                           button: { count in count == 0 ? "Next" : "Next · \(count) clip\(count == 1 ? "" : "s")" }) { clips in
                joining += clips
                pop = .join(id)
            }
            .id("clips")
        case .join(let id):
            PlanJoinPop(clips: $joining, onAdd: { pop = .clips(id) }, onDone: {
                entries = BatchRules.joining(joining, entry: id, in: entries)
                pop = nil
            }, saves: id != nil)
        case nil: EmptyView()
        }
    }

    private var addPop: some View {
        VStack(spacing: 0) {
            PlanPopTitle(title: "Add to your batch")
            HStack(alignment: .top, spacing: 12) {
                PlanSquare(asset: NewVideoKind.oneClip.animation, tile: NewVideoKind.oneClip.tile, title: "Single video",
                           line: "Each one gets its own place", id: "batchAddSingle") { pop = .videos }
                PlanSquare(asset: NewVideoKind.manyClips.animation, tile: NewVideoKind.manyClips.tile, title: "Join clips",
                           line: "Several clips, one video", id: "batchAddJoin") { joining = []; pop = .clips(nil) }
            }
            .fixedSize(horizontal: false, vertical: true)
        }
    }
}

// MARK: - Pieces

struct PlanAddTile: View {
    var body: some View {
        VStack(spacing: 7) {
            Image(systemName: "plus").font(.system(size: 26, weight: .semibold))
            Text(L10n.tr("Add")).font(CS.jakarta(14, .bold))
        }
        .foregroundStyle(PlanLook.blue)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(PlanLook.sky, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
    }
}

struct PlanRemove: View {
    var size: CGFloat = 25
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            Image(systemName: "xmark").font(.system(size: size * 0.42, weight: .heavy)).foregroundStyle(.white)
                .frame(width: size, height: size).background(Color(fixed: 0x0B1020, opacity: 0.65), in: Circle())
                .padding(8).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(L10n.tr("Remove")).accessibilityIdentifier("composerRemove")
    }
}

struct PlanLength: View {
    let seconds: Double
    var body: some View {
        Text(verbatim: CreateLimits.durationText(seconds)).font(CS.jakarta(11.5, .bold)).foregroundStyle(.white)
            .padding(.horizontal, 7).frame(height: 21).background(Color(fixed: 0x0B1020, opacity: 0.6), in: RoundedRectangle(cornerRadius: 9, style: .continuous))
    }
}

struct PlanClipTile: View {
    let clip: YourClip
    let duration: Double
    let onRemove: () -> Void
    var body: some View {
        YourClipPicture(clip: clip)
            .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
            .overlay(alignment: .topTrailing) { PlanRemove(action: onRemove) }
            .overlay(alignment: .bottomTrailing) { PlanLength(seconds: duration).padding(8) }
    }
}

struct PlanProductChip: View {
    let pick: PromotingChoice.Pick?
    var big = false
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(spacing: 4) {
                if pick != nil { Image(systemName: "checkmark").font(.system(size: big ? 12 : 9, weight: .heavy)).foregroundStyle(PlanLook.blue) }
                Text(verbatim: pick?.product ?? L10n.tr("+ Product")).font(CS.jakarta(big ? 15 : 11.5, .bold)).lineLimit(1).truncationMode(.tail)
            }
            .foregroundStyle(pick == nil ? PlanLook.blue : PlanLook.ink)
            .padding(.horizontal, 8).frame(maxWidth: .infinity).frame(height: big ? 44 : 32)
            .background(pick == nil ? .white : Color(fixed: 0xEDF0F8), in: Capsule())
            .overlay(Capsule().stroke(PlanLook.blue, lineWidth: pick == nil ? 1.5 : 0))
            .contentShape(Capsule())
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier("composerProduct")
    }
}

/// Overlap audio · Auto Zoom: icon, name and its check.
struct PlanSwitchChip: View {
    let icon: String
    let title: String
    @Binding var isOn: Bool
    let id: String
    var body: some View {
        Button { isOn.toggle() } label: {
            HStack(spacing: 7) {
                Image(systemName: icon).font(.system(size: 15, weight: .semibold))
                Text(L10n.tr(title)).font(CS.jakarta(13, .bold)).lineLimit(1).minimumScaleFactor(0.7)
                Spacer(minLength: 0)
                Image(systemName: isOn ? "checkmark.circle.fill" : "circle").font(.system(size: 19, weight: .semibold))
            }
            .foregroundStyle(isOn ? PlanLook.blue : Color(fixed: 0x8B93A5))
            .padding(.horizontal, 12).frame(maxWidth: .infinity).frame(height: 52)
            .planCard(20).contentShape(Rectangle())
        }
        .buttonStyle(BubblePress())
        .accessibilityValue(isOn ? "On" : "Off")
        .accessibilityIdentifier(id)
    }
}

/// Her videos of the iPhone, in a pop-up: tap to mark, in order.
struct PlanGalleryPop: View {
    let title: String
    let limit: Int
    /// Already in the Batch (or in the video being joined): shown, not chosen twice.
    let used: Set<String>
    let numbered: Bool
    let tallest: CGFloat
    var samples = false
    let button: (Int) -> String
    let onAdd: ([YourClip]) -> Void

    @StateObject private var library = GalleryLibrary()
    @State private var chosen: [String] = []

    private var clips: [YourClip] {
        if samples { return (0..<12).map { YourClip(id: "s\($0)", source: .sample($0), isBroll: false, duration: Double(7 + $0 * 3 % 20)) } }
        return library.assets.map { .asset($0, broll: false, keepsSound: false) }
    }
    private var allowed: Bool { samples || library.status == .authorized || library.status == .limited }

    var body: some View {
        VStack(spacing: 0) {
            PlanPopTitle(title: title)
            if allowed { grid } else if library.status == .notDetermined { ProgressView().frame(height: 200) } else { denied }
            if allowed {
                if !samples, library.status == .limited { more.padding(.top, 10) }
                PlanPopButton(title: button(chosen.count), enabled: !chosen.isEmpty, id: "galleryAdd") {
                    let all = clips
                    onAdd(chosen.compactMap { id in all.first { $0.id == id } })
                }
                .padding(.top, 14)
            }
        }
        .task { if !samples { await library.start() } }
        .onDisappear { library.stop() }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("galleryPop")
    }

    private var grid: some View {
        let all = clips
        return ScrollView {
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 8), count: 3), spacing: 8) {
                ForEach(all) { clip in tile(clip) }
            }
            .padding(3)
            if all.isEmpty {
                Text(L10n.tr("No videos in your library yet.")).font(CS.jakarta(14, .medium)).foregroundStyle(PlanLook.soft)
                    .frame(maxWidth: .infinity, minHeight: 160)
            }
        }
        .frame(height: max(220, tallest - 200))
    }

    private func tile(_ clip: YourClip) -> some View {
        let order = chosen.firstIndex(of: clip.id), there = used.contains(clip.id)
        return PlanGalleryPicture(clip: clip)
            .frame(height: 158)
            .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).stroke(order != nil ? PlanLook.blue : .clear, lineWidth: 3))
            .overlay(alignment: .topTrailing) {
                if !there { PlanTick(on: order != nil, number: numbered && limit > 1 ? order.map { $0 + 1 } : nil).padding(8) }
            }
            .overlay(alignment: .bottomTrailing) { PlanLength(seconds: clip.duration).padding(8) }
            .opacity(there ? 0.4 : 1)
            .contentShape(Rectangle())
            .onTapGesture {
                guard !there else { return }
                if let order { chosen.remove(at: order) } else if limit == 1 { chosen = [clip.id] } else if chosen.count < limit { chosen.append(clip.id) }
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(L10n.tr("Video, \(CreateLimits.durationText(clip.duration))"))
            .accessibilityAddTraits(order != nil ? [.isButton, .isSelected] : .isButton)
            .accessibilityIdentifier("galleryPopTile")
    }

    /// Photos off for CutSell: say so and open Settings.
    private var denied: some View {
        VStack(spacing: 16) {
            Text(L10n.tr("CutSell needs your permission to see your videos.")).font(CS.jakarta(15, .medium)).foregroundStyle(PlanLook.soft)
                .multilineTextAlignment(.center)
            PlanPopButton(title: "Open Settings", id: "galleryPermission") {
                if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
            }
        }
        .padding(.top, 10)
    }

    /// Only some videos were allowed.
    private var more: some View {
        Button(L10n.tr("Select more photos")) {
            guard let root = UIApplication.shared.connectedScenes.compactMap({ ($0 as? UIWindowScene)?.keyWindow?.rootViewController }).first else { return }
            var top = root
            while let presented = top.presentedViewController { top = presented }
            PHPhotoLibrary.shared().presentLimitedLibraryPicker(from: top)
        }
        .font(CS.jakarta(14, .bold)).foregroundStyle(PlanLook.blue)
        .accessibilityIdentifier("gallerySelectMore")
    }
}

/// A small picture for the grid (the big one of `YourClipPicture` would be slow with hundreds of videos).
struct PlanGalleryPicture: View {
    let clip: YourClip
    @State private var image: UIImage?

    var body: some View {
        if case .asset(let asset) = clip.source {
            Color(fixed: 0xDCE3F2)
                .overlay { if let image { Image(uiImage: image).resizable().scaledToFill() } }
                .task(id: clip.id) { await load(asset) }
        } else { YourClipPicture(clip: clip) }
    }

    private func load(_ asset: PHAsset) async {
        let options = PHImageRequestOptions()
        options.deliveryMode = .opportunistic
        options.isNetworkAccessAllowed = true
        options.resizeMode = .fast
        let pictures = AsyncStream<UIImage> { continuation in
            let id = PHImageManager.default().requestImage(for: asset, targetSize: CGSize(width: 330, height: 480), contentMode: .aspectFill,
                                                           options: options) { picture, info in
                if let picture { continuation.yield(picture) }
                if (info?[PHImageResultIsDegradedKey] as? Bool) != true { continuation.finish() }
            }
            continuation.onTermination = { _ in PHImageManager.default().cancelImageRequest(id) }
        }
        for await picture in pictures { image = picture }
    }
}

/// The clips of one video, in order: drag to change it, ✕ to take one out, Add for more.
struct PlanJoinPop: View {
    @Binding var clips: [YourClip]
    let onAdd: () -> Void
    let onDone: () -> Void
    let saves: Bool
    @State private var dragging: String?

    var body: some View {
        VStack(spacing: 0) {
            PlanPopTitle(title: "Join clips", note: "Hold and drag to change the order.")
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 9) {
                    ForEach(Array(clips.enumerated()), id: \.element.id) { index, clip in
                        PlanClipTile(clip: clip, duration: clip.duration) { withAnimation { clips.removeAll { $0.id == clip.id } } }
                            .overlay(alignment: .topLeading) { PlanTick(on: true, number: index + 1).padding(8) }
                            .frame(width: 100, height: 150)
                            .opacity(dragging == clip.id ? 0.5 : 1)
                            .onDrag { dragging = clip.id; return NSItemProvider(object: clip.id as NSString) }
                            .onDrop(of: [.text], delegate: JoinDrop(target: clip.id, clips: $clips, dragging: $dragging))
                            .accessibilityElement(children: .contain)
                            .accessibilityIdentifier("joinClip")
                    }
                    if clips.count < BatchRules.most {
                        Button(action: onAdd) { PlanAddTile().frame(width: 100, height: 150) }
                            .buttonStyle(BubblePress()).accessibilityIdentifier("joinAdd")
                    }
                }
                .padding(.horizontal, 2)
            }
            .frame(height: 152)
            Text(L10n.tr("\(clips.count) clip\(clips.count == 1 ? "" : "s") · \(CreateLimits.durationText(clips.reduce(0) { $0 + $1.duration }))"))
                .font(CS.jakarta(14, .semibold)).foregroundStyle(PlanLook.soft).padding(.top, 16)
            PlanPopButton(title: saves ? "Save" : "Add to batch", enabled: !clips.isEmpty, id: "joinDone", action: onDone).padding(.top, 14)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("joinPop")
    }

    struct JoinDrop: DropDelegate {
        let target: String
        @Binding var clips: [YourClip]
        @Binding var dragging: String?
        func dropEntered(info: DropInfo) {
            guard let dragging else { return }
            withAnimation(.easeOut(duration: 0.15)) { clips = YourVideoRules.moved(clips, from: dragging, to: target) }
        }
        func dropUpdated(info: DropInfo) -> DropProposal? { DropProposal(operation: .move) }
        func performDrop(info: DropInfo) -> Bool { dragging = nil; return true }
    }
}

// MARK: - Selly is cutting N videos

/// The same Selly screen as every tool, for a whole Batch: one number for all, each video's picture with its check, and
/// "Go to Edits" (they go on in Edits › Processing).
struct BatchCuttingView: View {
    let group: String
    let total: Int
    let onClose: () -> Void
    /// true = every video is done (Edits opens on Ready).
    let onGoToEdits: (Bool) -> Void

    @EnvironmentObject private var appState: AppState
    @ObservedObject private var queue = ProcessingQueue.shared
    @ObservedObject private var tracker = CutTracker.shared
    /// The rows as last seen: the ready ones leave the queue when the Batch is done.
    @State private var seen: [ProcessingQueue.Row] = []
    @State private var finishing = false

    private var rows: [ProcessingQueue.Row] { queue.rows(projects: appState.projects, tracker: tracker).filter { $0.group == group } }

    static func finished(_ rows: [ProcessingQueue.Row]) -> Bool {
        rows.allSatisfy { row in
            switch row.state { case .ready, .failed: return true; default: return false }
        }
    }

    var body: some View {
        let now = rows
        let gone = seen.filter { old in !now.contains { $0.id == old.id } }
        let states = now.map(\.state) + gone.map { _ in ProcessingQueue.State.ready }
        let done = !seen.isEmpty && Self.finished(now)
        let ready = states.filter { $0 == .ready }.count
        // Still going up from this iPhone (waiting on the server is not uploading).
        let uploading = now.contains { row in if case .uploading = row.state { return true }; return row.projectID == nil && row.state == .queued }
        SellyCuttingView(stage: CutTracker.Stage(step: 1, title: "", percent: done ? 100 : BatchRules.percent(states)),
                         uploading: uploading, onClose: { onGoToEdits(done) },
                         batch: SellyBatch(title: "Selly is cutting \(total) videos",
                                           line: uploading ? "Uploading your videos" : "Removing mistakes and silences",
                                           note: uploading ? "Keep CutSell open while they upload" : "\(ready) of \(total) ready. We will tell you when all are.",
                                           pictures: pictures(now, gone: gone), onBack: onClose))
            .onChange(of: now.map(\.id), initial: true) { _, ids in if ids.count >= seen.count, !now.isEmpty { seen = now } }
            .onChange(of: done, initial: true) { _, all in if all { finish() } }
    }

    private func pictures(_ now: [ProcessingQueue.Row], gone: [ProcessingQueue.Row]) -> [SellyBatch.Picture] {
        let order = seen.isEmpty ? now : seen
        return order.map { row in
            let current = now.first { $0.id == row.id }
            let mark: SellyBatch.Mark
            switch current?.state {
            case nil, .ready?: mark = .ready
            case .failed?: mark = .failed
            case .queued?: mark = .waiting
            default: mark = .working
            }
            return SellyBatch.Picture(id: row.id, image: current?.thumbnail ?? row.thumbnail, mark: mark)
        }
    }

    /// Selly celebrates a moment; then Edits, with the notice "Plan week".
    private func finish() {
        guard !finishing else { return }
        finishing = true
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 1_300_000_000)
            onGoToEdits(!rows.contains { if case .failed = $0.state { return true }; return false })
        }
    }
}

/// What a Batch changes on Selly's screen.
struct SellyBatch {
    enum Mark { case waiting, working, ready, failed }
    struct Picture: Identifiable { let id: String; let image: UIImage?; let mark: Mark }
    let title: String
    let line: String
    let note: String
    let pictures: [Picture]
    let onBack: () -> Void
}

struct SellyBatchPictures: View {
    let pictures: [SellyBatch.Picture]
    var body: some View {
        let width: CGFloat = pictures.count > 6 ? 28 : 42, gap: CGFloat = pictures.count > 6 ? 6 : 13
        HStack(spacing: gap) {
            ForEach(pictures) { picture in
                Color(fixed: 0xDCE3F2)
                    .overlay { if let image = picture.image { Image(uiImage: image).resizable().scaledToFill() } }
                    .frame(width: width, height: width * 54 / 42)
                    .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                    .opacity(picture.mark == .waiting ? 0.45 : 1)
                    .overlay(RoundedRectangle(cornerRadius: 11, style: .continuous).stroke(picture.mark == .working ? PlanLook.blue : .clear, lineWidth: 2.5))
                    .overlay(alignment: .topTrailing) {
                        if picture.mark == .ready || picture.mark == .failed {
                            Image(systemName: picture.mark == .ready ? "checkmark" : "exclamationmark").font(.system(size: 9, weight: .heavy)).foregroundStyle(.white)
                                .frame(width: 18, height: 18).background(picture.mark == .ready ? CS.wiSuccess : CS.wiError, in: Circle())
                                .overlay(Circle().stroke(.white, lineWidth: 2)).offset(x: 6, y: -6)
                        }
                    }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityIdentifier("sellyBatchPictures")
    }
}
