import AVFoundation
import Photos
import SwiftUI
import UIKit
import UniformTypeIdentifiers

// MARK: - "Your video" (PO 23 Dec, flow v6; docs/design-audit/flow-v6)

/// One screen between the camera / gallery and the cut, the same for one clip, several or B-roll. It replaces
/// "Choose your style" and "Ready to edit" in the create-video flow.

/// One clip of the video: a recording (a file) or a video / photo of the library.
struct YourClip: Identifiable {
    enum Source {
        case local(LocalVideo)
        case asset(PHAsset)
        case sample(Int)            // design screenshots only
    }

    let id: String
    let source: Source
    var isBroll: Bool
    var keepsSound = false
    let duration: Double
    var isPhoto = false

    static func local(_ video: LocalVideo) -> YourClip {
        YourClip(id: video.url.absoluteString, source: .local(video), isBroll: video.isBroll, keepsSound: video.keepsSound,
                 duration: video.duration, isPhoto: video.isPhoto)
    }

    static func asset(_ asset: PHAsset, broll: Bool, keepsSound: Bool) -> YourClip {
        let photo = asset.mediaType == .image
        return YourClip(id: asset.localIdentifier, source: .asset(asset), isBroll: broll || photo, keepsSound: keepsSound && !photo,
                        duration: photo ? 0 : asset.duration, isPhoto: photo)
    }

    /// The recording with what was chosen here (its speaker).
    var localVideo: LocalVideo? {
        guard case .local(var video) = source else { return nil }
        if isBroll { video.keepsSound = keepsSound }
        return video
    }
}

/// The rules of the screen, without views (unit-tested).
enum YourVideoRules {
    /// "1 talking · 3 B-roll", "3 clips · 0:45" or "1 clip · 0:10" (English; the screen translates it).
    static func subtitle(_ clips: [YourClip]) -> String {
        let shots = clips.filter(\.isBroll).count
        if clips.count > 1, shots > 0 { return "\(clips.count - shots) talking · \(shots) B-roll" }
        let time = BrollAfterStop.clock(clips.reduce(0) { $0 + $1.duration })
        return clips.count == 1 ? "1 clip · \(time)" : "\(clips.count) clips · \(time)"
    }

    /// The B-roll shots in their new order (or without one that was removed); the talking clips stay where they are.
    static func replacingShots(_ clips: [YourClip], with shots: [YourClip]) -> [YourClip] {
        var next = shots.makeIterator()
        return clips.compactMap { $0.isBroll ? next.next() : $0 }
    }

    static func moved(_ shots: [YourClip], from: String, to: String) -> [YourClip] {
        guard from != to, let a = shots.firstIndex(where: { $0.id == from }), let b = shots.firstIndex(where: { $0.id == to }) else { return shots }
        var out = shots
        let item = out.remove(at: a)
        out.insert(item, at: b)
        return out
    }

    /// The gallery's line over "Continue".
    static func galleryTitle(talking: Int, broll: Int) -> String {
        let count = talking + broll
        if count > 1, broll > 0 { return "\(talking) talking · \(broll) B-roll" }
        return count == 1 ? "1 clip selected" : "\(count) clips selected"
    }
    static func galleryHint(count: Int) -> String { count == 1 ? "Tap more to join them" : "In the order you tap" }

    /// The heights of the pictures on this screen: as drawn (402 × 874) or smaller, never past what is free.
    static func sequenceHeight(free: CGFloat) -> CGFloat { min(262, max(150, free)) }
    static func soloHeight(free: CGFloat) -> CGFloat { min(380, max(170, free)) }
}

struct YourVideoView: View {
    enum Corner { case add, retake, change
        var title: String {
            switch self {
            case .add: return "Add"
            case .retake: return "Retake"
            case .change: return "Change"
            }
        }
    }

    @Binding var clips: [YourClip]
    @Binding var keepOrder: Bool
    let corner: Corner
    let onBack: () -> Void
    let onCorner: () -> Void
    let onCreate: (StyleChoice) -> Void

    @State private var style = StyleChoice.saved()
    @State private var product = PromotingChoice.current
    @State private var askingProduct = false
    @State private var showingShots = false
    @State private var sent = false
    @StateObject private var player = YourVideoPlayer()

    private static let ink = Color(fixed: 0x0B1020), soft = Color(fixed: 0x4A5473), blue = Color(fixed: 0x1B46FA)
    private var shots: [YourClip] { clips.filter(\.isBroll) }

    var body: some View {
        GeometryReader { geo in
            VStack(alignment: .leading, spacing: 0) {
                top
                Text(L10n.tr("Your video")).font(CS.jakarta(27, .heavy)).tracking(-0.4).foregroundStyle(Self.ink)
                    .padding(.horizontal, 20).padding(.top, 2)
                    .accessibilityIdentifier("yourVideoTitle")
                Text(L10n.tr(YourVideoRules.subtitle(clips))).font(CS.jakarta(14.5, .regular)).foregroundStyle(Self.soft)
                    .padding(.horizontal, 20).padding(.top, 3)
                    .accessibilityIdentifier("yourVideoSubtitle")
                Spacer(minLength: 12)
                if clips.count > 1 { sequence(free: geo.size.height - fixedHeight) } else { solo(free: geo.size.height - fixedHeight) }
                Spacer(minLength: 12)
                options.padding(.horizontal, 18)
                CreateBlueButton(title: "Create video") {
                    guard !sent, !clips.isEmpty else { return }
                    sent = true
                    player.stop()
                    style.save()
                    onCreate(style)
                }
                .padding(.horizontal, 18).padding(.top, 20).padding(.bottom, 10)
                .accessibilityIdentifier("yourVideoCreate")
            }
            .frame(width: geo.size.width, height: geo.size.height, alignment: .top)
        }
        .background(EditorBackdrop())
        .overlay {
            if askingProduct {
                PromotingSheet(purpose: .record, onContinue: { pick in
                    product = pick
                    PromotingChoice.current = pick
                    askingProduct = false
                }, onClose: { askingProduct = false })
                .transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.2), value: askingProduct)
        .sheet(isPresented: $showingShots) {
            YourShotsSheet(shots: Binding(get: { shots }, set: { clips = YourVideoRules.replacingShots(clips, with: $0) }),
                           keepOrder: $keepOrder, onDone: { showingShots = false })
        }
        .onChange(of: clips.count) { _, _ in player.stop() }
        .onDisappear { player.stop() }
        .environment(\.colorScheme, .light)
        .preferredColorScheme(.light)
    }

    /// Everything that is not the pictures: top bar, titles, gaps, the options card and the button.
    private var fixedHeight: CGFloat { 44 + 60 + 24 + CGFloat(shots.isEmpty ? 3 : 4) * 54 + 90 + (clips.count > 1 ? 36 : 0) }

    private var top: some View {
        HStack {
            Button { player.stop(); onBack() } label: {
                Image(systemName: "chevron.left").font(.system(size: 20, weight: .semibold)).foregroundStyle(Self.ink)
                    .frame(width: 44, height: 44).contentShape(Rectangle())
            }
            .accessibilityLabel(L10n.tr("Back")).accessibilityIdentifier("yourVideoBack")
            Spacer()
            Button { player.stop(); onCorner() } label: {
                Text(verbatim: (corner == .add ? "+ " : "") + L10n.tr(corner.title)).font(CS.jakarta(16, .bold)).foregroundStyle(Self.blue)
                    .frame(height: 44).padding(.horizontal, 10).contentShape(Rectangle())
            }
            .accessibilityIdentifier("yourVideoCorner")
        }
        .buttonStyle(.plain)
        .padding(.leading, 8).padding(.trailing, 12)
    }

    // MARK: The clips

    /// Several clips: cards in the order they were tapped, over a line with one dot each. Scrolls sideways.
    private func sequence(free: CGFloat) -> some View {
        let height = YourVideoRules.sequenceHeight(free: free)
        let width = (height * 122 / 262).rounded()
        return ScrollView(.horizontal, showsIndicators: false) {
            VStack(spacing: 20) {
                HStack(spacing: 9) {
                    ForEach(Array(clips.enumerated()), id: \.element.id) { index, clip in
                        card(clip, number: index + 1).frame(width: width, height: height)
                    }
                }
                .frame(height: height)
                HStack(spacing: 9) {
                    ForEach(clips) { _ in
                        Circle().fill(Self.blue).frame(width: 7, height: 7).padding(3).background(Circle().fill(.white))
                            .overlay(Circle().stroke(Self.blue, lineWidth: 1)).frame(width: width)
                    }
                }
                .background(alignment: .center) { Capsule().fill(.white).frame(height: 3).padding(.leading, 14) }
            }
            .padding(.horizontal, 18)
        }
        .accessibilityIdentifier("yourVideoSequence")
    }

    private func card(_ clip: YourClip, number: Int) -> some View {
        YourClipPicture(clip: clip)
            .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
            .overlay(alignment: .topLeading) { BrollNumberBadge(number: number, size: 26).padding(10) }
            .overlay(alignment: .bottomLeading) {
                HStack(spacing: 0) {
                    Text(L10n.tr(clip.isBroll ? "B-roll" : "Talking")).font(CS.jakarta(12.5, .bold)).lineLimit(1)
                        .foregroundStyle(clip.isBroll ? .white : Self.ink)
                        .padding(.horizontal, 10).frame(height: 26)
                        .background(Capsule().fill(clip.isBroll ? Self.blue : .white))
                    Spacer(minLength: 2)
                    Text(verbatim: clip.isPhoto ? L10n.tr("Photo") : BrollAfterStop.clock(clip.duration))
                        .font(CS.jakarta(12.5, .semibold)).foregroundStyle(.white).shadow(color: .black.opacity(0.6), radius: 2)
                }
                .lineLimit(1).minimumScaleFactor(0.7)
                .padding(.horizontal, 10).padding(.bottom, 11)
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(L10n.tr(clip.isBroll ? "B-roll" : "Talking") + " \(number)")
    }

    /// One clip: big, with a play button.
    private func solo(free: CGFloat) -> some View {
        let height = YourVideoRules.soloHeight(free: free)
        return ZStack {
            if let clip = clips.first {
                YourClipPicture(clip: clip)
                if player.showing { PlayerLayerView(player: player.player, fill: true) }
                if !player.playing {
                    Image(systemName: "play.fill").font(.system(size: 22, weight: .bold)).foregroundStyle(Self.blue).offset(x: 2)
                        .frame(width: 58, height: 58).background(Circle().fill(.white))
                        .shadow(color: .black.opacity(0.18), radius: 8, y: 3)
                }
            }
        }
        .frame(width: (height * 214 / 380).rounded(), height: height)
        .clipShape(RoundedRectangle(cornerRadius: 26, style: .continuous))
        .contentShape(Rectangle())
        .onTapGesture { if let clip = clips.first { player.toggle(clip) } }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(L10n.tr(player.playing ? "Pause" : "Play"))
        .accessibilityAddTraits(.isButton)
        .accessibilityIdentifier("yourVideoPlay")
        .frame(maxWidth: .infinity)
    }

    // MARK: The options

    private var options: some View {
        VStack(spacing: 0) {
            Button { player.stop(); askingProduct = true } label: {
                row("Product", titleColor: Self.soft) {
                    Text(verbatim: product?.product ?? L10n.tr("None")).font(CS.jakarta(16, .semibold)).foregroundStyle(Self.ink)
                        .lineLimit(1).truncationMode(.tail)
                    chevron
                }
            }
            .accessibilityIdentifier("yourVideoProduct")
            if !shots.isEmpty {
                line
                Button { player.stop(); showingShots = true } label: {
                    row("B-roll", titleColor: Self.soft) {
                        Text(verbatim: "\(shots.count)").font(CS.jakarta(16, .semibold)).foregroundStyle(Self.ink)
                        chevron
                    }
                }
                .accessibilityIdentifier("yourVideoShots")
            }
            line
            row("Overlap audio") { YourVideoSwitch(isOn: $style.overlapAudio, title: "Overlap audio", id: "yourVideoOverlap") }
            line
            row("Auto Zoom") { YourVideoSwitch(isOn: $style.autoZoom, title: "Auto Zoom", id: "yourVideoZoom") }
        }
        .buttonStyle(.plain)
        .padding(.horizontal, 18)
        .background(.white.opacity(0.85), in: RoundedRectangle(cornerRadius: 24, style: .continuous))
    }

    private var line: some View { Rectangle().fill(Color(fixed: 0xE4E8F4)).frame(height: 1) }
    private var chevron: some View {
        Image(systemName: "chevron.right").font(.system(size: 13, weight: .semibold)).foregroundStyle(Color(fixed: 0x9AA6C4))
    }

    private func row<Trailing: View>(_ title: String, titleColor: Color = YourVideoView.ink, @ViewBuilder trailing: () -> Trailing) -> some View {
        HStack(spacing: 9) {
            Text(L10n.tr(title)).font(CS.jakarta(16, .semibold)).foregroundStyle(titleColor).lineLimit(1).layoutPriority(1)
            Spacer(minLength: 12)
            trailing()
        }
        .frame(height: 53).contentShape(Rectangle())
    }
}

/// The glossy blue button of the create-video flow (Continue, Create video).
struct CreateBlueButton: View {
    let title: String
    var enabled = true
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Text(L10n.tr(title)).font(CS.jakarta(18, .bold)).foregroundStyle(.white).lineLimit(1).minimumScaleFactor(0.8)
                .frame(maxWidth: .infinity).frame(height: 60)
                .background {
                    Capsule().fill(LinearGradient(stops: [
                        .init(color: Color(fixed: 0x5A93FF), location: 0), .init(color: Color(fixed: 0x2F68FF), location: 0.22),
                        .init(color: Color(fixed: 0x1B46FA), location: 0.78), .init(color: Color(fixed: 0x1437D6), location: 1),
                    ], startPoint: .top, endPoint: .bottom))
                    .shadow(color: Color(fixed: 0x1B46FA, opacity: enabled ? 0.25 : 0), radius: 11, y: 10)
                }
                .contentShape(Capsule())
        }
        .buttonStyle(BubblePress())
        .disabled(!enabled)
        .opacity(enabled ? 1 : 0.4)
    }
}

struct YourVideoSwitch: View {
    @Binding var isOn: Bool
    let title: String
    let id: String

    var body: some View {
        Button { isOn.toggle() } label: {
            Capsule().fill(isOn ? Color(fixed: 0x1B46FA) : Color(fixed: 0xD5DAE3)).frame(width: 48, height: 29)
                .overlay(alignment: isOn ? .trailing : .leading) { Circle().fill(.white).frame(width: 23, height: 23).padding(3) }
                .animation(.easeOut(duration: 0.15), value: isOn)
                .frame(height: 44).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(L10n.tr(title)).accessibilityValue(isOn ? "On" : "Off").accessibilityIdentifier(id)
    }
}

/// The clip's picture: the first frame of a recording, or Photos' own picture (no download of the video).
struct YourClipPicture: View {
    let clip: YourClip
    @State private var image: UIImage?

    var body: some View {
        Color(fixed: 0xDCE3F2)
            .overlay {
                if case .sample(let n) = clip.source {
                    LinearGradient(colors: [Color(hue: Double(n % 7) / 7, saturation: 0.25, brightness: 0.85),
                                            Color(hue: Double(n % 7) / 7, saturation: 0.35, brightness: 0.6)], startPoint: .top, endPoint: .bottom)
                } else if let image {
                    Image(uiImage: image).resizable().scaledToFill()
                }
            }
            .clipped()
            .task(id: clip.id) { await load() }
    }

    private func load() async {
        switch clip.source {
        case .sample: break
        case .local(let video):
            if video.isPhoto { image = UIImage(contentsOfFile: video.url.path); return }
            image = await CutTracker.firstFrame(of: video.previewURL ?? video.url)
        case .asset(let asset):
            let options = PHImageRequestOptions()
            options.deliveryMode = .opportunistic
            options.isNetworkAccessAllowed = true
            options.resizeMode = .fast
            let pictures = AsyncStream<UIImage> { continuation in
                PHImageManager.default().requestImage(for: asset, targetSize: CGSize(width: 660, height: 1170), contentMode: .aspectFill,
                                                      options: options) { picture, info in
                    if let picture { continuation.yield(picture) }
                    if (info?[PHImageResultIsDegradedKey] as? Bool) != true { continuation.finish() }
                }
            }
            for await picture in pictures { image = picture }
        }
    }
}

/// Plays the one clip on "Your video" (tap = play, tap again = pause).
@MainActor
final class YourVideoPlayer: ObservableObject {
    @Published private(set) var playing = false
    @Published private(set) var showing = false
    let player = AVPlayer()
    private var loaded: String?
    private var end: NSObjectProtocol?

    func toggle(_ clip: YourClip) {
        if playing { player.pause(); playing = false; return }
        if loaded == clip.id { start(); return }
        switch clip.source {
        case .sample: break
        case .local(let video): use(AVPlayerItem(url: video.previewURL ?? video.url), clip.id)
        case .asset(let asset):
            let options = PHVideoRequestOptions()
            options.isNetworkAccessAllowed = true
            options.deliveryMode = .automatic
            PHImageManager.default().requestPlayerItem(forVideo: asset, options: options) { [weak self] item, _ in
                guard let item else { return }
                Task { @MainActor in self?.use(item, clip.id) }
            }
        }
    }

    private func use(_ item: AVPlayerItem, _ id: String) {
        loaded = id
        if let end { NotificationCenter.default.removeObserver(end) }
        end = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: item, queue: .main) { [weak self] _ in
            Task { @MainActor in
                self?.playing = false
                _ = await self?.player.seek(to: .zero)
            }
        }
        player.replaceCurrentItem(with: item)
        start()
    }

    private func start() {
        try? AVAudioSession.sharedInstance().setCategory(.playback)
        try? AVAudioSession.sharedInstance().setActive(true)
        player.play()
        playing = true
        showing = true
    }

    func stop() {
        guard loaded != nil else { return }
        player.pause()
        player.replaceCurrentItem(with: nil)
        loaded = nil
        playing = false
        showing = false
    }
}

// MARK: - The B-roll shots (from "B-roll · N ›")

/// Every shot in a grid, as many as there are: hold and drag to change the order, × removes, the speaker keeps the
/// shot's own sound, "Keep this order" (all of it was on "Ready to edit").
struct YourShotsSheet: View {
    @Binding var shots: [YourClip]
    @Binding var keepOrder: Bool
    let onDone: () -> Void
    @State private var dragging: String?

    private let columns = Array(repeating: GridItem(.flexible(), spacing: 10), count: 3)
    private static let ink = Color(fixed: 0x0B1020), soft = Color(fixed: 0x4A5473)

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(verbatim: BrollAfterStop.shotsTitle(shots.count)).font(CS.jakarta(22, .heavy)).foregroundStyle(Self.ink)
                Spacer()
                Button(L10n.tr("Done"), action: onDone).font(CS.jakarta(16, .bold)).foregroundStyle(Color(fixed: 0x1B46FA))
                    .frame(height: 44).accessibilityIdentifier("yourShotsDone")
            }
            .padding(.top, 18)
            Text(L10n.tr("Hold and drag to change the order.")).font(CS.jakarta(14, .regular)).foregroundStyle(Self.soft)
            Text(L10n.tr("B-roll is silent. Tap the speaker to keep its sound.")).font(CS.jakarta(14, .regular)).foregroundStyle(Self.soft)
                .fixedSize(horizontal: false, vertical: true).padding(.top, 2)
            ScrollView {
                LazyVGrid(columns: columns, spacing: 12) {
                    ForEach(Array(shots.enumerated()), id: \.element.id) { index, shot in tile(shot, number: index + 1) }
                }
                .padding(.vertical, 14)
            }
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(L10n.tr("Keep this order")).font(CS.jakarta(16, .bold)).foregroundStyle(Self.ink)
                    Text(L10n.tr("Off = AI picks the best moment for each")).font(CS.jakarta(12.5, .regular)).foregroundStyle(Self.soft)
                        .lineLimit(2).minimumScaleFactor(0.8)
                }
                Spacer(minLength: 0)
                YourVideoSwitch(isOn: $keepOrder, title: "Keep this order", id: "yourShotsKeepOrder")
            }
            .padding(.horizontal, 16).padding(.vertical, 10)
            .background(.white.opacity(0.85), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
            .padding(.bottom, 12)
        }
        .padding(.horizontal, 18)
        .background(EditorBackdrop())
        .environment(\.colorScheme, .light)
        .onChange(of: shots.count) { _, count in if count == 0 { onDone() } }
    }

    private func tile(_ shot: YourClip, number: Int) -> some View {
        YourClipPicture(clip: shot)
            .aspectRatio(3 / 4, contentMode: .fit)
            .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .opacity(dragging == shot.id ? 0.5 : 1)
            .contentShape(Rectangle())
            .onDrag {
                dragging = shot.id
                return NSItemProvider(object: shot.id as NSString)
            }
            .onDrop(of: [UTType.text], delegate: YourShotDrop(target: shot.id, shots: $shots, dragging: $dragging))
            .overlay(alignment: .topLeading) { BrollNumberBadge(number: number, size: 26).padding(8) }
            .overlay(alignment: .topTrailing) {
                round("xmark", on: false, label: "Remove", id: "yourShotRemove") { shots.removeAll { $0.id == shot.id } }
            }
            .overlay(alignment: .bottomTrailing) {
                if !shot.isPhoto {
                    round(shot.keepsSound ? "speaker.wave.2.fill" : "speaker.slash.fill", on: shot.keepsSound, label: "Keep sound", id: "yourShotSound") {
                        if let i = shots.firstIndex(where: { $0.id == shot.id }) { shots[i].keepsSound.toggle() }
                    }
                }
            }
    }

    private func round(_ icon: String, on: Bool, label: String, id: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon).font(.system(size: 11, weight: .bold)).foregroundStyle(on ? .white : Self.ink)
                .frame(width: 28, height: 28).background(Circle().fill(on ? Color(fixed: 0x1B46FA) : .white))
                .frame(width: 44, height: 44).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(L10n.tr(label)).accessibilityValue(on ? "On" : "Off").accessibilityIdentifier(id)
    }
}

private struct YourShotDrop: DropDelegate {
    let target: String
    @Binding var shots: [YourClip]
    @Binding var dragging: String?

    func dropEntered(info: DropInfo) {
        guard let dragging, dragging != target else { return }
        withAnimation(.easeOut(duration: 0.15)) { shots = YourVideoRules.moved(shots, from: dragging, to: target) }
    }
    func dropUpdated(info: DropInfo) -> DropProposal? { DropProposal(operation: .move) }
    func performDrop(info: DropInfo) -> Bool { dragging = nil; return true }
}
