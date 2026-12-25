import AVFoundation
import AVKit
import CoreImage
import SwiftUI

// MARK: - Design media (PO 2 Dec)

/// The approved design media lives in R2 at assets/design/v1/ (never in this public repository). The app asks
/// GET /v1/design/manifest for short-lived links, keeps a copy in Application Support and shows it from there
/// next time. Missing files never block anything: the screens draw their colors and text without them.
@MainActor
final class DesignAssetStore: ObservableObject {
    static let shared = DesignAssetStore()

    struct Manifest: Decodable {
        struct Asset: Decodable { let name: String; let size: Int?; let url: String }
        let version: String
        let assets: [Asset]
    }

    /// File name → local copy, for every file already on this iPhone.
    @Published private(set) var local: [String: URL] = [:]
    private var loading = false

    nonisolated static var folder: URL {
        let root = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("CutSell/Design/v1", isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private init() { scan() }

    private func scan() {
        let files = (try? FileManager.default.contentsOfDirectory(at: Self.folder, includingPropertiesForKeys: nil)) ?? []
        local = Dictionary(uniqueKeysWithValues: files.map { ($0.lastPathComponent, $0) })
    }

    func url(_ name: String) -> URL? { local[name] }

    /// 7 Dec (PO on build 135: Selly "en sombra, frizado, con transparencias" on the blue): the Selly videos and
    /// stills now come with a real cut-out made once (picture | matte side by side: `<name>_alpha2.mp4`; a
    /// transparent PNG: `<name>_cut2.png`; v2 of 7 Dec: arm, products and labels kept whole, no floor glow). The app uses them when they are on the iPhone, else the colour key.
    func sellyURL(_ name: String) -> URL? {
        let base = (name as NSString).deletingPathExtension
        if name.hasSuffix(".mp4"), let alpha = local[base + "_alpha2.mp4"] { return alpha }
        // the Green screen card is a whole scene (Selly in front of the green screen and the beach): no cut-out
        if name.hasSuffix(".png"), name != CreateWithMode.greenScreen.cardFile, let cut = local[base + "_cut2.png"] { return cut }
        return local[name]
    }

    /// Downloads what is not here yet (small files first), a few tries when the network fails.
    func ensure() async {
        guard !loading else { return }
        loading = true
        defer { loading = false }
        for delay in [0.0, 3, 10, 30] {
            if delay > 0 { try? await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000)) }
            do {
                let manifest: Manifest = try await APIClient.shared.request("/v1/design/manifest")
                var missing = 0
                for asset in manifest.assets.sorted(by: { ($0.size ?? 0) < ($1.size ?? 0) })
                where local[asset.name] == nil && !asset.name.contains("/") && !asset.name.hasSuffix("_sunset.mp4") {   // not used (PO 25 Dec)
                    guard let link = URL(string: asset.url) else { continue }
                    do {
                        let (file, response) = try await URLSession.shared.download(from: link)
                        guard (response as? HTTPURLResponse)?.statusCode == 200 else { missing += 1; continue }
                        let target = Self.folder.appendingPathComponent(asset.name)
                        try? FileManager.default.removeItem(at: target)
                        try FileManager.default.moveItem(at: file, to: target)
                        local[asset.name] = target
                    } catch { missing += 1 }
                }
                CutSellDiagnostics.log("design_assets", ["ready": String(local.count), "missing": String(missing)])
                if missing == 0 { return }
            } catch {
                CutSellDiagnostics.log("design_manifest_failed", ["reason": String(describing: type(of: error))])
            }
        }
    }
}

/// 2 Dec (PO, on device): the Selly videos were rendered over their own gradient with soft circles; shown as they
/// are, that background sat as a box over the Home backdrop. Like the approved design videos, the background is
/// keyed out per row: each row's background colour is read at the left and right edges, and only pixels that
/// differ from it (Selly, the cart, the products, the board) are kept, with a soft ramp. Built-in Core Image
/// filters only, in the video's own (non-linear) colour values, so it matches the design render.
enum SellyKey {
    static let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])

    /// `source` with its background made transparent. `threshold`/`ramp` in 0-255 steps (design: 10 / 30).
    /// `neutralShadows` (Match, 5 Dec -- PO on build 131: "sale el muñeco con sombras azules"): the floor shadows
    /// in the Selly videos are the backdrop's own blue made darker, so the plain key kept them as blue blotches on any
    /// other background. With it on, a pixel that is just the row's background made darker becomes a see-through
    /// black of that darkness (a real shadow on any background); Selly, the cart and the products stay exactly.
    static func keyed(_ source: CIImage, threshold: CGFloat = 10, ramp: CGFloat = 30, neutralShadows: Bool = false) -> CIImage {
        let extent = source.extent
        guard extent.width > 24, extent.height > 2 else { return source }
        let smooth = source.clampedToExtent().applyingGaussianBlur(sigma: 3).cropped(to: extent)
        func edge(_ x: CGFloat) -> CIImage {
            smooth.cropped(to: CGRect(x: extent.minX + x, y: extent.minY, width: 1, height: extent.height))
                .clampedToExtent().cropped(to: extent)
        }
        let half = CIVector(x: 0.5, y: 0, z: 0, w: 0)
        func halved(_ image: CIImage) -> CIImage {
            image.applyingFilter("CIColorMatrix", parameters: [
                "inputRVector": half, "inputGVector": CIVector(x: 0, y: 0.5, z: 0, w: 0),
                "inputBVector": CIVector(x: 0, y: 0, z: 0.5, w: 0), "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 1)])
        }
        let background = halved(edge(6)).applyingFilter("CIAdditionCompositing",
                                                         parameters: [kCIInputBackgroundImageKey: halved(edge(extent.width - 7))])
        // 3 Dec (PO, on device: "holes" in the jeans): the built-in difference/maximum chain behaved like a
        // brightness comparison, so a product with the background's brightness but another colour (navy jeans,
        // brown boots) went see-through. One small kernel does exactly what the design key does: per pixel, the
        // largest of |R-R'|, |G-G'|, |B-B'| against the row's background, then the 10-40 ramp.
        if neutralShadows, let kernel = shadowKernel,
           let out = kernel.apply(extent: extent, arguments: [source, background, threshold / 255, ramp / 255]) {
            return out
        }
        if let kernel = keyKernel,
           let out = kernel.apply(extent: extent, arguments: [source, background, threshold / 255, ramp / 255]) {
            return out
        }
        let difference = source.applyingFilter("CIDifferenceBlendMode", parameters: [kCIInputBackgroundImageKey: background])
            .applyingFilter("CIMaximumComponent")
        let gain = 255 / ramp, bias = -threshold / ramp
        let mask = difference.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: gain, y: 0, z: 0, w: 0), "inputGVector": CIVector(x: 0, y: gain, z: 0, w: 0),
            "inputBVector": CIVector(x: 0, y: 0, z: gain, w: 0), "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 1),
            "inputBiasVector": CIVector(x: bias, y: bias, z: bias, w: 0)])
            .applyingFilter("CIColorClamp")
        return source.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: CIImage.empty().cropped(to: extent), kCIInputMaskImageKey: mask]).cropped(to: extent)
    }

    /// Per-channel key (premultiplied output). Core Image kernel language: compiled once, on any iOS we support.
    static let keyKernel: CIColorKernel? = CIColorKernel(source: """
        kernel vec4 sellyKey(__sample s, __sample b, float t, float r) {
            vec3 d = abs(s.rgb - b.rgb);
            float m = max(d.r, max(d.g, d.b));
            float a = clamp((m - t) / r, 0.0, 1.0) * s.a;
            return vec4(s.rgb * a, a);
        }
        """)

    /// The key with neutral shadows: k = how much of the background the pixel is (its projection on the background
    /// colour); what is left over after k x background is the object. A pure shadow (k < 1, nothing left over) gets
    /// alpha 1 - k and the colour that, laid over the background, gives the source pixel back exactly.
    static let shadowKernel: CIColorKernel? = CIColorKernel(source: """
        kernel vec4 sellyShadowKey(__sample s, __sample b, float t, float r) {
            float k = clamp(dot(s.rgb, b.rgb) / max(dot(b.rgb, b.rgb), 0.0001), 0.0, 1.0);
            vec3 d = abs(s.rgb - k * b.rgb);
            float obj = clamp((max(d.r, max(d.g, d.b)) - t) / r, 0.0, 1.0);
            float sh = clamp((1.0 - k - 0.04) / 0.96, 0.0, 1.0);
            vec3 shadow = clamp(s.rgb - (1.0 - sh) * b.rgb, 0.0, 1.0);
            float a = (obj + (1.0 - obj) * sh) * s.a;
            return vec4((s.rgb * obj + shadow * (1.0 - obj)) * s.a, a);
        }
        """)

    /// A `_alpha.mp4` frame: the picture in the left half, its matte (white = Selly) in the right half.
    static func matted(_ frame: CIImage) -> CIImage {
        let e = frame.extent
        let half = (e.width / 2).rounded(.down)
        let picture = frame.cropped(to: CGRect(x: e.minX, y: e.minY, width: half, height: e.height))
        let matte = frame.cropped(to: CGRect(x: e.minX + half, y: e.minY, width: half, height: e.height))
            .transformed(by: CGAffineTransform(translationX: -half, y: 0))
        let box = picture.extent
        return picture.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: CIImage.empty().cropped(to: box), kCIInputMaskImageKey: matte]).cropped(to: box)
    }

    /// A still (card or first frame) keyed the same way.
    static func keyedImage(_ url: URL, maxWidth: CGFloat = 900, neutralShadows: Bool = false) -> UIImage? {
        if url.lastPathComponent.hasSuffix("_cut2.png") { return UIImage(contentsOfFile: url.path) }   // already transparent
        guard var image = CIImage(contentsOf: url) else { return nil }
        let scale = min(1, maxWidth / image.extent.width)
        if scale < 1 { image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale)) }
        let out = keyed(image, neutralShadows: neutralShadows)
        guard let cg = context.createCGImage(out, from: out.extent) else { return nil }
        return UIImage(cgImage: cg)
    }
}

/// A speech bubble near Selly's head (white, tail at the bottom left), like the bubbles in the Create video.
struct SellyBubble: View {
    let text: String
    var body: some View {
        Text(text).font(CS.inter(15, .heavy)).foregroundStyle(Color(fixed: 0x0B1020))
            .padding(.horizontal, 14).padding(.vertical, 9)
            .background(Color.white, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay(alignment: .bottomLeading) {
                Triangle().fill(Color.white).frame(width: 14, height: 10).offset(x: 18, y: 8)
            }
            .shadow(color: Color(fixed: 0x0E1F6B, opacity: 0.25), radius: 8, y: 3)
    }

    private struct Triangle: Shape {
        func path(in rect: CGRect) -> Path {
            var p = Path()
            p.move(to: CGPoint(x: rect.minX, y: rect.minY))
            p.addLine(to: CGPoint(x: rect.maxX, y: rect.minY))
            p.addLine(to: CGPoint(x: rect.minX + rect.width * 0.2, y: rect.maxY))
            p.closeSubpath()
            return p
        }
    }
}

/// Nav v7 (PO 15 Dec, Figma 3271:2): where Selly, her bubble and the greeting sit, by the WHOLE screen (like the
/// "Meet your dot" screen she measured): the cart's wheels at 55.2 % of the height, its face in the middle, its
/// width 62 % of the screen; the greeting's first line centred at 64.9 %; the bubble up and left of the cart.
struct SellyPlacement<Stage: View, Greeting: View>: View {
    @ViewBuilder var stage: () -> Stage
    /// The cart's 720 × 1280 canvas; otherwise a 240-pt stage (a mode's video) standing on the same line.
    var isCart = true
    var bubble: String?
    /// 19 Dec: the new mascot stands further right (its head, not the cart, gets the bubble).
    var tip: CGPoint? = nil
    @ViewBuilder var greeting: () -> Greeting

    /// The cart videos: 720 × 1280 canvas, the cart 440 wide (its box centred), its wheels at 830.
    static func cartFrame(in size: CGSize) -> CGRect {
        let w = 0.62 * size.width * 720 / 440, h = w * 1280 / 720
        let midX = size.width / 2 - 0.06 * 0.62 * size.width            // the face, not the box with the tag, centred
        let top = 0.552 * size.height - 830 / 1280 * h
        return CGRect(x: midX - w / 2, y: top, width: w, height: h)
    }
    static var greetingLine1: CGFloat { 0.649 }
    static var bubbleOrigin: CGPoint { CGPoint(x: 0.115, y: 0.237) }
    /// Dot's bubble: its tail tip at 33.8 % of the width, 29.8 % of the height (her recording, 17 Dec).
    static var bubbleTip: CGPoint { CGPoint(x: 0.338, y: 0.298) }

    var body: some View {
        GeometryReader { geo in
            let box = Self.cartFrame(in: geo.size)
            ZStack(alignment: .topLeading) {
                if isCart {
                    stage().frame(width: box.width, height: box.height).position(x: box.midX, y: box.midY)
                        .allowsHitTesting(false)
                } else {
                    stage().padding(.horizontal, 20).frame(width: geo.size.width, height: 240)
                        .position(x: geo.size.width / 2, y: 0.552 * geo.size.height - 120)
                }
                if let bubble {
                    // Like Dot: the bubble's tail points down at Selly from above-left (measured on her recording).
                    Color.clear.frame(width: 1, height: 1)
                        .overlay(alignment: .bottom) {
                            SellyGlassBubble(text: bubble)
                                .transition(.scale(scale: 0.6, anchor: .bottom).combined(with: .opacity))
                                .id(bubble)
                        }
                        .position(x: (tip ?? Self.bubbleTip).x * geo.size.width, y: (tip ?? Self.bubbleTip).y * geo.size.height)
                }
                greeting()
                    .padding(.horizontal, 20)
                    .frame(width: geo.size.width)
                    .position(x: geo.size.width / 2, y: Self.greetingLine1 * geo.size.height + 14.5)
            }
            .animation(.spring(response: 0.35, dampingFraction: 0.7), value: bubble)
        }
        .ignoresSafeArea()
    }
}

/// The cart's little show (PO 15 Dec): its videos 3 and 4 play once, then 2 loops; meanwhile the bubbles
/// "Hey <name>!" and "What are we selling today?" come up every ~20 s. Used by Home and Selly.
enum CartShow {
    static let chain = ["selly_cart3.mp4", "selly_cart4.mp4", "selly_cart2.mp4"]
    static let still = "selly_cart.png"
    @MainActor static func urls(_ assets: DesignAssetStore) -> [URL]? {
        let urls = chain.compactMap { assets.sellyURL($0) }
        return urls.count == chain.count ? urls : nil
    }
    static func greeting(name: String) -> String {
        name.isEmpty ? L10n.tr("Hi, I'm Selly 👋") : L10n.tr("Hey") + " " + name + "!"
    }
    @MainActor static func bubbles(name: String, assets: DesignAssetStore,
                                   leadFiles: [String] = ["selly_cart3_alpha2.mp4", "selly_cart4_alpha2.mp4"],
                                   set: @escaping (String?) -> Void) async {
        func wait(_ seconds: Double) async -> Bool {
            try? await Task.sleep(nanoseconds: UInt64(max(0, seconds) * 1_000_000_000))
            return !Task.isCancelled
        }
        func length(_ name: String) async -> Double? {
            guard let url = assets.url(name), let duration = try? await AVURLAsset(url: url).load(.duration) else { return nil }
            let seconds = CMTimeGetSeconds(duration)
            return seconds.isFinite && seconds > 0 ? seconds : nil
        }
        set(nil)
        var lead = 0.0
        for file in leadFiles { lead += (await length(file)) ?? 5 }
        guard await wait(lead + 1.5) else { return }
        while !Task.isCancelled {
            set(greeting(name: name))
            guard await wait(2.6) else { return }
            set(L10n.tr("What are we selling today?"))
            guard await wait(3.2) else { return }
            set(nil)
            guard await wait(14) else { return }
        }
    }
}

/// 16 Dec (PO): Home's show -- her finished videos, background and all: "pinta la pantalla" opens, then
/// "etiqueta", "historia de compras", and "flotando" stays (loops).
/// v2 (16 Dec, PO: "mala calidad / blurry"): upscaled in Higgsfield to full 1080x2340, one file for day and one for
/// night (`_day` / `_night`), the cart's face centred, the $ white, the tag's thread visible. Until those are in R2,
/// the first set (day | night side by side, cropped) still plays.
enum HomeShow {
    static let files = ["home_show_1_paint.mp4", "home_show_2_tag.mp4", "home_show_3_shopping.mp4", "home_show_4_float.mp4"]
    static func files(night: Bool) -> [String] {
        files.map { $0.replacingOccurrences(of: ".mp4", with: night ? "_night.mp4" : "_day.mp4") }
    }
    enum Source: Equatable { case separate(day: [URL], night: [URL]), sideBySide([URL]) }
    @MainActor static func source(_ assets: DesignAssetStore) -> Source? {
        func all(_ names: [String]) -> [URL]? {
            let urls = names.compactMap { assets.url($0) }
            return urls.count == names.count ? urls : nil
        }
        // v3 (17 Dec, PO: "esto es lo que va en home"): tag -> shopping (without the sunglasses selfie) -> Dot-style
        // idle loop. Day only for now: until _night files exist the same videos play at night.
        if let day = all(v3Files) {
            return .separate(day: day, night: all(v3Files.map(nightName)) ?? day)
        }
        if let day = all(files(night: false)), let night = all(files(night: true)) { return .separate(day: day, night: night) }
        return all(files).map { .sideBySide($0) }
    }
    static let v3Files = ["home3_1_tag.mp4", "home3_2_shopping.mp4", "home3_3_dot4k.mp4"]   // 17 Dec: Dot in 4K, clean edges
    static func nightName(_ file: String) -> String { file.replacingOccurrences(of: ".mp4", with: "_night.mp4") }
    /// The videos that play once before the loop (the bubbles wait for them).
    @MainActor static func leadFiles(_ assets: DesignAssetStore) -> [String] {
        if v3Files.allSatisfy({ assets.url($0) != nil }) { return Array(v3Files.dropLast()) }
        return Array(files.dropLast())
    }
    /// Rebuilds the player only when the set changes (not at sunset: the player switches itself).
    static func idKey(_ source: Source) -> String {
        switch source {
        case .separate(let day, _): return "v2-" + day.map(\.lastPathComponent).joined()
        case .sideBySide(let urls): return "v1-" + urls.map(\.lastPathComponent).joined()
        }
    }
    /// The first set is day | night side by side; this half fills the screen.
    static func half(night: Bool, size: CGSize) -> CGRect {
        CGRect(x: night ? size.width / 2 : 0, y: 0, width: size.width / 2, height: size.height)
    }
}

/// Plays the Home show full screen: each video once, the last one looping, gapless (a queue player). With separate
/// day/night files it plays the right set (and at sunset/sunrise switches straight to the other set's loop); with
/// the first set it shows the day or the night half.
struct HomeShowVideo: UIViewRepresentable {
    let source: HomeShow.Source
    let night: Bool

    func makeUIView(context: Context) -> ShowView { let v = ShowView(); v.start(source: source, night: night); return v }
    func updateUIView(_ view: ShowView, context: Context) { if view.night != night { view.setNight(night) } }
    static func dismantleUIView(_ view: ShowView, coordinator: ()) { view.stop() }

    final class ShowView: UIView {
        override class var layerClass: AnyClass { AVPlayerLayer.self }
        private var playerLayer: AVPlayerLayer { layer as! AVPlayerLayer }
        private let player = AVQueuePlayer()
        private var source: HomeShow.Source = .sideBySide([])
        private(set) var night = false
        private var observer: NSObjectProtocol?

        private var urls: [URL] {
            switch source {
            case .separate(let day, let nightURLs): return night ? nightURLs : day
            case .sideBySide(let urls): return urls
            }
        }
        private var split: Bool { if case .sideBySide = source { return true } else { return false } }

        func start(source: HomeShow.Source, night: Bool) {
            self.source = source; self.night = night
            player.isMuted = true
            player.actionAtItemEnd = .advance
            playerLayer.player = player
            playerLayer.videoGravity = .resizeAspectFill
            backgroundColor = .clear
            let urls = self.urls
            guard let loop = urls.last else { return }
            for url in urls { player.insert(item(url), after: nil) }
            player.insert(item(loop), after: nil)          // the loop's next round, already queued
            observer = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: nil, queue: .main) { [weak self] note in
                guard let self, let loop = self.urls.last, let ended = note.object as? AVPlayerItem,
                      (ended.asset as? AVURLAsset)?.url == loop, self.player.items().count < 3 else { return }
                self.player.insert(self.item(loop), after: nil)   // keep one more round queued
            }
            player.play()
        }

        func setNight(_ value: Bool) {
            night = value
            if split {
                for queued in player.items() { queued.videoComposition = composition(for: queued.asset) }
                return
            }
            // Separate files: go straight to the other set's loop (the intro already played).
            guard let loop = urls.last else { return }
            player.removeAllItems()
            player.insert(item(loop), after: nil); player.insert(item(loop), after: nil)
            player.play()
        }

        func stop() {
            player.pause(); player.removeAllItems()
            if let observer { NotificationCenter.default.removeObserver(observer) }
        }

        private func item(_ url: URL) -> AVPlayerItem {
            let item = AVPlayerItem(asset: AVURLAsset(url: url))
            if split { item.videoComposition = composition(for: item.asset) }
            return item
        }

        private func composition(for asset: AVAsset) -> AVVideoComposition {
            let night = self.night
            let full = asset.tracks(withMediaType: .video).first.map { $0.naturalSize.applying($0.preferredTransform) } ?? CGSize(width: 1080, height: 1170)
            let size = CGSize(width: abs(full.width), height: abs(full.height))
            let half = HomeShow.half(night: night, size: size)
            let comp = AVMutableVideoComposition(asset: asset) { request in
                let picture = request.sourceImage.cropped(to: half).transformed(by: CGAffineTransform(translationX: -half.minX, y: 0))
                request.finish(with: picture, context: nil)
            }
            comp.renderSize = half.size
            return comp
        }
    }
}

/// The + menu (PO 16 Dec, Figma 3272:144): a white card (night #1C1C22) of rows -- a 44-pt grey circle with the
/// icon, the name in SF Pro 19 -- like ChatGPT's.
struct PlusMenu: View {
    struct Item { let title: String; let symbol: String; let id: String; let action: () -> Void }
    let night: Bool
    let items: [Item]
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(items, id: \.id) { item in
                Button(action: item.action) {
                    HStack(spacing: 16) {
                        Image(systemName: item.symbol).font(.system(size: 19))
                            .foregroundStyle(night ? Color.white : Color(fixed: 0x111111))
                            .frame(width: 44, height: 44)
                            .background(Circle().fill(Color(fixed: night ? 0x2C2C34 : 0xF1F1F3)))
                        Text(L10n.tr(item.title)).font(.system(size: 19)).foregroundStyle(ToolPalette.ink(night))
                        Spacer(minLength: 0)
                    }
                    .frame(width: 212).padding(.vertical, 6)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier(item.id)
            }
        }
        .padding(.horizontal, 14).padding(.vertical, 12)
        .background(RoundedRectangle(cornerRadius: 34, style: .continuous).fill(ToolPalette.card(night)))
        .overlay(RoundedRectangle(cornerRadius: 34, style: .continuous).stroke(Color(fixed: night ? 0x2C2C34 : 0xE6E9EF), lineWidth: 1))
        .shadow(color: Color(fixed: 0x0D0D33, opacity: 0.18), radius: 14, y: 8)
    }
}

/// The bubble of the cart (her mascot proposals, Figma 3271:2): glass with a white edge, white text.
struct SellyGlassBubble: View {
    // 17 Dec (PO: "el bubble pop es horrible, no es un bubble como en dot"): copied from her ChatGPT "Meet your dot"
    // recording (measured at 3x): a rounded box ~14 pt radius, light sky-blue glass a step lighter than the
    // background, a thin bright rim on top, white 16-pt text centred on up to two lines (max ~190 pt wide), and a
    // small rounded tail under its middle pointing down at Selly.
    let text: String
    @ObservedObject private var sun = SunClock.shared
    static let radius: CGFloat = 14
    static let maxTextWidth: CGFloat = 190
    /// The logo's ".ai" colours (sampled from the app's header).
    static let neon: [Color] = [Color(fixed: 0x5CE1FF), Color(fixed: 0x7A5CFF), Color(fixed: 0xE040C8), Color(fixed: 0xFF8A3D)]
    var body: some View {
        let fill = sun.isNight ? Color.white.opacity(0.16) : Color(red: 0.24, green: 0.62, blue: 1.0).opacity(0.92)
        // 17 Dec (PO: "este tip de color neón, adaptado a nuestro branding"): Dot's neon rim in the CutSell.ai
        // colours of the logo's ".ai": cyan -> violet -> magenta -> orange, with a soft glow of the same.
        let rim = LinearGradient(colors: Self.neon, startPoint: .leading, endPoint: .trailing)
        VStack(spacing: -1) {
            Text(verbatim: text).font(.system(size: 16, weight: .regular)).foregroundStyle(.white)
                .multilineTextAlignment(.center).lineSpacing(1).lineLimit(2)
                .frame(maxWidth: Self.maxTextWidth)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 18).padding(.vertical, 11)
                .background(fill, in: RoundedRectangle(cornerRadius: Self.radius, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: Self.radius, style: .continuous).strokeBorder(rim, lineWidth: 2))
                .background(RoundedRectangle(cornerRadius: Self.radius, style: .continuous).stroke(rim, lineWidth: 4).blur(radius: 6).opacity(0.85))
            BubbleTail().fill(fill).frame(width: 20, height: 8)
            // Dot's little round "thought" dot under the tail.
            Circle().fill(fill).overlay(Circle().strokeBorder(rim, lineWidth: 1)).frame(width: 8, height: 8).padding(.top, 6)
        }
        .fixedSize()
        .accessibilityIdentifier("sellyBubble")
    }
}

/// The small rounded bump under Dot's bubble.
struct BubbleTail: Shape {
    func path(in rect: CGRect) -> Path {
        var p = Path()
        p.move(to: CGPoint(x: rect.minX, y: rect.minY))
        p.addQuadCurve(to: CGPoint(x: rect.midX, y: rect.maxY), control: CGPoint(x: rect.midX - rect.width * 0.12, y: rect.minY))
        p.addQuadCurve(to: CGPoint(x: rect.maxX, y: rect.minY), control: CGPoint(x: rect.midX + rect.width * 0.12, y: rect.minY))
        p.closeSubpath()
        return p
    }
}

/// A Selly still (card or poster frame) with its background keyed out, keyed once off the main thread.
struct SellyStill: View {
    let url: URL
    var neutralShadows = false
    @State private var image: UIImage?

    var body: some View {
        ZStack { if let image { Image(uiImage: image).resizable().scaledToFit() } }
            .task(id: url) {
                let url = url, neutral = neutralShadows
                image = await Task.detached(priority: .userInitiated) { SellyKey.keyedImage(url, neutralShadows: neutral) }.value
            }
    }
}

/// A muted Selly video with its background keyed out, drawn into a transparent layer so the Home backdrop shows
/// through. Plays the intro once, then loops its last `loopSeconds` (or the whole video) for as long as it is shown.
struct SellyVideo: UIViewRepresentable {
    let url: URL
    var loopSeconds: Double? = nil
    /// Shown (keyed) until the first video frame is drawn.
    var poster: URL? = nil
    /// Start straight in the loop (the intro was already seen).
    var skipIntro = false
    /// Match: shadows keyed to neutral black (see SellyKey.keyed).
    var neutralShadows = false
    /// 15 Dec (PO, the cart): videos played once each after `url`, in order; the last one loops whole.
    var then: [URL] = []

    func makeUIView(context: Context) -> KeyedPlayerView {
        let view = KeyedPlayerView()
        view.neutralShadows = neutralShadows
        view.showPoster(poster)
        view.queue = then
        view.chainStart = url
        view.play(url: url, loopSeconds: then.isEmpty ? loopSeconds : nil, skipIntro: skipIntro)
        return view
    }

    func updateUIView(_ view: KeyedPlayerView, context: Context) {
        if view.chainStart != url {
            view.queue = then
            view.chainStart = url
            view.play(url: url, loopSeconds: then.isEmpty ? loopSeconds : nil, skipIntro: skipIntro)
        }
    }

    static func dismantleUIView(_ view: KeyedPlayerView, coordinator: ()) { view.stop() }

    final class KeyedPlayerView: UIView {
        private var player: AVPlayer?
        private var output: AVPlayerItemVideoOutput?
        private var link: CADisplayLink?
        private var endObserver: NSObjectProtocol?
        private var loopStart = CMTime.zero
        private(set) var current: URL?
        /// The chain: what is still to play once (the last one then loops), and the video it started from.
        var queue: [URL] = []
        var chainStart: URL?
        private var drewFrame = false
        var neutralShadows = false
        /// Frames are keyed at about twice the view's width (a 1664-pt-wide frame would be wasted work).
        private var targetWidth: CGFloat { max(320, bounds.width * UIScreen.main.scale) }

        override init(frame: CGRect) {
            super.init(frame: frame)
            backgroundColor = .clear
            isOpaque = false
            layer.contentsGravity = .resizeAspect
        }
        required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

        func showPoster(_ poster: URL?) {
            guard let poster else { return }
            let neutral = neutralShadows
            Task.detached(priority: .userInitiated) { [weak self] in
                guard let image = SellyKey.keyedImage(poster, neutralShadows: neutral)?.cgImage else { return }
                await MainActor.run { if let self, !self.drewFrame { self.layer.contents = image } }
            }
        }

        func play(url: URL, loopSeconds: Double?, skipIntro: Bool = false) {
            stop()
            current = url
            drewFrame = false
            let item = AVPlayerItem(url: url)
            let output = AVPlayerItemVideoOutput(pixelBufferAttributes: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
            item.add(output)
            let player = AVPlayer(playerItem: item)
            player.isMuted = true
            player.preventsDisplaySleepDuringVideoPlayback = false
            player.actionAtItemEnd = .pause
            self.player = player
            self.output = output
            loopStart = .zero
            if let loopSeconds {
                Task { [weak self] in
                    guard let duration = try? await item.asset.load(.duration) else { return }
                    let start = max(0, CMTimeGetSeconds(duration) - loopSeconds)
                    await MainActor.run {
                        guard let self else { return }
                        self.loopStart = CMTime(seconds: start, preferredTimescale: 600)
                        if skipIntro { self.player?.seek(to: self.loopStart, toleranceBefore: .zero, toleranceAfter: .zero) }
                    }
                }
            }
            // At the end: back to the loop start and on again (the intro plays once).
            endObserver = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: item, queue: .main) { [weak self] _ in
                guard let self, let player = self.player else { return }
                if !self.queue.isEmpty {                                  // the next video of the chain (its last frame stays up until then)
                    let next = self.queue.removeFirst()
                    self.play(url: next, loopSeconds: nil)
                    return
                }
                player.seek(to: self.loopStart, toleranceBefore: .zero, toleranceAfter: .zero) { _ in player.play() }
            }
            let link = CADisplayLink(target: self, selector: #selector(tick))
            link.preferredFrameRateRange = CAFrameRateRange(minimum: 15, maximum: 30, preferred: 24)
            link.add(to: .main, forMode: .common)
            self.link = link
            player.play()
        }

        func stop() {
            link?.invalidate(); link = nil
            if let endObserver { NotificationCenter.default.removeObserver(endObserver) }
            endObserver = nil
            player?.pause(); player = nil; output = nil
        }

        override func didMoveToWindow() {
            super.didMoveToWindow()
            // Off screen (another tab, a cover): pause; back on screen: go on.
            if window == nil { player?.pause() } else { player?.play() }
        }

        /// 3 Dec (PO: Clon stuck at 14 % then failed): Home stays alive under full-screen covers (camera, Clon,
        /// Sales Mix…) and under other tabs; the video kept decoding and keying there, competing with the Clon
        /// render for the GPU and memory. It now plays only while it is really on screen.
        private var suspended = false
        private var isOnScreen: Bool {
            guard let window, !isHidden else { return false }
            if window.rootViewController?.presentedViewController != nil { return false }
            var view: UIView? = self
            while let v = view {
                if v.isHidden || v.alpha < 0.01 || v.layer.opacity < 0.01 { return false }
                view = v.superview
            }
            return true
        }

        @objc private func tick() {
            guard let output, let player else { return }
            if !isOnScreen {
                if !suspended { suspended = true; player.pause(); link?.preferredFrameRateRange = CAFrameRateRange(minimum: 2, maximum: 4, preferred: 2) }
                return
            }
            if suspended {
                suspended = false
                player.play()
                link?.preferredFrameRateRange = CAFrameRateRange(minimum: 15, maximum: 30, preferred: 24)
            }
            let time = output.itemTime(forHostTime: CACurrentMediaTime())
            guard output.hasNewPixelBuffer(forItemTime: time),
                  let buffer = output.copyPixelBuffer(forItemTime: time, itemTimeForDisplay: nil) else { return }
            var image = CIImage(cvPixelBuffer: buffer)
            if current?.lastPathComponent.hasSuffix("_alpha2.mp4") == true {
                image = SellyKey.matted(image)                     // the real cut-out, no colour key
                let scale = min(1, targetWidth / image.extent.width)
                if scale < 1 { image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale)) }
                if let cg = SellyKey.context.createCGImage(image, from: image.extent) { layer.contents = cg; drewFrame = true }
                return
            }
            let scale = min(1, targetWidth / image.extent.width)
            if scale < 1 { image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale)) }
            let keyed = SellyKey.keyed(image, neutralShadows: neutralShadows)
            if let cg = SellyKey.context.createCGImage(keyed, from: keyed.extent) { layer.contents = cg; drewFrame = true }
        }

        deinit { link?.invalidate(); if let endObserver { NotificationCenter.default.removeObserver(endObserver) } }
    }
}

// MARK: - Modes (the "Create with" menu)

/// The seven modes of the Create menu (Figma "Create with v8").
enum CreateWithMode: String, CaseIterable, Identifiable {
    case create, broll, salesMix, voiceover, weekPlan, shopBoard, clon, greenScreen
    var id: String { rawValue }

    var title: String {
        switch self {
        case .create: return "Clean Cut"          // v9 (3 Dec): Create -> Clean Cut
        case .broll: return "B-roll"
        case .salesMix: return "Sales Mix"
        case .voiceover: return "Voiceover"
        case .weekPlan: return "Batch and Plan"   // v9 (3 Dec): Week Plan -> Batch and Plan
        case .shopBoard: return "Shop board"
        case .clon: return "Split screen"         // 7 Dec (PO): Split / Duet replaces Clon (same picture and video)
        case .greenScreen: return "Green screen"  // 6 Dec (PO)
        }
    }

    var phrase: String {
        switch self {
        case .create: return "One video, many at once, or combined into one."
        case .broll: return "Talk, then add product shots"
        case .salesMix: return "Few clips into many videos"
        case .voiceover: return "Your voice over your clips"
        case .weekPlan: return "Spread videos across the week"
        case .shopBoard: return "Collage posts for TikTok Shop"
        case .clon: return "Duet with yourself: 2, 3 or 4 parts"
        case .greenScreen: return "Put any background behind you"
        }
    }

    var tag: String? {
        switch self {
        // v9 (3 Dec, ADHD review): only two tags that mean something -- NEW and BETA; Voiceover says SOON (dimmed card).
        case .salesMix, .greenScreen: return "NEW"
        case .voiceover: return "SOON"
        case .clon: return "NEW"
        default: return nil
        }
    }

    /// R2 file names (assets/design/v1/).
    var videoFile: String {
        switch self {
        case .broll: return "selly_mode_broll.mp4"
        case .salesMix: return "selly_mode_salesmix.mp4"
        case .weekPlan: return "selly_mode_weekplan.mp4"
        case .shopBoard: return "selly_mode_shopboard_v5.mp4"   // PO: board alone on the app background, no grey shadows, white title, navy jeans (3 Dec)
        default: return "selly_mode_\(rawValue).mp4"
        }
    }
    var cardFile: String {
        switch self {
        case .broll: return "card_broll.png"
        case .salesMix: return "card_salesmix.png"
        case .weekPlan: return "card_weekplan.png"
        case .shopBoard: return "card_shopboard.png"
        case .greenScreen: return "card_greenscreen.png"
        default: return "card_\(rawValue).png"
        }
    }
    /// The line under "Editing with <mode>" on Home (the card's phrase unless the Figma screen says otherwise).
    var homePhrase: String {
        self == .weekPlan ? "Clean cut many videos at once, then plan your week" : phrase
    }

    /// v9 (3 Dec): the small cards under Clean Cut, in alphabetical order; Voiceover (not ready) last.
    /// 6 Dec (PO, Figma 3199:101): one per line, Green screen (NEW) in alphabetical order after Clone.
    /// The All tools icon of the mode (PO 16 Dec, Figma 3274:2).
    var toolIcon: String {
        switch self {
        case .create: return "Tool_cleanCut"
        case .broll: return "Tool_broll"
        case .weekPlan: return "Tool_batchPlan"
        case .clon: return "Tool_split"
        case .greenScreen: return "Tool_greenScreen"
        case .salesMix: return "Tool_salesMix"
        case .shopBoard: return "Tool_shopBoard"
        case .voiceover: return "Tool_voiceover"
        }
    }
    static let menuGrid: [CreateWithMode] = ([.broll, .weekPlan, .greenScreen, .salesMix, .shopBoard, .clon, .voiceover] as [CreateWithMode])   // 7 Dec: .clon = Split screen
        .filter { ($0 != .salesMix || SalesMixFeature.visible) && ($0 != .clon || SplitScreenFeature.visible) }

    /// Card color while the image is not on this iPhone yet.
    var cardTint: Color {
        switch self {
        // Figma v9 3167:2 image fills.
        case .create: return Color(fixed: 0xE3EAFF)
        case .broll: return Color(fixed: 0xE6F4FF)
        case .salesMix: return Color(fixed: 0xFDE8F3)
        case .voiceover: return Color(fixed: 0xECE9F7)
        case .weekPlan: return Color(fixed: 0xE4EEFF)
        case .shopBoard: return Color(fixed: 0xFFEDE6)
        case .clon: return Color(fixed: 0xE4ECFF)
        case .greenScreen: return Color(fixed: 0xDBF7E3)
        }
    }
}

/// Shared between the tab bar and the home: tapping Create again opens the menu.
@MainActor
final class CreateMenuState: ObservableObject {
    static let shared = CreateMenuState()
    @Published var showMenu = false
    @Published var mode: CreateWithMode = .create {
        // Green screen (6 Dec): her background only travels with videos chosen in that mode.
        didSet { if mode != .greenScreen { GreenScreenChoice.current = nil } }
    }
    /// 2 Dec (PO): Record in Clon mode opens the CutSell camera straight into Clon (read once by the camera).
    var cloneNext = false
    /// A mode was picked in the menu (Home then shows that mode; the chip shows only then, PO 30 Nov).
    @Published var modeChosen = false
    /// Nav v2 (13 Dec): Green screen picked in All tools -- Home opens its camera, as the Create menu card does.
    @Published var openGreenScreen = false
    /// Batch and Plan: Single video or Multiple, picked in its menu (over Tools, PO 23 Dec).
    @Published var batchPick: NewVideoKind?
    /// 24 Dec (PO): a tool opens straight away from Tools (no second home in between); leaving it goes back to Tools.
    @Published var toolPick: ToolLaunch?
    var cameFromTools = false
    enum ToolLaunch: Equatable { case newVideo(NewVideoKind), greenScreen, split }
    /// 24 Dec (PO): touching Plan in the bar opens the same Batch and Plan menu as Tools, over her week.
    @Published var openPlanMenu = false

    /// 3 Dec (PO): the Home tab -- back to the start screen (Selly's show, no mode).
    func goHome() {
        showMenu = false
        modeChosen = false
    }
}

// MARK: - Home (Figma "📱 Diseño nuevo · 2 dic" §2)

/// The new Create home: brand gradient with faint product shapes, the CutSell logo, the greeting by the
/// phone's clock, Selly in the middle (home video, or the chosen mode's video), "Editing with <mode>",
/// and the mode's own buttons: Record / Upload, Start Sales Mix, Plan my week or Make a board.
struct HomeV2View: View {
    let onUpload: (CreateMode) -> Void
    var onMix: () -> Void = {}
    let onRecord: () -> Void
    let onOpenProject: (Project) -> Void
    let selectTab: (MainTab) -> Void
    var askPromoting: (PromotingPurpose, @escaping () -> Void) -> Void = { _, then in then() }
    var onShopBoard: () -> Void = {}
    /// Green screen v3 (PO 8 Dec): its camera (Upload = with her gallery open first).
    var onGreenScreen: (Bool) -> Void = { _ in }
    /// Batch and Plan (3 Dec): Single (one video) or Multiple (2 to 10) -- cut clean, then Plan my week with them.
    var onBatchPlan: (CreateMode) -> Void = { _ in }
    /// Home v3 (PO 22 Dec): the "New video" sheet's three cards, and "Edit it myself" (free, nothing cut).
    var onNewVideo: (NewVideoKind) -> Void = { _ in }
    var onEditMyself: () -> Void = {}
    var onSplit: () -> Void = {}
    /// Design screenshots: the sheet already open.
    var newVideoOpen = false

    @ObservedObject private var assets = DesignAssetStore.shared
    @ObservedObject private var menu = CreateMenuState.shared
    @ObservedObject private var account = AccountProfile.shared
    @EnvironmentObject private var appState: AppState
    @State private var batchMenu = false
    @State private var voiceOverSoon = false
    private var modeChosen: Bool { menu.modeChosen }
    /// 2 Dec (PO): while no mode is picked, Home plays a little show (see `runIdleShow`).
    @State private var idle: IdleStep = .sellyIntro
    @State private var bubble: String?
    @State private var plusOpen = false
    /// 19 Dec: the mascot's opening clip, picked once when Home is built (first launch / back soon / after hours / night).
    @State private var mascotOpening: MascotClip?
    /// Home v3 opens with the peeking walk-in once per launch; coming back from a tool it is just the loop.
    @State private var homeOpening: MascotClip = MascotDirector.launchClip
    @Environment(\.scenePhase) private var scenePhase

    enum IdleStep: Equatable { case sellyIntro, sellyLoop, run, mode(CreateWithMode) }
    @ObservedObject private var sun = SunClock.shared
    /// 15 Dec (PO): Selly is the cart now -- video 3 (the tag drops, the cart fills up), 4 (it runs off and back),
    /// then 2 (blinking and smiling) in a loop; cut-outs made once (`_alpha2.mp4`), in R2 like the others.
    private var cartURLs: [URL]? { CartShow.urls(assets) }
    /// Home's show (16 Dec) while no mode is picked.
    /// 16 Dec (PO: "el robot sigue saliendo"): her videos stay on with a mode picked too -- no robot anywhere.
    private var showSource: HomeShow.Source? { HomeShow.source(assets) }
    /// The modes started from the + (Camera / Photos); the others keep their own start button.
    private var usesPlus: Bool {
        guard modeChosen else { return true }
        return [.create, .broll, .greenScreen, .clon, .voiceover].contains(menu.mode)
    }
    /// The cart's bubble ("Hey <name>!" / "What are we selling today?") while no mode is picked.
    private var showsCart: Bool { cartURLs != nil && !modeChosen }
    private var cartBubble: String? { showsCart ? bubble : nil }

    /// "Editing with <mode> ⌄" -- opens Create with.
    private var modeChip: some View {
        Button { menu.showMenu = true } label: {
            HStack(spacing: 6) {
                Text(L10n.tr("Editing with")).font(CS.inter(12, .semibold))
                Text(L10n.tr(menu.mode.title)).font(CS.inter(12, .heavy))
                Image(systemName: "chevron.down").font(.system(size: 10, weight: .bold))
            }
            .foregroundStyle(sun.isNight ? Color.white : CS.wiInk)
            .padding(.horizontal, 14).padding(.vertical, 9)
            .background(ToolPalette.card(sun.isNight), in: Capsule())
            .overlay(Capsule().stroke(Color(fixed: sun.isNight ? 0x2C2C34 : 0xE6E9EF), lineWidth: 1))
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("homeModeChip")
    }

    /// The cart chain while no mode is picked; a picked mode keeps its own video (the old stage).
    @ViewBuilder private var cartOrStage: some View {
        // 17 Dec (PO: "siguen saliendo cosas del menú anterior, el robot"): never the old robot, not even while a
        // mode is picked or before the cart videos load -- the cart, or its still, or nothing.
        if let urls = cartURLs {
            SellyVideo(url: urls[0], poster: assets.sellyURL(CartShow.still), then: Array(urls.dropFirst()))
                .id("cart-chain")
        } else if let url = assets.sellyURL(CartShow.still), let image = UIImage(contentsOfFile: url.path) {
            Image(uiImage: image).resizable().scaledToFit()
        } else {
            Color.clear
        }
    }
    /// Selly runs off with the cart to the right and back in from the left (new video, added when it exists).
    static let runFile = "selly_home_run_v3.mp4"   // 3 Dec: clean edges (no motion bands); v3: no see-through body (PO)

    /// PO 22 Dec (Home v3): the start screen is HomeV3View; a tool picked in Tools keeps its own screen for now.
    var body: some View {
        ZStack {
            if modeChosen {
                modeScreen.safeAreaInset(edge: .bottom) { CSTabBar(current: .create, select: selectTab) }
            } else {
                HomeV3View(name: firstName, onNewVideo: { kind in menu.mode = kind == .broll ? .broll : .create; onNewVideo(kind) },
                           onEditMyself: { menu.mode = .create; onEditMyself() }, onAskSelly: { selectTab(.match) },
                           onProfile: { selectTab(.you) }, selectTab: selectTab, opening: homeOpening, sheetOpenAtStart: newVideoOpen)
                    .onDisappear { homeOpening = .idle }
            }
        }
        .task { await assets.ensure() }
        .task { await account.refresh(session: appState.session) }
        .onAppear {
            if mascotOpening == nil {
                // PO 21 Dec: the app always opens with the mascot peeking in with its cart (then the rotation).
                mascotOpening = .idle
            }
            MascotMemory.lastSeen = Date()
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .active: MascotController.shared.cameBack(isNight: sun.isNight)
            case .background: MascotController.shared.leaving()
            default: break
            }
        }
        .onChange(of: menu.openGreenScreen, initial: true) { _, open in
            guard open else { return }
            menu.openGreenScreen = false
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.45) { onGreenScreen(false) }
        }
        .onChange(of: menu.toolPick, initial: true) { _, pick in
            guard let pick else { return }
            menu.toolPick = nil
            menu.modeChosen = false
            menu.cameFromTools = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                switch pick {
                case .newVideo(let kind): menu.mode = kind == .broll ? .broll : .create; onNewVideo(kind)
                case .greenScreen: menu.mode = .greenScreen; onGreenScreen(false)
                case .split: menu.mode = .clon; onSplit()
                }
            }
        }
        .onChange(of: menu.batchPick, initial: true) { _, kind in
            guard let kind else { return }
            menu.batchPick = nil
            menu.mode = .create
            menu.modeChosen = false
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
                // 24 Dec (PO): a Batch is several products, so it never asks for one; each video gets its own later.
                PromotingChoice.current = nil
                onBatchPlan(kind.batchMode)
            }
        }
        .overlay {
            GeometryReader { geo in
                NewVideoSheet(isOpen: $batchMenu, safeBottom: geo.safeAreaInsets.bottom, batch: true) { menu.batchPick = $0 }
                    .frame(width: geo.size.width, height: geo.size.height + geo.safeAreaInsets.top + geo.safeAreaInsets.bottom)
                    .ignoresSafeArea()
            }
        }
        .sheet(isPresented: $menu.showMenu) {
            CreateWithMenu(selected: modeChosen ? menu.mode : nil) { mode in
                if mode == .weekPlan {
                    menu.showMenu = false
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) { batchMenu = true }
                    return
                }
                withAnimation(.easeOut(duration: 0.25)) { menu.mode = mode; menu.modeChosen = true }
                menu.showMenu = false
                // Green screen v3 (PO 8 Dec): the card opens its camera straight away.
                if mode == .greenScreen { DispatchQueue.main.asyncAfter(deadline: .now() + 0.45) { onGreenScreen(false) } }
            }
            .presentationDetents([.large])              // 7 Dec (PO): back to the cards
            .presentationDragIndicator(.visible)
        }
        .alert(L10n.tr("Voiceover"), isPresented: $voiceOverSoon) {
            Button(L10n.tr("OK"), role: .cancel) {}
        } message: {
            Text(L10n.tr("Coming soon. For now you can record a voice over inside the editor of any cut."))
        }
    }

    private var modeScreen: some View {
        ZStack {
            if let mascot = MascotClip.urls(assets) {
                // 19 Dec (PO): the new mascot replaces the cart. It opens with the right clip (first launch / back
                // soon / back after hours / night), loops, reacts to a tap (see MascotDirector).
                if let mascotOpening {
                    MascotStage(assets: mascot, opening: mascotOpening).ignoresSafeArea().allowsHitTesting(false)
                        .id("mascot-v1")
                }
                GeometryReader { geo in
                    Color.clear.contentShape(Rectangle())
                        .frame(width: geo.size.width * MascotLayout.tapArea.width, height: geo.size.height * MascotLayout.tapArea.height)
                        .position(x: geo.size.width * MascotLayout.tapArea.midX, y: geo.size.height * MascotLayout.tapArea.midY)
                        .onTapGesture { MascotController.shared.tap() }
                        .accessibilityIdentifier("homeMascot")
                }
                .ignoresSafeArea()
                SellyPlacement(stage: { EmptyView() }, bubble: modeChosen ? nil : bubble, tip: MascotLayout.bubbleTip, greeting: {
                    if !modeChosen && !plusOpen { SellyGreetingView(name: firstName).accessibilityIdentifier("homeGreeting") }
                })
            } else if let show = showSource {
                // 16 Dec (PO): her finished videos are the whole background (the cart, the dome, the icons).
                HomeShowVideo(source: show, night: sun.isNight).ignoresSafeArea().allowsHitTesting(false)
                    .id(HomeShow.idKey(show))
                SellyPlacement(stage: { EmptyView() }, bubble: modeChosen ? nil : bubble, greeting: {
                    // 17 Dec (PO screenshot): a mode with its own panel (Batch and Plan...) covered the greeting.
                    if !modeChosen && !plusOpen { SellyGreetingView(name: firstName).accessibilityIdentifier("homeGreeting") }
                })
            } else {
                HomeV2Backdrop()
                // Nav v7 (PO 15 Dec, Figma 3271:2 / 3271:141): Selly and the greeting placed like ChatGPT's dot screen,
                // by the whole screen's height (the greeting's first line at the level of "Meet your dot").
                SellyPlacement(stage: { cartOrStage }, isCart: showsCart, bubble: cartBubble, greeting: {
                    SellyGreetingView(name: firstName).accessibilityIdentifier("homeGreeting")
                })
            }
            if plusOpen {
                (sun.isNight ? Color.black : Color.white).opacity(0.25).ignoresSafeArea()
                    .onTapGesture { withAnimation { plusOpen = false } }
            }
            VStack(spacing: 0) {
                header
                Spacer(minLength: 8)
                if modeChosen && !usesPlus {
                    modeChip.padding(.bottom, 14).transition(.opacity)
                }
                if usesPlus {
                    // 16 Dec (PO, Figma 3272:2): the + at the bottom left; a picked mode's chip next to it, so it
                    // never covers the greeting.
                    HStack(alignment: .center, spacing: 12) {
                        actions
                        Spacer(minLength: 0)
                        if modeChosen { modeChip }
                    }
                    .padding(.bottom, 26)
                } else {
                    // 17 Dec (PO: "el menú está ahí horrible, no se ve, sigue todo en el background"): a mode's own
                    // panel (Batch and Plan, Sales Mix, Shop board) sits on a solid card, like ChatGPT's sheets.
                    actions
                        .padding(.horizontal, 16).padding(.vertical, 18)
                        .frame(maxWidth: .infinity)
                        .background(RoundedRectangle(cornerRadius: 28, style: .continuous).fill(ToolPalette.card(sun.isNight)))
                        .overlay(RoundedRectangle(cornerRadius: 28, style: .continuous)
                            .stroke(Color(fixed: sun.isNight ? 0x2C2C34 : 0xE6E9EF), lineWidth: 1))
                        .shadow(color: Color(fixed: 0x0D0D33, opacity: 0.14), radius: 14, y: 6)
                        .padding(.bottom, 18)
                }
            }
            .padding(.horizontal, 20)
        }
    }

    // MARK: Header: logo + greeting by the phone's clock (PO 30 Nov)

    private var header: some View {
        VStack(spacing: 0) {
            HStack {
                if let logo = assets.url("cutsell_logo_white3d.png"), let image = UIImage(contentsOfFile: logo.path) {
                    Image(uiImage: image).resizable().interpolation(.high).scaledToFit().frame(height: 34)
                        .accessibilityLabel(L10n.tr("CutSell.ai"))
                } else {
                    Text(verbatim: "CutSell.ai").font(.system(size: 28, weight: .heavy, design: .rounded)).foregroundStyle(.white)
                }
                Spacer()
                // Nav v2 (PO 13 Dec, Figma 3256:121): Profile from Home's top button.
                Button { selectTab(.you) } label: {
                    Image(systemName: "person").font(.system(size: 18, weight: .semibold)).foregroundStyle(.white)
                        .frame(width: 44, height: 44).background(Circle().fill(.white.opacity(0.22)))
                }
                .accessibilityLabel(L10n.tr("Profile"))
                .accessibilityIdentifier("homeProfile")
            }
        }
        .padding(.top, 12)
    }

    private var firstName: String { account.name.split(separator: " ").first.map(String.init) ?? "" }

    /// 5–12 "Early bird", 12–18 "Afternoon", 18–22 "Evening", 22–5 "Up late, lil' owl" (PO 30 Nov), one line.
    static func greeting(name: String, now: Date = Date()) -> String {
        let hour = Calendar.current.component(.hour, from: now)
        let (word, emoji): (String, String)
        switch hour {
        case 5..<12: (word, emoji) = ("Early bird", "🐦")
        case 12..<18: (word, emoji) = ("Afternoon", "☀️")
        case 18..<22: (word, emoji) = ("Evening", "🌙")
        default: (word, emoji) = ("Up late, lil' owl", "🦉")
        }
        let text = L10n.tr(word)
        return name.isEmpty ? "\(text) \(emoji)" : "\(text), \(name) \(emoji)"
    }

    // MARK: Stage: Selly

    /// The video the stage plays now: the picked mode's, or the step of the idle show.
    private var stageFile: (file: String, still: String, loop: Double?, skipIntro: Bool) {
        if modeChosen { return (menu.mode.videoFile, menu.mode.cardFile, nil, false) }
        switch idle {
        case .sellyIntro: return ("selly_home_v3.mp4", "selly_home_final.png", 4.0, false)
        case .sellyLoop: return ("selly_home_v3.mp4", "selly_home_final.png", 4.0, true)
        case .run: return (Self.runFile, "selly_home_final.png", nil, false)
        case .mode(let mode): return (mode.videoFile, mode.cardFile, nil, false)
        }
    }

    @ViewBuilder private var stage: some View {
        let pick = stageFile
        let file = pick.file
        let still = pick.still
        ZStack {
            // The video once it is on the iPhone (its still shows until the first frame is drawn); until then the
            // still alone (small, it arrives first), so the stage is never empty.
            if let url = assets.sellyURL(file) {
                SellyVideo(url: url, loopSeconds: pick.loop, poster: assets.sellyURL(still), skipIntro: pick.skipIntro)
                    .id("\(file)-\(pick.skipIntro)")
                    .transition(.opacity)
            } else if still == CreateWithMode.greenScreen.cardFile, let url = assets.url(still),
                      let image = UIImage(contentsOfFile: url.path) {
                // Green screen has no Selly video yet: its card as it is, rounded (keying it would cut the scene).
                Image(uiImage: image).resizable().scaledToFit()
                    .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
                    .padding(.horizontal, 28)
                    .id(still)
            } else if let url = assets.sellyURL(still) {
                SellyStill(url: url).id(still)
            }
        }
        // Soft edges only: the background is keyed out, so nothing reads as a box.
        .mask(LinearGradient(stops: [.init(color: .clear, location: 0), .init(color: .black, location: 0.07),
                                     .init(color: .black, location: 0.93), .init(color: .clear, location: 1)],
                             startPoint: .top, endPoint: .bottom))
        .mask(LinearGradient(stops: [.init(color: .clear, location: 0), .init(color: .black, location: 0.04),
                                     .init(color: .black, location: 0.96), .init(color: .clear, location: 1)],
                             startPoint: .leading, endPoint: .trailing))
        .frame(maxWidth: .infinity)
        .aspectRatio(4.0 / 3.0, contentMode: .fit)
        .overlay(alignment: .topTrailing) {
            if let bubble, !modeChosen {
                SellyBubble(text: bubble)
                    .padding(.top, 4).padding(.trailing, 18)
                    .transition(.scale(scale: 0.6, anchor: .bottomLeading).combined(with: .opacity))
                    .id(bubble)
            }
        }
        .overlay(alignment: .bottom) {
            if !modeChosen, case .mode(let mode) = idle {
                Text(L10n.tr(mode.title)).font(CS.inter(13, .heavy)).foregroundStyle(.white)
                    .padding(.horizontal, 14).padding(.vertical, 6)
                    .background(Color.white.opacity(0.2), in: Capsule())
                    .overlay(Capsule().stroke(Color.white.opacity(0.45), lineWidth: 1))
                    .offset(y: 8)
                    .transition(.opacity)
                    .id(mode)
            }
        }
        .animation(.spring(response: 0.35, dampingFraction: 0.7), value: bubble)
        .animation(.easeOut(duration: 0.3), value: idle)
        .accessibilityHidden(true)
    }

    /// 2 Dec (PO): Selly's selfie loop for 7 s, then "Hi, I'm Selly 👋" / "What are we selling today?" in
    /// bubbles, then (when the video exists) Selly runs off with the cart to the right and back in from the
    /// left, the selfie again, and the video of each mode, one by one; then it starts over. Stops as soon as a
    /// mode is picked (the task is cancelled).
    private func runIdleShow() async {
        func wait(_ seconds: Double) async -> Bool {
            try? await Task.sleep(nanoseconds: UInt64(max(0, seconds) * 1_000_000_000))
            return !Task.isCancelled
        }
        func length(_ name: String) async -> Double? {
            guard let url = assets.url(name),
                  let duration = try? await AVURLAsset(url: url).load(.duration) else { return nil }
            let seconds = CMTimeGetSeconds(duration)
            return seconds.isFinite && seconds > 0 ? seconds : nil
        }
        idle = .sellyIntro
        bubble = nil
        if showSource != nil {
            await CartShow.bubbles(name: firstName, assets: assets, leadFiles: HomeShow.leadFiles(assets)) { bubble = $0 }
            return
        }
        if cartURLs != nil {
            await CartShow.bubbles(name: firstName, assets: assets) { bubble = $0 }
            return
        }
        // The arrival plays once, then 7 s of the selfie loop.
        let intro = max(0, (await length("selly_home_v3.mp4") ?? 4) - 4)
        guard await wait(intro + 7) else { return }
        while !Task.isCancelled {
            bubble = L10n.tr("Hi, I'm Selly 👋")
            guard await wait(2.4) else { return }
            bubble = L10n.tr("What are we selling today?")
            guard await wait(3.0) else { return }
            bubble = nil
            if let run = await length(Self.runFile) {
                idle = .run
                guard await wait(run) else { return }
                idle = .sellyLoop
                guard await wait(7) else { return }
            }
            for mode in [CreateWithMode.create] + CreateWithMode.menuGrid {   // never a tool that is off
                guard let seconds = await length(mode.videoFile) else { continue }
                idle = .mode(mode)
                guard await wait(seconds) else { return }
            }
            idle = .sellyLoop
            guard await wait(7) else { return }
        }
    }

    // MARK: Actions per mode

    @ViewBuilder private var actions: some View {
        switch modeChosen ? menu.mode : .create {
        case .salesMix:
            startButton("Start Sales Mix", id: "homeStartSalesMix") { askPromoting(.salesMix, onMix) }
        case .weekPlan:
            startButton("Batch and Plan", id: "homeBatchPlan") { batchMenu = true }
        case .shopBoard:
            startButton("Make a board", id: "homeMakeBoard", action: onShopBoard)
        case .voiceover:
            cameraButtons(record: { voiceOverSoon = true }, upload: { voiceOverSoon = true })
        case .greenScreen:
            // v3 (PO 8 Dec): the background is chosen in its own camera (free, no product question, no Clean Cut).
            cameraButtons(record: { onGreenScreen(false) }, upload: { onGreenScreen(true) })
        case .clon:
            // 7 Dec (PO): Split screen (was Clon) is made only with the CutSell camera, so no Upload.
            cameraButtons(record: { askPromoting(.record) { CreateMenuState.shared.cloneNext = true; onRecord() } }, upload: nil)
        default:
            cameraButtons(record: { askPromoting(.record, onRecord) },
                          upload: { askPromoting(.upload(.single)) { onUpload(.single) } })
        }
    }

    /// 16 Dec (PO, Figma 3272:2 / 3272:144): like ChatGPT, one + at the bottom left; it opens a small menu with
    /// Camera (record) and Photos (upload) -- no Record / Upload pills on the screen.
    private func cameraButtons(record: @escaping () -> Void, upload: (() -> Void)?) -> some View {
        let night = sun.isNight
        return Button { withAnimation(.spring(response: 0.3, dampingFraction: 0.8)) { plusOpen.toggle() } } label: {
            Image(systemName: "plus").font(.system(size: 22, weight: .regular))
                .foregroundStyle(night ? Color.white : Color(fixed: 0x0B1020))
                .rotationEffect(.degrees(plusOpen ? 45 : 0))
                .frame(width: 52, height: 52)
                .background(Circle().fill(ToolPalette.card(night)))
                .overlay(Circle().stroke(Color(fixed: night ? 0x2C2C34 : 0xE6E9EF), lineWidth: 1))
                .shadow(color: Color(fixed: 0x1A1A4D, opacity: 0.12), radius: 7, y: 4)
        }
        .buttonStyle(BubblePress())
        .accessibilityLabel(L10n.tr("Add a video"))
        .accessibilityIdentifier("homePlus")
        .overlay(alignment: .bottomLeading) {
            if plusOpen {
                PlusMenu(night: night, items: [
                    PlusMenu.Item(title: "Camera", symbol: "camera", id: "hubRecord", action: { plusOpen = false; record() }),
                ] + (upload.map { up in [PlusMenu.Item(title: "Photos", symbol: "photo", id: "hubMode_single", action: { plusOpen = false; up() })] } ?? []))
                .fixedSize()
                .offset(y: -62)
                .transition(.scale(scale: 0.7, anchor: .bottomLeading).combined(with: .opacity))
            }
        }
    }

    private func pill<Icon: View>(title: String, id: String, background: UInt32, ink: UInt32,
                                  action: @escaping () -> Void, @ViewBuilder icon: () -> Icon) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                icon().frame(width: 14, height: 14)
                Text(L10n.tr(title)).font(CS.jakarta(14, .bold)).foregroundStyle(Color(fixed: ink))   // Figma: Plus Jakarta Bold 14
            }
            .frame(width: 100, height: 34)
            .background(Color(fixed: background), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
            .shadow(color: Color(fixed: 0x0B1020, opacity: 0.10), radius: 6, y: 4)      // Nav v3: on the light part
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier(id)
    }

    private func roundButton<Inner: View>(title: String, id: String, action: @escaping () -> Void,
                                          @ViewBuilder inner: () -> Inner) -> some View {
        Button(action: action) {
            VStack(spacing: 8) {
                ZStack {
                    Circle().fill(.white).frame(width: 66, height: 66)
                        .shadow(color: Color(fixed: 0x0E1F6B, opacity: 0.25), radius: 10, y: 4)
                    inner()
                }
                Text(L10n.tr(title)).font(CS.inter(12, .semibold)).foregroundStyle(CS.wiInk)   // Nav v3: light part
            }
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier(id)
    }

    private func startButton(_ title: String, id: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Text(L10n.tr(title)).font(CS.inter(17, .bold))
                Image(systemName: "arrow.right").font(.system(size: 15, weight: .bold))
            }
            .foregroundStyle(.white)
            .frame(width: 230, height: 50)
            .background(CS.ctaGradient, in: Capsule())
            .overlay(Capsule().stroke(Color.white.opacity(0.9), lineWidth: 2))
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier(id)
    }
}

/// Brand gradient (#0B23A8 → #1B46FA → #2E7AFF → #D1E5FF) with faint product shapes (guitar, heels, bags, $,
/// sunglasses, sneakers, lipstick, camera, SALE tags), drawn with system symbols (lipstick: our own shape).
struct HomeV2Backdrop: View {
    enum Style { case fade, deep }
    /// 13 Dec (PO, Nav v3, "exactooo"): like ChatGPT's dot screen but with the CutSell blue; 14 Dec: the shape
    /// re-measured from her ChatGPT screenshot (a blue dome over white, see `.fade`); shopping icons
    /// white on the blue part, blue on the light part. `.deep` = the 6 Dec gradient (Selly's chat once it started).
    var style: Style = .fade

    /// The dome's edge (location = elliptical radius / 1.46, opacity of #1B46FA = 1 - smoothstep).
    static let domeEdge: [(location: CGFloat, opacity: Double)] = [
        (0, 1), (0.6748, 1), (0.729, 0.926), (0.7832, 0.741), (0.8374, 0.5), (0.8916, 0.259), (0.9458, 0.074), (1, 0),
    ]
    static var domeStops: [Gradient.Stop] {
        domeEdge.map { Gradient.Stop(color: Color(fixed: 0x1B46FA, opacity: $0.opacity), location: $0.location) }
    }
    /// 15 Dec (PO, Figma Nav v7 noche): ChatGPT's night colours measured along its dome -- navy, a soft violet-grey
    /// where the dome fades, then black -- on the same dome as by day.
    static let nightEdge: [(color: UInt32, location: CGFloat)] = [
        (0x152047, 0), (0x152047, 0.4082), (0x162148, 0.4537), (0x18234A, 0.4992), (0x19234A, 0.5415),
        (0x19234B, 0.5870), (0x1F2852, 0.6326), (0x2A305B, 0.6748), (0x353763, 0.7204), (0x3A3860, 0.7626),
        (0x3B3454, 0.8082), (0x322A40, 0.8537), (0x221D2B, 0.8959), (0x131118, 0.9415), (0x09070B, 0.9870),
        (0x050406, 1),
    ]
    static var nightStops: [Gradient.Stop] { nightEdge.map { Gradient.Stop(color: Color(fixed: $0.color), location: $0.location) } }
    @ObservedObject private var sun = SunClock.shared

    var body: some View {
        ZStack {
            switch style {
            case .fade where sun.isNight:
                Color(fixed: 0x050406)
                GeometryReader { geo in
                    let w = geo.size.width, h = geo.size.height
                    Rectangle()
                        .fill(EllipticalGradient(stops: Self.nightStops, center: .center,
                                                 startRadiusFraction: 0, endRadiusFraction: 0.5))
                        .frame(width: 2 * 0.878 * 1.46 * w, height: 2 * 0.85 * 1.46 * h)
                        .position(x: w / 2, y: -0.44 * h)
                }
                ProductShapes(color: Color.white.opacity(0.10), lowerColor: Color.white.opacity(0.10))
            case .fade:
                // 14 Dec (PO: "esta no es la degradación"): ChatGPT's dot screen measured from her screenshot -- a
                // big blue dome over white, solid at the top, its curved edge fading to white (sides first, the
                // middle lower, white by ~75 %). Fit: centre (50 %, -44 %), radii 0.878 W × 0.85 H, solid to
                // d = 0.985, white from d = 1.46 (smoothstep). Her blue #1B46FA instead of ChatGPT's.
                Color.white
                GeometryReader { geo in
                    let w = geo.size.width, h = geo.size.height
                    Rectangle()
                        .fill(EllipticalGradient(stops: Self.domeStops, center: .center,
                                                 startRadiusFraction: 0, endRadiusFraction: 0.5))
                        .frame(width: 2 * 0.878 * 1.46 * w, height: 2 * 0.85 * 1.46 * h)
                        .position(x: w / 2, y: -0.44 * h)
                }
                ProductShapes(color: Color.white.opacity(0.10), lowerColor: Color(fixed: 0x1B46FA, opacity: 0.16))
            case .deep:
                // 6 Dec (PO, Figma 3192:99 "ELEGIDA"): deep blue → the cart icon's blue → blue → soft light blue.
                LinearGradient(stops: [
                    .init(color: Color(fixed: 0x0B23A8), location: 0),
                    .init(color: Color(fixed: 0x1B46FA), location: 0.40),
                    .init(color: Color(fixed: 0x2E7AFF), location: 0.75),
                    .init(color: Color(fixed: 0xD1E5FF), location: 1),
                ], startPoint: .top, endPoint: .bottom)
                ProductShapes(color: Color.white.opacity(0.07))
            }
        }
        .ignoresSafeArea()
        .accessibilityHidden(true)
    }
}

/// The faint shopping icons of every screen (Figma 3192:99 "Iconos de productos"; PO 13 Dec: on all the screens).
/// White 7 % on the blue screens, blue 6 % on All tools' light background.
struct ProductShapes: View {
    let color: Color
    /// Nav v3: the icons in the lower (light) half take this colour instead.
    var lowerColor: Color?
    private let shapes: [(String, CGFloat, CGFloat, CGFloat, Double)] = [
        // 15 Dec (PO): the $ off the logo; clothes (a T-shirt), not guitars
        ("dollarsign", 0.513, 0.158, 58, -12), ("tshirt", 0.86, 0.30, 70, 18), ("tag", 0.12, 0.34, 60, -24),
        ("handbag", 0.16, 0.62, 76, 8), ("eyeglasses", 0.84, 0.56, 66, -10), ("shoe", 0.70, 0.78, 72, 6),
        ("dollarsign", 0.88, 0.86, 64, 14), ("bag", 0.28, 0.88, 60, -8), ("tag", 0.62, 0.10, 52, 20),
        ("camera", 0.30, 0.45, 60, -6),                                    // 6 Dec (PO): camera and lipstick too
    ]
    /// Lipstick has no system symbol: drawn here (Figma 3192:99, 54 pt at 50 % / 36 %).
    private let lipstick: (CGFloat, CGFloat, CGFloat, Double) = (0.50, 0.36, 54, 12)

    var body: some View {
        GeometryReader { geo in
            ZStack {
                ForEach(Array(shapes.enumerated()), id: \.offset) { _, shape in
                    Image(systemName: shape.0)
                        .font(.system(size: shape.3, weight: .regular))
                        .foregroundStyle(shape.2 > 0.5 ? (lowerColor ?? color) : color)
                        .rotationEffect(.degrees(shape.4))
                        .position(x: geo.size.width * shape.1, y: geo.size.height * shape.2)
                }
                LipstickShape()
                    .stroke(color, style: StrokeStyle(lineWidth: 2.4, lineCap: .round, lineJoin: .round))
                    .frame(width: lipstick.2, height: lipstick.2)
                    .rotationEffect(.degrees(lipstick.3))
                    .position(x: geo.size.width * lipstick.0, y: geo.size.height * lipstick.1)
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

/// Outline lipstick (base, sleeve, slanted tip) in a 24×24 box, like the Figma icon.
struct LipstickShape: Shape {
    func path(in rect: CGRect) -> Path {
        let k = min(rect.width, rect.height) / 24
        func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: rect.minX + x * k, y: rect.minY + y * k) }
        var path = Path()
        path.addRoundedRect(in: CGRect(origin: p(8, 13), size: CGSize(width: 8 * k, height: 8 * k)), cornerSize: CGSize(width: k, height: k))
        path.move(to: p(9, 13)); path.addLine(to: p(9, 8)); path.addLine(to: p(15, 8)); path.addLine(to: p(15, 13))
        path.move(to: p(10, 8)); path.addLine(to: p(10, 5)); path.addLine(to: p(14, 3)); path.addLine(to: p(14, 8))
        return path
    }
}

// MARK: - Create with menu (Figma "Create with v9" 3167:2, 3 Dec)

/// v9 (ADHD review, 3 Dec): one big "Clean Cut" card that says START HERE, then six small cards in alphabetical
/// order (Voiceover, not ready yet, last and dimmed), a short phrase on every card (no chips), and only two tags:
/// NEW and BETA.
struct CreateWithMenu: View {
    let selected: CreateWithMode?
    let onPick: (CreateWithMode) -> Void
    @ObservedObject private var assets = DesignAssetStore.shared

    private let grid = [GridItem(.flexible(), spacing: 18), GridItem(.flexible(), spacing: 18)]
    private static let ink = Color(fixed: 0x0A0F21)
    private static let gray = Color(fixed: 0x6B7385)
    private static let blue = Color(fixed: 0x1B46FA)

    @ObservedObject private var sun = SunClock.shared
    /// 16 Dec (PO): no robot pictures -- the same plain cards as All tools (Figma 3274:2), Clean Cut first.
    static let order: [CreateWithMode] = [.create] + CreateWithMode.menuGrid
    var body: some View {
        let night = sun.isNight
        ScrollView {
            VStack(alignment: .leading, spacing: 4) {
                Text(L10n.tr("Create with")).font(.system(size: 22, weight: .semibold)).foregroundStyle(ToolPalette.ink(night))
                Text(L10n.tr("Pick a mode. Selly edits your videos.")).font(.system(size: 14))
                    .foregroundStyle(Color(fixed: night ? 0xAAAAB4 : 0x6B7385))
                LazyVGrid(columns: grid, spacing: 18) {
                    ForEach(Self.order) { mode in
                        ToolCard(title: mode.title, icon: mode.toolIcon, night: night, soon: mode == .voiceover,
                                 selected: mode == selected) { onPick(mode) }
                            .accessibilityIdentifier("createWith_\(mode.rawValue)")
                    }
                }
                .padding(.top, 16)
            }
            .padding(.horizontal, 20).padding(.top, 24).padding(.bottom, 24)
        }
        .background(ToolPalette.background(night).ignoresSafeArea())
    }

    /// The card picture, cut to exactly its box (so it never spills over the card).
    private func image(_ mode: CreateWithMode, width: CGFloat?, height: CGFloat) -> some View {
        ZStack {
            mode.cardTint
            if let url = assets.url(mode.cardFile), let image = UIImage(contentsOfFile: url.path) {
                Image(uiImage: image).resizable().scaledToFill()
            }
        }
        .frame(width: width, height: height)
        .frame(maxWidth: width == nil ? .infinity : nil)
        .clipped()
    }

    /// NEW / BETA: blue with white letters; SOON: light blue with blue letters.
    private func tagView(_ tag: String) -> some View {
        let soon = tag == "SOON"
        return Text(L10n.tr(tag)).font(CS.jakarta(9, .bold))
            .foregroundStyle(soon ? Self.blue : .white)
            .padding(.horizontal, 6).frame(height: 16)
            .background(soon ? Color(fixed: 0xE5F0FF) : Self.blue, in: Capsule())
    }

    private func outline(_ mode: CreateWithMode, hero: Bool) -> some View {
        let on = mode == selected
        return RoundedRectangle(cornerRadius: 18, style: .continuous)
            .stroke(on ? Self.blue : (hero ? Color(fixed: 0x2E7AFF) : Color.white.opacity(0.6)), lineWidth: on ? 2.5 : (hero ? 1.5 : 1))
    }

    /// Clean Cut: the picture on the left (150 pt), START HERE, the name and its phrase (Figma 3167:7).
    private func heroCard(_ mode: CreateWithMode) -> some View {
        Button { onPick(mode) } label: {
            HStack(spacing: 16) {
                image(mode, width: 150, height: 150)
                VStack(alignment: .leading, spacing: 8) {
                    Text(L10n.tr("START HERE")).font(CS.jakarta(10, .bold)).foregroundStyle(.white)
                        .padding(.horizontal, 8).frame(height: 20)
                        .background(Self.blue, in: Capsule())
                    Text(L10n.tr(mode.title)).font(CS.jakarta(20, .heavy)).foregroundStyle(Self.ink)
                        .lineLimit(1).minimumScaleFactor(0.8)
                    Text(L10n.tr(mode.phrase)).font(CS.jakarta(12, .medium)).foregroundStyle(Self.gray)
                        .lineLimit(3).fixedSize(horizontal: false, vertical: true)
                }
                .padding(.trailing, 12)
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity, minHeight: 150, maxHeight: 150)
            .background(mode == selected ? Color(fixed: 0xEEF2FF) : .white)
            .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(outline(mode, hero: true))
            .shadow(color: Color(fixed: 0x0E1F6B, opacity: 0.18), radius: 10, y: 4)
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier("createWith_\(mode.rawValue)")
    }

    /// A small card: picture (100 pt), the tag on its top-right corner, the name and a two-line phrase (Figma 3167:16).
    private func card(_ mode: CreateWithMode) -> some View {
        Button { onPick(mode) } label: {
            VStack(alignment: .leading, spacing: 0) {
                image(mode, width: nil, height: 100).overlay(alignment: .topTrailing) {
                    if let tag = mode.tag { tagView(tag).padding(8) }
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text(L10n.tr(mode.title)).font(CS.jakarta(15, .heavy)).foregroundStyle(Self.ink)
                        .lineLimit(1).minimumScaleFactor(0.8)
                    Text(L10n.tr(mode.phrase)).font(CS.jakarta(11, .medium)).foregroundStyle(Self.gray)
                        .lineLimit(2).fixedSize(horizontal: false, vertical: true)
                }
                .padding(.horizontal, 12).padding(.top, 10)
                .frame(maxWidth: .infinity, minHeight: 66, alignment: .topLeading)
            }
            .background(mode == selected ? Color(fixed: 0xEEF2FF) : .white)
            .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(outline(mode, hero: false))
            .shadow(color: Color(fixed: 0x0E1F6B, opacity: 0.15), radius: 8, y: 3)
            // Voiceover is not ready yet: dimmed (it still opens and says "soon").
            .opacity(mode == .voiceover ? 0.6 : 1)
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier("createWith_\(mode.rawValue)")
    }
}


// MARK: - Batch and Plan (Figma "Batch and Plan v1" 3169:71 Multiple / 3169:149 Single, 3 Dec)

/// PO 3 Dec: "Debe dar la opción de single a multiple". Single = the gallery lets her pick one video; Multiple = up
/// to 10 (from 2). The videos are cut clean (one group, one notice), then Plan my week opens with them chosen.
/// Screenshots only: open Batch and Plan on Single.
enum BatchPlanPreview { @MainActor static var single = false }

struct BatchPlanActions: View {
    let onStart: (CreateMode) -> Void
    @State private var multiple = !BatchPlanPreview.single
    @ObservedObject private var sun = SunClock.shared
    /// 17 Dec (PO screenshot: white words on the white bottom of the dome): ink by day, white at night.
    private var ink: Color { sun.isNight ? .white : Color(fixed: 0x0D0D0D) }
    private var soft: Color { sun.isNight ? Color.white.opacity(0.85) : Color(fixed: 0x5D5D5D) }

    static let maxVideos = CreateLimits.maxClips   // 10 (PO 3 Dec)

    var body: some View {
        VStack(spacing: 0) {
            picker
            Button { onStart(multiple ? .bulk : .single) } label: {
                HStack(spacing: 8) {
                    Text(L10n.tr(multiple ? "Start batch" : "Upload one video")).font(CS.inter(17, .bold))
                    Image(systemName: "arrow.right").font(.system(size: 15, weight: .bold))
                }
                .foregroundStyle(.white)
                .frame(width: 220, height: 48)
                .background(CS.ctaGradient, in: Capsule())
                .overlay(Capsule().stroke(Color.white.opacity(0.9), lineWidth: 2))
            }
            .buttonStyle(BubblePress())
            .accessibilityIdentifier("homeBatchStart")
            .padding(.top, 9)
            Text(L10n.tr(multiple ? "Many videos: clean cut all, then plan" : "One video: clean cut, then plan"))
                .font(CS.inter(11, .bold)).foregroundStyle(soft)
                .padding(.top, 9)
            steps.padding(.top, 14)
        }
    }

    private var picker: some View {
        HStack(spacing: 4) {
            segment("Single video", on: !multiple, id: "batchSingle") { multiple = false }
            segment("Multiple", on: multiple, id: "batchMultiple") { multiple = true }
        }
        .padding(4)
        .background(sun.isNight ? Color.white.opacity(0.22) : Color.black.opacity(0.06), in: Capsule())
        .overlay(Capsule().stroke(sun.isNight ? Color.white.opacity(0.45) : Color.black.opacity(0.08), lineWidth: 1))
    }

    private func segment(_ title: String, on: Bool, id: String, action: @escaping () -> Void) -> some View {
        Button {
            withAnimation(.easeOut(duration: 0.2)) { action() }
        } label: {
            Text(L10n.tr(title)).font(CS.inter(13, .bold))
                .foregroundStyle(on ? Color(fixed: 0x5C4AED) : ink)
                .lineLimit(1).minimumScaleFactor(0.8)
                .frame(width: 124, height: 36)
                .background(on ? Color.white : Color.clear, in: Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier(id)
        .accessibilityAddTraits(on ? .isSelected : [])
    }

    static func stepTexts(multiple: Bool) -> [String] {
        multiple ? ["Pick up to 10 videos", "Keep CutSell open while they upload", "Close it. Selly tells you when they're ready"]
                 : ["Pick your video", "Keep CutSell open while it uploads", "Close it. Selly tells you when it's ready"]
    }

    private var steps: some View {
        VStack(alignment: .leading, spacing: 7) {
            ForEach(Array(Self.stepTexts(multiple: multiple).enumerated()), id: \.offset) { index, text in
                HStack(spacing: 10) {
                    Text(verbatim: "\(index + 1)").font(CS.inter(11, .bold)).foregroundStyle(ink)
                        .frame(width: 22, height: 22)
                        .background(sun.isNight ? Color.white.opacity(0.25) : Color.black.opacity(0.07), in: Circle())
                    Text(L10n.tr(text)).font(CS.inter(12, .medium)).foregroundStyle(ink)
                        .lineLimit(2).fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .frame(maxWidth: 322, alignment: .leading)
    }
}
