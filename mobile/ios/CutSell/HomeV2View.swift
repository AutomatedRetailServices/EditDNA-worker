import AVFoundation
import AVKit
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
                where local[asset.name] == nil && !asset.name.contains("/") {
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

/// A looping, muted video (Selly). Plays the intro once, then loops its last `loopSeconds` (the waving loop).
struct SellyVideo: UIViewRepresentable {
    let url: URL
    var loopSeconds: Double? = nil

    func makeUIView(context: Context) -> PlayerView {
        let view = PlayerView()
        view.play(url: url, loopSeconds: loopSeconds)
        return view
    }

    func updateUIView(_ view: PlayerView, context: Context) {
        if view.current != url { view.play(url: url, loopSeconds: loopSeconds) }
    }

    final class PlayerView: UIView {
        override class var layerClass: AnyClass { AVPlayerLayer.self }
        private var player: AVQueuePlayer?
        private var looper: AVPlayerLooper?
        private var endObserver: NSObjectProtocol?
        private(set) var current: URL?

        func play(url: URL, loopSeconds: Double?) {
            current = url
            if let endObserver { NotificationCenter.default.removeObserver(endObserver) }
            let item = AVPlayerItem(url: url)
            let queue = AVQueuePlayer()
            queue.isMuted = true
            queue.preventsDisplaySleepDuringVideoPlayback = false
            (layer as! AVPlayerLayer).player = queue
            (layer as! AVPlayerLayer).videoGravity = .resizeAspect
            backgroundColor = .clear
            player = queue
            if let loopSeconds {
                // Intro once, then the last part again and again.
                queue.insert(item, after: nil)
                endObserver = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: item, queue: .main) { [weak self] _ in
                    guard let self, let player = self.player else { return }
                    let duration = CMTimeGetSeconds(item.duration)
                    let start = max(0, duration - loopSeconds)
                    let loopItem = AVPlayerItem(url: url)
                    self.looper = AVPlayerLooper(player: player, templateItem: loopItem,
                                                 timeRange: CMTimeRange(start: CMTime(seconds: start, preferredTimescale: 600),
                                                                        end: CMTime(seconds: duration, preferredTimescale: 600)))
                    player.play()
                }
            } else {
                looper = AVPlayerLooper(player: queue, templateItem: item)
            }
            queue.play()
        }
    }
}

// MARK: - Modes (the "Create with" menu)

/// The seven modes of the Create menu (Figma "Create with v8").
enum CreateWithMode: String, CaseIterable, Identifiable {
    case create, broll, salesMix, voiceover, weekPlan, shopBoard, clon
    var id: String { rawValue }

    var title: String {
        switch self {
        case .create: return "Create"
        case .broll: return "B-roll"
        case .salesMix: return "Sales Mix"
        case .voiceover: return "Voiceover"
        case .weekPlan: return "Week Plan"
        case .shopBoard: return "Shop board"
        case .clon: return "Clon"
        }
    }

    var phrase: String {
        switch self {
        case .create: return "Single, bulk & combined"
        case .broll: return "Talk, then add product shots"
        case .salesMix: return "Few clips into many videos"
        case .voiceover: return "Your voice over your clips"
        case .weekPlan: return "Spread videos across the week"
        case .shopBoard: return "Collage posts for TikTok Shop"
        case .clon: return "Record yourself up to 4 times"
        }
    }

    var tag: String? {
        switch self {
        case .broll: return "UPDATED"
        case .salesMix, .shopBoard: return "NEW"
        case .voiceover: return "SOON"
        case .clon: return "BETA"
        default: return nil
        }
    }

    /// R2 file names (assets/design/v1/).
    var videoFile: String {
        switch self {
        case .broll: return "selly_mode_broll.mp4"
        case .salesMix: return "selly_mode_salesmix.mp4"
        case .weekPlan: return "selly_mode_weekplan.mp4"
        case .shopBoard: return "selly_mode_shopboard.mp4"
        default: return "selly_mode_\(rawValue).mp4"
        }
    }
    var cardFile: String {
        switch self {
        case .broll: return "card_broll.png"
        case .salesMix: return "card_salesmix.png"
        case .weekPlan: return "card_weekplan.png"
        case .shopBoard: return "card_shopboard.png"
        default: return "card_\(rawValue).png"
        }
    }
    /// Card color while the image is not on this iPhone yet.
    var cardTint: Color {
        switch self {
        case .create: return Color(fixed: 0xE1DEFD)
        case .broll: return Color(fixed: 0xDDF1F4)
        case .salesMix: return Color(fixed: 0xFDE8F3)
        case .voiceover: return Color(fixed: 0xE9E6F6)
        case .weekPlan: return Color(fixed: 0xD8E7FE)
        case .shopBoard: return Color(fixed: 0xFFE9DE)
        case .clon: return Color(fixed: 0xE4ECFF)
        }
    }
}

/// Shared between the tab bar and the home: tapping Create again opens the menu.
@MainActor
final class CreateMenuState: ObservableObject {
    static let shared = CreateMenuState()
    @Published var showMenu = false
    @Published var mode: CreateWithMode = .create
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

    @ObservedObject private var assets = DesignAssetStore.shared
    @ObservedObject private var menu = CreateMenuState.shared
    @ObservedObject private var account = AccountProfile.shared
    @EnvironmentObject private var appState: AppState
    @State private var voiceOverSoon = false
    /// The mode was picked in the menu (the chip shows only then, PO 30 Nov).
    @State private var modeChosen = false

    var body: some View {
        ZStack {
            HomeV2Backdrop()
            VStack(spacing: 0) {
                header
                Spacer(minLength: 8)
                stage
                Spacer(minLength: 8)
                if modeChosen {
                    VStack(spacing: 6) {
                        Button { menu.showMenu = true } label: {
                            HStack(spacing: 6) {
                                Text(L10n.tr("Editing with")).font(CS.inter(12, .semibold))
                                Text(L10n.tr(menu.mode.title)).font(CS.inter(12, .heavy))
                                Image(systemName: "chevron.down").font(.system(size: 10, weight: .bold))
                            }
                            .foregroundStyle(.white)
                            .padding(.horizontal, 14).padding(.vertical, 7)
                            .background(Color.white.opacity(0.2), in: Capsule())
                            .overlay(Capsule().stroke(Color.white.opacity(0.45), lineWidth: 1))
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("homeModeChip")
                        Text(L10n.tr(menu.mode.phrase)).font(CS.inter(12, .medium)).foregroundStyle(Color(fixed: 0xF0ECFF))
                    }
                    .padding(.bottom, 14)
                    .transition(.opacity)
                }
                actions
                    .padding(.bottom, 26)
            }
            .padding(.horizontal, 20)
        }
        .task { await assets.ensure() }
        .task { await account.refresh(session: appState.session) }
        .safeAreaInset(edge: .bottom) { CSTabBar(current: .create, select: selectTab) }
        .sheet(isPresented: $menu.showMenu) {
            CreateWithMenu(selected: modeChosen ? menu.mode : nil) { mode in
                withAnimation(.easeOut(duration: 0.25)) { menu.mode = mode; modeChosen = true }
                menu.showMenu = false
            }
            .presentationDetents([.large])
            .presentationDragIndicator(.visible)
        }
        .alert(L10n.tr("Voiceover"), isPresented: $voiceOverSoon) {
            Button(L10n.tr("OK"), role: .cancel) {}
        } message: {
            Text(L10n.tr("Coming soon. For now you can record a voice over inside the editor of any cut."))
        }
    }

    // MARK: Header: logo + greeting by the phone's clock (PO 30 Nov)

    private var header: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let logo = assets.url("cutsell_logo_white3d.png"), let image = UIImage(contentsOfFile: logo.path) {
                Image(uiImage: image).resizable().interpolation(.high).scaledToFit().frame(height: 34)
                    .accessibilityLabel(L10n.tr("CutSell.ai"))
            } else {
                Text(verbatim: "CutSell.ai").font(.system(size: 28, weight: .heavy, design: .rounded)).foregroundStyle(.white)
            }
            Text(Self.greeting(name: firstName))
                .font(.system(size: 17, weight: .regular, design: .rounded))
                .foregroundStyle(.white)
                .accessibilityIdentifier("homeGreeting")
        }
        .frame(maxWidth: .infinity, alignment: .leading)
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

    @ViewBuilder private var stage: some View {
        let file = modeChosen ? menu.mode.videoFile : "selly_home_v2.mp4"
        ZStack {
            if let url = assets.url(file) {
                SellyVideo(url: url, loopSeconds: modeChosen ? nil : 4.0)
                    .id(file)
                    .mask(RadialGradient(colors: [.black, .black, .clear], center: .center, startRadius: 60, endRadius: 210))
                    .transition(.opacity)
            } else if let still = assets.url(modeChosen ? menu.mode.cardFile : "selly_home_final.png"),
                      let image = UIImage(contentsOfFile: still.path) {
                Image(uiImage: image).resizable().scaledToFit()
                    .mask(RadialGradient(colors: [.black, .black, .clear], center: .center, startRadius: 60, endRadius: 210))
            }
        }
        .frame(maxWidth: .infinity)
        .aspectRatio(4.0 / 3.0, contentMode: .fit)
        .accessibilityHidden(true)
    }

    // MARK: Actions per mode

    @ViewBuilder private var actions: some View {
        switch modeChosen ? menu.mode : .create {
        case .salesMix:
            startButton("Start Sales Mix", id: "homeStartSalesMix") { askPromoting(.salesMix, onMix) }
        case .weekPlan:
            startButton("Plan my week", id: "homePlanWeek") {
                AppRouter.shared.pending = .planWeek
                selectTab(.plan)
            }
        case .shopBoard:
            startButton("Make a board", id: "homeMakeBoard", action: onShopBoard)
        case .voiceover:
            cameraButtons(record: { voiceOverSoon = true }, upload: { voiceOverSoon = true })
        default:
            cameraButtons(record: { askPromoting(.record, onRecord) },
                          upload: { askPromoting(.upload(.single)) { onUpload(.single) } })
        }
    }

    /// Record (red dot) and Upload (arrow in a gradient square), like the iPhone camera (Figma "Inicio v15").
    private func cameraButtons(record: @escaping () -> Void, upload: @escaping () -> Void) -> some View {
        HStack(spacing: 56) {
            roundButton(title: "Record", id: "hubRecord", action: record) {
                Circle().fill(Color(fixed: 0xF23468)).frame(width: 50, height: 50)
            }
            roundButton(title: "Upload", id: "hubMode_single", action: upload) {
                ZStack {
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .fill(LinearGradient(colors: [Color(fixed: 0x2E7AFF), Color(fixed: 0x8C4DFF)], startPoint: .topLeading, endPoint: .bottomTrailing))
                        .frame(width: 34, height: 34)
                    Image(systemName: "arrow.up").font(.system(size: 16, weight: .bold)).foregroundStyle(.white)
                }
            }
        }
    }

    private func roundButton<Inner: View>(title: String, id: String, action: @escaping () -> Void,
                                          @ViewBuilder inner: () -> Inner) -> some View {
        Button(action: action) {
            VStack(spacing: 8) {
                ZStack {
                    Circle().fill(.white).frame(width: 66, height: 66)
                        .shadow(color: Color(fixed: 0x261A73, opacity: 0.25), radius: 10, y: 4)
                    inner()
                }
                Text(L10n.tr(title)).font(CS.inter(12, .semibold)).foregroundStyle(.white)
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

/// Brand gradient (#8C4DFF → #6661FF → #2E7BFF → #D0E5FF) with faint product shapes (guitar, heels, bags, $,
/// sunglasses, sneakers, SALE tags), drawn with system symbols so no picture is shipped.
struct HomeV2Backdrop: View {
    private let shapes: [(String, CGFloat, CGFloat, CGFloat, Double)] = [
        ("dollarsign", 0.18, 0.12, 58, -12), ("guitars", 0.86, 0.30, 70, 18), ("tag", 0.12, 0.34, 60, -24),
        ("handbag", 0.16, 0.62, 76, 8), ("eyeglasses", 0.84, 0.56, 66, -10), ("shoe", 0.70, 0.78, 72, 6),
        ("dollarsign", 0.88, 0.86, 64, 14), ("bag", 0.28, 0.88, 60, -8), ("tag", 0.62, 0.10, 52, 20),
    ]

    var body: some View {
        GeometryReader { geo in
            ZStack {
                LinearGradient(stops: [
                    .init(color: Color(fixed: 0x8C4DFF), location: 0),
                    .init(color: Color(fixed: 0x6661FF), location: 0.42),
                    .init(color: Color(fixed: 0x2E7BFF), location: 0.78),
                    .init(color: Color(fixed: 0xD0E5FF), location: 1),
                ], startPoint: .top, endPoint: .bottom)
                ForEach(Array(shapes.enumerated()), id: \.offset) { _, shape in
                    Image(systemName: shape.0)
                        .font(.system(size: shape.3, weight: .regular))
                        .foregroundStyle(Color.white.opacity(0.07))
                        .rotationEffect(.degrees(shape.4))
                        .position(x: geo.size.width * shape.1, y: geo.size.height * shape.2)
                }
            }
        }
        .ignoresSafeArea()
        .accessibilityHidden(true)
    }
}

// MARK: - Create with menu (Figma "Create with v8")

struct CreateWithMenu: View {
    let selected: CreateWithMode?
    let onPick: (CreateWithMode) -> Void
    @ObservedObject private var assets = DesignAssetStore.shared

    private let grid = [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 4) {
                Text(L10n.tr("Create with")).font(CS.jakarta(24, .heavy)).foregroundStyle(CS.wiInk)
                Text(L10n.tr("Pick a mode. Selly edits your videos.")).font(CS.inter(13, .medium)).foregroundStyle(CS.wiSecondary)
                LazyVGrid(columns: grid, spacing: 12) {
                    ForEach(CreateWithMode.allCases.filter { $0 != .clon }) { mode in card(mode) }
                }
                .padding(.top, 12)
                wideCard(.clon).padding(.top, 12)
            }
            .padding(20)
        }
        .background(Color(fixed: 0xF6F5FC))
    }

    private func image(_ mode: CreateWithMode) -> some View {
        ZStack {
            mode.cardTint
            if let url = assets.url(mode.cardFile), let image = UIImage(contentsOfFile: url.path) {
                Image(uiImage: image).resizable().scaledToFill()
            }
        }
        .clipped()
    }

    private func tagView(_ tag: String) -> some View {
        let color: Color = tag == "UPDATED" ? Color(fixed: 0x1EBE6E) : tag == "SOON" ? .white : Color(fixed: 0x7A5CFF)
        return Text(L10n.tr(tag)).font(CS.inter(9, .heavy))
            .foregroundStyle(tag == "SOON" ? Color(fixed: 0x7A5CFF) : .white)
            .padding(.horizontal, 8).padding(.vertical, 3)
            .background(color, in: Capsule())
    }

    private func card(_ mode: CreateWithMode) -> some View {
        Button { onPick(mode) } label: {
            VStack(alignment: .leading, spacing: 0) {
                image(mode).frame(height: 118).overlay(alignment: .topTrailing) {
                    if let tag = mode.tag { tagView(tag).padding(8) }
                }
                VStack(alignment: .leading, spacing: 4) {
                    Text(L10n.tr(mode.title)).font(CS.inter(16, .heavy)).foregroundStyle(CS.wiInk)
                    if mode == .create {
                        HStack(spacing: 5) {
                            ForEach(["Single", "Bulk", "Combine"], id: \.self) { word in
                                Text(L10n.tr(word)).font(CS.inter(10, .bold)).foregroundStyle(Color(fixed: 0x5A4BC8))
                                    .padding(.horizontal, 7).padding(.vertical, 3)
                                    .background(Color(fixed: 0xECE7FF), in: Capsule())
                            }
                        }
                    } else {
                        Text(L10n.tr(mode.phrase)).font(CS.inter(11, .medium)).foregroundStyle(CS.wiSecondary).lineLimit(2)
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, minHeight: 68, alignment: .topLeading)
            }
            .background(mode == selected ? Color(fixed: 0xEEEBFF) : .white)
            .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous)
                .stroke(mode == selected ? Color(fixed: 0x8C4DFF) : Color(fixed: 0xE8E8F0), lineWidth: mode == selected ? 2 : 1))
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier("createWith_\(mode.rawValue)")
    }

    private func wideCard(_ mode: CreateWithMode) -> some View {
        Button { onPick(mode) } label: {
            HStack(spacing: 0) {
                image(mode).frame(width: 140, height: 92)
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Text(L10n.tr(mode.title)).font(CS.inter(16, .heavy)).foregroundStyle(CS.wiInk)
                        if let tag = mode.tag { tagView(tag) }
                    }
                    Text(L10n.tr(mode.phrase)).font(CS.inter(11, .medium)).foregroundStyle(CS.wiSecondary)
                }
                .padding(.horizontal, 14)
                Spacer(minLength: 0)
            }
            .background(mode == selected ? Color(fixed: 0xEEEBFF) : .white)
            .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous)
                .stroke(mode == selected ? Color(fixed: 0x8C4DFF) : Color(fixed: 0xE8E8F0), lineWidth: mode == selected ? 2 : 1))
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier("createWith_\(mode.rawValue)")
    }
}
