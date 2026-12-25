import SwiftUI
import UIKit

// MARK: - Home v3 + "New video" sheet (PO 22 Dec: Home option 3, sheet option B; docs/design-audit/app-simple-v1)

/// What she picked in the "New video" sheet.
enum NewVideoKind: String, CaseIterable, Identifiable {
    case oneClip, manyClips, broll
    var id: String { rawValue }
    var title: String {
        switch self {
        case .oneClip: return "One clip"
        case .manyClips: return "Many clips"
        case .broll: return "B-roll"
        }
    }
    var phrase: String {
        switch self {
        case .oneClip: return "Selly cuts mistakes"
        case .manyClips: return "Joined into one video"
        case .broll: return "Product on top"
        }
    }
    /// The 40-frame sheet of the moving 3D icon (Assets HomeV3/NewVideoAnim_*; our own Blender drawings).
    var animation: String {
        switch self {
        case .oneClip: return "NewVideoAnim_clip"
        case .manyClips: return "NewVideoAnim_many"
        case .broll: return "NewVideoAnim_broll"
        }
    }
    var iconWidth: CGFloat { self == .manyClips ? 98 : 94 }
    var tile: [Color] {
        switch self {
        case .oneClip: return [Color(fixed: 0xEEF4FF), Color(fixed: 0xDCE8FF)]
        case .manyClips: return [Color(fixed: 0xEDFBFF), Color(fixed: 0xD5F2FA)]
        case .broll: return [Color(fixed: 0xFFF1F6), Color(fixed: 0xFFDCE8)]
        }
    }
    /// Batch and Plan: One video, or up to 10 different ones (each its own cut), then the Plan. No B-roll there.
    static let batch: [NewVideoKind] = [.oneClip, .manyClips]
    var batchTitle: String { self == .manyClips ? "Multiple" : "Single video" }
    var batchPhrase: String { self == .manyClips ? "Many videos: clean cut all, then plan" : "One video: clean cut, then plan" }
    var batchButton: String { self == .manyClips ? "Start batch" : "Upload one video" }
    var batchMode: CreateMode { self == .manyClips ? .bulk : .single }
    /// Always one finished video (PO 22 Dec: no Single / Bulk / Combine): Many clips joins them.
    var galleryMode: CreateMode { self == .manyClips ? .combine : .single }
}

/// Where everything goes on Home v3, worked out from the screen. Pure numbers, so the tests can walk every iPhone.
/// 25 Dec (PO, approved picture 402 × 874): small buttons, white panel from y = 542, so the mascot has air under the
/// logo and the greeting; the mascot clips (1080 × 2340) drawn as wide as before.
struct HomeV3Layout: Equatable {
    static let barHeight: CGFloat = 66, barGap: CGFloat = 2
    /// The point of the clip that sits on the panel's top edge (a little under the floor shadow).
    static let clipFloor: CGFloat = 1447
    /// The top of the mascot's head in the clips.
    static let clipHead: CGFloat = 722

    /// From the safe area to the end of the greeting's second line (logo row, greeting, line).
    static let headerHeight: CGFloat = 114

    let size: CGSize
    let compact: Bool
    let bigHeight: CGFloat, cardHeight: CGFloat
    let panelTop: CGFloat
    /// The clips' frame on the screen.
    let clip: CGRect

    static func panelPad(_ compact: Bool) -> CGFloat { compact ? 14 : 18 }

    init(size: CGSize, safeTop: CGFloat, safeBottom: CGFloat) {
        self.size = size
        compact = size.height < 740
        bigHeight = compact ? 72 : 80
        cardHeight = compact ? 100 : 110
        let content = Self.panelPad(compact) + bigHeight + 10 + cardHeight + (compact ? 10 : 12)
        panelTop = size.height - safeBottom - Self.barGap - Self.barHeight - content
        // As wide as in the design; smaller only if the head would touch the greeting; never narrower than the screen.
        let wide = size.width * (416 / 390) / 1080
        let room = (panelTop - (safeTop + Self.headerHeight)) / (Self.clipFloor - Self.clipHead)
        let scale = max(size.width / 1080, min(wide, room))
        let w = 1080 * scale
        clip = CGRect(x: (size.width - w) * (25 / 26), y: panelTop - Self.clipFloor * scale, width: w, height: 2340 * scale)
    }

    /// The mascot with its cart (x 216–838, y 722–1314 of the clip), with a little margin: where a tap wakes it.
    var tapArea: CGRect {
        let s = clip.width / 1080
        return CGRect(x: clip.minX + 190 * s, y: clip.minY + 700 * s, width: 680 * s, height: 640 * s)
    }
}

/// 25 Dec (PO: "Good afternoon" too long, and not changing with the clock; "up late, Swanny"): the short greetings of the
/// earlier Home, by the phone's clock, and under them the approved questions (SellyGreeting) for the hour, day and date.
enum HomeV3Greeting {
    /// 5–12, 12–18, 18–22, 22–5.
    private static func part(_ date: Date, _ calendar: Calendar) -> Int {
        switch calendar.component(.hour, from: date) {
        case 5..<12: return 0
        case 12..<18: return 1
        case 18..<22: return 2
        default: return 3
        }
    }

    static let named = ["Early bird, {name} 🐦", "Afternoon, {name} ☀️", "Evening, {name} 🌙", "Up late, {name} 🦉"]
    static let plain = ["Early bird 🐦", "Afternoon ☀️", "Evening 🌙", "Up late 🦉"]

    static func line(name: String, now: Date = Date(), calendar: Calendar = .current, translate: (String) -> String = { $0 }) -> String {
        let i = part(now, calendar)
        return name.isEmpty ? translate(plain[i]) : translate(named[i]).replacingOccurrences(of: "{name}", with: name)
    }

    /// Steady within the same part of the day; another one at the next part or the next day.
    static func question(now: Date = Date(), calendar: Calendar = .current, translate: (String) -> String = { $0 }) -> String {
        let i = part(now, calendar)
        if i == 3 { return translate("Quick edit before bed?") }
        let options = SellyGreeting.secondOptions(now, calendar: calendar)
        let day = calendar.ordinality(of: .day, in: .era, for: now) ?? 0
        return translate(options[(day * 3 + i) % options.count])
    }
}

struct HomeV3View: View {
    let name: String
    let onNewVideo: (NewVideoKind) -> Void
    let onEditMyself: () -> Void
    let onAskSelly: () -> Void
    let onProfile: () -> Void
    let selectTab: (MainTab) -> Void
    /// The clip Home opens with (the peeking walk-in at launch; later just the loop).
    let opening: MascotClip
    var sheetOpenAtStart = false

    @ObservedObject private var assets = DesignAssetStore.shared
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var sheetOpen = false
    @State private var floating = false
    /// The sky of this moment; checked every half minute and when the app comes back.
    @State private var wanted = HomeV3View.now()
    /// The sky changed with Home open: the new clips start on the loop, not with the walk-in again.
    @State private var skyChanged = false
    @State private var onScreen = false
    private let skyClock = Timer.publish(every: 30, on: .main, in: .common).autoconnect()

    /// Design screenshots only: a fixed sky.
    static var fixedSky: HomeSky?
    static func now() -> HomeSky { fixedSky ?? HomeSky.at(Date()) }

    /// Today's day sky until every clip of the other one has been downloaded (or none has, as in the simulator).
    private var sky: HomeSky {
        wanted == .day || MascotClip.urls(assets) == nil || MascotClip.urls(assets, sky: wanted) != nil ? wanted : .day
    }

    /// The clips' own background (blue → white), read from them, so the screen is never empty before they arrive.
    static let sky: [Gradient.Stop] = [
        (0, 0x1941FC), (460, 0x1840FB), (700, 0x1E44FB), (900, 0x3558FA), (1000, 0x506DFA), (1200, 0x91A3F8),
        (1337, 0xBEC8F7), (1447, 0xDCE1F9), (1600, 0xFAF9FC), (2340, 0xFDFDFD),
    ].map { Gradient.Stop(color: Color(fixed: $0.1), location: $0.0 / 2340) }

    var body: some View {
        GeometryReader { geo in
            let safe = geo.safeAreaInsets
            let size = CGSize(width: geo.size.width + safe.leading + safe.trailing, height: geo.size.height + safe.top + safe.bottom)
            let layout = HomeV3Layout(size: size, safeTop: safe.top, safeBottom: safe.bottom)
            ZStack(alignment: .topLeading) {
                sky.top
                LinearGradient(stops: sky.stops, startPoint: .top, endPoint: .bottom)
                    .frame(width: size.width, height: layout.clip.height).offset(y: layout.clip.minY)
                if let mascot = MascotClip.urls(assets, sky: sky) {
                    MascotStage(assets: mascot, opening: skyChanged ? .idle : opening)
                        .frame(width: layout.clip.width, height: layout.clip.height)
                        .offset(x: layout.clip.minX, y: layout.clip.minY)
                        .allowsHitTesting(false).accessibilityHidden(true)
                        .id("home-v3-mascot-\(sky.rawValue)")
                }
                Color.clear.contentShape(Rectangle())
                    .frame(width: layout.tapArea.width, height: layout.tapArea.height)
                    .offset(x: layout.tapArea.minX, y: layout.tapArea.minY)
                    .onTapGesture { MascotController.shared.tap() }
                    .accessibilityIdentifier("homeMascot")
                // Every minute: the greeting follows the clock with the app open.
                TimelineView(.everyMinute) { clock in header(clock.date) }
                    .padding(.top, safe.top + 9).frame(width: size.width)
                panel(layout, safeBottom: safe.bottom)
                    .frame(width: size.width, height: size.height - layout.panelTop, alignment: .top)
                    .background(UnevenRoundedRectangle(topLeadingRadius: 38, topTrailingRadius: 38, style: .continuous).fill(.white))
                    .offset(y: layout.panelTop)
                NewVideoSheet(isOpen: $sheetOpen, safeBottom: safe.bottom, onPick: onNewVideo)
                    .frame(width: size.width, height: size.height)      // the clips are wider and taller than the screen
            }
            .frame(width: size.width, height: size.height, alignment: .topLeading)
            .clipped()
            .ignoresSafeArea()
        }
        .onReceive(skyClock) { _ in checkSky() }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didBecomeActiveNotification)) { _ in checkSky() }
        .onChange(of: sky) { _, now in skyChanged = true; if onScreen { StatusBarInk.set(light: now.isDark) } }
        .onDisappear { onScreen = false; StatusBarInk.set(light: false) }
        .onAppear {
            onScreen = true
            checkSky()
            if sheetOpenAtStart { sheetOpen = true }
            guard !reduceMotion else { return }
            withAnimation(.easeInOut(duration: 1.5).repeatForever(autoreverses: true)) { floating = true }
        }
    }

    private func checkSky() {
        let now = Self.now()
        if now != wanted { wanted = now }
        if onScreen { StatusBarInk.set(light: sky.isDark) }
    }

    private func header(_ now: Date) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                HomeV3Logo()
                Spacer(minLength: 12)
                Button(action: onProfile) {
                    Image(systemName: "person").font(.system(size: 18, weight: .semibold)).foregroundStyle(.white)
                        .frame(width: 44, height: 44).background(Circle().fill(.white.opacity(0.2)))
                }
                .accessibilityLabel(L10n.tr("Profile"))
                .accessibilityIdentifier("homeProfile")
            }
            Text(verbatim: HomeV3Greeting.line(name: name, now: now, translate: { L10n.tr($0) }))
                .font(CS.jakarta(22, .heavy)).tracking(-0.4).lineLimit(1).minimumScaleFactor(0.7)
                .accessibilityIdentifier("homeGreeting")
            Text(verbatim: HomeV3Greeting.question(now: now, translate: { L10n.tr($0) }))
                .font(CS.jakarta(14, .medium)).opacity(0.92).lineLimit(1).minimumScaleFactor(0.8)
                .accessibilityIdentifier("homeQuestion")
        }
        .foregroundStyle(.white)
        .padding(.leading, 22).padding(.trailing, 20)
    }

    private func panel(_ layout: HomeV3Layout, safeBottom: CGFloat) -> some View {
        VStack(spacing: 0) {
            Button { sheetOpen = true } label: {
                HStack(spacing: 0) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(L10n.tr("New video")).font(CS.jakarta(21, .heavy))
                        Text(L10n.tr("Record or upload")).font(CS.jakarta(13, .medium)).opacity(0.92)
                    }
                    .foregroundStyle(.white)
                    Spacer(minLength: 0)
                }
                .padding(.leading, 22)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .overlay(alignment: .trailing) {
                    let side: CGFloat = layout.compact ? 80 : 90
                    Image("HomeV3_camera").resizable().scaledToFit().frame(width: side, height: side)
                        .shadow(color: Color(fixed: 0x141E5A, opacity: 0.22), radius: 5, y: 6)
                        .rotationEffect(.degrees(floating ? 3 : -3)).offset(y: floating ? -4 : 4)
                        .padding(.trailing, 16)
                }
                .background(LinearGradient(colors: [Color(fixed: 0x2F66FF), Color(fixed: 0x1B46FA)], startPoint: .top, endPoint: .bottom),
                            in: RoundedRectangle(cornerRadius: 27, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 27, style: .continuous)
                    .strokeBorder(LinearGradient(colors: [.white.opacity(0.35), .clear], startPoint: .top, endPoint: .center), lineWidth: 1.5))
                .shadow(color: Color(fixed: 0x1B46FA, opacity: 0.36), radius: 11, y: 10)
                .contentShape(Rectangle())
            }
            .buttonStyle(BubblePress())
            .frame(height: layout.bigHeight)
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("homeNewVideo")
            .padding(.top, HomeV3Layout.panelPad(layout.compact))

            // 25 Dec (PO, option A): picture on the left, words beside it; Ask Selly a little wider for its PRO.
            let wide = layout.size.width - 36 - 12
            HStack(spacing: 12) {
                card("Selly Editor", "Edit it your way", image: "HomeV3_edit", pro: false, id: "homeEditMyself", layout, action: onEditMyself)
                    .rotating(floating ? 3 : -3)
                    .frame(width: wide * 166 / 354)
                card("Ask Selly", "Any change you want", image: "HomeV3_selly", pro: true, id: "homeAskSelly", layout, action: onAskSelly)
                    .rotating(0)
            }
            .padding(.top, 10)
            Spacer(minLength: 0)
            CSTabBar(current: .create, select: selectTab).padding(.bottom, safeBottom)
        }
        .padding(.horizontal, 18)
    }

    private func card(_ title: String, _ phrase: String, image: String, pro: Bool, id: String, _ layout: HomeV3Layout,
                      action: @escaping () -> Void) -> HomeV3Card {
        HomeV3Card(title: title, phrase: phrase, image: image, pro: pro, id: id, compact: layout.compact,
                   height: layout.cardHeight, lift: floating ? -3 : 3, action: action)
    }
}

/// The CutSell logo Home always had (white 3D letters), 104 pt wide (PO 25 Dec). It is in the app now, cut again letter by
/// letter: the downloaded file kept bits of its old violet background between them ("las letras están mal cortadas").
private struct HomeV3Logo: View {
    var body: some View {
        Image("HomeV3_logo").resizable().interpolation(.high).scaledToFit().frame(width: 104)
            .accessibilityLabel(Text(verbatim: "CutSell.ai"))
            .accessibilityIdentifier("homeLogo")
    }
}

/// "Selly Editor" (PO 23 Dec, was "Edit it myself") / "Ask Selly": white card, 3D icon, name, one line.
struct HomeV3Card: View {
    let title: String, phrase: String, image: String
    let pro: Bool
    let id: String
    let compact: Bool
    let height: CGFloat
    let lift: CGFloat
    var turn: Double = 0
    let action: () -> Void

    func rotating(_ degrees: Double) -> HomeV3Card { var c = self; c.turn = degrees; return c }

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                let side: CGFloat = compact ? 46 : 52
                Image(image).resizable().scaledToFit().frame(width: side, height: side)
                    .shadow(color: Color(fixed: 0x141E5A, opacity: 0.22), radius: 5, y: 6)
                    .rotationEffect(.degrees(turn)).offset(y: turn == 0 ? lift : 0)
                VStack(alignment: .leading, spacing: 0) {
                    HStack(spacing: 5) {
                        Text(L10n.tr(title)).font(CS.jakarta(15, .heavy)).foregroundStyle(Color(fixed: 0x0B1020))
                            .lineLimit(1).minimumScaleFactor(0.75)
                        // PO: PRO = the high plan, the most automatic editing.
                        if pro {
                            Text(verbatim: "PRO").font(CS.jakarta(9, .heavy)).tracking(0.3).foregroundStyle(.white)
                                .fixedSize().padding(.horizontal, 6).frame(height: 15)
                                .background(Color(fixed: 0x0B1020), in: Capsule())
                        }
                    }
                    Text(L10n.tr(phrase)).font(CS.jakarta(12, .medium)).foregroundStyle(Color(fixed: 0x5B6478))
                        .lineLimit(pro ? 2 : 1).minimumScaleFactor(0.75)
                        .frame(maxWidth: pro ? 84 : nil, alignment: .leading)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.top, 3)
                    if pro, !SellyPro.open {
                        HStack(spacing: 4) {
                            Image(systemName: "lock.fill").font(.system(size: 9, weight: .bold))
                            Text(L10n.tr("Coming soon")).font(CS.jakarta(10, .bold)).lineLimit(1).minimumScaleFactor(0.75)
                        }
                        .foregroundStyle(Color(fixed: 0x1B46FA))
                        .padding(.horizontal, 7).frame(height: 21)
                        .background(Color(fixed: 0xE8EEFF), in: Capsule())
                        .padding(.top, 6)
                    }
                }
                Spacer(minLength: 0)
            }
            .padding(.leading, 9).padding(.trailing, 8)
            .frame(maxWidth: .infinity, alignment: .leading).frame(height: height)
            .background(.white, in: RoundedRectangle(cornerRadius: 26, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 26, style: .continuous).stroke(Color(fixed: 0xEDF1F8), lineWidth: 1))
            .shadow(color: Color(fixed: 0x192D78, opacity: 0.10), radius: 10, y: 6)
            .contentShape(Rectangle())
        }
        .buttonStyle(BubblePress())
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier(id)
    }
}

/// The "New video" sheet (option B): three equal cards with moving 3D icons; a tap opens the next screen.
struct NewVideoSheet: View {
    @Binding var isOpen: Bool
    let safeBottom: CGFloat
    /// Batch and Plan (PO 23 Dec): its Single video / Multiple and its three steps, in this style with these icons.
    var batch = false
    @State private var drag: CGFloat = 0
    @State var batchKind = NewVideoKind.manyClips      // as today: Multiple comes chosen
    let onPick: (NewVideoKind) -> Void

    var body: some View {
        ZStack(alignment: .bottom) {
            if isOpen {
                Color(fixed: 0x0B1020, opacity: 0.42)
                    .onTapGesture { close() }
                    .transition(.opacity)
                    .accessibilityLabel(L10n.tr("Close"))
                    .accessibilityAddTraits(.isButton)
                VStack(alignment: .leading, spacing: 0) {
                    Capsule().fill(Color(fixed: 0xCFD6E4)).frame(width: 40, height: 5).frame(maxWidth: .infinity)
                        .padding(.top, 10).padding(.bottom, 16)
                    Text(L10n.tr(batch ? "Batch and Plan" : "New video")).font(CS.jakarta(24, .heavy)).tracking(-0.4).foregroundStyle(Color(fixed: 0x0B1020))
                        .padding(.horizontal, 6).padding(.bottom, 14)
                    HStack(alignment: .top, spacing: 10) {
                        ForEach(batch ? NewVideoKind.batch : NewVideoKind.allCases) { kind in card(kind) }
                    }
                    .fixedSize(horizontal: false, vertical: true)
                    if batch { batchInfo }
                }
                .padding(.horizontal, 16).padding(.bottom, max(20, safeBottom + 6))
                .background(UnevenRoundedRectangle(topLeadingRadius: 34, topTrailingRadius: 34, style: .continuous).fill(Color(fixed: 0xF6F8FD)))
                .offset(y: max(0, drag))
                .gesture(DragGesture().onChanged { drag = $0.translation.height }.onEnded { value in
                    if value.translation.height > 80 || value.predictedEndTranslation.height > 200 { close() } else { withAnimation(.spring(response: 0.3)) { drag = 0 } }
                })
                .transition(.move(edge: .bottom))
                .accessibilityAddTraits(.isModal)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
        .animation(.spring(response: 0.42, dampingFraction: 0.86), value: isOpen)
        .onChange(of: isOpen) { _, open in if open { drag = 0 } }
    }

    /// What the chosen card does, its three steps and its button (the words of the Batch and Plan home).
    private var batchInfo: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(L10n.tr(batchKind.batchPhrase)).font(CS.jakarta(15, .heavy)).foregroundStyle(Color(fixed: 0x0B1020))
                .accessibilityIdentifier("batchPhrase")
            ForEach(Array(BatchPlanActions.stepTexts(multiple: batchKind == .manyClips).enumerated()), id: \.offset) { index, text in
                HStack(spacing: 12) {
                    Text(verbatim: "\(index + 1)").font(CS.jakarta(13, .heavy)).foregroundStyle(Color(fixed: 0x1B46FA))
                        .frame(width: 26, height: 26).background(Color(fixed: 0xE8EEFF), in: Circle())
                    Text(L10n.tr(text)).font(CS.jakarta(14, .semibold)).foregroundStyle(Color(fixed: 0x33405E))
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            CreateBlueButton(title: batchKind.batchButton) {
                isOpen = false
                onPick(batchKind)
            }
            .padding(.horizontal, -4).padding(.top, 10)
            .accessibilityIdentifier("batchStart")
        }
        .padding(.horizontal, 6).padding(.top, 20)
    }

    private func close() { isOpen = false }

    private func card(_ kind: NewVideoKind) -> some View {
        Button {
            if batch { withAnimation(.easeOut(duration: 0.2)) { batchKind = kind }; return }
            isOpen = false
            onPick(kind)
        } label: {
            VStack(spacing: 4) {
                // The picture lies over the tile, so its size never makes the three cards wider than the screen.
                LinearGradient(colors: kind.tile, startPoint: .top, endPoint: .bottom)
                    .frame(maxWidth: .infinity).frame(height: 122)
                    .overlay {
                        NewVideoIcon(asset: kind.animation)
                            .frame(width: kind.iconWidth * NewVideoIcon.tileScale, height: kind.iconWidth * NewVideoIcon.tileScale)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .padding(.bottom, 8)
                Text(L10n.tr(batch ? kind.batchTitle : kind.title)).font(CS.jakarta(15.5, .heavy))
                    .foregroundStyle(batch && batchKind == kind ? Color(fixed: 0x1B46FA) : Color(fixed: 0x0B1020))
                    .lineLimit(1).minimumScaleFactor(0.7)
                if !batch { Text(L10n.tr(kind.phrase)).font(CS.jakarta(12, .medium)).foregroundStyle(Color(fixed: 0x5B6478))
                    .multilineTextAlignment(.center).lineLimit(2).minimumScaleFactor(0.85) }
                Spacer(minLength: 0)
            }
            .padding(6).padding(.bottom, 8)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(.white, in: RoundedRectangle(cornerRadius: 24, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 24, style: .continuous)
                .stroke(Color(fixed: 0x1B46FA), lineWidth: batch && batchKind == kind ? 3 : 0))
            .shadow(color: Color(fixed: 0x192D78, opacity: 0.10), radius: 10, y: 6)
            .contentShape(Rectangle())
        }
        .buttonStyle(BubblePress())
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(batch && batchKind == kind ? .isSelected : [])
        .accessibilityIdentifier("\(batch ? "batch" : "newVideo")_\(kind.rawValue)")
    }
}

/// A moving 3D icon: 40 frames in one picture (8 × 5), stepped by Core Animation (no timer, nothing redrawn in SwiftUI).
struct NewVideoIcon: UIViewRepresentable {
    let asset: String
    static let columns = 8, rows = 5, frames = 40
    static let seconds = 2.6
    /// Each frame carries 24 px of air around its 256 px (for the shadow).
    static let tileScale: CGFloat = 304 / 256

    static func rect(_ frame: Int) -> CGRect {
        CGRect(x: CGFloat(frame % columns) / CGFloat(columns), y: CGFloat(frame / columns) / CGFloat(rows),
               width: 1 / CGFloat(columns), height: 1 / CGFloat(rows))
    }
    static func image(_ asset: String) -> UIImage? { NSDataAsset(name: asset).flatMap { UIImage(data: $0.data) } }

    func makeUIView(context: Context) -> IconView {
        let v = IconView()
        v.isUserInteractionEnabled = false
        v.layer.contents = Self.image(asset)?.cgImage
        v.layer.contentsGravity = .resizeAspect
        v.layer.contentsRect = Self.rect(0)
        return v
    }
    func updateUIView(_ view: IconView, context: Context) {}

    final class IconView: UIView {
        override func didMoveToWindow() {
            super.didMoveToWindow()
            guard window != nil, !UIAccessibility.isReduceMotionEnabled else { return }
            let move = CAKeyframeAnimation(keyPath: "contentsRect")
            move.values = (0..<NewVideoIcon.frames).map { NSValue(cgRect: NewVideoIcon.rect($0)) }
            move.calculationMode = .discrete
            move.duration = NewVideoIcon.seconds
            move.repeatCount = .infinity
            move.isRemovedOnCompletion = false          // still moving after the app comes back
            layer.add(move, forKey: "frames")
        }
    }
}
