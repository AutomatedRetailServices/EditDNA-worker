import SwiftUI

/// The tabs. 2 Dec (PO, Figma "📱 Diseño nuevo · 2 dic"): the bar shows Create · Edits · Match · Profile;
/// 3 Dec (PO): plus Home in the middle (between Edits and Match), back to the start screen (Selly, no mode).
/// Shop board and Plan left the bar (they live in the Create menu as Shop board / Week Plan) but stay
/// reachable by code (routes, reminders, guides), so they keep their cases.
enum MainTab: String, CaseIterable, Hashable {
    case create, edits, home, match, shopBoard, plan, you, tools

    /// 13 Dec (PO, Figma Nav v2 3256:121/282/316, like ChatGPT): three buttons -- Home (the start screen),
    /// Selly in the middle (the chat, before "Match") and All tools (every function). Create, Edits, Plan, Shop
    /// board and Profile are reached from All tools (Profile also from Home's top button and the ⚙).
    /// 17 Dec (PO): Selly on the left, Home in the middle, tools on the right.
    static let barTabs: [MainTab] = [.match, .home, .tools]

    var title: String {
        switch self {
        case .create: return "Create"
        case .edits: return "Edits"
        case .home: return "Home"
        case .match: return "Match"
        case .shopBoard: return "Shop\nboards"     // two lines under the icon (PO 12 Nov)
        case .plan: return "Plan"
        case .you: return "Profile"
        case .tools: return "All tools"
        }
    }

    /// White Indigo line icons (Figma 1164:59 Nav/White), tinted in code.
    var image: String {
        switch self {
        case .create: return "WITabCreate"
        case .edits: return "WITabEdits"
        case .home: return "WITabHome"
        case .match: return "WITabMatch"
        case .shopBoard: return "WITabShopBoard"
        case .plan: return "WITabPlan"
        case .you: return "WITabProfile"
        case .tools: return "WITabCreate"
        }
    }
}

struct MainTabView: View {
    @State private var tab: MainTab
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var tracker = CutTracker.shared
    @ObservedObject private var exports = ExportTracker.shared
    @ObservedObject private var queue = ProcessingQueue.shared
    @ObservedObject private var planWeek = PlanWeekStore.shared
    @ObservedObject private var intro = IntroState.shared
    @ObservedObject private var router = AppRouter.shared
    /// A ready cut opened from the "Your cut is ready" banner.
    @State private var openReady: ReadyRoute?

    struct ReadyRoute: Identifiable { let id: String }

    init(initialTab: MainTab = .create) {
        _tab = State(initialValue: initialTab)
    }

    var body: some View {
        ZStack {
            // Build 24: Create stays alive in every tab, so an upload left with "Continue in background"
            // (or "Go to Edits") keeps going while the creator is elsewhere in CutSell.
            CreateFlowView(selectTab: select)
                .opacity(tab == .create ? 1 : 0)
                .allowsHitTesting(tab == .create)
                .accessibilityHidden(tab != .create)
            switch tab {
            case .create, .home:
                EmptyView()
            case .edits:
                ProjectsView(selectTab: select)
            case .match:
                MatchChatView(selectTab: select)   // 5 Dec (PO): Match v2, a chat with Selly
            case .shopBoard:
                ShopBoardsTabView(selectTab: select)
            case .plan:
                PlanView(selectTab: select)
            case .you:
                YouView(selectTab: select)
            case .tools:
                AllToolsView(selectTab: select)
            }
        }
        .overlay(alignment: .bottom) {
            // "<name> is ready · View" (Figma 1134:3027), above the tab bar, in every tab.
            if let toast = queue.readyToast {
                ReadyToast(name: toast.name) {
                    queue.readyToast = nil
                    openReady = ReadyRoute(id: toast.projectID)
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 84)
                .transition(.move(edge: .bottom).combined(with: .opacity))
                .task(id: toast.projectID) {
                    try? await Task.sleep(nanoseconds: 6_000_000_000)
                    if queue.readyToast?.projectID == toast.projectID { queue.readyToast = nil }
                }
            }
        }
        .animation(.easeOut(duration: 0.25), value: queue.readyToast?.projectID)
        // Mi kit "Use" a saved style: Match opens with the request filled in.
        .onReceive(NotificationCenter.default.publisher(for: .openMatchTab)) { _ in select(.match) }
        .overlay(alignment: .bottom) {
            // 23 Oct: a whole Bulk is done -- "Your 10 videos are ready ✨" / "9 ready, 1 needs attention" · View.
            if let text = queue.groupToast, queue.readyToast == nil {
                GroupReadyToast(text: text, action: queue.groupPlanIDs == nil ? "View" : "Plan week") {
                    queue.groupToast = nil
                    if let ids = queue.groupPlanIDs {
                        // Batch and Plan: Plan my week opens with the batch's videos already chosen.
                        queue.groupPlanIDs = nil
                        PlanWeekStore.shared.preselect = ids
                        AppRouter.shared.pending = .planWeek
                        select(.plan)
                    } else {
                        queue.requestedEditsFilter = "ready"
                        select(.edits)
                    }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 84)
                .transition(.move(edge: .bottom).combined(with: .opacity))
                .task(id: text) {
                    // Batch and Plan: a little longer, it is the way to Plan my week.
                    try? await Task.sleep(nanoseconds: queue.groupPlanIDs == nil ? 8_000_000_000 : 15_000_000_000)
                    if queue.groupToast == text { queue.groupToast = nil }
                }
            }
        }
        .animation(.easeOut(duration: 0.25), value: queue.groupToast)
        .tiktokReturnPrompt()                      // "Did you post it?" after Post to TikTok
        .overlay(alignment: .top) {
            if let projectID = tracker.readyBanner {
                ReadyBanner {
                    tracker.readyBanner = nil
                    openReady = ReadyRoute(id: projectID)
                } onDismiss: {
                    tracker.readyBanner = nil
                }
                .padding(.horizontal, 16)
                .transition(.move(edge: .top).combined(with: .opacity))
            }
        }
        .overlay(alignment: .top) {
            // An export finished while the creator was somewhere else in the app.
            if tracker.readyBanner == nil, let text = exports.readyBanner {
                ReadyBanner(title: text, subtitle: "Open the cut in Edits to save or share it") {
                    exports.readyBanner = nil
                    select(.edits)
                } onDismiss: {
                    exports.readyBanner = nil
                }
                .padding(.horizontal, 16)
                .transition(.move(edge: .top).combined(with: .opacity))
            }
        }
        .animation(.easeOut(duration: 0.25), value: tracker.readyBanner)
        .overlay {
            // The 4 welcome screens: first visit, or Perfil → Help & Support → Replay intro. They end on Create.
            if intro.showing {
                IntroView { intro.finish(); select(.create) }
                    .transition(.opacity)
                    .zIndex(10)
            }
        }
        .animation(.easeOut(duration: 0.25), value: intro.showing)
        .onAppear { intro.showIfFirstTime() }
        // "Try … now" in a guide: go to the tab; the screen there opens the feature.
        .onChange(of: router.pending) { _, destination in
            guard let destination else { return }
            tab = router.tab
            if destination == .edits || destination == .plan { router.pending = nil }
        }
        .animation(.easeOut(duration: 0.25), value: exports.readyBanner)
        .fullScreenCover(item: $openReady) { route in
            NavigationStack {
                CutProgressView(
                    projectID: route.id, fileName: "", thumbnail: nil,
                    onClose: { openReady = nil },
                    onOpenEdits: { openReady = nil; select(.edits) }
                )
            }
            .environmentObject(appState)
        }
        .task {
            AppStateBridge.refreshProjects = { try await appState.refreshProjects() }
            AppStateBridge.markReady = { id in
                if let index = appState.projects.firstIndex(where: { $0.projectID == id }) {
                    appState.projects[index].state = "draft_ready"
                }
            }
            // Build 24: cuts still being made on the server (e.g. CutSell was closed meanwhile) are
            // followed from launch, so they move to Ready with the notice as soon as they finish.
            for project in appState.projects where Project.processingStates.contains(project.state) {
                CutTracker.shared.follow(project: project)
            }
        }
        // A "Time to post" reminder was tapped: Plan opens that day.
        .onChange(of: planWeek.requestedDay) { _, day in if day != nil { tab = .plan } }
        .appColorScheme()
    }

    private func select(_ next: MainTab) {
        // Home = the Create tab's start screen: Selly, no mode picked.
        if next == .home { CreateMenuState.shared.goHome(); tab = .create; return }
        tab = next
    }
}

/// "Your cut is ready" banner shown in any tab when a cut finishes in the background.
struct ReadyBanner: View {
    var title = "Your cut is ready"
    var subtitle = "Tap to review it"
    let onOpen: () -> Void
    let onDismiss: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            Image("SplashCart").resizable().scaledToFit().frame(width: 34, height: 34)
            VStack(alignment: .leading, spacing: 2) {
                Text(L10n.tr(title)).font(CS.inter(15, .semibold)).foregroundStyle(Color.ink)
                Text(L10n.tr(subtitle)).font(CS.inter(12)).foregroundStyle(CS.textSecondaryF)
            }
            Spacer()
            Button(action: onDismiss) {
                Image(systemName: "xmark").font(.system(size: 13, weight: .bold)).foregroundStyle(CS.textMutedF)
                    .frame(width: 32, height: 32)
            }
            .accessibilityLabel(L10n.tr("Dismiss"))
        }
        .padding(12)
        .background(CS.surfaceCard, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).stroke(CS.accent.opacity(0.5), lineWidth: 1))
        .shadow(color: CS.accent.opacity(0.25), radius: 12)
        .contentShape(Rectangle())
        .onTapGesture(perform: onOpen)
        .accessibilityAddTraits(.isButton)
        .accessibilityIdentifier("readyBanner")
    }
}

/// Bottom bar, Nav v2 (PO 13 Dec, Figma 3256:121): a floating white capsule (300 × 64, 1 pt #E6E9EF, soft shadow)
/// with three icons and no words, like ChatGPT -- Home, Selly (a simple cart with two eyes) and All tools (four
/// circles). The picked one is filled and sits on a soft blue pill (84 × 48).
struct CSTabBar: View {
    let current: MainTab
    let select: (MainTab) -> Void
    @ObservedObject private var menu = CreateMenuState.shared
    @ObservedObject private var sun = SunClock.shared
    /// Night only on the screens with the blue dome (Home, Selly, All tools); the light screens keep the white bar.
    static func dark(current: MainTab, night: Bool) -> Bool { night && [.create, .match, .tools].contains(current) }

    /// Home is lit on the start screen (no mode); a mode picked from All tools, Edits, Plan, Shop board and
    /// Profile all live under All tools.
    static func lit(_ item: MainTab, current: MainTab, modeChosen: Bool) -> Bool {
        switch item {
        case .home: return current == .create && !modeChosen
        case .match: return current == .match
        default: return !(current == .match || (current == .create && !modeChosen))
        }
    }

    var body: some View {
        HStack(spacing: 16) {
            ForEach(MainTab.barTabs, id: \.self) { item in
                let isActive = Self.lit(item, current: current, modeChosen: menu.modeChosen)
                let dark = Self.dark(current: current, night: sun.isNight)
                Button {
                    if item == .home { CreateMenuState.shared.goHome() }
                    select(item)
                } label: {
                    NavIcon(tab: item, filled: isActive, night: dark)
                        .frame(width: 84, height: 48)
                        .background(isActive ? (dark ? Color(fixed: 0x2C2C36) : CS.accentSoft) : .clear, in: Capsule())
                        .contentShape(Capsule())
                        .animation(.spring(response: 0.3, dampingFraction: 0.75), value: isActive)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(L10n.tr(item == .match ? "Selly" : item.title))
                .accessibilityAddTraits(isActive ? .isSelected : [])
                .accessibilityIdentifier("tab_\(item.rawValue)")
            }
        }
        .frame(width: 300, height: 64)
        .background(Self.dark(current: current, night: sun.isNight) ? Color(fixed: 0x16161C) : Color.white, in: Capsule())
        .overlay(Capsule().stroke(Color(fixed: Self.dark(current: current, night: sun.isNight) ? 0x26262E : 0xE6E9EF), lineWidth: 1))
        .shadow(color: Color(fixed: 0x0A0F21, opacity: 0.10), radius: 10, x: 0, y: 6)
        .frame(maxWidth: .infinity)
        .padding(.bottom, 2)
    }
}

/// The three bar icons, drawn in code (Figma 3256:388): line when not picked, filled when picked; ink #0B1020.
struct NavIcon: View {
    let tab: MainTab
    let filled: Bool
    /// Night (PO 15 Dec, Figma Nav v7 noche): light icons on the dark bar.
    var night = false
    private var ink: Color { night ? (filled ? .white : Color(fixed: 0xAAAAB4)) : Color(fixed: 0x0B1020) }

    var body: some View {
        switch tab {
        case .home:
            ZStack {
                if filled { HomeShape().fill(ink) }
                HomeShape().stroke(ink, style: StrokeStyle(lineWidth: 2.2, lineJoin: .round))
            }
            .frame(width: 26, height: 26)
        case .match:
            SellyCartIcon(filled: filled, ink: ink, eyeColor: night ? Color(fixed: 0x2C2C36) : .white).frame(width: 30, height: 28)
        default:
            Canvas { context, size in
                let s = size.width / 26
                for (x, y) in [(7.5, 7.5), (18.5, 7.5), (7.5, 18.5), (18.5, 18.5)] {
                    let circle = Path(ellipseIn: CGRect(x: (x - 4) * s, y: (y - 4) * s, width: 8 * s, height: 8 * s))
                    if filled { context.fill(circle, with: .color(ink)) }
                    context.stroke(circle, with: .color(ink), lineWidth: 2.2 * s)
                }
            }
            .frame(width: 26, height: 26)
        }
    }
}

/// The house of Figma 3256:388 (26 pt box).
struct HomeShape: Shape {
    func path(in rect: CGRect) -> Path {
        let s = rect.width / 26
        func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: rect.minX + x * s, y: rect.minY + y * s) }
        var path = Path()
        path.move(to: p(4, 11.5)); path.addLine(to: p(13, 4)); path.addLine(to: p(22, 11.5))
        path.addLine(to: p(22, 21)); path.addQuadCurve(to: p(20.5, 22.5), control: p(22, 22.5))
        path.addLine(to: p(16, 22.5)); path.addLine(to: p(16, 16)); path.addQuadCurve(to: p(14.5, 14.5), control: p(16, 14.5))
        path.addLine(to: p(11.5, 14.5)); path.addQuadCurve(to: p(10, 16), control: p(10, 14.5)); path.addLine(to: p(10, 22.5))
        path.addLine(to: p(5.5, 22.5)); path.addQuadCurve(to: p(4, 21), control: p(4, 22.5)); path.closeSubpath()
        return path
    }
}

/// Selly's icon (Figma 3256:388): a simple cart with two eyes; filled = solid cart, white eyes.
struct SellyCartIcon: View {
    let filled: Bool
    var ink = Color(fixed: 0x0B1020)
    /// The eyes when filled (white on the ink cart; the bar's colour at night, when the ink is white).
    var eyeColor: Color = .white

    var body: some View {
        Canvas { context, size in
            let s = size.width / 30
            func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x * s, y: y * s) }
            var basket = Path()
            basket.move(to: p(2.5, 3.5)); basket.addLine(to: p(6, 3.5)); basket.addLine(to: p(8.6, 17.2))
            basket.addQuadCurve(to: p(10.6, 18.8), control: p(8.9, 18.8)); basket.addLine(to: p(23, 18.8))
            basket.addQuadCurve(to: p(24.95, 17.25), control: p(24.6, 18.8)); basket.addLine(to: p(27, 8)); basket.addLine(to: p(7.2, 8))
            let line = StrokeStyle(lineWidth: 2.2 * s, lineCap: .round, lineJoin: .round)
            if filled {
                var body = Path()
                body.move(to: p(7.2, 8)); body.addLine(to: p(27, 8)); body.addLine(to: p(24.95, 17.25))
                body.addQuadCurve(to: p(23, 18.8), control: p(24.6, 18.8)); body.addLine(to: p(10.6, 18.8))
                body.addQuadCurve(to: p(8.6, 17.2), control: p(8.9, 18.8)); body.closeSubpath()
                context.fill(body, with: .color(ink))
            }
            context.stroke(basket, with: .color(ink), style: line)
            let eye = filled ? eyeColor : ink
            for x in [14.2, 19.4] {
                context.fill(Path(ellipseIn: CGRect(x: (x - 1.25) * s, y: (12.6 - 1.7) * s, width: 2.5 * s, height: 3.4 * s)), with: .color(eye))
            }
            for x in [11.5, 21.5] {
                let wheel = Path(ellipseIn: CGRect(x: (x - 2) * s, y: (23.6 - 2) * s, width: 4 * s, height: 4 * s))
                if filled { context.fill(wheel, with: .color(ink)) } else { context.stroke(wheel, with: .color(ink), lineWidth: 2 * s) }
            }
        }
    }
}

/// The old bar (before Nav v2), kept for the design screenshots only.
struct CSTabBarV1: View {

    let current: MainTab
    let select: (MainTab) -> Void
    @ObservedObject private var menu = CreateMenuState.shared

    /// On the Create tab: Home is lit on the start screen (no mode), Create once a mode is picked.
    private func lit(_ item: MainTab) -> Bool {
        switch item {
        case .home: return current == .create && !menu.modeChosen
        case .create: return current == .create && menu.modeChosen
        default: return item == current
        }
    }

    var body: some View {
        HStack(spacing: 0) {
            ForEach(MainTab.barTabs, id: \.self) { item in
                let isActive = lit(item)
                Button {
                    // 2 Dec (PO): Create again while on Create opens the "Create with" menu.
                    if item == .create && current == .create { CreateMenuState.shared.showMenu = true }
                    if item == .home { CreateMenuState.shared.goHome() }
                    select(item)
                } label: {
                    // Icons on one line for every tab (Figma 3012:31: top-aligned, 5 pt down), so the two-line
                    // "Shop / boards" label does not push its icon up.
                    VStack(spacing: 2) {
                        Image(item.image)
                            .renderingMode(.template)
                            .resizable()
                            .interpolation(.high)
                            .frame(width: 24, height: 24)
                            .foregroundStyle(isActive ? CS.accent : CS.wiInk)
                        Text(item == .match ? item.title : L10n.tr(item.title))   // "Match" is a name, not translated
                            .font(CS.inter(11, isActive ? .bold : .medium))
                            .foregroundStyle(isActive ? CS.accent : CS.wiSecondary)
                            .lineLimit(2)
                            .lineSpacing(-2)
                            .minimumScaleFactor(0.8)
                            .multilineTextAlignment(.center)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.top, 5)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                    // 28 Oct (PO, "bubbly"): the active tab sits in a soft blue bubble.
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(isActive ? CS.accentSoft : .clear, in: Capsule())
                    .padding(.vertical, 4)
                    .padding(.horizontal, 4)
                    .contentShape(Rectangle())
                    .animation(.spring(response: 0.3, dampingFraction: 0.75), value: isActive)
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(isActive ? .isSelected : [])
                .accessibilityIdentifier("tab_\(item.rawValue)")
            }
        }
        .padding(.horizontal, 4)
        .frame(height: 68)        // floating capsule just above the home indicator
        .background(CS.wiPage, in: Capsule())
        .overlay(Capsule().stroke(CS.wiBorder, lineWidth: 1))
        .shadow(color: Color(fixed: 0x0D1433, opacity: 0.10), radius: 16, x: 0, y: 8)
        .padding(.horizontal, 16)
        .padding(.bottom, 2)
    }
}
