import SwiftUI

/// The tabs. 2 Dec (PO, Figma "📱 Diseño nuevo · 2 dic"): the bar shows Create · Edits · Match · Profile;
/// 3 Dec (PO): plus Home in the middle (between Edits and Match), back to the start screen (Selly, no mode).
/// Shop board and Plan left the bar (they live in the Create menu as Shop board / Week Plan) but stay
/// reachable by code (routes, reminders, guides), so they keep their cases.
enum MainTab: String, CaseIterable, Hashable {
    case create, edits, home, match, shopBoard, batch, plan, you, tools

    /// 13 Dec (PO, Figma Nav v2 3256:121/282/316, like ChatGPT): three buttons -- Home (the start screen),
    /// Selly in the middle (the chat, before "Match") and All tools (every function). Create, Edits, Plan, Shop
    /// board and Profile are reached from All tools (Profile also from Home's top button and the ⚙).
    /// 17 Dec (PO): Selly on the left, Home in the middle, tools on the right.
    /// 22 Dec (PO, Home v3): Home · Videos (Edits) · Plan · Tools, with their names; Selly opens from Home's "Ask Selly".
    /// 27 Dec (PO: "dividir en un botón Batch y un botón para Plan"): Batch makes the videos, Plan puts them on their days.
    static let barTabs: [MainTab] = [.home, .edits, .batch, .plan, .tools]

    var title: String {
        switch self {
        case .create: return "Create"
        case .edits: return "Edits"
        case .home: return "Home"
        case .match: return "Match"
        case .shopBoard: return "Shop\nboards"     // two lines under the icon (PO 12 Nov)
        case .batch: return "Batch"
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
        case .batch: return "WITabEdits"
        case .plan: return "WITabPlan"
        case .you: return "WITabProfile"
        case .tools: return "WITabCreate"
        }
    }
}

/// Selly AI PRO (the chat): nobody has access yet (PO 24 Dec). Turning this on opens it again.
enum SellyPro { static let open = false }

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
    @State private var sellyLocked = false

    struct ReadyRoute: Identifiable { let id: String }

    init(initialTab: MainTab = .create) {
        _tab = State(initialValue: initialTab)
    }

    /// The screen of each tab (apart from `body`, so the compiler can follow it).
    private var screens: some View {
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
            case .batch:
                PlanComposerView(kind: .manyClips, onClose: {}, onCreate: { job in
                    BatchDraft.entries = []
                    CreateMenuState.shared.start(job)
                    select(.create)
                }, tabBar: select)
            case .plan:
                PlanView(selectTab: select)
            case .you:
                YouView(selectTab: select)
            case .tools:
                AllToolsView(selectTab: select)
            }
        }
        .onChange(of: tab, initial: true) { _, now in StatusBarInk.homeTabShown = now == .create || now == .home }
        .planWhichDay($planWeek.askDay)
    }

    var body: some View {
        screens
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
                        // Made in Plan: Week Plan opens, with these first in "Ready to post".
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
            if destination == .thisWeek || destination == .planWeek { openReady = nil }
            if [.edits, .plan, .planWeek, .thisWeek].contains(destination) {
                // A turn later: the screens that listen (an editor to close) hear it first.
                DispatchQueue.main.async { router.pending = nil }
            }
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
        .alert(L10n.tr("Selly AI PRO is not available yet"), isPresented: $sellyLocked) {
            Button(L10n.tr("OK"), role: .cancel) {}
        } message: { Text(L10n.tr("We will tell you when it opens.")) }
    }

    private func select(_ next: MainTab) {
        if next != .create { CreateMenuState.shared.cameFromTools = false }
        // 24 Dec (PO): Selly AI PRO is locked for everybody for now.
        if next == .match, !SellyPro.open { sellyLocked = true; return }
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

/// Bottom bar, Home v3 (PO 22 Dec): a floating white capsule with four buttons and their names -- Home, Videos, Plan and
/// Tools. The picked one is blue on a soft blue pill.
struct CSTabBar: View {
    let current: MainTab
    let select: (MainTab) -> Void
    @ObservedObject private var menu = CreateMenuState.shared
    @ObservedObject private var sun = SunClock.shared
    /// Night only on Selly and Tools (they go dark after sunset); Home, Videos and Plan are always light.
    static func dark(current: MainTab, night: Bool) -> Bool { night && [.match, .tools].contains(current) }

    /// Home is lit on the start screen and on Selly (opened from Home); a tool's screen, Shop board and Profile
    /// belong to Tools.
    static func lit(_ item: MainTab, current: MainTab, modeChosen: Bool) -> Bool {
        let owner: MainTab
        switch current {
        case .create: owner = modeChosen ? .tools : .home
        case .home, .match: owner = .home
        case .edits, .batch, .plan: owner = current
        case .shopBoard, .you, .tools: owner = .tools
        }
        return item == owner
    }
    static func title(_ item: MainTab) -> String {
        switch item {
        case .edits: return "Edits"       // PO 24 Dec (was "Videos")
        case .tools: return "Tools"
        default: return item.title
        }
    }

    var body: some View {
        let dark = Self.dark(current: current, night: sun.isNight)
        HStack(spacing: 0) {
            ForEach(MainTab.barTabs, id: \.self) { item in
                let isActive = Self.lit(item, current: current, modeChosen: menu.modeChosen)
                Button {
                    if item == .home { CreateMenuState.shared.goHome() }
                    select(item)
                } label: {
                    VStack(spacing: 3) {
                        NavIcon(tab: item).frame(width: 22, height: 22)
                        Text(L10n.tr(Self.title(item))).font(CS.jakarta(10.5, isActive ? .bold : .semibold))
                            .lineLimit(1).minimumScaleFactor(0.7)
                    }
                    .foregroundStyle(isActive ? (dark ? Color.white : Color(fixed: 0x1B46FA)) : Color(fixed: dark ? 0xAAAAB4 : 0x0B1020))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(isActive ? Color(fixed: dark ? 0x2C2C36 : 0xE8EEFF) : .clear, in: Capsule())
                    .contentShape(Capsule())
                    .animation(.spring(response: 0.3, dampingFraction: 0.75), value: isActive)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(L10n.tr(Self.title(item)))
                .accessibilityAddTraits(isActive ? .isSelected : [])
                .accessibilityIdentifier("tab_\(item.rawValue)")
            }
        }
        .padding(6)
        .frame(maxWidth: 366).frame(height: 66)
        .background(Color(fixed: dark ? 0x16161C : 0xFFFFFF), in: Capsule())
        .overlay(Capsule().stroke(Color(fixed: dark ? 0x26262E : 0xEAEEF6), lineWidth: 1))
        .shadow(color: Color(fixed: 0x14235A, opacity: 0.14), radius: 12, x: 0, y: 8)
        .frame(maxWidth: .infinity)
        .padding(.bottom, 2)
    }
}

/// The four bar icons (24-pt line drawings, 2 pt, round ends), in the text's colour.
struct NavIcon: View {
    let tab: MainTab

    static func path(_ tab: MainTab) -> Path {
        var p = Path()
        func line(_ points: [(CGFloat, CGFloat)], close: Bool = false) {
            p.move(to: CGPoint(x: points[0].0, y: points[0].1))
            for q in points.dropFirst() { p.addLine(to: CGPoint(x: q.0, y: q.1)) }
            if close { p.closeSubpath() }
        }
        switch tab {
        case .home:
            line([(3, 10.5), (12, 3), (21, 10.5), (21, 21), (15, 21), (15, 15), (9, 15), (9, 21), (3, 21)], close: true)
        case .edits:
            p.addRoundedRect(in: CGRect(x: 3, y: 4, width: 18, height: 16), cornerSize: CGSize(width: 4, height: 4))
            line([(10, 9), (15, 12), (10, 15)], close: true)
        case .batch:
            // Two videos, one behind the other.
            p.addRoundedRect(in: CGRect(x: 3, y: 8, width: 14, height: 12), cornerSize: CGSize(width: 3.5, height: 3.5))
            line([(8.6, 11.6), (12.4, 14), (8.6, 16.4)], close: true)
            p.move(to: CGPoint(x: 7, y: 4)); p.addLine(to: CGPoint(x: 17.5, y: 4))
            p.addQuadCurve(to: CGPoint(x: 21, y: 7.5), control: CGPoint(x: 21, y: 4)); p.addLine(to: CGPoint(x: 21, y: 16))
        case .plan:
            p.addRoundedRect(in: CGRect(x: 3, y: 5, width: 18, height: 16), cornerSize: CGSize(width: 3, height: 3))
            line([(3, 10), (21, 10)]); line([(8, 3), (8, 7)]); line([(16, 3), (16, 7)])
        default:
            for (x, y) in [(7, 7), (17, 7), (7, 17), (17, 17)] as [(CGFloat, CGFloat)] {
                p.addEllipse(in: CGRect(x: x - 3.5, y: y - 3.5, width: 7, height: 7))
            }
        }
        return p
    }

    var body: some View {
        Self.path(tab).stroke(style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
            .frame(width: 24, height: 24).scaleEffect(22.0 / 24)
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
