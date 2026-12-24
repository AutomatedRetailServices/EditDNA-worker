import SwiftUI

/// 24 Dec (PO): Sales Mix is off everywhere in the app. Its screens and its engine stay, so turning this on brings it
/// back as it was; the ones she already made keep showing in her videos.
enum SalesMixFeature { static let visible = false }

/// 24 Dec (PO: "vamos a sacarlo de todas las pantallas hasta nuevo aviso"): Split screen is off everywhere (Tools, the
/// Create menu, the camera). Its screens stay, so turning this on brings it back. Cutting a clip ("Split" in the
/// editor) is another thing and stays.
enum SplitScreenFeature { static let visible = false }

/// All tools (PO 13 Dec 2026, Figma Nav v2 3256:316): every function in cards, two per row, like ChatGPT's grid.
/// Each card opens exactly what it opened before (the Create menu modes, Edits, My kit); the ⚙ opens Profile.
struct AllToolsView: View {
    let selectTab: (MainTab) -> Void
    var batchMenuAtStart: NewVideoKind?
    @ObservedObject private var menu = CreateMenuState.shared
    @State private var showKit = false
    @State private var voiceOverSoon = false
    @State private var batchMenu = false
    @State private var newVideoMenu = false

    enum Tool: String, CaseIterable, Identifiable {
        case cleanCut, edits, broll, batchPlan, split, greenScreen, salesMix, shopBoard, myKit, voiceover
        static let allCases: [Tool] = [.cleanCut, .edits, .broll, .batchPlan, .split, .greenScreen, .salesMix, .shopBoard, .myKit, .voiceover]
            .filter { ($0 != .salesMix || SalesMixFeature.visible) && ($0 != .split || SplitScreenFeature.visible) }
        var id: String { rawValue }

        var mode: CreateWithMode? {
            switch self {
            case .cleanCut: return .create
            case .broll: return .broll
            case .batchPlan: return .weekPlan
            case .split: return .clon
            case .greenScreen: return .greenScreen
            case .salesMix: return .salesMix
            case .shopBoard: return .shopBoard
            case .voiceover: return .voiceover
            case .edits, .myKit: return nil
            }
        }
        var title: String {
            switch self {
            case .edits: return "Edits"
            case .myKit: return "My kit"
            default: return mode?.title ?? ""
            }
        }
        var phrase: String {
            switch self {
            case .edits: return "Your videos: ready and in progress"
            case .myKit: return "Your styles, logo, sounds"
            default: return mode?.phrase ?? ""
            }
        }
        var tag: String? { self == .cleanCut ? "START HERE" : mode?.tag }
        /// Figma 3274:2: the colour icon of the card (Assets "Tools/Tool_<name>").
        var icon: String { "Tool_" + rawValue }
        var tint: Color {
            switch self {
            case .edits: return Color(fixed: 0xEDF2FA)
            case .myKit: return Color(fixed: 0xF2EDFF)
            default: return mode?.cardTint ?? Color(fixed: 0xEDF2FA)
            }
        }
    }

    @State private var search = ""
    @FocusState private var searching: Bool
    @ObservedObject private var sun = SunClock.shared

    /// The cards that match what she types (by name, English or Spanish).
    static func matching(_ text: String) -> [Tool] {
        let q = text.trimmingCharacters(in: .whitespaces).lowercased()
        guard !q.isEmpty else { return Tool.allCases }
        return Tool.allCases.filter { $0.title.lowercased().contains(q) || L10n.tr($0.title).lowercased().contains(q) }
    }

    /// 16 Dec (PO: "mira el menú de ChatGPT, adáptalo así de simple", Figma 3274:2 / 3274:90): plain cards with the
    /// name and a small colour icon, the ⚙ at the top, a search box at the bottom; light by day, black by night.
    var body: some View {
        let night = sun.isNight
        ZStack {
            ToolPalette.background(night).ignoresSafeArea()
            ScrollView {
                VStack(spacing: 0) {
                    HStack {
                        Spacer()
                        Button { selectTab(.you) } label: {
                            Image(systemName: "gearshape").font(.system(size: 19, weight: .regular))
                                .foregroundStyle(night ? Color.white : Color(fixed: 0x111111))
                                .frame(width: 44, height: 44)
                                .background(Circle().fill(ToolPalette.card(night)))
                                .overlay(Circle().stroke(ToolPalette.edge(night), lineWidth: 1))
                        }
                        .accessibilityLabel(L10n.tr("Profile"))
                        .accessibilityIdentifier("toolsProfile")
                    }
                    .padding(.top, 6).padding(.bottom, 16)
                    LazyVGrid(columns: [GridItem(.flexible(), spacing: 18), GridItem(.flexible(), spacing: 18)], spacing: 18) {
                        ForEach(Self.matching(search)) { tool in
                            ToolCard(title: tool.title, icon: tool.icon, night: night, soon: tool == .voiceover) { open(tool) }
                                .accessibilityIdentifier("tool_\(tool.rawValue)")
                        }
                    }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 90)
            }
            .scrollDismissesKeyboard(.immediately)
        }
        .safeAreaInset(edge: .bottom) {
            VStack(spacing: 14) {
                HStack(spacing: 10) {
                    Image(systemName: "magnifyingglass").font(.system(size: 19, weight: .semibold))
                        .foregroundStyle(night ? Color.white : Color(fixed: 0x111111))
                    TextField(L10n.tr("Search"), text: $search)
                        .font(.system(size: 17)).foregroundStyle(night ? Color.white : Color(fixed: 0x0D0D0D))
                        .focused($searching).submitLabel(.search)
                        .accessibilityIdentifier("toolsSearch")
                    if !search.isEmpty {
                        Button { search = "" } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(Color(fixed: 0x9A9AA0)) }
                    }
                }
                .padding(.horizontal, 16).frame(height: 48)
                .background(Capsule().fill(ToolPalette.card(night)))
                .overlay(Capsule().stroke(ToolPalette.edge(night), lineWidth: 1))
                .padding(.horizontal, 20)
                if !searching { CSTabBar(current: .tools, select: selectTab) }
            }
        }
        .overlay {
            GeometryReader { geo in
                NewVideoSheet(isOpen: $batchMenu, safeBottom: geo.safeAreaInsets.bottom, batch: true, batchKind: batchMenuAtStart ?? .manyClips) { kind in
                    menu.batchPick = kind
                    selectTab(.create)
                }
                .frame(width: geo.size.width, height: geo.size.height + geo.safeAreaInsets.top + geo.safeAreaInsets.bottom)
                .ignoresSafeArea()
                NewVideoSheet(isOpen: $newVideoMenu, safeBottom: geo.safeAreaInsets.bottom) { launch(.newVideo($0)) }
                    .frame(width: geo.size.width, height: geo.size.height + geo.safeAreaInsets.top + geo.safeAreaInsets.bottom)
                    .ignoresSafeArea()
            }
        }
        .onAppear { if batchMenuAtStart != nil { batchMenu = true } }
        .fullScreenCover(isPresented: $showKit) { MyKitPage(back: { showKit = false }) }
        .alert(L10n.tr("Voiceover"), isPresented: $voiceOverSoon) {
            Button(L10n.tr("OK"), role: .cancel) {}
        } message: {
            Text(L10n.tr("Coming soon. For now you can record a voice over inside the editor of any cut."))
        }
    }

    private func open(_ tool: Tool) {
        CutSellDiagnostics.log("tools_open", ["tool": tool.rawValue])
        switch tool {
        case .edits: selectTab(.edits)
        case .myKit: showKit = true
        case .voiceover: voiceOverSoon = true
        case .batchPlan: searching = false; batchMenu = true
        case .cleanCut: searching = false; newVideoMenu = true        // the same "New video" sheet as Home
        case .broll: launch(.newVideo(.broll))                        // the product, then the camera
        case .greenScreen: launch(.greenScreen)
        case .split: launch(.split)
        case .shopBoard: searching = false; selectTab(.shopBoard)
        default:
            guard let mode = tool.mode else { return }
            menu.mode = mode
            menu.modeChosen = true
            selectTab(.create)
        }
    }

    /// Straight into the tool (PO 24 Dec): Home's flow runs it, without showing a second home first.
    private func launch(_ pick: CreateMenuState.ToolLaunch) {
        searching = false
        menu.toolPick = pick
        selectTab(.create)
    }
}


/// The ChatGPT-like look of the tool cards (PO 16 Dec, Figma 3274:2 day / 3274:90 night).
enum ToolPalette {
    static func background(_ night: Bool) -> Color { Color(fixed: night ? 0x0D0D0F : 0xF9F9F9) }
    static func card(_ night: Bool) -> Color { night ? Color(fixed: 0x1C1C22) : .white }
    static func edge(_ night: Bool) -> Color { Color(fixed: night ? 0x2C2C34 : 0xE8E8E8) }
    static func ink(_ night: Bool) -> Color { night ? .white : Color(fixed: 0x0D0D0D) }
}

/// A tool card: the name (SF Pro 17) and a 26-pt colour icon under it, 112 pt high, radius 24, a 1-pt edge.
struct ToolCard: View {
    let title: String
    let icon: String
    let night: Bool
    var soon = false
    var selected = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 0) {
                Text(L10n.tr(title)).font(.system(size: 17)).foregroundStyle(ToolPalette.ink(night))
                    .lineLimit(1).minimumScaleFactor(0.8)
                Spacer(minLength: 8)
                HStack {
                    Image(icon).resizable().scaledToFit().frame(width: 26, height: 26)
                    Spacer()
                    if soon {
                        Text(L10n.tr("SOON")).font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(Color(fixed: night ? 0xAAAAB4 : 0x8A8F9C))
                    }
                }
            }
            .padding(.horizontal, 20).padding(.top, 22).padding(.bottom, 18)
            .frame(maxWidth: .infinity, minHeight: 112, maxHeight: 112, alignment: .topLeading)
            .background(RoundedRectangle(cornerRadius: 24, style: .continuous).fill(ToolPalette.card(night)))
            .overlay(RoundedRectangle(cornerRadius: 24, style: .continuous)
                .stroke(selected ? CS.accent : ToolPalette.edge(night), lineWidth: selected ? 2 : 1))
            .shadow(color: .black.opacity(night ? 0 : 0.04), radius: 5, y: 3)
            .opacity(soon ? 0.55 : 1)
        }
        .buttonStyle(.plain)
    }
}
