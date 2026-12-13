import SwiftUI

/// All tools (PO 13 Dec 2026, Figma Nav v2 3256:316): every function in cards, two per row, like ChatGPT's grid.
/// Each card opens exactly what it opened before (the Create menu modes, Edits, My kit); the ⚙ opens Profile.
struct AllToolsView: View {
    let selectTab: (MainTab) -> Void
    @ObservedObject private var menu = CreateMenuState.shared
    @State private var showKit = false
    @State private var voiceOverSoon = false

    enum Tool: String, CaseIterable, Identifiable {
        case cleanCut, edits, broll, batchPlan, split, greenScreen, salesMix, shopBoard, myKit, voiceover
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
        var tint: Color {
            switch self {
            case .edits: return Color(fixed: 0xEDF2FA)
            case .myKit: return Color(fixed: 0xF2EDFF)
            default: return mode?.cardTint ?? Color(fixed: 0xEDF2FA)
            }
        }
    }

    var body: some View {
        ZStack {
            Color(fixed: 0xF7F8FB).ignoresSafeArea()
            ProductShapes(color: CS.accent.opacity(0.06)).ignoresSafeArea()
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    HStack {
                        Text(L10n.tr("All tools")).font(CS.jakarta(28, .heavy)).foregroundStyle(CS.wiInk)
                        Spacer()
                        Button { selectTab(.you) } label: {
                            Image(systemName: "gearshape").font(.system(size: 19, weight: .semibold)).foregroundStyle(CS.wiInk)
                                .frame(width: 44, height: 44)
                                .background(Circle().fill(.white))
                                .overlay(Circle().stroke(Color(fixed: 0xE6E9EF), lineWidth: 1))
                        }
                        .accessibilityLabel(L10n.tr("Profile"))
                        .accessibilityIdentifier("toolsProfile")
                    }
                    .padding(.top, 14).padding(.bottom, 16)
                    LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                        ForEach(Tool.allCases) { tool in card(tool) }
                    }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 20)
            }
        }
        .safeAreaInset(edge: .bottom) { CSTabBar(current: .tools, select: selectTab) }
        .fullScreenCover(isPresented: $showKit) { MyKitPage(back: { showKit = false }) }
        .alert(L10n.tr("Voiceover"), isPresented: $voiceOverSoon) {
            Button(L10n.tr("OK"), role: .cancel) {}
        } message: {
            Text(L10n.tr("Coming soon. For now you can record a voice over inside the editor of any cut."))
        }
    }

    /// Figma 3256:316: 171 × 116, radius 24, white, 1 pt #E6E9EF; title ExtraBold 16, line Medium 11, a 30 pt colour
    /// square (the mode's colour in Create with) and its tag.
    private func card(_ tool: Tool) -> some View {
        let soon = tool == .voiceover
        return Button { open(tool) } label: {
            VStack(alignment: .leading, spacing: 4) {
                Text(L10n.tr(tool.title)).font(CS.jakarta(16, .heavy)).foregroundStyle(CS.wiInk)
                Text(L10n.tr(tool.phrase)).font(CS.jakarta(11, .medium)).foregroundStyle(CS.wiSecondary)
                    .lineLimit(2).fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 6)
                HStack {
                    RoundedRectangle(cornerRadius: 9).fill(tool.tint).frame(width: 30, height: 30)
                    Spacer()
                    if let tag = tool.tag {
                        Text(L10n.tr(tag)).font(CS.jakarta(9, .heavy))
                            .foregroundStyle(soon ? CS.wiSecondary : .white)
                            .padding(.horizontal, 7).frame(height: 18)
                            .background(Capsule().fill(soon ? Color(fixed: 0xEDEFF5) : CS.accent))
                    }
                }
            }
            .padding(16)
            .frame(maxWidth: .infinity, minHeight: 116, alignment: .topLeading)
            .background(RoundedRectangle(cornerRadius: 24).fill(.white))
            .overlay(RoundedRectangle(cornerRadius: 24).stroke(Color(fixed: 0xE6E9EF), lineWidth: 1))
            .opacity(soon ? 0.55 : 1)
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("tool_\(tool.rawValue)")
    }

    private func open(_ tool: Tool) {
        CutSellDiagnostics.log("tools_open", ["tool": tool.rawValue])
        switch tool {
        case .edits: selectTab(.edits)
        case .myKit: showKit = true
        case .voiceover: voiceOverSoon = true
        default:
            guard let mode = tool.mode else { return }
            menu.mode = mode
            menu.modeChosen = true
            if mode == .greenScreen { menu.openGreenScreen = true }   // the card opens its camera, as in Create with
            selectTab(.create)
        }
    }
}
