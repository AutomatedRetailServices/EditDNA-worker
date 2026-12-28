import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Editor v5 panels (Figma 04_Editor · "Editor v5 · Paneles")
//
// Every panel has the same shape: a card above the toolbar and under the timeline, with a title,
// a grey subtitle and ✓ (or X) to close. When a panel is tall the video gets smaller so the
// timeline stays in view; a panel never covers the rows.

/// The tornasol gradient of the brand (#19E6FF → #1769FF → #7C3AED → #FF21D7).
enum Tornasol {
    static let colors = [Color(hex: 0x19E6FF), Color(hex: 0x1769FF), Color(hex: 0x1B46FA), Color(hex: 0xFF21D7)]
    static let horizontal = LinearGradient(colors: colors, startPoint: .leading, endPoint: .trailing)
    static func horizontal(opacity: Double) -> LinearGradient {
        LinearGradient(colors: colors.map { $0.opacity(opacity) }, startPoint: .leading, endPoint: .trailing)
    }
    static let angular = AngularGradient(colors: colors + [colors[0]], center: .center)
}

enum EditorPanelKind: Equatable {
    case overlayAdd
    case overlay(String)
    case volume
    case speed
    case voice(String)
    case sound(String)
    case audio
    /// Green screen (6 Dec, Figma 3201:885): Off / Your photo / Color.
    case background
    /// Duplícate con Selly (10 Dec, Figma 3234:219): "Your copies".
    case copies
    /// Editor v6.1 (PO 19 Dec, Figma 3308:513): Brightness, Contrast, Saturation, Warmth, Vignette of the whole video.
    case adjust

    /// Card height (Figma); the video gets smaller by this much.
    func height(isVideoOverlay: Bool = true) -> CGFloat {
        switch self {
        case .overlayAdd: return 112
        case .overlay: return isVideoOverlay ? 226 : 214
        case .volume: return 222   // + This part / Whole video (Figma 27b)
        case .speed: return 156   // + This part / Whole video (Figma 28b)
        case .voice: return 176   // Figma 1128:272
        case .sound: return 124
        case .audio: return 230
        case .background: return 250
        case .copies: return 244
        case .adjust: return 330
        }
    }
}

/// The card every panel uses.
struct PanelCardV5<Accessory: View, Content: View>: View {
    let title: String
    var subtitle: String = ""
    var closeIsCheck = true
    let onClose: () -> Void
    @ViewBuilder var accessory: () -> Accessory
    @ViewBuilder var content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .center, spacing: 8) {
                Text(L10n.tr(title)).font(.system(size: 17, weight: .semibold)).foregroundStyle(CS.textPrimaryF).lineLimit(1)
                if !subtitle.isEmpty {
                    Text(L10n.tr(subtitle)).font(.system(size: 14)).foregroundStyle(CS.textSecondaryF).lineLimit(1).minimumScaleFactor(0.8)
                }
                Spacer(minLength: 4)
                accessory()
                Button(action: onClose) {
                    Image(closeIsCheck ? "Ed5CloseCheck" : "Ed5CloseX").renderingMode(.template).resizable().foregroundStyle(closeIsCheck ? CS.accent : CS.wiInk).frame(width: 22, height: 22)
                        .frame(width: 34, height: 34).contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(closeIsCheck ? "Done" : "Close")
                .accessibilityIdentifier("panelClose")
            }
            .padding(.leading, 15).padding(.trailing, 8).padding(.top, 8)
            content()
                .padding(.horizontal, 15)
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(CS.wiPage, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 20, style: .continuous).stroke(Color(hex: 0x19345F), lineWidth: 1))
        .padding(.horizontal, 16)
    }
}

extension PanelCardV5 where Accessory == EmptyView {
    init(title: String, subtitle: String = "", closeIsCheck: Bool = true, onClose: @escaping () -> Void,
         @ViewBuilder content: @escaping () -> Content) {
        self.title = title; self.subtitle = subtitle; self.closeIsCheck = closeIsCheck; self.onClose = onClose
        self.accessory = { EmptyView() }; self.content = content
    }
}

/// Dark rounded pill button (Mute, Clean up voice, Record again…); blue when on.
struct PillButtonV5: View {
    let title: String
    let systemImage: String
    var isOn = false
    var destructive = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: systemImage).font(.system(size: 14, weight: .semibold))
                Text(L10n.tr(title)).font(.system(size: 15, weight: .medium)).lineLimit(1).fixedSize(horizontal: true, vertical: false)
            }
            .foregroundStyle(destructive ? Color(hex: 0xFF4D6D) : (isOn ? Color(fixed: 0xFFFFFF) : CS.wiInk))
            .padding(.horizontal, 14)
            .frame(height: 36)
            .background(isOn ? Color(hex: 0x1B46FA) : Color(hex: 0x0A1326), in: RoundedRectangle(cornerRadius: 18))
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(isOn ? .isSelected : [])
    }
}

/// Slider whose dot sits exactly at the % shown (0...maximum); cyan → magenta fill, white dot.
struct GradientSliderV5: View {
    @Binding var value: Double
    let maximum: Double
    let onCommit: () -> Void
    static let knob: CGFloat = 24

    var body: some View {
        GeometryReader { proxy in
            let width = proxy.size.width
            let usable = max(1, width - Self.knob)
            let center = Self.knob / 2 + usable * CGFloat(min(max(0, value / maximum), 1))
            ZStack(alignment: .leading) {
                Capsule().fill(Color(fixed: 0xD5DAE3)).frame(height: 4).padding(.horizontal, Self.knob / 2)
                Capsule().fill(LinearGradient(colors: [CS.accent, CS.accent],
                                              startPoint: .leading, endPoint: .trailing))
                    .frame(width: max(0, center - Self.knob / 2), height: 4)
                    .offset(x: Self.knob / 2)
                Circle().fill(Color(fixed: 0xFFFFFF)).frame(width: Self.knob, height: Self.knob).overlay(Circle().stroke(CS.accent, lineWidth: 2))
                    .shadow(color: .black.opacity(0.35), radius: 2, y: 1)
                    .offset(x: center - Self.knob / 2)
            }
            .frame(height: proxy.size.height)
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0)
                .onChanged { drag in
                    let fraction = Double(min(max(0, (drag.location.x - Self.knob / 2) / usable), 1))
                    var result = (fraction * maximum * 100).rounded() / 100
                    if abs(result - 1) < 0.03 { result = 1 }
                    value = result
                }
                .onEnded { _ in onCommit() })
        }
        .frame(height: 30)
        .accessibilityElement()
        .accessibilityLabel(L10n.tr("Volume"))
        .accessibilityValue("\(Int((value * 100).rounded()))%")
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment: value = min(maximum, value + 0.05)
            case .decrement: value = max(0, value - 0.05)
            @unknown default: break
            }
            onCommit()
        }
        .accessibilityIdentifier("volumeSlider")
    }
}

// MARK: Overlay · add (Figma 1119:670)

struct OverlayAddPanelV5: View {
    let onPhoto: () -> Void
    let onVideo: () -> Void
    /// Green screen (6 Dec): the Background panel.
    var onBackground: (() -> Void)?
    let onClose: () -> Void

    var body: some View {
        PanelCardV5(title: "Add overlay", subtitle: "From your Photos", closeIsCheck: false, onClose: onClose) {
            HStack(spacing: 16) {
                choice("Photo", icon: "Ed5Photo", action: onPhoto).accessibilityIdentifier("overlayAddPhoto")
                choice("Video", icon: "Ed5Video", action: onVideo).accessibilityIdentifier("overlayAddVideo")
                if let onBackground {
                    choice("Background", icon: "Ed5Photo", action: onBackground).accessibilityIdentifier("overlayAddBackground")
                }
            }
            .padding(.top, 6)
        }
        .frame(height: EditorPanelKind.overlayAdd.height())
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("overlayAddPanel")
    }

    private func choice(_ title: String, icon: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(icon).resizable().frame(width: 26, height: 26)
                Text(L10n.tr(title)).font(.system(size: 16, weight: .semibold)).foregroundStyle(CS.textPrimaryF)
            }
            .frame(maxWidth: .infinity).frame(height: 52)
            .background(Color(hex: 0x0A1326), in: RoundedRectangle(cornerRadius: 14))
        }
        .buttonStyle(.plain)
    }
}

// MARK: Overlay · selected (Figma 1124:1191 · 1124:1590)

struct OverlayPanelV5: View {
    @ObservedObject var model: DraftEditorViewModel
    let overlayID: String
    let onClose: () -> Void

    private var item: OverlayOnScreen? { model.overlaysOnScreen.first { $0.id == overlayID } }
    private var style: OverlayStyle { model.overlayStyle(overlayID) }
    private var isVideo: Bool { item?.kind == .video }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            Rectangle().fill(Color(hex: 0x19345F)).frame(height: 1).padding(.horizontal, 15).padding(.top, 4)
            if style.graphic != nil {
                // Match graphic (Figma 3186:212): change its words; the server draws it again.
                GraphicFieldsEditor(model: model, overlayID: overlayID)
            } else if style.matte {
                // Clon in layers (Figma 3173:807): a clone stays where it was recorded.
                Text(L10n.tr("Position")).font(.system(size: 13, weight: .medium)).foregroundStyle(CS.textSecondaryF)
                    .padding(.leading, 15).padding(.top, 9)
                Text(L10n.tr("Stays where you recorded it (same spot, same size)."))
                    .font(.system(size: 12, weight: .medium)).foregroundStyle(CS.textSecondaryF)
                    .padding(.horizontal, 15).padding(.top, 6)
                    .frame(height: 68, alignment: .top)
            } else {
            Text(L10n.tr("Layout")).font(.system(size: 13, weight: .medium)).foregroundStyle(CS.textSecondaryF)
                .padding(.leading, 15).padding(.top, 9)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 10) {
                    ForEach(OverlayLayout.allCases) { layout in layoutCard(layout) }
                }
                .padding(.horizontal, 15)
            }
            .frame(height: 74)
            .padding(.top, 2)
            }
            HStack {
                Text(L10n.tr("Edge")).font(.system(size: 13, weight: .medium)).foregroundStyle(CS.textSecondaryF)
                Spacer()
                edgeSegments
            }
            .padding(.horizontal, 15).padding(.top, 10)
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .frame(height: EditorPanelKind.overlay(overlayID).height(isVideoOverlay: isVideo))
        .background(CS.wiPage, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 22, style: .continuous).stroke(Color(hex: 0x19345F), lineWidth: 1))
        .padding(.horizontal, 16)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("overlayPanel")
    }

    private var header: some View {
        HStack(alignment: .top, spacing: 0) {
            Image("Ed5Film").renderingMode(.template).resizable().frame(width: 18, height: 18).foregroundStyle(CS.accent)
                .frame(width: 30, height: 30)
                .background(CS.accentSoft, in: RoundedRectangle(cornerRadius: 8))
                .padding(.top, 4)
            VStack(alignment: .leading, spacing: 2) {
                Text(model.overlayTitle(overlayID)).font(.system(size: 16, weight: .semibold)).foregroundStyle(CS.textPrimaryF)
                Text(style.graphic != nil
                     ? L10n.tr("Graphic · \(EditorTime.minutes(item?.start ?? 0))–\(EditorTime.minutes(item?.end ?? 0))")
                     : style.matte
                     ? L10n.tr("Clon · \(EditorTime.minutes(item?.start ?? 0))–\(EditorTime.minutes(item?.end ?? 0))")
                     : L10n.tr("Overlay · \(EditorTime.minutes(item?.start ?? 0))–\(EditorTime.minutes(item?.end ?? 0))"))
                    .font(.system(size: 11.5)).foregroundStyle(CS.textSecondaryF).monospacedDigit()
            }
            .padding(.leading, 8).padding(.top, 5)
            Spacer(minLength: 4)
            if isVideo {
                roundButton(style.muted ? "Muted" : "Sound", image: "Ed5Muted",
                            systemImage: style.muted ? nil : "speaker.wave.2.fill", isOn: !style.muted) {
                    model.setOverlayStyle(id: overlayID) { $0.muted.toggle() }
                }
                .accessibilityIdentifier("overlaySound")
            }
            if !style.matte {
                roundButton("Fill", image: "Ed5Fill", isOn: style.fill) {
                    model.setOverlayStyle(id: overlayID) { $0.fill.toggle() }
                }
                .accessibilityIdentifier("overlayFill")
            }
            roundButton("Front", image: "Ed5Front", isOn: false) {
                model.bringOverlayToFront(id: overlayID)
            }
            .accessibilityIdentifier("overlayFront")
            Button(action: onClose) {
                Image("Ed5CloseCheck").renderingMode(.template).resizable().foregroundStyle(CS.accent).frame(width: 22, height: 22).frame(width: 34, height: 34)
            }
            .buttonStyle(.plain)
            .padding(.top, 4)
            .accessibilityLabel(L10n.tr("Done"))
            .accessibilityIdentifier("panelClose")
        }
        .padding(.leading, 15).padding(.trailing, 8).padding(.top, 9)
    }

    private func roundButton(_ title: String, image: String, systemImage: String? = nil, isOn: Bool,
                             action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 4) {
                ZStack {
                    Circle().fill(Color(hex: 0x0A1326))
                    if isOn { Circle().strokeBorder(CS.accent, lineWidth: 2) }
                    if let systemImage {
                        Image(systemName: systemImage).font(.system(size: 15, weight: .semibold)).foregroundStyle(CS.cyan)
                    } else {
                        Image(image).renderingMode(.template).resizable().frame(width: 20, height: 20)
                            .foregroundStyle(isOn ? CS.accent : CS.wiInk)
                    }
                }
                .frame(width: 36, height: 36)
                Text(L10n.tr(title)).font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(isOn ? CS.cyan : CS.textSecondaryF)
            }
            .frame(width: 52)
        }
        .buttonStyle(.plain)
    }

    private func layoutCard(_ layout: OverlayLayout) -> some View {
        let chosen = style.layout == layout
        return Button {
            model.setOverlayStyle(id: overlayID) { $0.layout = layout }
        } label: {
            VStack(spacing: 5) {
                LayoutMiniPhone(layout: layout)
                    .frame(width: 33.6, height: 53.76)
                    .overlay(RoundedRectangle(cornerRadius: 6.7).stroke(chosen ? CS.accent : .clear, lineWidth: 1.7))
                Text(L10n.tr(layout.title)).font(.system(size: 8.8, weight: .medium))
                    .foregroundStyle(chosen ? CS.cyan : CS.textSecondaryF).lineLimit(1).fixedSize()
            }
            .frame(width: 52)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(L10n.tr("Layout \(layout.title)"))
        .accessibilityAddTraits(chosen ? .isSelected : [])
        .accessibilityIdentifier("layout_\(layout.rawValue)")
    }

    private var edgeSegments: some View {
        HStack(spacing: 0) {
            ForEach(OverlayEdge.allCases) { edge in
                let chosen = style.edge == edge
                Button { model.setOverlayStyle(id: overlayID) { $0.edge = edge } } label: {
                    Text(L10n.tr(edge.title)).font(.system(size: 13, weight: .medium))
                        .foregroundStyle(chosen ? Color(fixed: 0xFFFFFF) : CS.textSecondaryF)
                        .frame(maxWidth: .infinity).frame(height: 28)
                        .background { if chosen { Capsule().fill(CS.accent) } }
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("edge_\(edge.rawValue)")
            }
        }
        .padding(3)
        .frame(width: 232, height: 34)
        .background(Color(hex: 0x0A1326), in: Capsule())
    }
}

/// The small phone of a layout card: grey = the video, tornasol = the overlay.
struct LayoutMiniPhone: View {
    let layout: OverlayLayout

    var body: some View {
        GeometryReader { proxy in
            let w = proxy.size.width, h = proxy.size.height
            ZStack(alignment: .topLeading) {
                Color(fixed: 0xD5DAE3)
                if let base = layout.baseRegion {
                    Color(fixed: 0xD5DAE3).frame(width: w * base.width, height: h * base.height)
                }
                if let region = layout.region {
                    CS.accent.opacity(0.55)
                        .frame(width: w * region.width, height: h * region.height)
                        .offset(x: w * region.minX, y: h * region.minY)
                } else {
                    RoundedRectangle(cornerRadius: 2.5).fill(CS.accent)
                        .frame(width: 16, height: 20.4)
                        .offset(x: 14.1, y: 6.45)
                }
            }
        }
        .background(Color(fixed: 0xE9ECF1))
        .clipShape(RoundedRectangle(cornerRadius: 6.7))
    }
}

// MARK: Volume (Figma 1119:990): the whole video, or the selected clip

struct VolumePanelV5: View {
    @ObservedObject var model: DraftEditorViewModel
    /// The selected clip (video, voice, sound or video overlay), or the whole video.
    let target: VolumeTarget
    let onThisPart: () -> Void
    let onWhole: () -> Void
    let onClose: () -> Void
    @State private var value: Double = 1

    /// "Part 0:04–0:09" (short so the time range fits next to Mute)
    private var partLabel: String {
        guard case .video(let id) = target,
              let w = EditorTracks.clipWindows(model).first(where: { $0.clipID == id }) else { return "Selected clip" }
        func t(_ s: Double) -> String { let v = Int(s.rounded()); return "\(v / 60):" + String(format: "%02d", v % 60) }
        return "Part \(t(w.start))–\(t(w.end))"
    }

    var body: some View {
        let muted = model.isMuted(target)
        PanelCardV5(title: "Volume", subtitle: target == .whole ? "Whole video" : partLabel, onClose: onClose, accessory: {
            PillButtonV5(title: muted ? "Unmute" : "Mute", systemImage: muted ? "speaker.slash.fill" : "speaker.wave.2",
                         isOn: muted) {
                model.setMuted(target, !muted)
            }
            .accessibilityIdentifier("volumeMute")
        }) {
            // PO 10 Dec (Figma 27b): "This part" / "Whole video" instead of the hint.
            ScopeChoiceV5(whole: target == .whole, onThisPart: onThisPart, onWhole: onWhole).padding(.top, 10)
            HStack(spacing: 12) {
                GradientSliderV5(value: $value, maximum: 2) { model.setVolume(target, value) }
                    .opacity(muted ? 0.45 : 1)
                Text(L10n.tr(muted ? "Muted" : "\(Int((value * 100).rounded()))%"))
                    .font(.system(size: 15, weight: .semibold)).monospacedDigit().foregroundStyle(CS.wiInk)
                    .frame(width: 58, alignment: .trailing)
                    .accessibilityIdentifier("volumePercent")
            }
            .padding(.top, 8)
            if !model.cleanKeys(for: target).isEmpty {
                CleanUpRowV5(model: model, target: target).padding(.top, 8)
            }
        }
        .frame(height: EditorPanelKind.volume.height())
        .onAppear { value = model.volume(of: target) }
        .onChange(of: target) { _, new in value = model.volume(of: new) }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("volumePanel")
    }
}

/// Clean up voice: a clear On / Off with what it does, and "Cleaning… 40%" while the server makes
/// the clean copy (the preview plays it as soon as it is ready; Off plays the original).
struct CleanUpRowV5: View {
    @ObservedObject var model: DraftEditorViewModel
    let target: VolumeTarget
    @ObservedObject private var center = CleanAudioCenter.shared

    var body: some View {
        let on = model.cleanUpOn(target)
        let keys = model.cleanKeys(for: target)
        let progress = on ? center.progress(keys, project: model.project) : nil
        let failed = on && center.failed(keys, project: model.project)
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 10) {
                Toggle(isOn: Binding(get: { on }, set: { model.setCleanUp(target, $0) })) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(L10n.tr("Clean up voice")).font(.system(size: 15, weight: .medium)).foregroundStyle(CS.wiInk)
                        Text(L10n.tr("Removes background noise from the voice"))
                            .font(.system(size: 12)).foregroundStyle(CS.textSecondaryF).lineLimit(1).minimumScaleFactor(0.8)
                    }
                }
                .toggleStyle(SwitchToggleStyle(tint: Color(hex: 0x1B46FA)))
                .accessibilityIdentifier("cleanUpToggle")
            }
            if let progress {
                HStack(spacing: 8) {
                    ProgressView(value: Double(progress), total: 100).tint(CS.cyan).frame(maxWidth: 140)
                    Text(L10n.tr("Cleaning… \(progress)%")).font(.system(size: 12, weight: .medium)).monospacedDigit()
                        .foregroundStyle(CS.textSecondaryF)
                        .accessibilityIdentifier("cleanUpProgress")
                }
            } else if failed {
                Button(L10n.tr("Couldn't clean the voice. Tap to try again.")) { center.retry(keys, project: model.project) }
                    .font(.system(size: 12, weight: .medium)).foregroundStyle(CS.cyan)
                    .accessibilityIdentifier("cleanUpRetry")
            } else if on {
                Text(L10n.tr("Playing the clean voice")).font(.system(size: 12)).foregroundStyle(CS.textMutedF)
                    .accessibilityIdentifier("cleanUpReady")
            }
        }
    }
}

// MARK: Speed (Figma 1119:1315)

struct SpeedPanelV5: View {
    @ObservedObject var model: DraftEditorViewModel
    /// PO 10 Dec: the part tapped on the timeline, or nil = the whole video (like Volume, Figma 1119:990).
    let clipID: String?
    let onThisPart: () -> Void
    let onWhole: () -> Void
    let onClose: () -> Void

    /// "Part 0:04–0:09"
    private var partLabel: String {
        guard let clipID, let w = EditorTracks.clipWindows(model).first(where: { $0.clipID == clipID }) else { return "Selected clip" }
        func t(_ s: Double) -> String { let v = Int(s.rounded()); return "\(v / 60):" + String(format: "%02d", v % 60) }
        return "Part \(t(w.start))–\(t(w.end))"
    }

    var body: some View {
        PanelCardV5(title: "Speed", subtitle: clipID == nil ? "Whole video" : partLabel, onClose: onClose) {
            ScopeChoiceV5(whole: clipID == nil, onThisPart: onThisPart, onWhole: onWhole).padding(.top, 10)
            HStack(spacing: 8) {
                ForEach(ClipSpeed.choices, id: \.self) { speed in
                    let chosen = clipID.map { model.clipSpeed($0) == speed } ?? (model.wholeVideoSpeed == speed)
                    Button {
                        if let clipID { model.setClipSpeed(clipID: clipID, speed: speed) } else { model.setWholeVideoSpeed(speed) }
                    } label: {
                        Text(ClipSpeed.label(speed)).font(.system(size: 15, weight: .medium)).foregroundStyle(chosen ? Color.white : CS.wiInk)
                            .frame(maxWidth: .infinity).frame(height: 42)
                            .background(chosen ? Color(hex: 0x1B46FA) : Color(hex: 0x0A1326), in: RoundedRectangle(cornerRadius: 12))
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(chosen ? .isSelected : [])
                    .accessibilityIdentifier("speed_\(ClipSpeed.label(speed))")
                }
            }
            .padding(.top, 10)
        }
        .frame(height: EditorPanelKind.speed.height())
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("speedPanel")
    }
}

/// PO 10 Dec (Figma 27b / 28b): two buttons, the same look as the speed buttons.
struct ScopeChoiceV5: View {
    let whole: Bool
    let onThisPart: () -> Void
    let onWhole: () -> Void

    var body: some View {
        HStack(spacing: 6) {
            option("This part", on: !whole, id: "scopeThisPart", action: onThisPart)
            option("Whole video", on: whole, id: "scopeWholeVideo", action: onWhole)
        }
    }

    private func option(_ title: String, on: Bool, id: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(L10n.tr(title)).font(.system(size: 15, weight: .medium)).foregroundStyle(on ? Color.white : CS.wiInk)
                .frame(maxWidth: .infinity).frame(height: 36)
                .background(on ? Color(hex: 0x1B46FA) : Color(hex: 0x0A1326), in: RoundedRectangle(cornerRadius: 12))
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(on ? .isSelected : [])
        .accessibilityIdentifier(id)
    }
}

// MARK: Voiceover selected (Figma 1119:1634 · Panel/Voiceover 1, node 1128:272) -- exactly the design:
// mic tile · title · time range · Lower video · Clean up · Retake · ✓ · divider · Voice slider 0/100/200 · % · Delete voiceover.

struct VoiceClipPanelV5: View {
    @ObservedObject var model: DraftEditorViewModel
    let clipID: String
    let onRecordAgain: () -> Void
    let onDelete: () -> Void
    let onClose: () -> Void
    @State private var value: Double = 1

    private var clip: AudioClipItem? { model.audioClips.first { $0.id == clipID } }
    private static let cardBG = CS.wiPage, border = Color(hex: 0x19345F), control = Color(hex: 0x0A1326)
    private static let secondary = Color(hex: 0xAFC4E8), muted = Color(hex: 0x6F86AE), error = Color(hex: 0xFF4D67)

    // White Indigo (23 Oct): the voice over keeps its approved (dark) design.
    var body: some View { voiceOverContent.environment(\.colorScheme, .light) }

    @ViewBuilder private var voiceOverContent: some View {
        let duck = clip?.duckVideo ?? false
        let clean = model.cleanUpOn(.audio(clipID))
        ZStack(alignment: .topLeading) {
            // mic tile
            RoundedRectangle(cornerRadius: 8)
                .fill(CS.accentSoft)
                .frame(width: 30, height: 30)
                .overlay(Image(systemName: "mic").font(.system(size: 15, weight: .semibold)).foregroundStyle(CS.accent))
                .offset(x: 15, y: 13)
            Text(L10n.tr(clip.map { model.title(of: $0) } ?? "Voiceover"))
                .font(.system(size: 16, weight: .semibold)).foregroundStyle(CS.textPrimaryF).lineLimit(1)
                .frame(width: 96, alignment: .leading)
                .offset(x: 53, y: 12)
            Text(range).font(.system(size: 11.5)).foregroundStyle(Self.secondary).lineLimit(1)
                .offset(x: 53, y: 32)
            action("VoPanelDuck", label: "Lower\nvideo", on: duck, id: "lowerVideoSound") {
                model.updateAudioClip(id: clipID) { $0.duckVideo.toggle() }
            }
            .offset(x: 151, y: 9)
            action("VoPanelSparkle", label: "Clean up", on: clean, id: "cleanUpToggle") {
                model.setCleanUp(.audio(clipID), !clean)
            }
            .offset(x: 205, y: 9)
            action("VoPanelRetake", label: "Retake", on: false, id: "recordAgain", action: onRecordAgain)
                .offset(x: 259, y: 9)
            Button(action: onClose) {
                Image("VoPanelCheck").renderingMode(.template).resizable().foregroundStyle(CS.accent).frame(width: 22, height: 22).frame(width: 40, height: 40)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(L10n.tr("Done"))
            .accessibilityIdentifier("panelClose")
            .offset(x: 312, y: 8)
            Rectangle().fill(Self.border).frame(width: 326, height: 1).offset(x: 15, y: 69)
            Text(L10n.tr("Voice")).font(.system(size: 13, weight: .medium)).foregroundStyle(Self.secondary).offset(x: 15, y: 88)
            slider.offset(x: 80, y: 85)
            ForEach([(0, 87.5), (100, 182.5), (200, 281.5)], id: \.0) { item in
                Text(L10n.tr("\(item.0)")).font(.system(size: 9.5, weight: .medium)).foregroundStyle(Self.muted)
                    .offset(x: item.1, y: 107)
            }
            Text(L10n.tr("\(Int((value * 100).rounded()))%"))
                .font(.system(size: 13, weight: .semibold)).monospacedDigit().foregroundStyle(CS.textPrimaryF)
                .frame(width: 48, height: 26)
                .background(Self.control, in: RoundedRectangle(cornerRadius: 8))
                .offset(x: 293, y: 83)
                .accessibilityIdentifier("volumePercent")
            Button(action: onDelete) {
                HStack(spacing: 8) {
                    Image("VoPanelTrash").renderingMode(.template).resizable().foregroundStyle(Self.error).frame(width: 18, height: 18)
                    Text(L10n.tr("Delete voiceover")).font(.system(size: 13.5, weight: .medium)).foregroundStyle(Self.error)
                }
                .frame(width: 326, height: 38)
                .background(Self.error.opacity(0.14), in: RoundedRectangle(cornerRadius: 12))
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("voiceDelete")
            .offset(x: 15, y: 125)
        }
        .frame(width: 358, height: 176, alignment: .topLeading)
        .background(Self.cardBG, in: RoundedRectangle(cornerRadius: 22))
        .overlay(RoundedRectangle(cornerRadius: 22).stroke(Self.border, lineWidth: 1))
        .frame(maxWidth: .infinity)
        .onAppear { value = clip?.volume ?? 1 }
        .onChange(of: clipID) { _, _ in value = clip?.volume ?? 1 }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("voiceClipPanel")
    }

    /// "0:03 – 0:11": where the voice plays on the video.
    private var range: String {
        guard let clip else { return "" }
        func t(_ s: Double) -> String { let v = Int(max(0, s).rounded()); return "\(v / 60):" + String(format: "%02d", v % 60) }
        return "\(t(clip.start)) – \(t(clip.start + (clip.sourceOut - clip.sourceIn)))"
    }

    /// Figma Btn/Lower video · Clean up · Retake: a 36 pt round control (cyan ring + cyan label when on).
    private func action(_ icon: String, label: String, on: Bool, id: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 4) {
                ZStack {
                    RoundedRectangle(cornerRadius: 18).fill(Self.control)
                    if on { RoundedRectangle(cornerRadius: 18).stroke(CS.accent, lineWidth: 2) }
                    Image(icon).renderingMode(.template).resizable().frame(width: 20, height: 20)
                        .foregroundStyle(on ? CS.accent : CS.wiInk)
                }
                .frame(width: 36, height: 36)
                Text(L10n.tr(label)).font(.system(size: 10.5, weight: .medium)).multilineTextAlignment(.center)
                    .lineSpacing(0).foregroundStyle(on ? CS.accent : Self.secondary)
                    .fixedSize()
            }
            .frame(width: 54, alignment: .top)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label.replacingOccurrences(of: "\n", with: " "))
        .accessibilityValue(on ? "on" : "off")
        .accessibilityIdentifier(id)
    }

    /// Voice 0 ... 200 %: 200 pt track (#0A1326), gradient fill, 22 pt knob (Figma 1128:300-305).
    private var slider: some View {
        let track: CGFloat = 200
        let x = track * CGFloat(min(max(0, value / 2), 1))
        return ZStack(alignment: .leading) {
            Capsule().fill(Self.control).frame(width: track, height: 6)
            Capsule().fill(CS.accent)
                .frame(width: x, height: 6)
            Image("VoPanelKnob").resizable().frame(width: 22, height: 22).offset(x: x - 11)
        }
        .frame(width: track, height: 22)
        .padding(.horizontal, 11)
        .contentShape(Rectangle())
        .gesture(DragGesture(minimumDistance: 0)
            .onChanged { drag in
                var result = (Double(min(max(0, (drag.location.x - 11) / track), 1)) * 200).rounded() / 100
                if abs(result - 1) < 0.03 { result = 1 }
                value = result
            }
            .onEnded { _ in model.updateAudioClip(id: clipID) { $0.volume = value } })
        .accessibilityElement()
        .accessibilityLabel(L10n.tr("Voice volume"))
        .accessibilityValue("\(Int((value * 100).rounded()))%")
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment: value = min(2, value + 0.05)
            case .decrement: value = max(0, value - 0.05)
            @unknown default: break
            }
            model.updateAudioClip(id: clipID) { $0.volume = value }
        }
    }
}

// MARK: Sound selected (a CutSell sound or music clip)

struct SoundClipPanelV5: View {
    @ObservedObject var model: DraftEditorViewModel
    let clipID: String
    let onDelete: () -> Void
    let onClose: () -> Void
    @State private var value: Double = 1

    private var clip: AudioClipItem? { model.audioClips.first { $0.id == clipID } }

    var body: some View {
        PanelCardV5(title: clip.map { model.title(of: $0) } ?? "Sound",
                    subtitle: clip?.kind == .music ? "Music" : "CutSell sound", onClose: onClose) {
            HStack(spacing: 12) {
                GradientSliderV5(value: $value, maximum: 2) { setVolume(value) }
                Text(L10n.tr("\(Int((value * 100).rounded()))%"))
                    .font(.system(size: 15, weight: .semibold)).monospacedDigit().foregroundStyle(CS.wiInk)
                    .frame(width: 52, alignment: .trailing)
            }
            .padding(.top, 4)
            HStack(spacing: 8) {
                if clip?.kind == .music {
                    PillButtonV5(title: "Lower video sound", systemImage: "speaker.wave.1", isOn: clip?.duckVideo ?? false) {
                        model.updateAudioClip(id: clipID) { $0.duckVideo.toggle() }
                    }
                }
                PillButtonV5(title: (clip?.muted ?? false) ? "Unmute" : "Mute",
                             systemImage: (clip?.muted ?? false) ? "speaker.slash.fill" : "speaker.wave.2",
                             isOn: clip?.muted ?? false) {
                    model.setMuted(.audio(clipID), !(clip?.muted ?? false))
                }
                .accessibilityIdentifier("soundMute")
                PillButtonV5(title: "Delete", systemImage: "trash", destructive: true, action: onDelete)
                    .accessibilityIdentifier("soundDelete")
            }
            .padding(.top, 8)
        }
        .frame(height: EditorPanelKind.sound(clipID).height())
        .onAppear { value = clip?.volume ?? 1 }
        .onChange(of: clipID) { _, _ in value = clip?.volume ?? 1 }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("soundClipPanel")
    }

    private func setVolume(_ volume: Double) {
        model.updateAudioClip(id: clipID) { $0.volume = volume }
    }
}

// MARK: Audio · CutSell sounds (Figma 1119:1973)

struct AudioPanelV5: View {
    @ObservedObject var model: DraftEditorViewModel
    @ObservedObject var library = SfxLibrary.shared
    let playhead: () -> Double
    /// (name, clip id) of the sound just added (the editor selects it).
    let onAdded: (String, String) -> Void
    let onMusic: () -> Void
    let onClose: () -> Void
    @State private var chosen: String?

    private let columns = Array(repeating: GridItem(.flexible(), spacing: 10), count: 3)

    var body: some View {
        PanelCardV5(title: "CutSell sounds", subtitle: "Tap one to hear it", onClose: onClose) {
            LazyVGrid(columns: columns, spacing: 10) {
                ForEach(SfxLibrary.buttons, id: \.id) { sound in
                    Button {
                        chosen = sound.id
                        library.play(sound.id)
                    } label: {
                        Text(sound.name).font(.system(size: 16, weight: .medium)).foregroundStyle(CS.wiInk)
                            .frame(maxWidth: .infinity).frame(height: 54)
                            .background(Color(hex: 0x0A1326), in: RoundedRectangle(cornerRadius: 14))
                            .overlay(RoundedRectangle(cornerRadius: 14).stroke(chosen == sound.id ? CS.cyan : .clear, lineWidth: 1.5))
                            .overlay(alignment: .topTrailing) {
                                // Still downloading: a spinner, and the sound can't be added yet.
                                if !library.ready.contains(sound.id) {
                                    ProgressView().controlSize(.mini).tint(CS.wiInk).padding(6)
                                        .accessibilityIdentifier("soundDownloading")
                                }
                            }
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("sound_\(sound.id)")
                }
            }
            .padding(.top, 6)
            HStack(spacing: 10) {
                let wanted = chosen ?? "tap"
                let ready = library.ready.contains(wanted)
                Button {
                    // Never a silent clip: added only once its file is on this iPhone.
                    if let clipID = model.addSound(sfxID: wanted, at: playhead()) {
                        onAdded(SfxLibrary.name(of: wanted), clipID)
                    }
                } label: {
                    HStack(spacing: 8) {
                        if ready {
                            Image(systemName: "plus").font(.system(size: 15, weight: .bold))
                        } else {
                            ProgressView().controlSize(.small).tint(.white)
                        }
                        Text(L10n.tr(ready ? "Add at playhead" : "Getting sound…")).font(.system(size: 15, weight: .medium))
                    }
                    .foregroundStyle(.white).padding(.horizontal, 14).frame(height: 36)
                    .background(CS.accent.opacity(ready ? 1 : 0.55), in: RoundedRectangle(cornerRadius: 12))
                }
                .buttonStyle(.plain)
                .disabled(!ready)
                .accessibilityIdentifier("addSoundAtPlayhead")
                Button(action: onMusic) {
                    HStack(spacing: 8) {
                        Image(systemName: "music.note").font(.system(size: 14, weight: .semibold))
                        Text(L10n.tr("Music from Files")).font(.system(size: 15, weight: .medium))
                    }
                    .foregroundStyle(CS.wiInk).padding(.horizontal, 12).frame(height: 36)
                    .background(Color(hex: 0x0A1326), in: RoundedRectangle(cornerRadius: 12))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("musicFromFiles")
            }
            .padding(.top, 12)
            if library.failed && !library.loading {
                Button(L10n.tr("Sounds couldn't download. Tap to try again.")) { Task { await library.ensure() } }
                    .font(.system(size: 11, weight: .medium)).foregroundStyle(CS.cyan)
                    .padding(.top, 4)
                    .accessibilityIdentifier("soundsRetry")
            }
        }
        .frame(height: EditorPanelKind.audio.height())
        .task { await library.ensure() }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("audioPanel")
    }
}

// MARK: Voice-over in two steps (Figma 1119:2316 record · 1120:4 preview)

enum VoiceSheetStep: Equatable { case record, review }

struct VoiceOverSheetV5: View {
    @ObservedObject var model: DraftEditorViewModel
    @ObservedObject var recorder: VoiceRecorder
    let start: Double
    /// "Record again": the voice-over this take replaces.
    let replacing: String?
    @Binding var countdown: Int?
    /// Voiceover: the video follows the recording (play from here; nil = stop).
    var onFollow: ((Double?) -> Void)? = nil
    let onDone: (DraftEditorViewModel.RecordedVoiceOverOutcome) -> Void
    let onCancel: () -> Void

    /// Where this voice goes: the cursor when the first take began (the video moves it while she records).
    @State private var startedAt: Double?
    @StateObject private var listener = TakePlayer()
    @State private var step: VoiceSheetStep = .record
    @State private var samples: [Float] = []
    @State private var enhance = true
    @State private var saving = false

    static func height(_ step: VoiceSheetStep) -> CGFloat { step == .record ? 318 : 272 }

    private var isRecording: Bool { recorder.state == .recording }
    private var takeURL: URL? { recorder.recordedURL }

    // White Indigo (PO 23 Oct): the approved voice-over design, only its colours: white sheet, blue mics,
    // black pause / stop, blue Save.
    var body: some View { voiceOverContent.environment(\.colorScheme, .light) }

    @ViewBuilder private var voiceOverContent: some View {
        VStack(spacing: 0) {
            Capsule().fill(Color(fixed: 0xD5D9E2)).frame(width: 38, height: 5).padding(.top, 12)
            if step == .record { recordStep } else { reviewStep }
            Spacer(minLength: 0)
        }
        // No X (Figma 1119:2316 / 1120:4): it closes by sliding down from the handle or tapping outside it.
        .frame(maxWidth: .infinity)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .background(CS.wiPage, in: RoundedRectangle(cornerRadius: 26, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 26, style: .continuous).stroke(CS.wiBorder, lineWidth: 1))
        .onChange(of: recorder.recordedURL) { _, url in if url != nil { step = .review } }
        .task(id: takeURL) {
            if let url = takeURL { samples = await Waveform.samples(url: url, count: 60) } else { samples = [] }
        }
        .onAppear { if recorder.recordedURL != nil { step = .review } }
        .onChange(of: isRecording && !recorder.isPaused) { _, running in
            if running {
                let from = startedAt ?? replacing.flatMap { id in model.voiceClips.first { $0.id == id }?.start } ?? start
                startedAt = from
                onFollow?(from + recorder.elapsed)
            } else {
                onFollow?(nil)
            }
        }
        .onDisappear { listener.stop(); onFollow?(nil) }
        .accessibilityElement(children: .contain)       // its buttons keep their own names (VoiceOver, UI tests)
        .accessibilityIdentifier(step == .record ? "voiceRecordSheet" : "voiceReviewSheet")
    }

    // Step 1: record
    private var recordStep: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Image(systemName: "mic").font(.system(size: 19, weight: .medium)).foregroundStyle(CS.accent).frame(width: 26, height: 26)
                Text(L10n.tr("Recording voice-over")).font(CS.inter(18, .bold)).foregroundStyle(CS.wiInk)
            }
            .padding(.top, 14)
            Text(isRecording ? (recorder.isPaused ? "Paused · " : "● REC · ") + VoiceRecorder.formatted(recorder.elapsed)
                             : "Add your voice to this video")
                .font(CS.inter(13, .semibold)).foregroundStyle(CS.wiSecondary).monospacedDigit()
                .padding(.top, 4)
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(L10n.tr("Enhance voice")).font(CS.inter(15, .semibold)).foregroundStyle(CS.wiInk)
                    Text(L10n.tr("Removes background noise and sounds, so only your voice is heard."))
                        .font(CS.inter(12, .medium)).foregroundStyle(CS.wiSecondary).fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 4)
                Toggle("", isOn: $enhance).labelsHidden().tint(CS.accent)
                    .allowsHitTesting(!(isRecording || countdown != nil))   // stays bright (Figma), just not changeable
                    .accessibilityIdentifier("enhanceVoice")
            }
            .padding(.horizontal, 16).padding(.vertical, 10)
            .background(CS.wiCard, in: RoundedRectangle(cornerRadius: 14))
            .padding(.horizontal, 22).padding(.top, 12)
            if isRecording {
                LiveWave(levels: recorder.levels).frame(height: 22).padding(.horizontal, 40).padding(.top, 8)
                    .accessibilityIdentifier("liveWave")
            }
            HStack(alignment: .top, spacing: 0) {
                control("Tap to pause") {
                    Button {
                        guard isRecording else { return }
                        if recorder.isPaused { recorder.resume() } else { recorder.pause() }
                    } label: {
                        ZStack {
                            Circle().fill(Color(fixed: 0x0B1020))     // White Indigo: black circle, white bars
                            if recorder.isPaused {
                                Image(systemName: "play.fill").font(.system(size: 18, weight: .bold)).foregroundStyle(.white)
                            } else {
                                HStack(spacing: 6) {
                                    RoundedRectangle(cornerRadius: 3.5).fill(.white).frame(width: 7, height: 22)
                                    RoundedRectangle(cornerRadius: 3.5).fill(.white).frame(width: 7, height: 22)
                                }
                            }
                        }
                        .frame(width: 48, height: 48)
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("voicePause")
                }
                control("Tap / hold to record") {
                    Button { tapMic() } label: {
                        ZStack {
                            Circle().strokeBorder(Tornasol.angular, lineWidth: 3).frame(width: 84, height: 84)
                                .shadow(color: Color(hex: 0x1B46FA, opacity: 0.6), radius: isRecording && !recorder.isPaused ? 12 : 6)
                            Image("Ed4VoiceMicBig").resizable().frame(width: 84, height: 84)
                            if isRecording && !recorder.isPaused {
                                Circle().stroke(Color(hex: 0xFF3861), lineWidth: 2).frame(width: 92, height: 92)
                            }
                        }
                    }
                    .buttonStyle(.plain)
                    .allowsHitTesting(countdown == nil)        // stays bright during 3 · 2 · 1 (Figma)
                    .accessibilityLabel(isRecording ? "Recording" : "Record")
                    .accessibilityIdentifier("voiceRecord")
                }
                control("Tap to finish") {
                    Button { if isRecording { recorder.stop() } } label: {
                        ZStack {
                            Circle().fill(Color(fixed: 0x0B1020))     // White Indigo: black circle, red square
                            RoundedRectangle(cornerRadius: 5).fill(Color(fixed: 0xFF3861)).frame(width: 20, height: 20)
                        }
                        .frame(width: 48, height: 48)
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("voiceFinish")
                }
            }
            .padding(.top, 10)
            if case .permissionDenied = recorder.state {
                Text(L10n.tr("Allow the microphone in Settings to record.")).font(.system(size: 11)).foregroundStyle(CS.error)
            }
        }
    }

    private func control<Content: View>(_ label: String, @ViewBuilder _ content: () -> Content) -> some View {
        VStack(spacing: 8) {
            ZStack { content() }.frame(height: 88)
            Text(L10n.tr(label)).font(CS.inter(10, .medium)).foregroundStyle(CS.wiSecondary).lineLimit(1)
        }
        .frame(maxWidth: .infinity)
    }

    /// Mic: a 3 · 2 · 1 countdown over the video, then it records (tap again pauses / resumes).
    private func tapMic() {
        if isRecording {
            if recorder.isPaused { recorder.resume() } else { recorder.pause() }
            return
        }
        guard countdown == nil else { return }
        listener.stop()
        if takeURL != nil { recorder.discardTake() }
        Task { @MainActor in
            for value in [3, 2, 1] {
                countdown = value
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                guard countdown != nil else { return }   // cancelled
            }
            countdown = nil
            await recorder.start(enhance: enhance)
        }
    }

    // Step 2: preview
    private var reviewStep: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Image(systemName: "mic").font(.system(size: 19, weight: .medium)).foregroundStyle(CS.accent).frame(width: 26, height: 26)
                Text(L10n.tr("Voice-over")).font(CS.inter(18, .bold)).foregroundStyle(CS.wiInk)
            }
            .padding(.top, 14)
            Text(L10n.tr("Preview your recording before saving."))
                .font(CS.inter(13, .medium)).foregroundStyle(CS.wiSecondary).padding(.top, 4)
            // Figma 1120:91 (Waveform/MinimalPeaks): 310 x 34 box, 42 rounded peaks, blue = heard, light = still to hear.
            GeometryReader { proxy in
                let progress = listener.duration > 0 ? listener.time / listener.duration : 0
                let peaks = MinimalPeaks.values(samples, count: 42)
                let pitch = (proxy.size.width - 8) / CGFloat(peaks.count)
                ZStack(alignment: .topLeading) {
                    ForEach(Array(peaks.enumerated()), id: \.offset) { index, level in
                        let h = max(6, 26 * CGFloat(level))
                        RoundedRectangle(cornerRadius: 1.6)
                            .fill(Double(index) / Double(peaks.count) < progress ? CS.accent : Color(fixed: 0xC9CFD9))
                            .frame(width: 3.2, height: h)
                            .offset(x: 4.4 + CGFloat(index) * pitch, y: (34 - h) / 2)
                    }
                    RoundedRectangle(cornerRadius: 0.75).fill(CS.wiInk)
                        .frame(width: 1.5, height: 28)
                        .offset(x: max(0, min(proxy.size.width - 1.5, proxy.size.width * CGFloat(progress))), y: 3)
                }
                .contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance: 0).onEnded { value in
                    listener.seek(fraction: Double(value.location.x / max(1, proxy.size.width)))
                })
            }
            .frame(height: 34)
            .background(CS.wiCard, in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(CS.wiBorder, lineWidth: 1))
            .padding(.horizontal, 40).padding(.top, 24)
            .accessibilityIdentifier("reviewWave")
            HStack {
                Text(VoiceRecorder.formatted(listener.time))
                Spacer()
                Text(VoiceRecorder.formatted(listener.duration > 0 ? listener.duration : recorder.elapsed))
            }
            .font(CS.inter(12, .medium)).monospacedDigit().foregroundStyle(CS.wiSecondary)
            .padding(.horizontal, 30).padding(.top, 8)
            HStack(spacing: 14) {
                Button { if let url = takeURL { listener.toggle(url: url) } } label: {
                    Label(listener.isPlaying ? "Pause" : "Play", systemImage: listener.isPlaying ? "pause.fill" : "play.fill")
                        .font(CS.inter(15, .semibold)).foregroundStyle(CS.wiInk)
                        .frame(maxWidth: .infinity).frame(height: 46)
                        .background(Color(fixed: 0xFFFFFF), in: RoundedRectangle(cornerRadius: 14))
                        .overlay(RoundedRectangle(cornerRadius: 14).stroke(CS.wiInk, lineWidth: 1.5))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("voicePlay")
                Button {
                    listener.stop()
                    recorder.discardTake()
                    step = .record
                } label: {
                    Label(L10n.tr("Retake"), systemImage: "arrow.counterclockwise")
                        .font(CS.inter(15, .semibold)).foregroundStyle(CS.wiInk)
                        .frame(maxWidth: .infinity).frame(height: 46)
                        .background(Color(fixed: 0xFFFFFF), in: RoundedRectangle(cornerRadius: 14))
                        .overlay(RoundedRectangle(cornerRadius: 14).stroke(CS.wiInk, lineWidth: 1.5))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("voiceRetake")
                Button { if let url = takeURL { Task { await save(url) } } } label: {
                    Label(saving ? "Saving…" : "Save", systemImage: "checkmark")
                        .font(CS.inter(15, .semibold)).foregroundStyle(Color(fixed: 0xFFFFFF))
                        .frame(maxWidth: .infinity).frame(height: 46)
                        .softPuff(.blue, in: RoundedRectangle(cornerRadius: 14))
                }
                .buttonStyle(.plain)
                .disabled(saving)
                .accessibilityIdentifier("voiceSave")
            }
            .padding(.horizontal, 24).padding(.top, 20)
        }
    }

    private func save(_ url: URL) async {
        listener.stop()
        saving = true
        var upload = url
        if enhance, let better = await VoiceEnhancer.enhance(url) { upload = better }
        let outcome = await model.addRecordedVoiceOver(fileURL: upload, at: startedAt ?? start, enhanced: enhance, replacing: replacing)
        saving = false
        if upload != url { try? FileManager.default.removeItem(at: upload) }
        if outcome != .failed {
            recorder.finishTake()
            onDone(outcome)
        }
    }
}

/// 3 · 2 · 1 over the video before the voice-over records (tornasol ring, Figma 1119:2316).
struct CountdownOverlayV5: View {
    let value: Int
    @State private var progress: CGFloat = 0

    var body: some View {
        // Figma 1119:2316: the ring sits high on the video (28 pt under its top edge), over the picture itself.
        ZStack(alignment: .top) {
            Color.black.opacity(0.35)          // Figma: the video is dimmed under 3 · 2 · 1
            VStack(spacing: 14) {
                ZStack {
                    Circle().stroke(Color.white.opacity(0.15), lineWidth: 6)
                    Circle().trim(from: 0, to: progress)
                        .stroke(Tornasol.angular, style: StrokeStyle(lineWidth: 6, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                    Text(L10n.tr("\(value)")).font(.system(size: 64, weight: .bold)).foregroundStyle(.white)
                }
                .frame(width: 128, height: 128)
                Text(L10n.tr("Get ready…")).font(.system(size: 17, weight: .semibold)).foregroundStyle(.white)
                Text(L10n.tr("Recording starts in \(value) second\(value == 1 ? "" : "s")"))
                    .font(.system(size: 13)).foregroundStyle(CS.textSecondaryF)
            }
            .padding(.top, 28)
        }
        .onAppear { restart() }
        .onChange(of: value) { _, _ in restart() }
        .accessibilityIdentifier("voiceCountdown")
    }

    private func restart() {
        progress = 0
        withAnimation(.linear(duration: 1)) { progress = 1 }
    }
}

// MARK: - Music from Files: kept as .m4a (the voice-over upload takes AAC .m4a)

enum MusicImport {
    /// Copies the picked song into an .m4a the upload accepts (nil if it can't be read).
    static func m4a(from url: URL) async -> URL? {
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let local = FileManager.default.temporaryDirectory.appendingPathComponent("music-src-\(UUID().uuidString).\(url.pathExtension.isEmpty ? "m4a" : url.pathExtension)")
        guard (try? FileManager.default.copyItem(at: url, to: local)) != nil else { return nil }
        if local.pathExtension.lowercased() == "m4a" { return local }
        let asset = AVURLAsset(url: local)
        guard let export = AVAssetExportSession(asset: asset, presetName: AVAssetExportPresetAppleM4A) else { return nil }
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("music-\(UUID().uuidString).m4a")
        export.outputURL = out
        export.outputFileType = .m4a
        await export.export()
        try? FileManager.default.removeItem(at: local)
        return export.status == .completed ? out : nil
    }

    static let types: [UTType] = [.audio, .mp3, .mpeg4Audio, .wav, .aiff]
}


/// Figma's "MinimalPeaks" waveform: the take's loudness as `count` peaks (0.25 ... 1), so quiet parts are short
/// and loud parts tall, like the design.
enum MinimalPeaks {
    static func values(_ samples: [Float], count: Int) -> [Float] {
        guard !samples.isEmpty else { return Array(repeating: 0.4, count: count) }
        let top = max(samples.max() ?? 1, 0.0001)
        return (0..<count).map { i in
            let a = i * samples.count / count, b = max(a + 1, (i + 1) * samples.count / count)
            let slice = samples[a..<min(b, samples.count)]
            let peak = (slice.max() ?? 0) / top
            return 0.25 + 0.75 * peak
        }
    }
}


/// Match motion graphic text (Figma 3186:212): its fields as text boxes, Update draws it again on the server
/// (POST /v1/match/graphics, no model call), Delete removes the line.
struct GraphicFieldsEditor: View {
    @ObservedObject var model: DraftEditorViewModel
    let overlayID: String
    @State private var values: [String: String] = [:]
    @State private var keys: [String] = []
    @State private var updating = false
    @State private var problem: String?

    private var item: [String: JSONValue]? {
        model.mediaOverlays.first { $0["overlay_id"]?.stringValue == overlayID }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(L10n.tr("Text")).font(.system(size: 13, weight: .medium)).foregroundStyle(CS.textSecondaryF)
            ScrollView(.vertical, showsIndicators: false) {
                VStack(spacing: 8) {
                    ForEach(keys, id: \.self) { key in
                        HStack(spacing: 10) {
                            Text(L10n.tr(Self.title(key))).font(.system(size: 12, weight: .medium))
                                .foregroundStyle(CS.textSecondaryF).frame(width: 56, alignment: .leading)
                            TextField("", text: Binding(get: { values[key] ?? "" }, set: { values[key] = $0 }))
                                .font(.system(size: 15, weight: .semibold)).foregroundStyle(CS.textPrimaryF)
                                .keyboardType(Self.numeric(key) ? .numbersAndPunctuation : .default)
                                .accessibilityIdentifier("graphicField_\(key)")
                        }
                        .padding(.horizontal, 12).frame(height: 40)
                        .background(RoundedRectangle(cornerRadius: 12).fill(Color(hex: 0x0A1326)))
                        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color(hex: 0x19345F), lineWidth: 1))
                    }
                }
            }
            .frame(maxHeight: 92)
            if let problem {
                Text(L10n.tr(problem)).font(.system(size: 11.5, weight: .medium)).foregroundStyle(Color(hex: 0xFF4D6D))
            }
            HStack {
                Button { Task { await model.removeMediaOverlay(id: overlayID) } } label: {
                    Text(L10n.tr("🗑  Delete this graphic")).font(.system(size: 13, weight: .semibold)).foregroundStyle(Color(hex: 0xFF4D6D))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("graphicDelete")
                Spacer()
                Button { Task { await update() } } label: {
                    Group {
                        if updating { ProgressView().tint(.white) } else { Text(L10n.tr("Update")) }
                    }
                    .font(.system(size: 14, weight: .semibold)).foregroundStyle(.white)
                    .frame(width: 104, height: 34).background(Capsule().fill(CS.accent))
                }
                .buttonStyle(.plain)
                .disabled(updating)
                .accessibilityIdentifier("graphicUpdate")
            }
        }
        .padding(.horizontal, 15).padding(.top, 9)
        .onAppear(perform: load)
        .onChange(of: overlayID) { _, _ in load() }
    }

    private func load() {
        let fields = item?["motion_graphic"]?["fields"]?.objectValue ?? [:]
        keys = fields.keys.filter { $0 != "tx" && $0 != "ty" }.sorted { Self.order($0) < Self.order($1) }
        values = fields.mapValues { value in
            if let text = value.stringValue { return text }
            if let number = value.doubleValue { return number == number.rounded() ? String(Int(number)) : String(number) }
            if let list = value.arrayValue { return list.compactMap(\.stringValue).joined(separator: ", ") }
            return ""
        }
        problem = nil
    }

    private func update() async {
        guard let session = Optional(model.session) else { return }
        updating = true
        defer { updating = false }
        var fields: [String: JSONValue] = [:]
        for key in keys {
            let text = (values[key] ?? "").trimmingCharacters(in: .whitespaces)
            if key == "items" {
                fields[key] = .array(text.split(separator: ",").map { .string($0.trimmingCharacters(in: .whitespaces)) })
            } else if Self.numeric(key), let number = Double(text.replacingOccurrences(of: ",", with: "")) {
                fields[key] = .number(number)
            } else {
                fields[key] = .string(text)
            }
        }
        do {
            struct Submitted: Decodable { let job_id: String }
            let submitted: Submitted = try await APIClient.shared.request(
                "/v1/match/graphics", method: "POST",
                body: JSONValue.object(["project_id": .string(model.project.projectID), "user_id": .string(session.userID),
                                        "overlay_id": .string(overlayID), "fields": .object(fields)]), timeout: 30)
            for _ in 0..<120 {
                let status: JobStatus = try await APIClient.shared.request("/v1/jobs/\(submitted.job_id)")
                if status.state == "finished" {
                    let notDone = status.result?["not_done"]?.arrayValue?.compactMap(\.stringValue) ?? []
                    await model.reloadFromServer()
                    problem = notDone.first.map { _ in "That text doesn't fit. Try fewer words." }
                    if problem == nil { load() }
                    CutSellDiagnostics.log("graphic_updated", ["ok": problem == nil ? "yes" : "no"])
                    return
                }
                if ["failed", "canceled", "stopped"].contains(status.state) { break }
                try await Task.sleep(nanoseconds: 1_000_000_000)
            }
            problem = "Couldn't update the graphic. Try again."
        } catch {
            problem = "Couldn't update the graphic. Try again."
            CutSellDiagnostics.log("graphic_update_failed", Retry.fields(error))
        }
    }

    static func numeric(_ key: String) -> Bool { key == "to" || key == "from" }
    static func order(_ key: String) -> Int {
        ["price", "text", "title", "name", "to", "label", "sub", "old_price", "role", "handle", "items", "author",
         "before", "after", "prefix", "suffix", "from"].firstIndex(of: key) ?? 99
    }
    static func title(_ key: String) -> String {
        ["price": "Price", "old_price": "Old price", "label": "Label", "text": "Text", "sub": "Under", "title": "Title",
         "items": "Items", "to": "Count to", "from": "From", "prefix": "Before", "suffix": "After", "name": "Name",
         "role": "Role", "handle": "Handle", "author": "Author", "before": "Left", "after": "Right"][key] ?? key.capitalized
    }
}
