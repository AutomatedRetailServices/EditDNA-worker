import SwiftUI

// MARK: - Adjust (Editor v6.1, PO 19 Dec 2026, Figma 3308:513)
//
// Light and colour of the whole video: Brightness, Contrast, Saturation, Warmth, Vignette. Saved on the draft
// as `color_adjust` (the same field the preview, the iPhone export and the server's render already read).

/// One Adjust slider: its draft key, its name and how far the draft value goes at ±100.
struct AdjustKnob: Identifiable, Equatable {
    let key: String
    let title: String
    /// The draft value at +100 (and at -100 when `centered`).
    let scale: Double
    /// From the middle (-100…+100) or from the left (0…100).
    let centered: Bool
    var id: String { key }

    static let all: [AdjustKnob] = [
        AdjustKnob(key: "exposure", title: "Brightness", scale: 0.6, centered: true),
        AdjustKnob(key: "contrast", title: "Contrast", scale: 0.5, centered: true),
        AdjustKnob(key: "saturation", title: "Saturation", scale: 1, centered: true),
        AdjustKnob(key: "temperature", title: "Warmth", scale: 1, centered: true),
        AdjustKnob(key: "vignette", title: "Vignette", scale: 1, centered: false),
    ]

    /// The number shown (-100…100) for a draft value.
    func shown(_ value: Double) -> Int { Int((value / scale * 100).rounded()) }
    /// The draft value for a shown number.
    func value(_ shown: Int) -> Double {
        let limited = max(centered ? -100 : 0, min(100, shown))
        return (Double(limited) / 100 * scale * 1000).rounded() / 1000
    }

    func read(_ values: ColorAdjustValues) -> Double {
        switch key {
        case "exposure": return values.exposure
        case "contrast": return values.contrast
        case "saturation": return values.saturation
        case "temperature": return values.temperature
        default: return values.vignette
        }
    }

    func write(_ value: Double, into values: inout ColorAdjustValues) {
        switch key {
        case "exposure": values.exposure = value
        case "contrast": values.contrast = value
        case "saturation": values.saturation = value
        case "temperature": values.temperature = value
        default: values.vignette = value
        }
    }
}

extension ColorAdjustValues {
    /// The draft's `color_adjust` object (nil when nothing is changed).
    var draftObject: JSONValue? {
        guard !isNeutral else { return nil }
        var object: [String: JSONValue] = [:]
        for knob in AdjustKnob.all {
            let v = knob.read(self)
            if abs(v) >= 1e-4 { object[knob.key] = .number(v) }
        }
        return .object(object)
    }
}

extension DraftEditorViewModel {
    /// Editor v6.1 Adjust: light and colour of the whole video (one Undo step per change).
    @discardableResult
    func setColorAdjust(_ values: ColorAdjustValues) -> Task<Void, Never> {
        let object = values.draftObject
        return applyDraftChange { $0["color_adjust"] = object }
    }
}

struct AdjustPanelV6: View {
    @ObservedObject var model: DraftEditorViewModel
    let onClose: () -> Void
    @State private var values = ColorAdjustValues()

    var body: some View {
        PanelCardV5(title: "Adjust", subtitle: "Whole video", onClose: onClose, accessory: {
            Button {
                values = ColorAdjustValues()
                model.setColorAdjust(values)
            } label: {
                Label(L10n.tr("Reset"), systemImage: "arrow.counterclockwise")
                    .font(.system(size: 12, weight: .semibold)).foregroundStyle(CS.wiInk)
                    .padding(.horizontal, 10).frame(height: 30)
                    .background(Color(fixed: 0xF0F2F7), in: Capsule())
            }
            .buttonStyle(.plain)
            .disabled(values.isNeutral)
            .opacity(values.isNeutral ? 0.45 : 1)
            .accessibilityIdentifier("adjustReset")
        }) {
            VStack(spacing: 10) {
                ForEach(AdjustKnob.all) { knob in
                    AdjustRowV6(knob: knob, shown: Binding(
                        get: { knob.shown(knob.read(values)) },
                        set: { knob.write(knob.value($0), into: &values) }
                    )) {
                        model.setColorAdjust(values)
                    }
                }
            }
            .padding(.top, 10)
        }
        .frame(height: EditorPanelKind.adjust.height())
        .onAppear { values = model.colorAdjust }
        .onChange(of: model.colorAdjust) { _, new in values = new }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("adjustPanel")
    }
}

/// "Brightness        +24" over a slider that fills from the middle (or from the left for Vignette).
struct AdjustRowV6: View {
    let knob: AdjustKnob
    @Binding var shown: Int
    let onCommit: () -> Void
    static let knobSize: CGFloat = 22

    var body: some View {
        VStack(spacing: 2) {
            HStack {
                Text(L10n.tr(knob.title)).font(.system(size: 14, weight: .medium)).foregroundStyle(CS.wiInk)
                Spacer()
                Text(verbatim: shown > 0 && knob.centered ? "+\(shown)" : shown < 0 ? "−\(-shown)" : "\(shown)")
                    .font(.system(size: 14, weight: .semibold)).monospacedDigit().foregroundStyle(CS.wiInk)
                    .accessibilityIdentifier("adjustValue_\(knob.key)")
            }
            GeometryReader { proxy in
                let usable = max(1, proxy.size.width - Self.knobSize)
                let lower = knob.centered ? -100.0 : 0
                let fraction = CGFloat((Double(shown) - lower) / (100 - lower))
                let knobX = Self.knobSize / 2 + usable * fraction
                let zeroX = Self.knobSize / 2 + usable * CGFloat((0 - lower) / (100 - lower))
                ZStack(alignment: .leading) {
                    Capsule().fill(Color(fixed: 0xE0E5EC)).frame(height: 4).padding(.horizontal, Self.knobSize / 2)
                    Capsule().fill(Color(fixed: 0x1B46FA))
                        .frame(width: abs(knobX - zeroX), height: 4)
                        .offset(x: min(knobX, zeroX))
                    if knob.centered {
                        Rectangle().fill(Color(fixed: 0xC0C7D3)).frame(width: 2, height: 12).offset(x: zeroX - 1)
                    }
                    Circle().fill(Color(fixed: 0xFFFFFF)).frame(width: Self.knobSize, height: Self.knobSize)
                        .shadow(color: .black.opacity(0.25), radius: 2.5, y: 1)
                        .offset(x: knobX - Self.knobSize / 2)
                }
                .frame(height: proxy.size.height)
                .contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance: 0)
                    .onChanged { drag in
                        let f = Double(min(max(0, (drag.location.x - Self.knobSize / 2) / usable), 1))
                        var next = Int((lower + f * (100 - lower)).rounded())
                        if knob.centered, abs(next) <= 3 { next = 0 }      // a little stop at 0
                        shown = next
                    }
                    .onEnded { _ in onCommit() })
                .onTapGesture(count: 2) { shown = 0; onCommit() }
            }
            .frame(height: 26)
        }
        .accessibilityElement()
        .accessibilityLabel(L10n.tr(knob.title))
        .accessibilityValue("\(shown)")
        .accessibilityIdentifier("adjust_\(knob.key)")
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment: shown = min(100, shown + 5)
            case .decrement: shown = max(knob.centered ? -100 : 0, shown - 5)
            @unknown default: break
            }
            onCommit()
        }
    }
}
