import PhotosUI
import SwiftUI

// MARK: - Editor panel "Your copies" (Figma 3234:219, PO 10 Dec)
//
// Copy 1 / Copy 2 (which copy her fingers move), its Sound (+ Mute), the room photo, Reset, Done; swipe down closes.
// ("Starts −/+" from the Figma is left out: in a Duplícate only one copy speaks at a time, so there is nothing to
// sync. Told to the PO with the first build.)

struct CopiesPanel: View {
    @ObservedObject var model: DraftEditorViewModel
    @Binding var selected: Int
    let onClose: () -> Void

    @State private var volume: Double = 1
    @State private var room: PhotosPickerItem?
    @State private var busy = false
    @State private var failed = false
    @State private var drag: CGFloat = 0

    private static let ink = Color(fixed: 0x0B1020), gray = Color(fixed: 0x6B7385), blue = Color(fixed: 0x1B46FA)

    private var moved: Bool {
        model.copyPerson(selected) != PersonPlacement(json: model.displayDraft?["copies"]?["people"]?.arrayValue?
            .dropFirst(selected).first?["start_person"])
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Capsule().fill(Color(fixed: 0xCCD3E5)).frame(width: 40, height: 5)
                .frame(maxWidth: .infinity).padding(.top, 6)
            HStack(spacing: 8) {
                Text(L10n.tr("Your copies")).font(CS.jakarta(17, .heavy)).foregroundStyle(Self.ink)
                Spacer()
                Button {
                    Task { await model.resetCopyPerson(selected) }
                } label: {
                    Text(verbatim: "↺ " + L10n.tr("Reset")).font(CS.jakarta(14, .bold))
                        .foregroundStyle(moved ? Self.blue : Color(fixed: 0x99A1B3))
                        .frame(width: 92, height: 34)
                        .background(Color.white, in: Capsule())
                        .overlay(Capsule().stroke(moved ? Self.blue : Color(fixed: 0x99A1B3), lineWidth: 1.5))
                }
                .buttonStyle(.plain).disabled(!moved).accessibilityIdentifier("copiesReset")
                Button(action: onClose) {
                    Text(L10n.tr("Done")).font(CS.jakarta(14, .bold)).foregroundStyle(.white)
                        .frame(width: 90, height: 34).background(Self.blue, in: Capsule())
                }
                .buttonStyle(.plain).accessibilityIdentifier("copiesDone")
            }
            .padding(.top, 2)
            Text(L10n.tr(model.copyIsFixed(selected) ? "This copy stays where you recorded it · Swipe down to close"
                                                     : "Touch a copy to select it · Swipe down to close"))
                .font(CS.jakarta(12, .medium)).foregroundStyle(Self.gray).lineLimit(1).minimumScaleFactor(0.8)
                .padding(.top, 6)
            // Copy 1 / Copy 2 (/ 3 / 4)
            HStack(spacing: 0) {
                ForEach(0..<max(2, model.copiesCount), id: \.self) { index in
                    Button { selected = index } label: {
                        Text(verbatim: String(format: L10n.tr("Copy %d"), index + 1)).font(CS.jakarta(13, .bold))
                            .foregroundStyle(selected == index ? .white : Color(fixed: 0x3A4152))
                            .frame(maxWidth: .infinity).frame(height: 32)
                            .background(selected == index ? Self.blue : .clear, in: Capsule())
                    }
                    .buttonStyle(.plain).accessibilityIdentifier("copiesTab_\(index + 1)")
                }
            }
            .padding(4).frame(height: 40)
            .background(Color(fixed: 0xEEF2F8), in: Capsule())
            .padding(.top, 12)
            // Sound of this copy (+ Mute)
            HStack(spacing: 10) {
                Text(L10n.tr("Sound")).font(CS.jakarta(14, .heavy)).foregroundStyle(Self.ink)
                GradientSliderV5(value: $volume, maximum: 2) { model.setCopyVolume(selected, volume) }
                Text(verbatim: "\(Int((volume * 100).rounded()))%").font(CS.jakarta(14, .heavy)).foregroundStyle(Self.ink)
                    .frame(width: 48, alignment: .trailing)
                Button {
                    volume = volume <= 0.001 ? 1 : 0
                    model.setCopyVolume(selected, volume)
                } label: {
                    Text(verbatim: "🔈 " + L10n.tr(volume <= 0.001 ? "Unmute" : "Mute")).font(CS.jakarta(13, .bold))
                        .foregroundStyle(Self.gray).frame(height: 34).padding(.horizontal, 10)
                        .background(Color.white, in: Capsule())
                        .overlay(Capsule().stroke(Color(fixed: 0x99A1B3), lineWidth: 1.5))
                }
                .buttonStyle(.plain).accessibilityIdentifier("copiesMute")
            }
            .padding(.top, 14)
            // The room
            PhotosPicker(selection: $room, matching: .images, preferredItemEncoding: .current) {
                HStack(spacing: 6) {
                    if busy { ProgressView().tint(Self.blue) }
                    Text(L10n.tr(model.copiesRoomIsVideo ? "Room: your video · Use a photo" : "Room: from your video · Change photo")).font(CS.jakarta(14, .bold)).foregroundStyle(Self.blue)
                }
                .frame(maxWidth: .infinity).frame(height: 38)
                .background(Color.white, in: Capsule())
                .overlay(Capsule().stroke(Color(fixed: 0x99A1B3), lineWidth: 1.5))
            }
            .disabled(busy)
            .accessibilityIdentifier("copiesRoom")
            .padding(.top, 14)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 18).padding(.bottom, 12)
        .frame(maxWidth: .infinity, alignment: .topLeading).frame(height: EditorPanelKind.copies.height())
        .background(Color.white, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 22, style: .continuous).stroke(Color(fixed: 0xE5E8F0), lineWidth: 1))
        .padding(.horizontal, 10)
        .offset(y: max(0, drag))
        .gesture(DragGesture(minimumDistance: 12).onChanged { drag = $0.translation.height }.onEnded { value in
            if value.translation.height > 70 || value.predictedEndTranslation.height > 160 { onClose() }
            withAnimation(.easeOut(duration: 0.2)) { drag = 0 }
        })
        .onAppear { volume = model.copyVolume(selected) }
        .onChange(of: selected) { _, index in volume = model.copyVolume(index) }
        .onChange(of: room) { _, item in
            guard let item else { return }
            busy = true
            Task {
                if let data = try? await item.loadTransferable(type: Data.self),
                   let pick = await GreenScreenChoice.addPhoto(data, name: "Room") {
                    failed = !(await model.applyGreenScreen(pick))
                } else {
                    failed = true
                }
                busy = false
                room = nil
            }
        }
        .alert(L10n.tr("Couldn't put this background"), isPresented: $failed) {
            Button(L10n.tr("OK"), role: .cancel) {}
        }
        .accessibilityIdentifier("copiesPanel")
    }
}

/// Her fingers on the preview of a Duplícate: touch a copy (the nearest one is chosen) and drag, pinch or turn it.
struct CopiesGestureLayer: View {
    @ObservedObject var model: DraftEditorViewModel
    @Binding var selected: Int
    let redraw: () -> Void

    @State private var start: PersonPlacement?
    @State private var current: PersonPlacement?
    @State private var drag: CGSize = .zero
    @State private var pinch: CGFloat = 1
    @State private var turn: Angle = .zero

    var body: some View {
        GeometryReader { geo in
            let size = geo.size
            ZStack {
                Color.clear.contentShape(Rectangle())
                // With her video as the room we don't know where each copy stood on screen: no boxes, the tabs choose.
                ForEach(model.copiesRoomIsVideo ? [] : Array(0..<model.copiesCount), id: \.self) { index in
                    let p = (index == selected ? current : nil) ?? model.copyPerson(index)
                    outline(p, index: index, chosen: index == selected, in: size)
                }
                Text(L10n.tr("Drag · pinch · turn this copy")).font(CS.jakarta(11, .bold)).foregroundStyle(.white).lineLimit(1).minimumScaleFactor(0.6)
                    .padding(.horizontal, 12).frame(height: 24)
                    .background(Color(fixed: 0x0A1020, opacity: 0.75), in: Capsule())
                    .frame(maxHeight: .infinity, alignment: .top).padding(.top, 10)
                    .allowsHitTesting(false)
            }
            .gesture(SimultaneousGesture(
                DragGesture(minimumDistance: 0).onChanged { value in
                    begin(at: value.startLocation, size: size)
                    drag = value.translation
                    update(size)
                }.onEnded { _ in finish() },
                SimultaneousGesture(
                    MagnifyGesture().onChanged { value in begin(at: nil, size: size); pinch = value.magnification; update(size) }
                        .onEnded { _ in finish() },
                    RotateGesture().onChanged { value in begin(at: nil, size: size); turn = value.rotation; update(size) }
                        .onEnded { _ in finish() })))
        }
        .accessibilityIdentifier("copiesGestures")
    }

    /// Dashed blue box + "Copy N" on the chosen copy (Figma 3234:219); a thin outline on the others.
    private func outline(_ p: PersonPlacement, index: Int, chosen: Bool, in size: CGSize) -> some View {
        let w = size.width * 0.34 * CGFloat(p.scale), h = size.height * 0.62 * CGFloat(p.scale)
        return ZStack(alignment: .top) {
            RoundedRectangle(cornerRadius: 12)
                .stroke(chosen ? GreenScreenTiles.blue : Color.white.opacity(0.5),
                        style: StrokeStyle(lineWidth: chosen ? 3 : 1, dash: chosen ? [6, 4] : [4, 4]))
                .frame(width: w, height: h)
            if chosen {
                Text(verbatim: String(format: L10n.tr("Copy %d"), index + 1)).font(CS.jakarta(12, .heavy)).foregroundStyle(.white)
                    .padding(.horizontal, 10).frame(height: 22)
                    .background(GreenScreenTiles.blue, in: Capsule())
                    .offset(y: -30)
            }
        }
        .rotationEffect(.degrees(p.rotation))
        .position(x: size.width / 2 + CGFloat(p.x) * size.width, y: size.height * 0.55 + CGFloat(p.y) * size.height)
        .allowsHitTesting(false)
    }

    private func begin(at point: CGPoint?, size: CGSize) {
        guard start == nil else { return }
        if let point, size.width > 0, size.height > 0, !model.copiesRoomIsVideo {
            // the copy whose centre is nearest the finger
            var best = selected, distance = CGFloat.infinity
            for index in 0..<model.copiesCount where !model.copyIsFixed(index) {
                let p = model.copyPerson(index)
                let c = CGPoint(x: size.width / 2 + CGFloat(p.x) * size.width, y: size.height * 0.55 + CGFloat(p.y) * size.height)
                let d = hypot(c.x - point.x, c.y - point.y)
                if d < distance { distance = d; best = index }
            }
            selected = best
        }
        guard !model.copyIsFixed(selected) else { return }
        start = model.copyPerson(selected)
    }

    private func update(_ size: CGSize) {
        guard let start, size.width > 0, size.height > 0 else { return }
        var next = start
        next.x = start.x + Double(drag.width / size.width)
        next.y = start.y + Double(drag.height / size.height)
        next.scale = start.scale * Double(pinch)
        next.rotation = start.rotation + turn.degrees
        next = next.clamped()
        current = next
        CopiesLive.editor.moving = (selected, next)
        redraw()
    }

    private func finish() {
        guard let done = current else { start = nil; return }
        let index = selected
        start = nil; drag = .zero; pinch = 1; turn = .zero
        // Shown there at once; the save goes on behind, so the next move can start right away.
        var places = (0..<model.copiesCount).map { model.copyPerson($0) }
        if places.indices.contains(index) { places[index] = done }
        CopiesLive.editor.saved = places
        CopiesLive.editor.moving = nil
        current = nil
        redraw()
        Task { await model.setCopyPerson(index, done) }
    }
}
