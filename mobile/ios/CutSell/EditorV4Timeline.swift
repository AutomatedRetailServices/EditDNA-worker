import AVFoundation
import SwiftUI
import UIKit

/// Editor v4 timeline (Figma 1083:2559, approved 13 Oct 2026). Like CapCut, it starts at the left:
/// a column of row icons (speaker = mute the video's sound · mic · layers) and right after it the
/// fixed white cursor. The tracks slide under the cursor by themselves while the video plays, or
/// with a finger; two fingers zoom. Rows: video (frames, the clip's caption on top, its audio at
/// the bottom, Auto Zoom ◇ keyframes), voice-over, overlay. "+" only on rows that have something.
struct TimelineV4: View {
    @ObservedObject var model: DraftEditorViewModel
    @ObservedObject var playback: DraftPlaybackController
    @Binding var selection: EditorSelection?
    @Binding var pixelsPerSecond: CGFloat
    let onAddVideo: () -> Void
    let onAddVoice: () -> Void
    let onAddOverlay: () -> Void
    let onToggleVideoSound: () -> Void
    /// A panel is open under the timeline: show fewer rows (the rest slide up and down).
    var compact = false

    @State private var dragStartTime: Double?
    /// Editor v6.1 (PO 19 Dec, like CutAI): the play line stands still in the middle and the tracks slide under it;
    /// a finger sliding the tracks moves the time. (Replaces PO 21 Nov's moving line, Figma 14d.)
    @State private var panStart: Double?
    /// Where the line is while a finger slides the tracks (the player may still be catching up).
    @State private var scrubTime: Double?
    /// Editor v6.1 Cover: the Cover screen is open; the tile reloads its picture after Save.
    @State private var coverOpen = false
    /// The slide that keeps going after a flick.
    @State private var glideTimer: Timer?
    @State private var coverVersion = 0
    /// The edit's first frame, for the Cover tile before a cover is picked (like CutAI).
    @State private var firstFrame: UIImage?
    /// A finger is moving the play line.
    @State private var lineDrag = false
    @State private var tracksWidth: CGFloat = 300
    /// Where the finger moving the line is (points from the left of the tracks), for sliding at the sides.
    @State private var lineFingerX: CGFloat?
    @State private var edgeTimer: Timer?
    /// Last time the finger asked the line to go to (for the UI probe; the player may not be ready in samples).
    @State private var lineTarget: Double?
    /// The rows under the video row slide up and down when there are more than fit.
    @State private var rowScroll: CGFloat = 0
    @State private var rowScrollStart: CGFloat?
    @State private var dragAxisVertical: Bool?
    /// A voice-over or sound edge being dragged (trim).
    @State private var audioTrim: AudioTrimState?
    @State private var zoomStart: CGFloat?
    @State private var keyframeDrag: (id: String, dx: CGFloat)?
    /// A clip edge being dragged (trim by the edges).
    @State private var trimDrag: TrimDragState?
    /// A clip lifted with a long press and dragged to another place (reorder, CapCut-like).
    @State private var liftDrag: LiftDragState?
    /// A voice-over or an overlay held and dragged sideways (new start time).
    @State private var moveDrag: MoveDragState?
    /// An overlay edge being dragged (trim).
    @State private var overlayTrim: OverlayTrimState?

    static let height: CGFloat = 162
    static let rowHeight: CGFloat = 38
    static let lowerTop: CGFloat = 90

    /// Timeline height for `rows` rows under the video row (2 to 3 shown; more slide).
    static func height(rows: Int, compact: Bool) -> CGFloat {
        lowerTop + CGFloat(max(2, min(rows, compact ? 2 : 3))) * rowHeight
    }

    /// The rows under the video: voice-over, sounds (when there are any), then one row per
    /// overlay layer (the higher number is drawn on top of the video).
    enum LowerRow: Hashable { case voice, sounds, layer(Int) }

    static func lowerRows(for model: DraftEditorViewModel) -> [LowerRow] {
        var rows: [LowerRow] = [.voice]
        if !model.soundClips.isEmpty || model.pendingVoiceOvers.contains(where: \.isMusic) { rows.append(.sounds) }
        let top = max(0, model.topOverlayLayer)
        rows += (0...top).map { LowerRow.layer($0) }
        return rows
    }

    static func height(for model: DraftEditorViewModel, compact: Bool) -> CGFloat {
        height(rows: lowerRows(for: model).count, compact: compact)
    }

    static let minZoom: CGFloat = 6
    static let maxZoom: CGFloat = 240
    /// The tracks use the whole width (the row names and icons slide with them, before 0:00, like CutAI).
    static let cursorX: CGFloat = 0

    // Rows, measured from the top of the timeline area (Figma y 615).
    private static let videoBandY: CGFloat = 30
    private static let videoY: CGFloat = 33

    private var duration: Double { max(0.1, playback.duration > 0 ? playback.duration : model.timelineDuration) }

    private var rows: [LowerRow] { Self.lowerRows(for: model) }
    private var timelineHeight: CGFloat { Self.height(rows: rows.count, compact: compact) }
    private var maxRowScroll: CGFloat {
        max(0, CGFloat(rows.count) * Self.rowHeight - (timelineHeight - Self.lowerTop))
    }

    var body: some View {
        GeometryReader { proxy in
            let width = proxy.size.width
            let now = playback.currentTime
            let pps = pixelsPerSecond
            let height = timelineHeight
            let scrollY = min(rowScroll, maxRowScroll)
            // Editor v6.1 (like CutAI): the line in the middle, the tracks slide under it.
            let shownNow = scrubTime ?? now
            let center = Self.playheadX(width: width)
            let x: (Double) -> CGFloat = { seconds in center + CGFloat(seconds - shownNow) * pps }
            let cursorAt = center
            ZStack(alignment: .topLeading) {
                // Editor v6.2 (PO 20 Dec, like CutAI): the page's own light colour, white lanes, the time big at the
                // left and the ruler on the same line.
                Color(fixed: 0xF5F7FA)
                timeLabel(now).offset(x: 12, y: 0)
                ruler(width: width, x: x).offset(y: 6)
                band(width: width, y: Self.videoBandY, height: 56, left: x(0))
                videoRowHeader(x0: x(0))

                // Rows under the video row (voice · sounds · overlay layers), sliding up and down.
                ZStack(alignment: .topLeading) {
                    ForEach(Array(rows.enumerated()), id: \.element) { index, row in
                        let y = CGFloat(index) * Self.rowHeight
                        band(width: width, y: y, height: Self.rowHeight, left: x(0))
                        lowerRow(row, width: width, x: x)
                            .offset(y: y + 3)
                    }
                }
                .frame(width: width, height: CGFloat(rows.count) * Self.rowHeight, alignment: .topLeading)
                .offset(y: Self.lowerTop - scrollY)
                .mask(alignment: .topLeading) {
                    Rectangle().frame(width: max(0, width - Self.cursorX + 2), height: max(0, height - Self.lowerTop))
                        .offset(x: Self.cursorX - 2, y: Self.lowerTop)
                }

                ZStack(alignment: .topLeading) {
                    videoTrack(width: width, x: x).offset(y: Self.videoY)
                    keyframes(width: width, x: x).offset(y: Self.videoY)
                }
                .frame(width: width, height: height, alignment: .topLeading)
                .mask(alignment: .topLeading) {
                    Rectangle().frame(width: max(0, width - Self.cursorX + 2), height: height).offset(x: Self.cursorX - 2)
                }

                // Add video: always there, small, at the right end of the video row.
                plusButton(action: onAddVideo, label: "Add video")
                    .offset(x: width - 34, y: Self.videoY + 13)

                rowIcons(scrollY: scrollY, height: height, x0: x(0))

                // The play line (Figma 14d): from the ruler down to the last row shown, with a handle on top.
                if cursorAt >= Self.cursorX - 1, cursorAt <= width + 1 {
                    RoundedRectangle(cornerRadius: 1).fill(CS.wiInk)
                        .frame(width: 2, height: height - Self.videoBandY + 4)
                        .offset(x: cursorAt - 1, y: Self.videoBandY - 9)
                        .allowsHitTesting(false)
                    Color.clear.frame(width: 2, height: 2)
                        .offset(x: cursorAt - 1, y: Self.videoBandY - 9)
                        .allowsHitTesting(false)
                        .accessibilityIdentifier("timelinePlayLine")
                }
            }
            .frame(width: width, height: height, alignment: .topLeading)
            .clipped()
            .contentShape(Rectangle())
            .gesture(scrub)
            .simultaneousGesture(zoom)
            .onAppear { tracksWidth = max(40, width - Self.cursorX) }
            .task(id: model.selectedClips.first?["clip_id"]?.stringValue) { await loadFirstFrame() }
            .onChange(of: width) { _, new in tracksWidth = max(40, new - Self.cursorX) }
        }
        .frame(height: timelineHeight)
        .overlay(alignment: .top) { Rectangle().fill(CS.wiBorder).frame(height: 1).offset(y: -1) }
        .animation(.easeOut(duration: 0.2), value: rows.count)
        // Build 18: the selected voice / sound / overlay's row is always in view (with a panel open
        // only two rows show; the selected overlay's row was hidden below, so it could not be
        // dragged or trimmed).
        .onChange(of: selection) { _, _ in revealSelectedRow() }
        .onChange(of: compact) { _, _ in revealSelectedRow() }
        .onChange(of: rows.count) { _, _ in revealSelectedRow() }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("timelineV4")
        .accessibilityValue(String(format: "view %.1f line %.1f", viewStart, lineTarget ?? playback.currentTime))
        .fullScreenCover(isPresented: $coverOpen) {
            CoverEditorView(projectID: model.project.projectID, item: playback.player.currentItem, duration: duration) {
                coverOpen = false
                coverVersion += 1
            }
        }
    }

    @ViewBuilder
    private func lowerRow(_ row: LowerRow, width: CGFloat, x: @escaping (Double) -> CGFloat) -> some View {
        switch row {
        case .voice: voiceTrack(width: width, x: x)
        case .sounds: soundTrack(width: width, x: x)
        case .layer(let layer): overlayTrack(layer: layer, width: width, x: x)
        }
    }

    /// The row (under the video) of the selected item, if any.
    private var selectedRowIndex: Int? {
        switch selection {
        case .voiceOver?: return rows.firstIndex(of: .voice)
        case .sound(let id)?:
            if model.audioClips.first(where: { $0.id == id })?.kind == .voice { return rows.firstIndex(of: .voice) }
            return rows.firstIndex(of: .sounds)
        case .overlay(let id, isText: false)?:
            let layer = model.overlaysOnScreen.first { $0.id == id }?.style.layer ?? 0
            return rows.firstIndex(of: .layer(layer))
        case .overlay(_, isText: true)?, .broll?: return rows.firstIndex(of: .layer(0))
        default: return nil
        }
    }

    private func revealSelectedRow() {
        guard let index = selectedRowIndex else { return }
        let visible = max(1, Int(((timelineHeight - Self.lowerTop) / Self.rowHeight).rounded(.down)))
        let top = CGFloat(index) * Self.rowHeight
        let current = min(rowScroll, maxRowScroll)
        if top < current {
            withAnimation(.easeOut(duration: 0.2)) { rowScroll = top }
        } else if index >= Int((current / Self.rowHeight).rounded()) + visible {
            withAnimation(.easeOut(duration: 0.2)) { rowScroll = min(maxRowScroll, CGFloat(index - visible + 1) * Self.rowHeight) }
        }
    }

    /// The time at the left edge of the tracks (the line stands in the middle).
    private var viewStart: Double {
        (scrubTime ?? playback.currentTime) - Double(Self.playheadX(width: tracksWidth) / pixelsPerSecond)
    }

    /// Time shown at the cursor's resting place: the playhead, but never so far that the cut's end
    /// leaves the right part of the timeline (the room before the video "+").
    /// Where the white line stands: the middle of the tracks (right of the icon column), as in CapCut.
    static func playheadX(width: CGFloat) -> CGFloat { (cursorX + max(0, width - cursorX) / 2).rounded() }

    private var visibleSeconds: Double {
        TimelineViewport.visibleSeconds(tracksWidth: tracksWidth, pixelsPerSecond: pixelsPerSecond)
    }

    static func scrollTime(now: Double, duration: Double, width: CGFloat, pixelsPerSecond: CGFloat) -> Double {
        let visible = Double(max(40, width - cursorX - 40) / pixelsPerSecond)
        return min(now, max(0, duration - visible))
    }

    /// A row's grey lane, from 0:00 (`left`) to the right edge.
    private func band(width: CGFloat, y: CGFloat, height: CGFloat, left: CGFloat) -> some View {
        let from = max(0, left)
        return RoundedRectangle(cornerRadius: 6).fill(Color(fixed: 0xFFFFFF))
            .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color(fixed: 0xE3E7EE), lineWidth: 1))
            .frame(width: max(0, width - from + 8), height: max(0, height - 4))
            .offset(x: from, y: y + 2)
            .allowsHitTesting(false)
    }

    private func timeLabel(_ now: Double) -> some View {
        HStack(spacing: 4) {
            Text(EditorTime.clock(scrubTime ?? now)).font(.system(size: 17, weight: .semibold)).foregroundStyle(Color(fixed: 0x1A1F36))
            Text(L10n.tr("/ \(EditorTime.clock(duration))")).font(.system(size: 17, weight: .medium)).foregroundStyle(CS.wiSecondary)
        }
        .monospacedDigit()
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("timelineTime")
    }

    private func plusButton(action: @escaping () -> Void, label: String) -> some View {
        Button(action: action) {
            Text(L10n.tr("+")).font(.system(size: 18, weight: .medium)).foregroundStyle(CS.wiInk)
                .frame(width: 24, height: 24)
                .background(Color(fixed: 0xFFFFFF), in: RoundedRectangle(cornerRadius: 6))
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color(fixed: 0xC9CFD9), lineWidth: 1))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }

    // MARK: Row names and icons (before 0:00, sliding with the tracks, like CutAI)

    /// Editor v6.1 (Figma 3308:123): "Video sound" (tap = sound on / off) and the Cover tile, left of the video row.
    private func videoRowHeader(x0: CGFloat) -> some View {
        let muted = model.videoTrackVolume <= 0.001
        return ZStack(alignment: .topLeading) {
            Button(action: onToggleVideoSound) {
                VStack(spacing: 2) {
                    Image(systemName: muted ? "speaker.slash.fill" : "speaker.wave.2.fill")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(muted ? CS.error : Color(fixed: 0x1A1F36))
                        .frame(height: 20)
                    Text(L10n.tr(muted ? "Sound\noff" : "Video\nsound"))
                        .font(CS.inter(11, .medium)).foregroundStyle(CS.wiSecondary)
                        .multilineTextAlignment(.center).lineLimit(2)
                }
                .frame(width: 62, height: 56)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .offset(x: x0 - 135, y: Self.videoBandY)
            .accessibilityLabel(L10n.tr(muted ? "Turn the video sound on" : "Video sound"))
            .accessibilityIdentifier("rowVideoSound")
            .accessibilityValue(muted ? "off" : "on")
            Button { playback.pause(); coverOpen = true } label: {
                ZStack {
                    if let cover = coverPicture ?? firstFrame {
                        Image(uiImage: cover).resizable().scaledToFill()
                    } else {
                        Color(fixed: 0x1A1F36)
                    }
                    Color.black.opacity(0.35)
                    VStack(spacing: 3) {
                        Image(systemName: "pencil").font(.system(size: 12, weight: .bold))
                        Text(L10n.tr("Cover")).font(CS.inter(11, .semibold))
                    }
                    .foregroundStyle(Color(fixed: 0xFFFFFF))
                }
                .frame(width: 49, height: 54)
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            }
            .buttonStyle(.plain)
            .offset(x: x0 - 72, y: Self.videoBandY + 1)
            .accessibilityIdentifier("timelineCover")
        }
        .opacity(x0 > 8 ? 1 : 0)
        .allowsHitTesting(x0 > 8)
    }

    private func loadFirstFrame() async {
        try? await Task.sleep(nanoseconds: 600_000_000)          // the player builds its item first
        guard let item = playback.player.currentItem else { return }
        let generator = AVAssetImageGenerator(asset: item.asset)
        generator.videoComposition = item.videoComposition
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 200, height: 200)
        if let cg = try? await generator.image(at: CMTime(seconds: 0.1, preferredTimescale: 600)).image {
            firstFrame = UIImage(cgImage: cg)
        }
    }

    /// The cover picked for this cut (or the first frame of the strip when there is none yet).
    private var coverPicture: UIImage? {
        _ = coverVersion
        return CoverStore.image(model.project.projectID)
    }

    private func rowIcons(scrollY: CGFloat, height: CGFloat, x0: CGFloat) -> some View {
        let layers = rows.filter { if case .layer = $0 { return true } else { return false } }.count
        return ZStack(alignment: .topLeading) {
            ZStack(alignment: .topLeading) {
                ForEach(Array(rows.enumerated()), id: \.element) { index, row in
                    Group {
                        switch row {
                        case .voice:
                            rowIcon("Ed4RowMic", label: "Voice-over", action: onAddVoice)
                        case .sounds:
                            Image(systemName: "music.note").font(.system(size: 15, weight: .semibold))
                                .foregroundStyle(CS.wiInk)
                                .frame(width: 30, height: 30)
                                .background(Color(fixed: 0xFFFFFF), in: RoundedRectangle(cornerRadius: 8))
                                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color(fixed: 0xE0E5EC), lineWidth: 1))
                                .accessibilityLabel(L10n.tr("Sounds"))
                        case .layer(let layer):
                            rowIcon("Ed4RowLayers", label: "Overlay layer \(layer + 1)", action: onAddOverlay)
                                .overlay(alignment: .topTrailing) {
                                    if layers > 1 { LayerBadge(number: layer + 1).offset(x: 6, y: -6) }
                                }
                        }
                    }
                    .offset(x: x0 - 52, y: CGFloat(index) * Self.rowHeight + 3)
                }
            }
            .offset(y: Self.lowerTop - scrollY)
            .mask(alignment: .topLeading) {
                Rectangle().frame(width: max(0, x0 - 8), height: max(0, height - Self.lowerTop)).offset(y: Self.lowerTop)
            }
        }
        .opacity(x0 > 8 ? 1 : 0)
        .allowsHitTesting(x0 > 8)
    }

    private func rowIcon(_ image: String, label: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(image).renderingMode(.template).resizable().frame(width: 16, height: 16)
                .foregroundStyle(CS.wiInk)
                .frame(width: 30, height: 30)
                .background(Color(fixed: 0xFFFFFF), in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color(fixed: 0xE0E5EC), lineWidth: 1))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }

    // MARK: Gestures

    /// Editor v6.1 (PO 19 Dec, like CutAI): a finger sliding the tracks sideways moves the time under the still line in
    /// the middle; up / down over the rows under the video slides them (when there are more).
    private var scrub: some Gesture {
        DragGesture(minimumDistance: 6)
            .onChanged { value in
                guard keyframeDrag == nil else { return }
                if dragAxisVertical == nil {
                    dragAxisVertical = abs(value.translation.height) > abs(value.translation.width)
                        && value.startLocation.y > Self.lowerTop && maxRowScroll > 0
                }
                if dragAxisVertical == true {
                    if rowScrollStart == nil { rowScrollStart = rowScroll }
                    rowScroll = max(0, min(maxRowScroll, (rowScrollStart ?? 0) - value.translation.height))
                    return
                }
                if panStart == nil {
                    stopGlide()
                    panStart = scrubTime ?? playback.currentTime
                    playback.pause()
                    lineDrag = true
                }
                let target = min(max(0, (panStart ?? 0) - Double(value.translation.width / pixelsPerSecond)), duration)
                scrubTime = target
                lineTarget = target
                playback.seek(to: target)
            }
            .onEnded { value in
                // PO 20 Dec: a flick keeps the tracks sliding after the finger lets go, slowing down (like CutAI).
                let flick = value.predictedEndTranslation.width - value.translation.width
                if dragAxisVertical != true, panStart != nil, abs(flick) > 24 {
                    let from = scrubTime ?? playback.currentTime
                    glide(from: from, to: min(max(0, from - Double(flick * 1.6 / pixelsPerSecond)), duration))
                }
                #if DEBUG
                NSLog("CUTSELLB17 scrub_end t=%.2f vertical=%@", playback.currentTime, dragAxisVertical == true ? "yes" : "no")
                #endif
                dragStartTime = nil
                rowScrollStart = nil
                dragAxisVertical = nil
                lineDrag = false
                panStart = nil
                lineFingerX = nil
                edgeTimer?.invalidate()
                edgeTimer = nil
                // the line stays where the finger left it while the player lands there
                if glideTimer == nil {
                    let landing = scrubTime
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { if scrubTime == landing, glideTimer == nil { scrubTime = nil } }
                }
            }
    }

    /// The slide after a flick: eases out over about 0.7 s, moving the time (and the picture) as it goes.
    private func glide(from: Double, to: Double) {
        stopGlide()
        let start = Date()
        let length = 0.7
        glideTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60, repeats: true) { timer in
            let t = min(1, Date().timeIntervalSince(start) / length)
            let eased = 1 - pow(1 - t, 3)
            let now = from + (to - from) * eased
            scrubTime = now
            lineTarget = now
            playback.seek(to: now)
            if t >= 1 {
                timer.invalidate()
                glideTimer = nil
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { if glideTimer == nil, scrubTime == now { scrubTime = nil } }
            }
        }
    }

    private func stopGlide() {
        glideTimer?.invalidate()
        glideTimer = nil
    }

    /// Two fingers zoom in and out on the same timeline (the line stays in the middle).
    private var zoom: some Gesture {
        MagnificationGesture()
            .onChanged { scale in
                if zoomStart == nil { zoomStart = pixelsPerSecond }
                pixelsPerSecond = max(Self.minZoom, min(Self.maxZoom, (zoomStart ?? 30) * scale))
            }
            .onEnded { _ in zoomStart = nil }
    }

    // MARK: Ruler: "00:00 • 00:02 • 00:04" sliding with the tracks

    /// The ruler starts right of the time ("00:03 / 00:54").
    static let rulerLeft: CGFloat = 172

    private func ruler(width: CGFloat, x: @escaping (Double) -> CGFloat) -> some View {
        let step = Self.labelStep(pixelsPerSecond)
        let first = max(0, Int(viewStart / step) - 1)
        let last = Int((viewStart + Double(width / pixelsPerSecond)) / step) + 1
        return ZStack(alignment: .topLeading) {
            ForEach(first...max(first, last), id: \.self) { index in
                let seconds = Double(index) * step
                let px = x(seconds)
                if seconds <= duration + 0.01, px > Self.rulerLeft, px < width - 14 {
                    Text(EditorTime.clock(seconds))
                        .font(.system(size: 12.5, weight: .medium)).monospacedDigit()
                        .foregroundStyle(CS.wiSecondary)
                        .fixedSize()
                        .position(x: px, y: 6)
                }
                let mid = x(seconds + step / 2)
                if seconds + step / 2 <= duration, mid > Self.rulerLeft - 10, mid < width - 4 {
                    Text(L10n.tr("•")).font(.system(size: 8, weight: .bold)).foregroundStyle(CS.wiSecondary)
                        .position(x: mid, y: 6)
                }
            }
        }
        .frame(width: width, height: 14, alignment: .topLeading)
        .allowsHitTesting(false)
    }

    /// Seconds between ruler labels: about one label every 60 points (2 s at the default zoom).
    static func labelStep(_ pixelsPerSecond: CGFloat) -> Double {
        for step in [0.5, 1, 2, 5, 10, 15, 30, 60] where Double(pixelsPerSecond) * step >= 55 { return step }
        return 120
    }

    static func label(_ seconds: Double) -> String { EditorTime.clock(seconds) }

    // MARK: Video track (frames · caption on top · audio at the bottom)

    private func videoTrack(width: CGFloat, x: @escaping (Double) -> CGFloat) -> some View {
        let clips = model.selectedClips
        let windows = Self.windows(clips: Self.liftOrder(clips, lift: liftDrag), trim: trimDrag)
        return ZStack(alignment: .topLeading) {
            ForEach(Array(windows.enumerated()), id: \.element.clipID) { index, window in
                // While the START edge is dragged its right side stays put and the left side
                // follows the finger; the clips after it move when the finger lifts (ripple).
                let shift = Self.startDragShift(window: window, trim: trimDrag)
                let lifted = liftDrag?.clipID == window.clipID
                // A lifted clip follows the finger; the others already stand in their new places.
                let left = lifted ? x(liftDrag?.originalStart ?? window.start) + (liftDrag?.dx ?? 0)
                                  : x(window.start) + CGFloat(shift / window.speed) * pixelsPerSecond
                let clipWidth = max(4, CGFloat(window.end - window.start) * pixelsPerSecond - 2)
                if left + clipWidth > -40, left < width + 40 {
                    let clip = clips.first { $0["clip_id"]?.stringValue == window.clipID }
                    let isSelected = selection == .video(window.clipID)
                    let caption = model.captionsEnabled ? Self.caption(of: clip, window: window, trim: trimDrag, model: model) : ""
                    ClipBlockV4(
                        url: model.previewVideoURL(forSource: window.sourceID),
                        sourceStart: window.sourceStart,
                        length: window.sourceLength,
                        number: index + 1,
                        caption: caption,
                        speech: trimDrag?.clipID == window.clipID ? trimDrag?.speech ?? [] : Self.speech(of: clip),
                        muted: model.clipIsSilent(window.clipID) || model.videoTrackVolume <= 0.001,
                        width: clipWidth,
                        isSelected: isSelected
                    )
                    .overlay(alignment: .topTrailing) {
                        if model.clipIsSilent(window.clipID) { MuteBadge().padding(.top, 17).padding(.trailing, 4) }
                    }
                    .scaleEffect(lifted ? 1.06 : 1)
                    .shadow(color: .black.opacity(lifted ? 0.6 : 0), radius: lifted ? 8 : 0, y: lifted ? 4 : 0)
                    .zIndex(lifted ? 2 : 0)
                    .offset(x: left, y: lifted ? -4 : 0)
                    .onTapGesture {
                        selection = selection == .video(window.clipID) ? nil : .video(window.clipID)
                    }
                    .accessibilityElement(children: .ignore)
                    .accessibilityAddTraits(.isButton)
                    .accessibilityIdentifier("timelineClip_\(index)")
                    .accessibilityValue("\(isSelected ? "selected" : "")\(model.clipIsSilent(window.clipID) ? " muted" : "")")
                    .overlay(alignment: .bottomTrailing) {
                        if window.speed != 1 {
                            Text(ClipSpeed.label(window.speed))
                                .font(.system(size: 9, weight: .bold)).foregroundStyle(.white)
                                .padding(.horizontal, 4).padding(.vertical, 1)
                                .background(Color(hex: 0x1B46FA), in: RoundedRectangle(cornerRadius: 3))
                                .padding(.trailing, 4).padding(.bottom, 12)
                                .allowsHitTesting(false)
                        }
                    }
                    .gesture(liftGesture(clipID: window.clipID, windowStart: window.start))
                    if isSelected && !lifted {
                        trimHandle(.start, clipID: window.clipID, index: index)
                            .offset(x: left - TrimHandleV4.outside)
                        trimHandle(.end, clipID: window.clipID, index: index)
                            .offset(x: left + clipWidth - TrimHandleV4.width + TrimHandleV4.outside)
                    }
                }
            }
        }
        .frame(width: width, height: 50, alignment: .topLeading)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("videoTrack")
    }

    // MARK: Lift a clip and drop it somewhere else (hold, then drag)

    private func liftGesture(clipID: String, windowStart: Double) -> some Gesture {
        LongPressGesture(minimumDuration: 0.3)
            .sequenced(before: DragGesture(minimumDistance: 0))
            .onChanged { value in
                guard case .second(true, let drag) = value else { return }
                if liftDrag == nil {
                    playback.pause()
                    SnapFeedback.lift()
                    let ids = model.selectedClips.compactMap { $0["clip_id"]?.stringValue }
                    liftDrag = LiftDragState(clipID: clipID, originalStart: windowStart, originalOrder: ids, order: ids)
                }
                guard var lift = liftDrag else { return }
                lift.dx = drag?.translation.width ?? 0
                let clips = model.selectedClips
                let lengths = clips.map { max(0, ($0["end"]?.doubleValue ?? 0) - ($0["start"]?.doubleValue ?? 0)) / ClipSpeed.of($0) }
                if let from = clips.firstIndex(where: { $0["clip_id"]?.stringValue == clipID }) {
                    let center = lift.originalStart + lengths[from] / 2 + Double(lift.dx / pixelsPerSecond)
                    let order = ClipReorder.order(lengths: lengths, from: from, center: center)
                        .compactMap { clips[$0]["clip_id"]?.stringValue }
                    if order != lift.order { SnapFeedback.tick() }
                    lift.order = order
                }
                liftDrag = lift
            }
            .onEnded { _ in
                guard let lift = liftDrag else { return }
                if lift.order != lift.originalOrder {
                    // One save when the finger lifts (the new order is on screen at once).
                    model.reorderNow(clipIDs: lift.order)
                }
                liftDrag = nil
            }
    }

    /// The clips in the order the lifted clip makes (the original order when nothing is lifted).
    static func liftOrder(_ clips: [[String: JSONValue]], lift: LiftDragState?) -> [[String: JSONValue]] {
        guard let lift else { return clips }
        return lift.order.compactMap { id in clips.first { $0["clip_id"]?.stringValue == id } }
    }

    // MARK: Move a voice-over or an overlay sideways (hold, then drag), with magnets

    /// Where things stick: the cursor, the clip joins and the other items' edges.
    private func magnets(excluding id: String) -> [Double] {
        var points: [Double] = [playback.currentTime, 0]
        for window in EditorTracks.clipWindows(model) { points.append(window.start); points.append(window.end) }
        for clip in model.audioClips where clip.id != id { points.append(clip.start); points.append(clip.end) }
        for item in model.overlaysOnScreen where item.id != id { points.append(item.start); points.append(item.end) }
        return points
    }

    /// Hold, then drag (an item that is not selected: a plain swipe still slides the timeline).
    private func moveGesture(kind: MoveDragState.Kind, id: String, start: Double, length: Double) -> some Gesture {
        LongPressGesture(minimumDuration: 0.3)
            .sequenced(before: DragGesture(minimumDistance: 0, coordinateSpace: .global))
            .onChanged { value in
                guard case .second(true, let drag) = value else { return }
                moveChanged(kind: kind, id: id, start: start, length: length, dx: drag?.translation.width ?? 0)
            }
            .onEnded { _ in moveEnded() }
    }

    /// Build 18: a SELECTED overlay, sound or voice moves with a plain drag (like CapCut); no hold.
    private func directMoveGesture(kind: MoveDragState.Kind, id: String, start: Double, length: Double) -> some Gesture {
        DragGesture(minimumDistance: 6, coordinateSpace: .global)
            .onChanged { drag in moveChanged(kind: kind, id: id, start: start, length: length, dx: drag.translation.width) }
            .onEnded { _ in moveEnded() }
    }

    private func moveChanged(kind: MoveDragState.Kind, id: String, start: Double, length: Double, dx: CGFloat) {
        if moveDrag == nil {
            #if DEBUG
            NSLog("CUTSELLB18 move_start kind=%@ selection=%@", "\(kind)", "\(String(describing: selection))")
            #endif
            playback.pause()
            SnapFeedback.lift()
            moveDrag = MoveDragState(kind: kind, id: id, originalStart: start, length: length, start: start)
            switch kind {
            case .voice: selection = .voiceOver(id)
            case .sound: selection = .sound(id)
            case .overlay: selection = .overlay(id, isText: false)
            }
        }
        guard var move = moveDrag else { return }
        let proposed = max(0, move.originalStart + Double(dx / pixelsPerSecond))
        let snapped = TimelineSnap.snapStart(proposed, length: length, magnets: magnets(excluding: id),
                                             pixelsPerSecond: pixelsPerSecond)
        if snapped.snapped != nil && snapped.snapped != move.snappedTo { SnapFeedback.tick() }
        move.snappedTo = snapped.snapped
        move.start = max(0, snapped.start)
        moveDrag = move
    }

    private func moveEnded() {
        guard let move = moveDrag else { return }
        moveDrag = nil
        guard abs(move.start - move.originalStart) >= 0.01 else { return }
        CutSellDiagnostics.log("timeline_item_moved", ["kind": "\(move.kind)", "from": String(format: "%.2f", move.originalStart),
                                                       "to": String(format: "%.2f", move.start)])
        switch move.kind {
        case .voice, .sound:
            // One save when the finger lifts (voices go to the first free place).
            model.moveAudioClip(id: move.id, to: move.start)
        case .overlay:
            let total = max(move.length, model.timelineDuration)
            if model.overlayStyle(move.id).matte {
                // 4 Dec (PO: "the clone is tied to second 0, I can't move when it starts"): a clone lasts as long
                // as the video, so "keep it whole inside the video" pinned it at 0. A clone may start later; its
                // end is cut where the video ends.
                let begin = min(move.start, max(0, model.timelineDuration - 0.3))
                model.setOverlayTime(id: move.id, start: begin, end: min(begin + move.length, max(begin + 0.3, model.timelineDuration)))
                return
            }
            let begin = min(move.start, max(0, total - move.length))
            if model.pendingOverlays.contains(where: { $0.id == move.id }) {
                model.updatePendingOverlay(id: move.id, start: begin, end: begin + move.length)
            } else {
                model.setOverlayTime(id: move.id, start: begin, end: begin + move.length)
            }
        }
    }

    /// Start shown for an item while it is dragged (its saved start otherwise).
    private func shownStart(_ id: String, _ start: Double) -> Double {
        moveDrag?.id == id ? moveDrag?.start ?? start : start
    }

    /// The cut's clips one after the other (no gaps), with the clip being trimmed at its new size.
    static func windows(clips: [[String: JSONValue]], trim: TrimDragState?) -> [EditorTracks.ClipWindow] {
        var cursor = 0.0
        return clips.compactMap { clip in
            let id = clip["clip_id"]?.stringValue
            var start = clip["start"]?.doubleValue ?? 0
            var end = clip["end"]?.doubleValue ?? start
            if let trim, trim.clipID == id {
                if trim.edge == .start { start = trim.value } else { end = trim.value }
            }
            let speed = ClipSpeed.of(clip)
            let length = max(0, end - start) / speed
            defer { cursor += length }
            guard let id, length > 0 else { return nil }
            return EditorTracks.ClipWindow(clipID: id, start: cursor, end: cursor + length, sourceStart: start,
                              sourceID: clip["source_asset_id"]?.stringValue, speed: speed)
        }
    }

    /// Seconds the trimmed clip is drawn to the left while its start edge is dragged outward
    /// (to the right when shortened), so its right side does not move under the finger.
    static func startDragShift(window: EditorTracks.ClipWindow, trim: TrimDragState?) -> Double {
        guard let trim, trim.clipID == window.clipID, trim.edge == .start else { return 0 }
        return trim.value - trim.original
    }

    /// The caption on the clip: the words heard in its (new) window, unless it was written by hand.
    static func caption(of clip: [String: JSONValue]?, window: EditorTracks.ClipWindow, trim: TrimDragState?,
                        model: DraftEditorViewModel) -> String {
        guard let clip else { return "" }
        if let trim, trim.clipID == window.clipID, !TrimMath.captionEditedByHand(clip) {
            return trim.caption
        }
        return clip["caption_text"]?.stringValue ?? clip["text"]?.stringValue ?? ""
    }

    // MARK: Trim handles (white, on the selected clip's edges)

    private func trimHandle(_ edge: TrimEdge, clipID: String, index: Int) -> some View {
        TrimHandleV4(edge: edge, active: trimDrag?.clipID == clipID && trimDrag?.edge == edge,
                     blocked: trimDrag?.clipID == clipID && trimDrag?.edge == edge && trimDrag?.atNeighbor == true)
            .highPriorityGesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in trimChanged(edge: edge, clipID: clipID, index: index, dx: value.translation.width) }
                    .onEnded { _ in trimEnded() }
            )
            .accessibilityLabel(edge == .start ? "Trim the start of the clip" : "Trim the end of the clip")
            .accessibilityIdentifier(edge == .start ? "trimHandleStart" : "trimHandleEnd")
    }

    private func trimChanged(edge: TrimEdge, clipID: String, index: Int, dx: CGFloat) {
        let clips = model.selectedClips
        guard index < clips.count, clips[index]["clip_id"]?.stringValue == clipID else { return }
        if trimDrag == nil {
            playback.pause()
            let clip = clips[index]
            let original = edge == .start ? (clip["start"]?.doubleValue ?? 0) : (clip["end"]?.doubleValue ?? 0)
            let sourceID = clip["source_asset_id"]?.stringValue
            let pool = model.displayDraft?.objectValue.map { TrimMath.wordPool($0, sourceID: sourceID) } ?? []
            trimDrag = TrimDragState(
                clipID: clipID, edge: edge, original: original, value: original,
                limits: TrimMath.limits(clips: clips, index: index, edge: edge,
                                        sourceDuration: model.sourceDuration(forSource: sourceID)),
                otherEdge: edge == .start ? (clip["end"]?.doubleValue ?? 0) : (clip["start"]?.doubleValue ?? 0),
                sourceID: sourceID, pool: pool,
                mirrored: clip["mirror"]?.boolValue == true || model.displayDraft?["mirror"]?.boolValue == true
            )
        }
        guard var drag = trimDrag else { return }
        // The finger moves on the played timeline; a 2x clip covers twice as much of its original.
        let speed = ClipSpeed.of(clips[index])
        let resolved = TrimMath.resolve(proposed: drag.original + Double(dx / pixelsPerSecond) * speed, edge: edge, limits: drag.limits)
        if resolved.atNeighbor && !drag.atNeighbor { TrimHaptics.neighbor() }
        if resolved.passed && !drag.passed { TrimHaptics.passed() }
        if resolved.atSourceEdge && !drag.atSourceEdge { TrimHaptics.sourceEdge() }
        drag.value = resolved.value
        drag.atNeighbor = resolved.atNeighbor
        drag.passed = resolved.passed
        drag.atSourceEdge = resolved.atSourceEdge
        trimDrag = drag
        // The exact frame at the handle and "+0,4 s" on the video.
        let added = edge == .end ? drag.value - drag.original : drag.original - drag.value
        model.trimScrub = TrimScrub(sourceID: drag.sourceID,
                                    sourceTime: edge == .end ? max(drag.otherEdge, drag.value - 1.0 / 30) : drag.value,
                                    delta: added, mirrored: drag.mirrored)
    }

    private func trimEnded() {
        guard let drag = trimDrag else { return }
        model.trimScrub = nil
        // One save when the finger lifts (the new size is on screen at once, ripple included).
        if abs(drag.value - drag.original) >= 0.001 {
            model.trimClip(clipID: drag.clipID, edge: drag.edge, to: drag.value)
        }
        trimDrag = nil
    }

    /// The spoken parts of a clip (source seconds), for its audio strip.
    static func speech(of clip: [String: JSONValue]?) -> [ClosedRange<Double>] {
        let words = clip?["words"]?.arrayValue?.compactMap(\.objectValue) ?? []
        return words.compactMap { word in
            guard let start = word["start"]?.doubleValue, let end = word["end"]?.doubleValue, end > start else { return nil }
            return start...end
        }
    }

    // MARK: Auto Zoom ◇ keyframes (tap = select · drag = move · Delete removes)

    private func keyframes(width: CGFloat, x: @escaping (Double) -> CGFloat) -> some View {
        let marks = model.videoKeyframeMarks
        let on = model.autoZoomEnabled
        return ZStack(alignment: .topLeading) {
            ForEach(marks) { mark in
                diamond(mark, dimmed: mark.isAI && !on, x: x, width: width, y: 25)
            }
        }
        .frame(width: width, height: 50, alignment: .topLeading)
    }

    /// One ◇ (tap = select, the toolbar's Delete removes it; drag = move it in its clip / overlay).
    @ViewBuilder
    private func diamond(_ mark: KeyframeMark, dimmed: Bool, x: @escaping (Double) -> CGFloat, width: CGFloat,
                         y: CGFloat) -> some View {
        let dx = keyframeDrag?.id == mark.id ? keyframeDrag?.dx ?? 0 : 0
        let px = x(mark.time) + dx
        if px > Self.cursorX - 8, px < width + 8 {
            ZoomDiamond(isSelected: selection == .zoom(mark.id), dimmed: dimmed)
                .frame(width: 26, height: 26)
                .contentShape(Rectangle())
                .position(x: px, y: y)
                .onTapGesture { selection = selection == .zoom(mark.id) ? nil : .zoom(mark.id) }
                .gesture(DragGesture(minimumDistance: 4)
                    .onChanged { value in
                        playback.pause()
                        selection = .zoom(mark.id)
                        keyframeDrag = (mark.id, value.translation.width)
                    }
                    .onEnded { value in
                        keyframeDrag = nil
                        let target = mark.time + Double(value.translation.width / pixelsPerSecond)
                        model.moveKeyframe(id: mark.id, to: max(0, min(duration - 0.01, target)))
                    })
                .accessibilityElement()
                .accessibilityLabel(L10n.tr("Keyframe at \(EditorTime.tenths(mark.time))"))
                .accessibilityValue(String(format: "%.2f", mark.time))
                .accessibilityIdentifier(mark.isAI ? "zoomKeyframe" : "userKeyframe")
        }
    }

    // MARK: Voice-over track (draft voice clips, plus recordings still uploading)

    private func audioTrimRange(_ clip: AudioClipItem) -> (start: Double, end: Double) {
        if let trim = audioTrim, trim.id == clip.id { return (trim.start, trim.end) }
        let start = shownStart(clip.id, clip.start)
        return (start, start + clip.length)
    }

    private func voiceTrack(width: CGFloat, x: @escaping (Double) -> CGFloat) -> some View {
        let voices = model.voiceClips.sorted { $0.start < $1.start }
        let pending = model.pendingVoiceOvers.filter { !$0.isMusic }
        let lastEnd = (voices.map(\.end) + pending.map(\.end)).max()
        let labels = Self.voiceLabels(
            voices.enumerated().map { index, clip in
                let range = audioTrimRange(clip)
                return VoiceLabelInput(key: clip.id, title: "Voiceover \(index + 1)", left: x(range.start),
                                       width: max(8, CGFloat(range.end - range.start) * pixelsPerSecond), status: .saved)
            } + pending.enumerated().map { index, item in
                VoiceLabelInput(key: "pending_\(item.id)", title: "Voiceover \(voices.count + index + 1)",
                                left: x(item.start), width: max(8, CGFloat(item.duration) * pixelsPerSecond),
                                status: item.failed ? .failed : .uploading)
            }
        )
        return ZStack(alignment: .topLeading) {
            ForEach(Array(voices.enumerated()), id: \.element.id) { index, clip in
                let range = audioTrimRange(clip)
                let left = x(range.start)
                let blockWidth = max(8, CGFloat(range.end - range.start) * pixelsPerSecond)
                let isSelected = selection == .voiceOver(clip.id)
                if left + blockWidth > -20, left < width + 20 {
                    VoiceBlockV4(
                        title: "Voiceover \(index + 1)",
                        assetID: clip.assetID ?? clip.id,
                        width: blockWidth,
                        isSelected: isSelected,
                        showsLabel: false
                    )
                    .overlay(alignment: .trailing) {
                        if clip.muted || clip.volume <= 0.001 { MuteBadge().padding(.trailing, 3) }
                    }
                    .scaleEffect(moveDrag?.id == clip.id ? 1.05 : 1)
                    .offset(x: left, y: moveDrag?.id == clip.id ? -2 : 0)
                    .onTapGesture { selection = isSelected ? nil : .voiceOver(clip.id) }
                    .highPriorityGesture(directMoveGesture(kind: .voice, id: clip.id, start: clip.start, length: clip.length),
                                             including: isSelected ? .all : .subviews)
                        .gesture(moveGesture(kind: .voice, id: clip.id, start: clip.start, length: clip.length),
                                 including: isSelected ? .subviews : .all)
                    if isSelected && moveDrag == nil {
                        audioTrimHandle(.start, clip: clip).offset(x: left - TrimHandleV4.outside)
                        audioTrimHandle(.end, clip: clip).offset(x: left + blockWidth - TrimHandleV4.width + TrimHandleV4.outside)
                    }
                }
            }
            // Saved a moment ago: on the row at once while it uploads (tap to retry if it failed).
            ForEach(Array(pending.enumerated()), id: \.element.id) { index, item in
                let left = x(item.start)
                let blockWidth = max(8, CGFloat(item.duration) * pixelsPerSecond)
                if left + blockWidth > 0, left < width + 20 {
                    VoiceBlockV4(
                        title: "Voiceover \(voices.count + index + 1)",
                        assetID: item.id,
                        width: blockWidth,
                        isSelected: false,
                        localURL: PendingVoiceOverStore.fileURL(item),
                        status: item.failed ? .failed : .uploading,
                        showsLabel: false
                    )
                    .offset(x: left)
                    .onTapGesture { if item.failed { model.retryPendingVoiceOver(id: item.id) } }
                    .accessibilityLabel(item.failed ? "Voice-over not uploaded. Tap to try again." : "Voice-over uploading")
                }
            }
            // Labels on their own layer, above every block: a short voice's label runs past its
            // end and the next voice's label moves over so no label is ever cut or covered.
            ForEach(labels, id: \.key) { label in
                if label.x + label.width > 0, label.x < width + 20 {
                    VoiceLabelV4(title: label.title, status: label.status, onTab: !label.inside,
                                 selected: label.inside && selection == .voiceOver(label.key))
                        .offset(x: label.x, y: 5)
                }
            }
            if model.needsFirstVoice {
                RecordYourVoicePill(action: onAddVoice).offset(x: max(Self.cursorX + 4, x(0) + 4))
            }
            // "+" only when the row already has a voice: right after the last one and its label.
            if let lastEnd {
                let labelEnd = labels.map { $0.x + $0.width }.max() ?? 0
                // Room for the end trim handle: a drag on the handle must never land on "+" (iPhone probe, 21 Oct).
                let px = max(Self.cursorX + 4, x(lastEnd) + 22, labelEnd + 8)
                if px < width - 24 {
                    plusButton(action: onAddVoice, label: "Add voice-over")
                        .offset(x: px, y: 3)
                }
            }
        }
        .frame(width: width, height: 30, alignment: .topLeading)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("voiceTrack")
    }

    // MARK: Sounds row: CutSell sounds and music from Files

    private func soundTrack(width: CGFloat, x: @escaping (Double) -> CGFloat) -> some View {
        let sounds = model.soundClips.sorted { $0.start < $1.start }
        let pending = model.pendingVoiceOvers.filter(\.isMusic)
        return ZStack(alignment: .topLeading) {
            ForEach(sounds) { clip in
                let range = audioTrimRange(clip)
                let left = x(range.start)
                let blockWidth = max(10, CGFloat(range.end - range.start) * pixelsPerSecond)
                let isSelected = selection == .sound(clip.id)
                if left + blockWidth > -20, left < width + 20 {
                    SoundBlockV5(title: model.title(of: clip), isMusic: clip.kind == .music, width: blockWidth, isSelected: isSelected,
                                 muted: clip.muted || clip.volume <= 0.001, start: range.start)
                        .scaleEffect(moveDrag?.id == clip.id ? 1.05 : 1)
                        .offset(x: left, y: moveDrag?.id == clip.id ? -2 : 0)
                        .onTapGesture { selection = isSelected ? nil : .sound(clip.id) }
                        .highPriorityGesture(directMoveGesture(kind: .sound, id: clip.id, start: clip.start, length: clip.length),
                                             including: isSelected ? .all : .subviews)
                        .gesture(moveGesture(kind: .sound, id: clip.id, start: clip.start, length: clip.length),
                                 including: isSelected ? .subviews : .all)
                    if isSelected && moveDrag == nil {
                        audioTrimHandle(.start, clip: clip).offset(x: left - TrimHandleV4.outside)
                        audioTrimHandle(.end, clip: clip).offset(x: left + blockWidth - TrimHandleV4.width + TrimHandleV4.outside)
                    }
                }
            }
            ForEach(pending) { item in
                SoundBlockV5(title: item.failed ? "Music · tap to retry" : "Music…", isMusic: true,
                             width: max(10, CGFloat(item.duration) * pixelsPerSecond), isSelected: false)
                    .opacity(0.7)
                    .offset(x: x(item.start))
                    .onTapGesture { if item.failed { model.retryPendingVoiceOver(id: item.id) } }
            }
        }
        .frame(width: width, height: 30, alignment: .topLeading)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("soundTrack")
    }

    /// White handles on a selected voice-over or sound: shorter or longer (never past its recording).
    private func audioTrimHandle(_ edge: TrimEdge, clip: AudioClipItem) -> some View {
        TrimHandleV4(edge: edge, active: audioTrim?.id == clip.id && audioTrim?.edge == edge, blocked: audioTrim?.atLimit == true && audioTrim?.edge == edge, height: 30)
            .highPriorityGesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        if audioTrim == nil {
                            playback.pause()
                            audioTrim = AudioTrimState(id: clip.id, edge: edge, start: clip.start, end: clip.end,
                                                       limits: model.audioTrimLimits(clip, edge: edge))
                        }
                        guard var trim = audioTrim else { return }
                        let delta = Double(value.translation.width / pixelsPerSecond)
                        let proposed = TimelineSnap.snap((edge == .start ? clip.start : clip.end) + delta,
                                                         to: magnets(excluding: clip.id), pixelsPerSecond: pixelsPerSecond).value
                        let bounded = min(trim.limits.upperBound, max(trim.limits.lowerBound, proposed))
                        let atLimit = bounded != proposed
                        if atLimit && !trim.atLimit { TrimHaptics.neighbor() }
                        trim.atLimit = atLimit
                        if edge == .start { trim.start = bounded } else { trim.end = bounded }
                        audioTrim = trim
                    }
                    .onEnded { _ in
                        guard let trim = audioTrim else { return }
                        audioTrim = nil
                        let value = trim.edge == .start ? trim.start : trim.end
                        let original = trim.edge == .start ? clip.start : clip.end
                        if abs(value - original) >= 0.01 { model.trimAudioClip(id: clip.id, edge: trim.edge, to: value) }
                    }
            )
            .accessibilityIdentifier(edge == .start ? "audioTrimStart" : "audioTrimEnd")
    }

    struct VoiceLabelInput {
        let key: String
        let title: String
        let left: CGFloat
        let width: CGFloat
        let status: VoiceBlockV4.Status
    }

    struct VoiceLabelPlacement {
        let key: String
        let title: String
        let x: CGFloat
        let width: CGFloat
        let status: VoiceBlockV4.Status
        /// Fits inside its own block (otherwise it sits on its own blue tab).
        let inside: Bool
    }

    /// Where each "Voiceover N" label goes: at its block's start, or just after the previous
    /// label when that one ran long. Never on top of another label, never cut.
    static func voiceLabels(_ inputs: [VoiceLabelInput]) -> [VoiceLabelPlacement] {
        var previousEnd = -CGFloat.greatestFiniteMagnitude
        return inputs.sorted { $0.left < $1.left }.map { input in
            let width = VoiceLabelV4.width(title: input.title, status: input.status)
            let x = max(input.left + 7, previousEnd + 6)
            previousEnd = x + width
            // Inside its block only at its usual place; a label moved over sits on its own tab so it
            // stays readable over the next voice's waveform.
            let inside = x <= input.left + 7.5 && x + width <= input.left + input.width - 4
            return VoiceLabelPlacement(key: input.key, title: input.title, x: x, width: width,
                                       status: input.status, inside: inside)
        }
    }

    // MARK: Overlay rows (one per layer; photos and videos over the video)

    private func overlayTrack(layer: Int, width: CGFloat, x: @escaping (Double) -> CGFloat) -> some View {
        let items = model.overlaysOnScreen.filter { $0.style.layer == layer }
        // Older text overlays and B-roll placements (made before this editor) stay on the first row.
        let legacy = layer == 0 ? legacyOverlayItems : []
        let isTop = layer == max(0, model.topOverlayLayer)
        let ends = items.map(\.end) + legacy.map(\.end)
        return ZStack(alignment: .topLeading) {
            Color.clear
                .frame(width: max(0, width - max(0, x(0))), height: 30)
                .offset(x: max(0, x(0)))
                .accessibilityIdentifier(items.isEmpty && legacy.isEmpty ? "overlayTrackEmpty" : "overlayTrack")
            ForEach(legacy) { item in
                let left = x(item.start)
                let itemWidth = max(10, CGFloat(item.end - item.start) * pixelsPerSecond - 2)
                if left + itemWidth > 0, left < width + 20 {
                    Text(L10n.tr(item.title))
                        .font(CS.inter(10, .semibold))
                        .foregroundStyle(selection == item.selection ? CS.accent : Color(fixed: 0xFFFFFF)).lineLimit(1)
                        .padding(.horizontal, 7)
                        .frame(width: itemWidth, height: 30, alignment: .leading)
                        .background(selection == item.selection ? Color(fixed: 0xFFFFFF) : CS.accent, in: RoundedRectangle(cornerRadius: 7))
                        .overlay(RoundedRectangle(cornerRadius: 7).stroke(selection == item.selection ? CS.accent : .clear, lineWidth: 2))
                        .offset(x: left)
                        .onTapGesture { selection = selection == item.selection ? nil : item.selection }
                }
            }
            ForEach(items) { item in
                let start = overlayTrim?.id == item.id ? overlayTrim?.start ?? item.start : shownStart(item.id, item.start)
                let end = overlayTrim?.id == item.id ? overlayTrim?.end ?? item.end : start + (item.end - item.start)
                let left = x(start)
                let itemWidth = max(10, CGFloat(end - start) * pixelsPerSecond - 2)
                let isSelected = selection == .overlay(item.id, isText: false)
                if left + itemWidth > -30, left < width + 30 {
                    OverlayBlockV4(item: item, title: model.overlayTitle(item.id), width: itemWidth, isSelected: isSelected)
                        .scaleEffect(moveDrag?.id == item.id ? 1.05 : 1)
                        .offset(x: left, y: moveDrag?.id == item.id ? -2 : 0)
                        .onTapGesture {
                            #if DEBUG
                            NSLog("CUTSELLB18 overlay_block_tap id=%@ selected=%@", item.id, isSelected ? "yes" : "no")
                            #endif
                            if item.failed { model.retryPendingOverlay(id: item.id); return }
                            selection = isSelected ? nil : .overlay(item.id, isText: false)
                        }
                        .highPriorityGesture(directMoveGesture(kind: .overlay, id: item.id, start: item.start, length: item.end - item.start),
                                             including: isSelected ? .all : .subviews)
                        .gesture(moveGesture(kind: .overlay, id: item.id, start: item.start, length: item.end - item.start),
                                 including: isSelected ? .subviews : .all)
                    if isSelected && moveDrag == nil {
                        overlayTrimHandle(.start, item: item)
                            .offset(x: left - TrimHandleV4.outside)
                        overlayTrimHandle(.end, item: item)
                            .offset(x: left + itemWidth - TrimHandleV4.width + TrimHandleV4.outside)
                    }
                }
            }
            // Keyframe ◇ of the overlays on this row, over their blocks.
            ForEach(items) { item in
                ForEach(model.overlayKeyframeMarks(overlayID: item.id)) { mark in
                    diamond(mark, dimmed: false, x: x, width: width, y: 15)
                }
            }
            // A video overlay whose sound is off shows the mute icon.
            ForEach(items.filter { $0.kind == .video && $0.style.muted }) { item in
                let left = x(shownStart(item.id, item.start))
                if left > Self.cursorX - 20, left < width {
                    MuteBadge().offset(x: left + 4, y: 17).allowsHitTesting(false)
                }
            }
            // "+" on the top row once there is something: the next overlay can go on a new layer.
            if isTop, let lastEnd = ends.max() {
                let px = max(Self.cursorX + 4, x(lastEnd) + 22)
                if px < width - 24 {
                    plusButton(action: onAddOverlay, label: "Add a photo or video")
                        .offset(x: px, y: 3)
                }
            }
        }
        .frame(width: width, height: 30, alignment: .topLeading)
    }

    private struct LegacyOverlayItem: Identifiable {
        let id: String
        let start: Double
        let end: Double
        let title: String
        let selection: EditorSelection
    }

    private var legacyOverlayItems: [LegacyOverlayItem] {
        var items: [LegacyOverlayItem] = []
        for item in model.textOverlays {
            let id = item["overlay_id"]?.stringValue ?? UUID().uuidString
            let start = item["start"]?.doubleValue ?? 0
            items.append(LegacyOverlayItem(id: id, start: start, end: item["end"]?.doubleValue ?? start + 1,
                                           title: item["text"]?.stringValue ?? "", selection: .overlay(id, isText: true)))
        }
        for placement in model.timelineComposition?.brollPlacements ?? [] {
            items.append(LegacyOverlayItem(id: placement.placementID, start: placement.timelineStartSec,
                                           end: placement.timelineEndSec, title: "Video", selection: .broll(placement.placementID)))
        }
        return items
    }

    /// White handles on a selected overlay's edges: shorter or longer on screen.
    private func overlayTrimHandle(_ edge: TrimEdge, item: OverlayOnScreen) -> some View {
        TrimHandleV4(edge: edge, active: overlayTrim?.id == item.id && overlayTrim?.edge == edge, blocked: false, height: 30)
            .highPriorityGesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        if overlayTrim == nil {
                            #if DEBUG
                            NSLog("CUTSELLB18 overlay_trim_start edge=%@", edge == .start ? "start" : "end")
                            #endif
                            playback.pause()
                            overlayTrim = OverlayTrimState(id: item.id, edge: edge, start: item.start, end: item.end,
                                                           originalStart: item.start, originalEnd: item.end)
                        }
                        guard var trim = overlayTrim else { return }
                        let delta = Double(value.translation.width / pixelsPerSecond)
                        let total = max(item.end, model.timelineDuration)
                        let points = magnets(excluding: item.id)
                        if edge == .start {
                            let proposed = TimelineSnap.snap(max(0, trim.originalStart + delta), to: points, pixelsPerSecond: pixelsPerSecond)
                            // A video overlay cannot start before its own first frame.
                            let earliest = item.kind == .video ? max(0, trim.originalStart - item.sourceStart) : 0
                            trim.start = min(max(earliest, proposed.value), trim.end - 0.2)
                        } else {
                            let proposed = TimelineSnap.snap(trim.originalEnd + delta, to: points, pixelsPerSecond: pixelsPerSecond)
                            trim.end = max(trim.start + 0.2, min(total, proposed.value))
                        }
                        overlayTrim = trim
                    }
                    .onEnded { _ in
                        guard let trim = overlayTrim else { return }
                        overlayTrim = nil
                        let sourceStart = item.kind == .video ? item.sourceStart + (trim.start - trim.originalStart) : nil
                        if model.pendingOverlays.contains(where: { $0.id == item.id }) {
                            model.updatePendingOverlay(id: item.id, start: trim.start, end: trim.end)
                        } else {
                            model.setOverlayTime(id: item.id, start: trim.start, end: trim.end, sourceStart: sourceStart)
                        }
                    }
            )
            .accessibilityIdentifier(edge == .start ? "overlayTrimStart" : "overlayTrimEnd")
    }
}

/// ◇ with a dot in the centre (the Figma keyframe), cyan when selected.
struct ZoomDiamond: View {
    let isSelected: Bool
    var dimmed = false

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 2)
                .fill(isSelected ? CS.cyan : Color(hex: 0x050814))
                .frame(width: 11, height: 11)
                .overlay(RoundedRectangle(cornerRadius: 2).stroke(isSelected ? Color.white : CS.cyan, lineWidth: 1.5))
                .rotationEffect(.degrees(45))
            Circle().fill(isSelected ? Color(hex: 0x050814) : CS.cyan).frame(width: 3.5, height: 3.5)
        }
        .opacity(dimmed ? 0.45 : 1)
        .shadow(color: .black.opacity(0.5), radius: 1.5)
    }
}

/// The frames along a clip. There were never more than 16 (672 points), so the rest of a long clip was blank (PO 30 Dec).
enum ClipTiles {
    static let most = 60

    /// How many frames and how wide each one is: always the whole clip. 42 points, wider only in a very long clip.
    static func layout(width: CGFloat) -> (count: Int, width: CGFloat) {
        let count = max(1, min(most, Int((width / 42).rounded(.up))))
        return (count, max(42, width / CGFloat(count)))
    }
}

/// One clip of the video track (Figma: 50 high, white 1 pt border, 42-wide frames, the caption on
/// top and the clip's audio at the bottom).
private struct ClipBlockV4: View {
    let url: URL?
    let sourceStart: Double
    let length: Double
    let number: Int
    let caption: String
    let speech: [ClosedRange<Double>]
    let muted: Bool
    let width: CGFloat
    let isSelected: Bool

    var body: some View {
        let (tiles, tileWidth) = ClipTiles.layout(width: width)
        ZStack(alignment: .topLeading) {
            HStack(spacing: 0) {
                ForEach(0..<tiles, id: \.self) { index in
                    ClipFrameImage(url: url, seconds: sourceStart + 0.2 + length * Double(index) / Double(tiles))
                        .frame(width: tileWidth, height: 50)
                        .clipped()
                }
            }
            .frame(width: width, height: 50, alignment: .leading)
            .clipped()
            if !caption.isEmpty {
                Text(caption)
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(.white)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .padding(.horizontal, 5)
                    .frame(width: width, height: 15, alignment: .leading)
                    .background(Color.black.opacity(0.45))
            }
            // PO 22 Dec: a clip with no sound (muted, or its sound extracted) shows no sound bars.
            if !muted {
                audioStrip
                    .frame(width: width, height: 10)
                    .background(Color.black.opacity(0.35))
                    .offset(y: 40)
            }
        }
        .frame(width: width, height: 50)
        .clipShape(RoundedRectangle(cornerRadius: 7))
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(isSelected ? CS.accent : Color(fixed: 0xFFFFFF), lineWidth: isSelected ? 3 : 1))
        .overlay {
            if isSelected {
                HStack {
                    RoundedRectangle(cornerRadius: 3).fill(Color(hex: 0xC7CFDB)).frame(width: 7)
                    Spacer()
                    RoundedRectangle(cornerRadius: 3).fill(Color(hex: 0xC7CFDB)).frame(width: 7)
                }
                .padding(.vertical, 1)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(L10n.tr("Clip \(number)"))
    }

    /// Cyan bars where the clip has speech (from the words' times), low where it is quiet.
    private var audioStrip: some View {
        let bars = max(1, Int((width - 4) / 3))
        return HStack(alignment: .bottom, spacing: 1) {
            ForEach(0..<bars, id: \.self) { index in
                RoundedRectangle(cornerRadius: 0.5)
                    .fill(muted ? Color(hex: 0x6F86AE) : CS.cyan)
                    .frame(width: 2, height: level(index, of: bars))
            }
        }
        .padding(.leading, 3)
        .frame(width: width, height: 10, alignment: .bottomLeading)
    }

    private func level(_ index: Int, of count: Int) -> CGFloat {
        let t = sourceStart + length * (Double(index) + 0.5) / Double(count)
        let spoken = speech.isEmpty || speech.contains { $0.contains(t) }
        guard spoken else { return 2 }
        let seed = abs((number &* 131 &+ index &* 7919) % 7)
        return CGFloat(3 + seed)
    }
}

/// "Voiceover N" on the mic row: inside its block, or on its own blue tab when the block is short.
struct VoiceLabelV4: View {
    let title: String
    let status: VoiceBlockV4.Status
    let onTab: Bool
    /// Inside the selected (white) block: blue text.
    var selected = false

    /// Room the label takes (text at 10 pt semibold, plus the upload / retry mark and the tab).
    static func width(title: String, status: VoiceBlockV4.Status) -> CGFloat {
        CGFloat(title.count) * 6.2 + (status == .saved ? 0 : 13) + 12
    }

    var body: some View {
        HStack(spacing: 4) {
            if status == .uploading {
                ProgressView().controlSize(.mini).tint(.white)
            } else if status == .failed {
                Image(systemName: "arrow.clockwise").font(.system(size: 9, weight: .bold)).foregroundStyle(.white)
            }
            Text(L10n.tr(title))
                .font(CS.inter(10, .semibold))
                .foregroundStyle(selected ? CS.accent : Color(fixed: 0xFFFFFF))
                .lineLimit(1)
                .fixedSize()
        }
        .padding(.horizontal, onTab ? 6 : 0)
        .frame(height: 20)
        .background {
            if onTab { Capsule().fill(CS.accent) }
        }
        .fixedSize()
        .allowsHitTesting(false)
        .accessibilityIdentifier("voiceLabel")
    }
}

/// A clip held and dragged to another place in the cut.
struct LiftDragState {
    let clipID: String
    /// Its place on the timeline when it was lifted (seconds).
    let originalStart: Double
    let originalOrder: [String]
    var order: [String]
    var dx: CGFloat = 0
}

/// A voice-over or an overlay held and dragged sideways.
struct MoveDragState {
    enum Kind { case voice, sound, overlay }
    let kind: Kind
    let id: String
    let originalStart: Double
    let length: Double
    var start: Double
    var snappedTo: Double?
}

/// A voice-over / sound edge being dragged (timeline seconds).
struct AudioTrimState {
    let id: String
    let edge: TrimEdge
    var start: Double
    var end: Double
    let limits: ClosedRange<Double>
    var atLimit = false
}

/// The tornasol number on a layer row's icon (Figma 1125:1191).
struct LayerBadge: View {
    let number: Int
    var body: some View {
        Text(L10n.tr("\(number)"))
            .font(.system(size: 9, weight: .semibold)).foregroundStyle(.white)
            .frame(width: 14, height: 14)
            .background(CS.accent, in: Circle())
            .allowsHitTesting(false)
            .accessibilityIdentifier("layerBadge")
    }
}

/// One CutSell sound or music clip on the sounds row.
struct SoundBlockV5: View {
    let title: String
    let isMusic: Bool
    let width: CGFloat
    let isSelected: Bool
    var muted = false
    /// Where it starts on the timeline (read by the UI tests).
    var start: Double = 0

    var body: some View {
        HStack(spacing: 4) {
            Image(systemName: muted ? "speaker.slash.fill" : (isMusic ? "music.note" : "waveform"))
                .font(.system(size: 9, weight: .bold))
            Text(L10n.tr(title)).font(.system(size: 10, weight: .semibold)).lineLimit(1)
        }
        // White Indigo: solid blue with white text; the selected one white with a blue border.
        .foregroundStyle(isSelected ? CS.accent : Color(fixed: 0xFFFFFF))
        .padding(.horizontal, 6)
        .frame(width: width, height: 30, alignment: .leading)
        .background(isSelected ? Color(fixed: 0xFFFFFF) : CS.accent, in: RoundedRectangle(cornerRadius: 7))
        .clipShape(RoundedRectangle(cornerRadius: 7))
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(CS.accent, lineWidth: isSelected ? 2 : 0))
        // A short sound (Tap is 0.6 s) is still easy to touch: the touch area is at least 32 wide.
        .frame(width: max(width, 32), alignment: .leading)
        .contentShape(Rectangle())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(muted ? "\(title), muted" : title)
        .accessibilityValue(String(format: "%.2f-%.2f", start, Double(width)))
        .accessibilityIdentifier("soundBlock")
    }
}

/// The small mute icon on a silent clip of the timeline.
struct MuteBadge: View {
    var body: some View {
        Image(systemName: "speaker.slash.fill")
            .font(.system(size: 8, weight: .bold)).foregroundStyle(.white)
            .frame(width: 15, height: 15)
            .background(CS.error.opacity(0.9), in: Circle())
            .accessibilityIdentifier("muteBadge")
    }
}

/// An overlay edge being dragged.
struct OverlayTrimState {
    let id: String
    let edge: TrimEdge
    var start: Double
    var end: Double
    let originalStart: Double
    let originalEnd: Double
}

/// A light knock when something sticks to a magnet, a firmer one when a clip is lifted.
enum SnapFeedback {
    @MainActor static func tick() { UIImpactFeedbackGenerator(style: .light).impactOccurred(intensity: 0.7) }
    @MainActor static func lift() { UIImpactFeedbackGenerator(style: .medium).impactOccurred() }
}

/// One photo / video overlay on the overlay row: its real picture(s), the % while it uploads,
/// "retry" when the upload failed (Figma 1026:3400).
struct OverlayBlockV4: View {
    let item: OverlayOnScreen
    var title: String = ""
    let width: CGFloat
    let isSelected: Bool

    var body: some View {
        let tiles = max(1, min(12, Int((width / 30).rounded(.up))))
        ZStack(alignment: .leading) {
            HStack(spacing: 0) {
                ForEach(0..<tiles, id: \.self) { index in
                    OverlayMediaPicture(url: item.url, kind: item.kind,
                                        seconds: item.sourceStart + (item.end - item.start) * Double(index) / Double(tiles))
                        .frame(width: 30, height: 30).clipped()
                }
            }
            .frame(width: width, height: 30, alignment: .leading)
            .clipped()
            if !title.isEmpty, item.uploading == nil, !item.failed {
                // PO 20 Nov ("todo lo que se overlay en foto o video debe presentarse tal como es"), Figma 14c 3090:733:
                // a photo or video shows its own picture(s); its name goes in a small dark tag on top
                // (selected: the 2 pt blue border below). It used to be a solid blue bar (White Indigo).
                Text(L10n.tr(title)).font(CS.inter(9, .semibold))
                    .foregroundStyle(Color(fixed: 0xFFFFFF))
                    .lineLimit(1)
                    .padding(.horizontal, 4).padding(.vertical, 1)
                    .background(RoundedRectangle(cornerRadius: 4).fill(Color(fixed: 0x0B1020).opacity(0.6)))
                    .padding(.leading, 3)
                    .frame(maxHeight: .infinity, alignment: .top)
                    .padding(.top, 3)
            }
            if let progress = item.uploading {
                Color.black.opacity(0.45)
                Text(L10n.tr("\(Int((progress * 100).rounded()))%"))
                    .font(.system(size: 10, weight: .bold)).monospacedDigit().foregroundStyle(.white)
                    .padding(.leading, 6)
            } else if item.failed {
                CS.error.opacity(0.55)
                Image(systemName: "arrow.clockwise").font(.system(size: 11, weight: .bold)).foregroundStyle(.white)
                    .padding(.leading, 6)
            }
        }
        .frame(width: width, height: 30)
        .clipShape(RoundedRectangle(cornerRadius: 7))
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(CS.accent, lineWidth: isSelected ? 2 : 1))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(item.kind == .video ? "Video overlay" : "Photo overlay")
        .accessibilityIdentifier("overlayBlock")
        .accessibilityValue(String(format: "%@ %.2f-%.2f", item.kind == .video ? "video" : "photo", item.start, item.end))
    }
}

/// State of one clip edge while it is dragged.
struct TrimDragState {
    let clipID: String
    let edge: TrimEdge
    /// The edge's place in the original before the drag (seconds).
    let original: Double
    var value: Double
    let limits: TrimMath.Limits
    /// The clip's other edge (unchanged by this drag).
    let otherEdge: Double
    let sourceID: String?
    /// Every word heard in this original (for the caption and the audio strip while dragging).
    let pool: [[String: JSONValue]]
    let mirrored: Bool
    var atNeighbor = false
    var passed = false
    var atSourceEdge = false

    private var window: (Double, Double) { edge == .start ? (value, otherEdge) : (otherEdge, value) }
    var caption: String { TrimMath.text(of: TrimMath.words(in: pool, start: window.0, end: window.1)) }
    /// The speech of the new window, so the clip's audio strip grows with it.
    var speech: [ClosedRange<Double>] {
        TrimMath.words(in: pool, start: window.0, end: window.1).compactMap { word in
            guard let s = word["start"]?.doubleValue, let e = word["end"]?.doubleValue, e > s else { return nil }
            return s...e
        }
    }
}

/// White handle on a selected clip's edge (CapCut-like): outward brings back hidden material,
/// inward shortens the clip.
struct TrimHandleV4: View {
    static let width: CGFloat = 14
    /// How far it stands outside the clip, so it is easy to grab.
    static let outside: CGFloat = 6
    let edge: TrimEdge
    let active: Bool
    let blocked: Bool
    var height: CGFloat = 50

    var body: some View {
        UnevenRoundedRectangle(
            topLeadingRadius: edge == .start ? 6 : 1, bottomLeadingRadius: edge == .start ? 6 : 1,
            bottomTrailingRadius: edge == .end ? 6 : 1, topTrailingRadius: edge == .end ? 6 : 1)
            .fill(blocked ? Color(hex: 0xFFD60A) : Color.white)
            .frame(width: Self.width, height: height)
            .overlay(Capsule().fill(Color(hex: 0x050814).opacity(0.7)).frame(width: 2.5, height: min(16, height * 0.45)))
            .shadow(color: .black.opacity(active ? 0.5 : 0.3), radius: active ? 4 : 2)
            .scaleEffect(y: active ? 1.06 : 1)
            // A bigger area to grab than what is drawn.
            .contentShape(Rectangle().inset(by: -10))
    }
}

/// One voice-over on its track (Figma: blue #1769FF block, cyan border, "Voiceover 1" and the
/// recording's real waveform in cyan). The label is never cut: on a short block it runs past the
/// block's end on its own blue tab.
struct VoiceBlockV4: View {
    enum Status { case saved, uploading, failed }

    let title: String
    let assetID: String
    let width: CGFloat
    let isSelected: Bool
    var localURL: URL? = nil
    var status: Status = .saved
    /// The timeline draws the labels on their own layer (so they are never covered).
    var showsLabel: Bool = true
    @State private var samples: [Float] = []

    /// Room the label needs inside the block (text + paddings).
    static let labelRoom: CGFloat = 74

    var body: some View {
        let room = Self.labelRoom + (status == .saved ? 0 : 14)
        let labelInside = width >= room
        let waveStart: CGFloat = labelInside ? room - 6 : 4
        let bars = max(2, Int((width - waveStart - 4) / 3.4))
        ZStack(alignment: .leading) {
            // White Indigo: solid blue with a white waveform; the selected one white with a blue border.
            RoundedRectangle(cornerRadius: 7).fill(isSelected ? Color(fixed: 0xFFFFFF) : CS.accent.opacity(status == .saved ? 1 : 0.7))
            HStack(alignment: .center, spacing: 1.4) {
                ForEach(0..<bars, id: \.self) { index in
                    RoundedRectangle(cornerRadius: 1)
                        .fill(isSelected ? CS.accent : Color(fixed: 0xFFFFFF))
                        .frame(width: 2, height: max(3, 17 * CGFloat(level(index, of: bars))))
                }
            }
            .padding(.leading, waveStart)
            .frame(width: width, alignment: .leading)
            .clipped()
        }
        .frame(width: width, height: 30)
        .clipShape(RoundedRectangle(cornerRadius: 7))
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(borderColor, style: borderStyle))
        .overlay(alignment: .leading) { if showsLabel { label(inside: labelInside) } }
        .task(id: assetID) {
            if let url = localURL ?? VoiceOverStore.url(for: assetID) { samples = await Waveform.samples(url: url, count: 90) }
        }
        .accessibilityIdentifier(status == .saved ? "voiceBlock" : "voiceBlockPending")
    }

    private var borderColor: Color {
        if isSelected { return CS.accent }
        return status == .failed ? CS.error : CS.accent
    }

    private var borderStyle: StrokeStyle {
        StrokeStyle(lineWidth: isSelected ? 2 : 1, dash: status == .uploading ? [4, 3] : [])
    }

    private func label(inside: Bool) -> some View {
        HStack(spacing: 4) {
            if status == .uploading {
                ProgressView().controlSize(.mini).tint(.white)
            } else if status == .failed {
                Image(systemName: "arrow.clockwise").font(.system(size: 9, weight: .bold)).foregroundStyle(.white)
            }
            Text(L10n.tr(title))
                .font(CS.inter(10, .semibold))
                .foregroundStyle(isSelected && inside ? CS.accent : Color(fixed: 0xFFFFFF))
                .lineLimit(1)
                .fixedSize()
        }
        .padding(.horizontal, inside ? 0 : 6)
        .frame(height: 20)
        .background {
            if !inside { Capsule().fill(CS.accent) }
        }
        .padding(.leading, 7)
        .fixedSize()
        .allowsHitTesting(false)
    }

    /// Real loudness when the recording is on this iPhone; otherwise an even placeholder pattern.
    private func level(_ index: Int, of count: Int) -> Float {
        if !samples.isEmpty {
            let position = Int(Float(index) / Float(max(1, count)) * Float(samples.count))
            return samples[min(samples.count - 1, position)]
        }
        let seed = abs((assetID.hashValue &+ index &* 7919) % 100)
        return 0.25 + Float(seed) / 140
    }
}

extension EditorTime {
    /// "00:12.4"
    static func precise(_ seconds: Double) -> String { tenths(seconds) }
}
