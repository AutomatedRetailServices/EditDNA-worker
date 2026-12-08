@preconcurrency import AVFoundation
import CoreImage
import SwiftUI

// MARK: - Split screen v2 (PO 8 Dec 2026, Figma 3228:2 / 3228:28)
//
// After the last part: "Adjust your parts". She touches a part and moves it inside its box with her fingers (drag,
// pinch to zoom, turn), Reset puts them back, then "Clean Cut" (pauses and repeats removed, captions) or "Straight
// to edit" (the whole video). Moving the parts happens on the iPhone (free).

struct SplitAdjustView: View {
    let parts: [URL]
    let layout: SplitLayout
    let onBack: () -> Void
    /// The parts as she left them, and whether it goes through Clean Cut.
    let onDone: ([PersonPlacement], Bool) -> Void
    var busy = false

    @State private var moves: [PersonPlacement]
    @State private var selected: Int?
    @State private var start: PersonPlacement?
    @State private var drag: CGSize = .zero
    @State private var pinch: CGFloat = 1
    @State private var turn: Angle = .zero

    private static let blue = Color(fixed: 0x1B46FA), ink = Color(fixed: 0x0B1020), gray = Color(fixed: 0x6B7385)

    init(parts: [URL], layout: SplitLayout, onBack: @escaping () -> Void,
         onDone: @escaping ([PersonPlacement], Bool) -> Void, busy: Bool = false) {
        self.parts = parts; self.layout = layout; self.onBack = onBack; self.onDone = onDone; self.busy = busy
        _moves = State(initialValue: Array(repeating: PersonPlacement(), count: parts.count))
    }

    private var moved: Bool { moves.contains { !$0.isIdentity } }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Button(action: onBack) {
                    Text(verbatim: "‹").font(CS.jakarta(22, .bold)).foregroundStyle(.white)
                        .frame(width: 40, height: 40).background(Color(fixed: 0x0A1020, opacity: 0.55), in: Circle())
                }
                .buttonStyle(.plain).accessibilityIdentifier("splitAdjustBack")
                Text(L10n.tr("Adjust your parts")).font(CS.jakarta(17, .bold)).foregroundStyle(.white)
                Spacer()
                Button { withAnimation(.easeOut(duration: 0.2)) { moves = moves.map { _ in PersonPlacement() } } } label: {
                    Text(verbatim: "↺ " + L10n.tr("Reset")).font(CS.jakarta(14, .bold))
                        .foregroundStyle(moved ? Self.blue : Color(fixed: 0x99A1B3))
                        .frame(width: 92, height: 34).background(Color.white, in: Capsule())
                }
                .buttonStyle(.plain).disabled(!moved).accessibilityIdentifier("splitAdjustReset")
            }
            .padding(.horizontal, 20).padding(.top, 8)
            GeometryReader { geo in
                // the video's own shape (9:16), as big as fits: what she sees is what the video will be
                let h = min(geo.size.height, geo.size.width * 16 / 9), w = h * 9 / 16
                canvas(CGSize(width: w, height: h))
                    .frame(width: w, height: h)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            .padding(.top, 12)
            Text(L10n.tr("Touch a part to move, zoom or turn")).font(CS.jakarta(12, .bold)).foregroundStyle(.white)
                .padding(.horizontal, 16).frame(height: 30)
                .background(Color(fixed: 0x0A1020, opacity: 0.75), in: Capsule())
                .padding(.vertical, 12)
            choices
        }
        .background(Color.black.ignoresSafeArea())
        .overlay {
            if busy {
                Color.black.opacity(0.6).ignoresSafeArea()
                VStack(spacing: 12) {
                    ProgressView().tint(.white)
                    Text(L10n.tr("Putting your parts together…")).font(CS.jakarta(15, .bold)).foregroundStyle(.white)
                }
            }
        }
        .accessibilityIdentifier("splitAdjust")
    }

    // MARK: The parts

    private func canvas(_ size: CGSize) -> some View {
        ZStack(alignment: .topLeading) {
            Color.black
            ForEach(0..<min(parts.count, layout.parts), id: \.self) { i in
                part(i, size: size)
            }
            ForEach(1..<layout.parts, id: \.self) { i in line(i, size: size) }
            if let i = selected { selection(i, size: size) }
        }
        .frame(width: size.width, height: size.height)
        .clipped()
        .contentShape(Rectangle())
        .simultaneousGesture(SpatialTapGesture().onEnded { value in
            selected = (0..<layout.parts).first { layout.rect($0, in: size).contains(value.location) }
        })
        .gesture(SimultaneousGesture(
            DragGesture(minimumDistance: 4).onChanged { value in
                if selected == nil { selected = (0..<layout.parts).first { layout.rect($0, in: size).contains(value.startLocation) } }
                begin(); drag = value.translation; update(size)
            }.onEnded { _ in end() },
            SimultaneousGesture(
                MagnifyGesture().onChanged { value in begin(); pinch = value.magnification; update(size) }.onEnded { _ in end() },
                RotateGesture().onChanged { value in begin(); turn = value.rotation; update(size) }.onEnded { _ in end() })))
    }

    /// One part in its box, moved as she left it (the same maths as the video: SplitCompose.moved).
    private func part(_ i: Int, size: CGSize) -> some View {
        let r = layout.rect(i, in: size)
        let m = moves[i]
        return ZStack(alignment: .topLeading) {
            if layout.sameSpace {
                // the whole picture as filmed, seen through this part's strip
                LoopPart(url: parts[i]).frame(width: size.width, height: size.height)
                    .offset(x: -r.minX, y: -r.minY)
            } else {
                LoopPart(url: parts[i]).frame(width: r.width, height: r.height)
            }
        }
        .frame(width: r.width, height: r.height, alignment: .topLeading)
        .scaleEffect(m.scale)
        .rotationEffect(.degrees(m.rotation))
        .offset(x: CGFloat(m.x) * r.width, y: CGFloat(m.y) * r.height)
        .frame(width: r.width, height: r.height)
        .background(Color.black)
        .clipped()
        .overlay(alignment: .topLeading) {
            Text(verbatim: L10n.tr("Part") + " \(i + 1)").font(CS.jakarta(12, .bold)).foregroundStyle(.white)
                .shadow(color: .black.opacity(0.5), radius: 2).padding(10)
        }
        .offset(x: r.minX, y: r.minY)
        .allowsHitTesting(false)
    }

    private func line(_ i: Int, size: CGSize) -> some View {
        let r = layout.rect(i, in: size)
        return Path { p in
            if r.minX > 1 { p.addRect(CGRect(x: r.minX - 1, y: r.minY, width: 2, height: r.height)) }
            if r.minY > 1 { p.addRect(CGRect(x: r.minX, y: r.minY - 1, width: r.width, height: 2)) }
        }
        .fill(Color.white).allowsHitTesting(false)
    }

    /// Figma 3228:2: white box, blue-ringed corners, the blue turn knob on top.
    private func selection(_ i: Int, size: CGSize) -> some View {
        let r = layout.rect(i, in: size).insetBy(dx: 10, dy: 10)
        return ZStack {
            Rectangle().stroke(Color.white, lineWidth: 2)
            ForEach(0..<4, id: \.self) { c in
                Circle().fill(Color.white).overlay(Circle().stroke(Self.blue, lineWidth: 2)).frame(width: 12, height: 12)
                    .position(x: c % 2 == 0 ? 0 : r.width, y: c < 2 ? 0 : r.height)
            }
            Circle().fill(Self.blue).overlay(Circle().stroke(Color.white, lineWidth: 2)).frame(width: 18, height: 18)
                .position(x: r.width / 2, y: 12)
        }
        .frame(width: r.width, height: r.height)
        .offset(x: r.minX, y: r.minY)
        .allowsHitTesting(false)
    }

    private func begin() {
        guard start == nil, let i = selected else { return }
        start = moves[i]
    }

    private func update(_ size: CGSize) {
        guard let i = selected, let start else { return }
        let r = layout.rect(i, in: size)
        var next = start
        next.x = start.x + Double(drag.width / max(r.width, 1))
        next.y = start.y + Double(drag.height / max(r.height, 1))
        next.scale = start.scale * Double(pinch)
        next.rotation = start.rotation + turn.degrees
        moves[i] = next.clamped()
    }

    private func end() {
        start = nil; drag = .zero; pinch = 1; turn = .zero
    }

    // MARK: Clean Cut or straight to edit (Figma 3228:2 sheet)

    private var choices: some View {
        VStack(spacing: 10) {
            choice("Clean Cut", "Removes pauses and repeats, adds captions", primary: true, id: "splitCleanCut") {
                onDone(moves, true)
            }
            choice("Straight to edit", "Your whole video, nothing cut", primary: false, id: "splitStraightToEdit") {
                onDone(moves, false)
            }
        }
        .padding(.horizontal, 24).padding(.top, 20).padding(.bottom, 8)
        .frame(maxWidth: .infinity)
        .background(Color.white.ignoresSafeArea(edges: .bottom),
                    in: UnevenRoundedRectangle(topLeadingRadius: 24, topTrailingRadius: 24, style: .continuous))
        .disabled(busy)
    }

    private func choice(_ title: String, _ detail: String, primary: Bool, id: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 4) {
                Text(L10n.tr(title)).font(CS.jakarta(17, .bold)).foregroundStyle(primary ? .white : Self.ink)
                Text(L10n.tr(detail)).font(CS.jakarta(12, .medium))
                    .foregroundStyle(primary ? Color(fixed: 0xE0E8FF) : Self.gray)
            }
            .padding(.horizontal, 20).frame(maxWidth: .infinity, alignment: .leading).frame(height: 64)
            .background(primary ? Self.blue : Color(fixed: 0xF2F4FF), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        }
        .buttonStyle(.plain).accessibilityIdentifier(id)
    }
}

// MARK: - Putting moved parts together (a custom compositor: each part is drawn, moved, and kept in its box)

final class SplitMovedInstruction: NSObject, AVVideoCompositionInstructionProtocol {
    struct Part {
        let trackID: CMPersistentTrackID
        let orientation: CGImagePropertyOrientation
        let box: CGRect            // top-left coordinates, in the render size
        let move: PersonPlacement
    }

    let timeRange: CMTimeRange
    let enablePostProcessing = false
    let containsTweening = true
    let requiredSourceTrackIDs: [NSValue]?
    let passthroughTrackID = kCMPersistentTrackID_Invalid
    let parts: [Part]
    let size: CGSize
    let sameSpace: Bool

    init(timeRange: CMTimeRange, parts: [Part], size: CGSize, sameSpace: Bool) {
        self.timeRange = timeRange; self.parts = parts; self.size = size; self.sameSpace = sameSpace
        requiredSourceTrackIDs = parts.map { NSNumber(value: $0.trackID) }
    }
}

final class SplitMovedCompositor: NSObject, AVVideoCompositing {
    let sourcePixelBufferAttributes: [String: Any]? = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
    ]
    let requiredPixelBufferAttributesForRenderContext: [String: Any] = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
    ]
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let lock = NSLock()
    /// A part that has ended stays on its last frame.
    private var last: [CMPersistentTrackID: CIImage] = [:]

    func renderContextChanged(_ newRenderContext: AVVideoCompositionRenderContext) {}

    func startRequest(_ request: AVAsynchronousVideoCompositionRequest) {
        guard let instruction = request.videoCompositionInstruction as? SplitMovedInstruction,
              let out = request.renderContext.newPixelBuffer() else {
            request.finish(with: SplitError.export); return
        }
        let size = instruction.size
        var frame = CIImage(color: .black).cropped(to: CGRect(origin: .zero, size: size))
        for part in instruction.parts {
            var picture: CIImage?
            if let buffer = request.sourceFrame(byTrackID: part.trackID) {
                let image = CIImage(cvPixelBuffer: buffer).oriented(part.orientation)
                picture = image.transformed(by: CGAffineTransform(translationX: -image.extent.minX, y: -image.extent.minY))
                lock.lock(); last[part.trackID] = picture; lock.unlock()
            } else {
                lock.lock(); picture = last[part.trackID]; lock.unlock()
            }
            guard let picture else { continue }
            frame = SplitCompose.moved(picture, box: part.box, move: part.move, size: size, sameSpace: instruction.sameSpace)
                .composited(over: frame)
        }
        context.render(frame, to: out)
        request.finish(withComposedVideoFrame: out)
    }
}

extension SplitCompose {
    /// One upright part picture placed like the video (Core Image coordinates, y up), moved by `move` about its box's
    /// centre and kept inside its box.
    static func moved(_ picture: CIImage, box: CGRect, move: PersonPlacement, size: CGSize, sameSpace: Bool) -> CIImage {
        let upright = picture.extent.size
        let ciBox = CGRect(x: box.minX, y: size.height - box.maxY, width: box.width, height: box.height)
        let place: CGAffineTransform
        if sameSpace {
            // the whole picture fills the frame as it was filmed; only this part's strip shows
            let s = max(size.width / max(upright.width, 1), size.height / max(upright.height, 1))
            place = CGAffineTransform(scaleX: s, y: s)
                .concatenating(CGAffineTransform(translationX: (size.width - upright.width * s) / 2,
                                                 y: (size.height - upright.height * s) / 2))
        } else {
            let s = max(box.width / max(upright.width, 1), box.height / max(upright.height, 1))
            place = CGAffineTransform(scaleX: s, y: s)
                .concatenating(CGAffineTransform(translationX: ciBox.midX - upright.width * s / 2,
                                                 y: ciBox.midY - upright.height * s / 2))
        }
        return picture.transformed(by: place.concatenating(move.transform(in: ciBox))).cropped(to: ciBox)
    }

    /// The parts put together after she moved some of them (the compositor above), with every part's sound.
    static func compose(_ parts: [URL], layout: SplitLayout, moves: [PersonPlacement]) async throws -> LocalVideo {
        if moves.allSatisfy(\.isIdentity) { return try await compose(parts, layout: layout) }
        let composition = AVMutableComposition()
        var placed: [SplitMovedInstruction.Part] = []
        var lengths: [Double] = []
        var audioParams: [AVMutableAudioMixInputParameters] = []
        for (i, url) in parts.enumerated() {
            let asset = AVURLAsset(url: url)
            let duration = try await asset.load(.duration)
            lengths.append(duration.seconds)
            guard let source = try await asset.loadTracks(withMediaType: .video).first,
                  let track = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)
            else { continue }
            try track.insertTimeRange(CMTimeRange(start: .zero, duration: duration), of: source, at: .zero)
            let transform = try await source.load(.preferredTransform)
            placed.append(.init(trackID: track.trackID, orientation: ExportFrameRenderer.orientation(of: transform),
                                box: layout.rect(i, in: size), move: i < moves.count ? moves[i] : PersonPlacement()))
            if let sound = try await asset.loadTracks(withMediaType: .audio).first,
               let audio = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) {
                try audio.insertTimeRange(CMTimeRange(start: .zero, duration: duration), of: sound, at: .zero)
                let params = AVMutableAudioMixInputParameters(track: audio)
                params.setVolume(1, at: .zero)
                audioParams.append(params)
            }
        }
        let total = CMTime(seconds: SplitMath.duration(lengths), preferredTimescale: 600)
        let video = AVMutableVideoComposition()
        video.customVideoCompositorClass = SplitMovedCompositor.self
        video.renderSize = size
        video.frameDuration = CMTime(value: 1, timescale: 30)
        video.instructions = [SplitMovedInstruction(timeRange: CMTimeRange(start: .zero, duration: total), parts: placed,
                                                    size: size, sameSpace: layout.sameSpace)]
        let mix = AVMutableAudioMix()
        mix.inputParameters = audioParams
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("split_\(UUID().uuidString).mov")
        guard let export = AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetHighestQuality) else {
            throw SplitError.export
        }
        export.videoComposition = video
        export.audioMix = mix
        export.outputURL = out
        export.outputFileType = .mov
        export.timeRange = CMTimeRange(start: .zero, duration: total)
        let box = ShopVideoBackground.Box(export)
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            box.value.exportAsynchronously {
                if box.value.status == .completed { continuation.resume() } else {
                    continuation.resume(throwing: box.value.error ?? SplitError.export)
                }
            }
        }
        for url in parts { try? FileManager.default.removeItem(at: url) }
        return LocalVideo(url: out, name: "Split screen", duration: total.seconds, contentType: "video/quicktime")
    }
}
