@preconcurrency import AVFoundation
import SwiftUI
import UIKit

// MARK: - Split screen / Duet (PO 7 Dec 2026, replaces Clon; Figma 3212:2 start, 3212:46 recording)
//
// One person records herself 2, 3 or 4 times in the same place, doing different things; the screen splits and
// every part plays at the same time. While she records part k, the parts already recorded play dimmed in their
// places (heard with headphones) so she can answer them. At the end the iPhone puts the parts together (each part
// fills its box) and the video goes on like a Clon video: no automatic cut (the parts would go out of step).

enum SplitLayout: String, CaseIterable, Identifiable {
    case twoSide, twoTop, three, four
    var id: String { rawValue }

    var parts: Int { switch self { case .twoSide, .twoTop: return 2; case .three: return 3; case .four: return 4 } }

    /// 7 Dec (PO's reference video): side by side, the room is ONE room — each part shows its own strip of the
    /// same camera picture (phone still), so the line between her two selves is not seen. Top/bottom and 4 keep
    /// each part whole in its box (a standing person would be cut in half otherwise).
    var sameSpace: Bool { self == .twoSide || self == .three }

    var title: String {
        switch self { case .twoSide: return "2 · side"; case .twoTop: return "2 · top"; case .three: return "3"; case .four: return "4" }
    }

    /// Part `i`'s box in a frame of `size` (top-left origin, as on screen).
    func rect(_ i: Int, in size: CGSize) -> CGRect {
        let w = size.width, h = size.height
        switch self {
        case .twoSide: return CGRect(x: CGFloat(i) * w / 2, y: 0, width: w / 2, height: h)
        case .twoTop: return CGRect(x: 0, y: CGFloat(i) * h / 2, width: w, height: h / 2)
        case .three: return CGRect(x: CGFloat(i) * w / 3, y: 0, width: w / 3, height: h)
        case .four: return CGRect(x: CGFloat(i % 2) * w / 2, y: CGFloat(i / 2) * h / 2, width: w / 2, height: h / 2)
        }
    }
}

enum SplitMath {
    /// Aspect-fill a `source` picture into `box`: the scale and the crop of the source (its own coordinates).
    static func fill(source: CGSize, box: CGSize) -> (scale: CGFloat, crop: CGRect) {
        let scale = max(box.width / max(source.width, 1), box.height / max(source.height, 1))
        let cw = box.width / scale, ch = box.height / scale
        return (scale, CGRect(x: (source.width - cw) / 2, y: (source.height - ch) / 2, width: cw, height: ch))
    }

    /// The part of the upright camera picture that lands in `box` when the whole picture fills the frame.
    static func strip(_ box: CGRect, crop: CGRect, scale: CGFloat) -> CGRect {
        CGRect(x: crop.minX + box.minX / scale, y: crop.minY + box.minY / scale,
               width: box.width / scale, height: box.height / scale)
    }

    /// The final length: the longest part (the others end and stay on their last frame).
    static func duration(_ parts: [Double]) -> Double { parts.max() ?? 0 }
}

// MARK: Camera (front, video + sound into a file per part)

final class SplitCamera: NSObject, ObservableObject, AVCaptureFileOutputRecordingDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    private let output = AVCaptureMovieFileOutput()
    private let queue = DispatchQueue(label: "cutsell.split.camera")
    private var finished: CheckedContinuation<URL?, Never>?
    @Published var isRecording = false
    @Published var front = true

    func configure() {
        queue.async { [self] in
            session.beginConfiguration()
            session.sessionPreset = .hd1920x1080
            session.inputs.forEach { session.removeInput($0) }
            if let cam = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: front ? .front : .back),
               let input = try? AVCaptureDeviceInput(device: cam), session.canAddInput(input) { session.addInput(input) }
            if let mic = AVCaptureDevice.default(for: .audio), let input = try? AVCaptureDeviceInput(device: mic),
               session.canAddInput(input) { session.addInput(input) }
            if session.outputs.isEmpty, session.canAddOutput(output) { session.addOutput(output) }
            if let connection = output.connection(with: .video) {
                if connection.isVideoRotationAngleSupported(90) { connection.videoRotationAngle = 90 }
                if connection.isVideoMirroringSupported { connection.isVideoMirrored = front }
            }
            session.commitConfiguration()
            if !session.isRunning { session.startRunning() }
        }
    }

    func flip() { front.toggle(); configure() }

    /// After part 1: same light, colour and focus for every part, so the strips join without a visible line.
    func lockLook() {
        queue.async { [self] in
            guard let device = (session.inputs.compactMap { $0 as? AVCaptureDeviceInput }.first { $0.device.hasMediaType(.video) })?.device,
                  (try? device.lockForConfiguration()) != nil else { return }
            if device.isExposureModeSupported(.locked) { device.exposureMode = .locked }
            if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked }
            if device.isFocusModeSupported(.locked) { device.focusMode = .locked }
            device.unlockForConfiguration()
        }
    }
    func stop() { queue.async { [self] in if session.isRunning { session.stopRunning() } } }

    func start() {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("split_part_\(UUID().uuidString).mov")
        queue.async { [self] in output.startRecording(to: url, recordingDelegate: self) }
        isRecording = true
    }

    func finish() async -> URL? {
        await withCheckedContinuation { continuation in
            finished = continuation
            queue.async { [self] in output.stopRecording() }
        }
    }

    func fileOutput(_ output: AVCaptureFileOutput, didFinishRecordingTo url: URL, from connections: [AVCaptureConnection],
                    error: Error?) {
        DispatchQueue.main.async { [self] in
            isRecording = false
            let ok = error == nil || (error as NSError?)?.userInfo[AVErrorRecordingSuccessfullyFinishedKey] as? Bool == true
            finished?.resume(returning: ok ? url : nil)
            finished = nil
        }
    }
}

private struct SplitPreview: UIViewRepresentable {
    let session: AVCaptureSession
    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.layer.session = session
        view.layer.videoGravity = .resizeAspectFill
        return view
    }
    func updateUIView(_ uiView: PreviewView, context: Context) {}
    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        override var layer: AVCaptureVideoPreviewLayer { super.layer as! AVCaptureVideoPreviewLayer }
    }
}

/// A recorded part playing in a loop (muted unless headphones are in, so the mic does not pick it up).
struct LoopPart: UIViewRepresentable {
    let url: URL
    func makeUIView(context: Context) -> PlayerView {
        let view = PlayerView()
        let item = AVPlayerItem(url: url)
        let player = AVQueuePlayer()
        view.looper = AVPlayerLooper(player: player, templateItem: item)
        player.isMuted = !CloneSupport.headphonesConnected
        view.layer.player = player
        view.layer.videoGravity = .resizeAspectFill
        player.play()
        return view
    }
    func updateUIView(_ uiView: PlayerView, context: Context) {}
    static func dismantleUIView(_ uiView: PlayerView, coordinator: ()) { uiView.layer.player?.pause() }
    final class PlayerView: UIView {
        var looper: AVPlayerLooper?
        override class var layerClass: AnyClass { AVPlayerLayer.self }
        override var layer: AVPlayerLayer { super.layer as! AVPlayerLayer }
    }
}

// MARK: Putting the parts together

enum SplitCompose {
    static let size = CGSize(width: 1080, height: 1920)

    static func compose(_ parts: [URL], layout: SplitLayout) async throws -> LocalVideo {
        let composition = AVMutableComposition()
        var instructions: [AVMutableVideoCompositionLayerInstruction] = []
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
            let natural = try await source.load(.naturalSize)
            let transform = try await source.load(.preferredTransform)
            let upright = CGRect(origin: .zero, size: natural).applying(transform).standardized.size
            let box = layout.rect(i, in: size)
            let layer = AVMutableVideoCompositionLayerInstruction(assetTrack: track)
            if layout.sameSpace {
                // the whole picture fills the frame as it was filmed; only this part's strip shows
                let fit = SplitMath.fill(source: upright, box: size)
                layer.setTransform(transform
                    .concatenating(CGAffineTransform(translationX: -fit.crop.minX, y: -fit.crop.minY))
                    .concatenating(CGAffineTransform(scaleX: fit.scale, y: fit.scale)), at: .zero)
                let strip = SplitMath.strip(box, crop: fit.crop, scale: fit.scale)
                layer.setCropRectangle(strip.applying(transform.inverted()).standardized, at: .zero)
            } else {
                let fit = SplitMath.fill(source: upright, box: box.size)
                // upright picture → scaled → its crop's corner at the box's corner
                layer.setTransform(transform
                    .concatenating(CGAffineTransform(translationX: -fit.crop.minX, y: -fit.crop.minY))
                    .concatenating(CGAffineTransform(scaleX: fit.scale, y: fit.scale))
                    .concatenating(CGAffineTransform(translationX: box.minX, y: box.minY)), at: .zero)
                // only the part's own box shows (the crop is in the camera file's own coordinates)
                layer.setCropRectangle(fit.crop.applying(transform.inverted()).standardized, at: .zero)
            }
            instructions.append(layer)
            if let sound = try await asset.loadTracks(withMediaType: .audio).first,
               let audio = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) {
                try audio.insertTimeRange(CMTimeRange(start: .zero, duration: duration), of: sound, at: .zero)
                let params = AVMutableAudioMixInputParameters(track: audio)
                params.setVolume(1, at: .zero)
                audioParams.append(params)
            }
        }
        let total = CMTime(seconds: SplitMath.duration(lengths), preferredTimescale: 600)
        let main = AVMutableVideoCompositionInstruction()
        main.timeRange = CMTimeRange(start: .zero, duration: total)
        main.layerInstructions = instructions
        main.backgroundColor = UIColor.black.cgColor
        let video = AVMutableVideoComposition()
        video.renderSize = size
        video.frameDuration = CMTime(value: 1, timescale: 30)
        video.instructions = [main]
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

enum SplitError: Error { case export }

// MARK: Screens

private enum SplitColor {
    static let blue = Color(fixed: 0x1B46FA)
    static let ink = Color(fixed: 0x0B1020)
    static let gray = Color(fixed: 0x6B7385)
    static let line = Color(fixed: 0xE6E9EF)
    static let red = Color(fixed: 0xF23468)
}

/// Figma 3212:2: title + NEW, layout (2 · side, 2 · top, 3, 4), 4 tips, "Start part 1".
struct SplitStartView: View {
    @Binding var layout: SplitLayout
    let onClose: () -> Void
    let onStart: () -> Void

    static let tips = ["Put your phone on something steady", "Stay inside your part",
                       "When you finish talking, stay and react", "Use headphones to hear your other parts"]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button(action: onClose) {
                Text("✕").font(CS.jakarta(18, .bold)).foregroundStyle(SplitColor.ink).frame(width: 34, height: 34, alignment: .leading)
            }
            .buttonStyle(.plain).padding(.top, 10).accessibilityIdentifier("splitClose")
            HStack(spacing: 12) {
                Text(L10n.tr("Split screen")).font(CS.jakarta(32, .heavy)).foregroundStyle(SplitColor.ink)
                Text(L10n.tr("NEW")).font(CS.jakarta(12, .heavy)).foregroundStyle(.white)
                    .frame(width: 43, height: 19).background(SplitColor.blue, in: RoundedRectangle(cornerRadius: 4))
            }
            .padding(.top, 10)
            Text(L10n.tr("Record yourself 2, 3 or 4 times, doing different things. The screen splits; each part is you."))
                .font(CS.jakarta(15, .medium)).foregroundStyle(SplitColor.gray).fixedSize(horizontal: false, vertical: true)
                .padding(.top, 10)
            Text(L10n.tr("Layout")).font(CS.jakarta(15, .bold)).foregroundStyle(SplitColor.ink).padding(.top, 18)
            HStack(spacing: 10) {
                ForEach(SplitLayout.allCases) { item in layoutTile(item) }
            }
            .padding(.top, 9)
            VStack(alignment: .leading, spacing: 14) {
                ForEach(Self.tips, id: \.self) { tip in
                    HStack(alignment: .top, spacing: 10) {
                        Text("✓").font(CS.jakarta(12, .bold)).foregroundStyle(.white)
                            .frame(width: 20, height: 20).background(SplitColor.blue, in: Circle())
                        Text(L10n.tr(tip)).font(CS.jakarta(15, .medium)).foregroundStyle(SplitColor.ink)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            .padding(16).frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.white, in: RoundedRectangle(cornerRadius: 18))
            .overlay(RoundedRectangle(cornerRadius: 18).stroke(SplitColor.line, lineWidth: 1))
            .padding(.top, 20)
            Spacer(minLength: 12)
            Button(action: onStart) {
                Text(L10n.tr("Start part 1")).font(CS.jakarta(16, .bold)).foregroundStyle(.white)
                    .frame(maxWidth: .infinity).frame(height: 52)
                    .background(CS.ctaGradient, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            }
            .buttonStyle(BubblePress()).accessibilityIdentifier("splitStart")
            .padding(.bottom, 24)
        }
        .padding(.horizontal, 24)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color.white.ignoresSafeArea())
    }

    /// 78×104 tile: a 34×60 phone with the split lines, the name under it.
    private func layoutTile(_ item: SplitLayout) -> some View {
        let on = item == layout
        let ink = on ? SplitColor.blue : SplitColor.gray
        return Button { layout = item } label: {
            VStack(spacing: 8) {
                ZStack {
                    RoundedRectangle(cornerRadius: 6).fill(on ? Color(fixed: 0xE3EAFF) : Color(fixed: 0xF2F2F7))
                    RoundedRectangle(cornerRadius: 6).stroke(ink, lineWidth: 1)
                    GeometryReader { geo in
                        Path { path in
                            let s = geo.size
                            switch item {
                            case .twoSide: path.addRect(CGRect(x: s.width / 2 - 1, y: 0, width: 2, height: s.height))
                            case .twoTop: path.addRect(CGRect(x: 0, y: s.height / 2 - 1, width: s.width, height: 2))
                            case .three:
                                path.addRect(CGRect(x: s.width / 3 - 1, y: 0, width: 2, height: s.height))
                                path.addRect(CGRect(x: 2 * s.width / 3 - 1, y: 0, width: 2, height: s.height))
                            case .four:
                                path.addRect(CGRect(x: s.width / 2 - 1, y: 0, width: 2, height: s.height))
                                path.addRect(CGRect(x: 0, y: s.height / 2 - 1, width: s.width, height: 2))
                            }
                        }
                        .fill(ink)
                    }
                }
                .frame(width: 34, height: 60)
                Text(L10n.tr(item.title)).font(CS.jakarta(12, .bold)).foregroundStyle(on ? SplitColor.blue : SplitColor.ink)
            }
            .padding(.top, 10).frame(width: 78, height: 104, alignment: .top)
            .background(Color.white, in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(on ? SplitColor.blue : Color(fixed: 0xE0E3EB), lineWidth: on ? 2 : 1))
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("splitLayout_\(item.rawValue)")
    }
}

/// The whole flow: start → record part 1…n (Figma 3212:46) → put together → `onUse`.
struct SplitFlowView: View {
    let onClose: () -> Void
    let onUse: (LocalVideo) -> Void

    @StateObject private var camera = SplitCamera()
    @State private var layout: SplitLayout = .twoSide
    @State private var started = false
    @State private var parts: [URL] = []
    @State private var seconds = 0
    @State private var timer: Timer?
    @State private var composing = false
    @State private var failed = false
    /// Split v2 (PO 8 Dec, Figma 3228:2): after the last part she adjusts them, then Clean Cut or straight to edit.
    @State private var adjusting = false

    var body: some View {
        Group {
            if !started {
                SplitStartView(layout: $layout, onClose: onClose, onStart: {
                    started = true
                    camera.configure()
                    CutSellDiagnostics.log("split_start", ["layout": layout.rawValue])
                })
            } else if adjusting {
                SplitAdjustView(parts: parts, layout: layout, onBack: {
                    // back: record the parts again
                    adjusting = false
                    for url in parts { try? FileManager.default.removeItem(at: url) }
                    parts.removeAll()
                    camera.configure()
                }, onDone: { moves, cleanCut in
                    Task { await finish(moves: moves, cleanCut: cleanCut) }
                }, busy: composing)
            } else {
                recording
            }
        }
        .onDisappear { timer?.invalidate(); camera.stop() }
        .alert(L10n.tr("Couldn't put the parts together"), isPresented: $failed) {
            Button(L10n.tr("OK"), role: .cancel) {}
        }
    }

    private var current: Int { min(parts.count, layout.parts - 1) }

    private var recording: some View {
        GeometryReader { geo in
            let size = geo.size
            let box = layout.rect(current, in: size)
            ZStack(alignment: .topLeading) {
                SplitPreview(session: camera.session).ignoresSafeArea()
                // the other parts: recorded ones play dimmed in their place, the rest are dark
                ForEach(0..<layout.parts, id: \.self) { i in
                    if i != current {
                        let r = layout.rect(i, in: size)
                        ZStack {
                            if i < parts.count {
                                if layout.sameSpace {
                                    // the earlier part as filmed (whole picture), seen only in its own strip
                                    LoopPart(url: parts[i]).frame(width: size.width, height: size.height)
                                        .offset(x: -r.minX, y: -r.minY).frame(width: r.width, height: r.height, alignment: .topLeading)
                                        .opacity(0.85)
                                } else {
                                    LoopPart(url: parts[i]).opacity(0.6)
                                }
                            }
                            Color.black.opacity(i < parts.count ? (layout.sameSpace ? 0.08 : 0.25) : 0.55)
                            Text(verbatim: L10n.tr("Part") + " \(i + 1)" + (i < parts.count ? " ✓" : ""))
                                .font(CS.jakarta(13, .bold)).foregroundStyle(.white)
                                .padding(.horizontal, 14).frame(height: 32)
                                .background(Color.black.opacity(0.5), in: Capsule())
                                .frame(maxHeight: .infinity, alignment: .top).padding(.top, 16)
                        }
                        .frame(width: r.width, height: r.height).clipped()
                        .offset(x: r.minX, y: r.minY)
                    }
                }
                // her spot
                RoundedRectangle(cornerRadius: 20).stroke(Color.white.opacity(0.9), lineWidth: 2)
                    .frame(width: box.width - 24, height: box.height - 24)
                    .offset(x: box.minX + 12, y: box.minY + 12)
                Text(L10n.tr("Your spot")).font(CS.jakarta(13, .bold)).foregroundStyle(.white)
                    .padding(.horizontal, 14).frame(height: 32).background(SplitColor.blue, in: Capsule())
                    .frame(width: box.width).offset(x: box.minX, y: box.minY + 16)
                VStack(spacing: 0) {
                    HStack {
                        Button { onClose() } label: {
                            Text("✕").font(CS.jakarta(16, .bold)).foregroundStyle(.white)
                                .frame(width: 40, height: 40).background(Color.black.opacity(0.35), in: Circle())
                        }
                        .accessibilityIdentifier("splitCloseRec")
                        Spacer()
                        HStack(spacing: 8) {
                            Circle().fill(SplitColor.red).frame(width: 9, height: 9).opacity(camera.isRecording ? 1 : 0.4)
                            Text(verbatim: (camera.isRecording ? "REC " + Self.clock(seconds) + " · " : "")
                                 + L10n.tr("Part") + " \(current + 1) " + L10n.tr("of") + " \(layout.parts)")
                                .font(CS.jakarta(14, .bold)).foregroundStyle(.white)
                        }
                        .padding(.horizontal, 16).frame(height: 34).background(Color.black.opacity(0.45), in: Capsule())
                        Spacer()
                        Button { camera.flip() } label: {
                            Image(systemName: "arrow.triangle.2.circlepath.camera").foregroundStyle(.white)
                                .frame(width: 40, height: 40).background(Color.black.opacity(0.35), in: Circle())
                        }
                        .disabled(camera.isRecording || !parts.isEmpty).opacity(parts.isEmpty ? 1 : 0)
                    }
                    .padding(.horizontal, 20).padding(.top, 58)   // full screen: below the Dynamic Island
                    Spacer()
                    Text(L10n.tr("Stay on your side of the line")).font(CS.jakarta(13, .semibold)).foregroundStyle(.white)
                        .padding(.horizontal, 18).frame(height: 32).background(Color.black.opacity(0.5), in: Capsule())
                    recordButton.padding(.top, 60).padding(.bottom, 56)
                }
                .frame(width: size.width, height: size.height)
                if composing {
                    Color.black.opacity(0.6).ignoresSafeArea()
                    VStack(spacing: 12) {
                        ProgressView().tint(.white)
                        Text(L10n.tr("Putting your parts together…")).font(CS.jakarta(15, .bold)).foregroundStyle(.white)
                    }
                    .frame(width: size.width, height: size.height)
                }
            }
        }
        // full screen, so the parts on screen sit exactly where they will be in the video
        .ignoresSafeArea()
        .background(Color.black.ignoresSafeArea())
    }

    /// Figma: 104 grey ring, 90 gradient, 78 black, red 32 square while recording (a dot when not).
    private var recordButton: some View {
        Button { toggle() } label: {
            ZStack {
                Circle().fill(Color(fixed: 0x45474F)).frame(width: 104, height: 104)
                Circle().fill(CS.ctaGradient).frame(width: 90, height: 90)
                Circle().fill(Color(fixed: 0x070910)).frame(width: 78, height: 78)
                if camera.isRecording {
                    RoundedRectangle(cornerRadius: 8).fill(SplitColor.red).frame(width: 32, height: 32)
                } else {
                    Circle().fill(SplitColor.red).frame(width: 56, height: 56)
                }
            }
        }
        .buttonStyle(.plain).disabled(composing).accessibilityIdentifier("splitRecord")
    }

    private func toggle() {
        if camera.isRecording {
            timer?.invalidate()
            Task { @MainActor in
                guard let url = await camera.finish() else { return }
                parts.append(url)
                if parts.count == 1 { camera.lockLook() }
                CutSellDiagnostics.log("split_part", ["part": "\(parts.count)", "of": "\(layout.parts)"])
                if parts.count == layout.parts { camera.stop(); adjusting = true }
            }
        } else {
            seconds = 0
            camera.start()
            timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in Task { @MainActor in seconds += 1 } }
        }
    }

    @MainActor
    private func finish(moves: [PersonPlacement], cleanCut: Bool) async {
        composing = true
        camera.stop()
        do {
            let video = try await SplitCompose.compose(parts, layout: layout, moves: moves)
            // Straight to edit: like a Clon video (the whole video, captions on), see CreateFlowView.
            // Clean Cut (PO 8 Dec): no layers stored, so it goes through Clean Cut like any recording.
            if !cleanCut { CloneLayersStore.shared.put(CloneLayers.Output(background: video.url, clones: []), for: video.url) }
            CutSellDiagnostics.log("split_done", ["parts": "\(layout.parts)", "seconds": "\(Int(video.duration))",
                                                  "clean_cut": cleanCut ? "1" : "0",
                                                  "moved": "\(moves.filter { !$0.isIdentity }.count)"])
            composing = false
            onUse(video)
        } catch {
            composing = false
            failed = true
            adjusting = false
            parts.removeAll()
            camera.configure()
            CutSellDiagnostics.log("split_failed", Retry.fields(error))
        }
    }

    static func clock(_ s: Int) -> String { String(format: "%d:%02d", s / 60, s % 60) }
}
