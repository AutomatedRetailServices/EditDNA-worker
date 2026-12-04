import AVFoundation
import CoreImage
import CoreImage.CIFilterBuiltins
import Foundation
import simd

/// Clon in layers (PO 4 Dec 2026: "in Edit each clone must be its own line, so the parts can be edited").
/// Instead of one finished video, Clon makes:
///  - the background: the last take (the creator, with her own voice), 1080 x 1920;
///  - one file per earlier take (a clone): 2160 x 1920, the clone's picture in the LEFT half (black around it)
///    and its matte in the RIGHT half (white = the person), with the clone's own voice.
/// The server draws each clone as its own line (media_overlay_render._append_matte_overlay); the editor shows it
/// with `MatteVideoView`. Nothing is cut automatically (clone_job.py), so the lines stay in step.
enum CloneLayers {
    struct Output {
        let background: URL
        let clones: [URL]
    }

    /// Size of a clone file: picture and matte side by side.
    static var packedSize: CGSize { CGSize(width: CloneRender.outputSize.width * 2, height: CloneRender.outputSize.height) }

    static func render(_ takes: [CloneTake], progress: @escaping @Sendable (Double) -> Void) async throws -> Output {
        guard let last = takes.last else { throw CloneRender.RenderError.noTakes }
        let earlier = Array(takes.dropLast())
        let layers = Double(takes.count)
        let frameTimes = last.frames.map(\.t)

        // Loudness: the same per-take gains the one-file Clon used, so the voices sound the same.
        var sounds: [[Float]] = []
        for take in takes { sounds.append(try await CloneRender.readSound(take.videoURL, seconds: last.duration)) }
        let soundGains = sounds.map { CloneMath.gain(rms: CloneMath.rms($0)) }
        func cursor(_ k: Int) -> CloneRender.SoundCursor {
            CloneRender.SoundCursor(sounds[k].map { $0 * soundGains[k] })
        }

        // Background: the last take turned upright.
        let background = try await CloneRender.FrameReader(url: last.videoURL)
        CloneRender.matchColour(to: background)
        let backgroundURL = try await write(size: CloneRender.outputSize, frameTimes: frameTimes,
                                            sound: cursor(takes.count - 1), label: "background",
                                            progress: { p in progress(p / layers) }) { i in
            background.frame(i).map { CloneRender.portrait($0, width: CGFloat(last.width), height: CGFloat(last.height)) }
        }

        // Light: one brightness factor per clone (as in the one-file Clon).
        let gains = await brightness(last: last, earlier: earlier)
        var cloneURLs: [URL] = []
        for (k, take) in earlier.enumerated() {
            let reader = try await CloneRender.FrameReader(url: take.videoURL)
            let gain = k < gains.count ? gains[k] : SIMD3<Float>(repeating: 1)
            let done = Double(k + 1)
            let url = try await write(size: packedSize, frameTimes: frameTimes, sound: cursor(k), label: "clone\(k + 1)",
                                      progress: { p in progress((done + p) / layers) }) { i in
                packed(i, t: frameTimes[i], last: last, take: take, reader: reader, gain: gain)
            }
            cloneURLs.append(url)
        }
        DispatchQueue.main.async { progress(1) }
        return Output(background: backgroundURL, clones: cloneURLs)
    }

    /// One clone frame: picture (left) and matte (right), both in the last take's view, upright.
    static func packed(_ i: Int, t: Double, last: CloneTake, take: CloneTake, reader: CloneRender.FrameReader,
                       gain: SIMD3<Float>) -> CIImage? {
        let width = CGFloat(last.width), height = CGFloat(last.height)
        let black = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
        let target = last.camera(i)
        let j = CloneMath.frameIndex(at: t, frameTimes: take.frameTimes)
        var picture = black, matte = black
        if let image = reader.frame(j), let mask = CloneRender.mask(take, frame: j),
           let corners = CloneMath.cornersInTarget(clone: take.camera(j), anchor: take.anchorPoint, target: target),
           let placed = CloneRender.placed(image, mask: mask, take: take, frame: j, target: target, gain: gain) {
            picture = placed.composited(over: black)
            let warp = CIFilter.perspectiveTransform()
            func ci(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x, y: height - p.y) }
            warp.inputImage = CIImage(color: .white).cropped(to: mask.extent).applyingFilter(
                "CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: CIImage.empty(), kCIInputMaskImageKey: mask])
            warp.topLeft = ci(corners[0]); warp.topRight = ci(corners[1])
            warp.bottomRight = ci(corners[2]); warp.bottomLeft = ci(corners[3])
            if let shape = warp.outputImage?.cropped(to: black.extent) { matte = shape.composited(over: black) }
        }
        let left = CloneRender.portrait(picture, width: width, height: height)
        let right = CloneRender.portrait(matte, width: width, height: height)
            .transformed(by: CGAffineTransform(translationX: CloneRender.outputSize.width, y: 0))
        return right.composited(over: left)
    }

    static func brightness(last: CloneTake, earlier: [CloneTake]) async -> [SIMD3<Float>] {
        guard let background = try? await CloneRender.FrameReader(url: last.videoURL), let ref = background.frame(0),
              let target = CloneRender.backgroundAverage(ref, mask: CloneRender.mask(last, frame: 0)) else {
            return earlier.map { _ in SIMD3<Float>(repeating: 1) }
        }
        var gains: [SIMD3<Float>] = []
        for take in earlier {
            guard let reader = try? await CloneRender.FrameReader(url: take.videoURL), let image = reader.frame(0),
                  let mean = CloneRender.backgroundAverage(image, mask: CloneRender.mask(take, frame: 0)) else {
                gains.append(SIMD3<Float>(repeating: 1)); continue
            }
            let luma = SIMD3<Float>(0.2126, 0.7152, 0.0722)
            let ratio = simd_dot(target, luma) / max(simd_dot(mean, luma), 0.02)
            gains.append(SIMD3<Float>(repeating: min(max(ratio, 0.95), 1.05)))
        }
        return gains
    }

    /// Writes one layer (H.264 + its voice) with the same pull-based writer as the one-file Clon
    /// (pictures and sound each pulled by the writer, an autorelease pool per picture, 30 s watchdog).
    static func write(size: CGSize, frameTimes: [Double], sound: CloneRender.SoundCursor, label: String,
                      progress: @escaping @Sendable (Double) -> Void,
                      frame: @escaping (Int) -> CIImage?) async throws -> URL {
        let url = try persistentMediaURL(extension: "mov")
        try? FileManager.default.removeItem(at: url)
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let w = Int(size.width), h = Int(size.height)
        let videoIn = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h,
            AVVideoColorPropertiesKey: CloneRender.colorProperties,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: w > 1080 ? 16_000_000 : 10_000_000,
                                              AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                                              AVVideoAllowFrameReorderingKey: false]])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: videoIn, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h])
        let audioIn = AVAssetWriterInput(mediaType: .audio, outputSettings: [
            AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 48_000, AVNumberOfChannelsKey: 1,
            AVEncoderBitRateKey: 128_000])
        guard writer.canAdd(videoIn), writer.canAdd(audioIn) else { throw CloneRender.RenderError.writer }
        writer.add(videoIn); writer.add(audioIn)
        guard writer.startWriting() else { throw writer.error ?? CloneRender.RenderError.writer }
        writer.startSession(atSourceTime: .zero)

        var made = 0
        let bounds = CGRect(origin: .zero, size: size)
        let video = CloneRender.ClonePump(input: videoIn, label: "clone.layer.video") {
            if made >= frameTimes.count { return .done }
            let i = made
            let ok: Bool? = autoreleasepool {
                guard let image = frame(i) else { return nil }
                guard let pool = adaptor.pixelBufferPool else { return false }
                var buffer: CVPixelBuffer?
                CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer)
                guard let buffer else { return false }
                CloneRender.context.render(image.cropped(to: bounds), to: buffer, bounds: bounds,
                                          colorSpace: CloneRender.videoColorSpace)
                return adaptor.append(buffer, withPresentationTime: CMTime(seconds: frameTimes[i], preferredTimescale: 90_000))
            }
            guard let ok else { return .done }   // the take ended early
            if !ok && writer.status == .failed { return .failed }
            made += 1
            if i % 15 == 0 {
                let p = Double(i) / Double(max(1, frameTimes.count))
                DispatchQueue.main.async { progress(p) }
            }
            return .appended
        }
        let audio = CloneRender.ClonePump(input: audioIn, label: "clone.layer.audio") {
            if sound.written >= sound.samples.count { return .done }
            return CloneRender.appendChunk(sound, limit: sound.samples.count, input: audioIn) ? .appended : .failed
        }
        let watchdog = Task {
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                let waiting = [video, audio].filter { !$0.isFinished }
                if waiting.isEmpty { return }
                if waiting.allSatisfy({ $0.idle > 30 }) {
                    CutSellDiagnostics.log("clone_layer_stalled", ["layer": label, "frame": "\(made)",
                                                                   "of": "\(frameTimes.count)"])
                    writer.cancelWriting()
                    video.stop(); audio.stop()
                    return
                }
            }
        }
        async let videoDone: Void = video.run()
        async let audioDone: Void = audio.run()
        _ = await (videoDone, audioDone)
        watchdog.cancel()
        if writer.status == .cancelled { throw CloneRender.RenderError.stalled }
        if writer.status == .failed || video.failed || audio.failed { throw writer.error ?? CloneRender.RenderError.writer }
        await writer.finishWriting()
        guard writer.status == .completed else { throw writer.error ?? CloneRender.RenderError.writer }
        return url
    }
}
