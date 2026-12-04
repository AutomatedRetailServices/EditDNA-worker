@preconcurrency import AVFoundation
import CoreImage
import CoreImage.CIFilterBuiltins
import Foundation
import simd

/// Clon AR: the videos made from the takes, all on the iPhone.
/// - `makeLiveClone`: after each take, its cut-out (transparent HEVC) for the live preview of the next takes.
/// - `render`: the final video. Background = the LAST take (room + you, with its camera movement); on top, the
///   earlier takes projected with the last take's camera frame by frame, soft edges, light/colour matched; the sound
///   of every take mixed at the same loudness. Same size and format as Record (1080 x 1920 portrait .mov).
enum CloneRender {
    enum RenderError: Error { case noTakes, reader, writer, stalled }

    static let context = CIContext(options: [.cacheIntermediates: false])
    /// 4 Dec (PO: "la piel se pone roja y oscura"): pictures were written with no colour matching (colorSpace nil),
    /// so Core Image's linear light went into the video as if it were normal video light: skin (200,150,120) came out
    /// (158,90,58). Every Clon picture is now written in the camera's own colour (BT.709) and the file says so.
    /// Written back in exactly the colour the takes were read in (a 709 curve on output after an sRGB read made skin
    /// lighter: 200,150,120 -> 208,165,139). Set from the first picture of the last take before each Clon is made.
    nonisolated(unsafe) static var videoColorSpace: CGColorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()

    /// Uses the colour the reader hands out (what Core Image read the take as) for everything written next.
    static func matchColour(to reader: FrameReader) {
        if let space = reader.frame(0)?.colorSpace { videoColorSpace = space }
        CutSellDiagnostics.log("clone_colour", ["space": (videoColorSpace.name as String?) ?? "unnamed"])
    }
    static let colorProperties: [String: String] = [
        AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
        AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]

    // MARK: Reading the takes

    final class FrameReader {
        private let reader: AVAssetReader
        private let output: AVAssetReaderTrackOutput
        private(set) var index = -1
        private(set) var image: CIImage?

        init(url: URL) async throws {
            let asset = AVURLAsset(url: url)
            guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw RenderError.reader }
            reader = try AVAssetReader(asset: asset)
            output = AVAssetReaderTrackOutput(track: track, outputSettings: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
            output.alwaysCopiesSampleData = false
            guard reader.canAdd(output) else { throw RenderError.reader }
            reader.add(output)
            guard reader.startReading() else { throw RenderError.reader }
        }

        var failure: String? {
            reader.status == .failed ? (reader.error as NSError?).map { "\($0.domain) \($0.code)" } ?? "failed" : nil
        }

        /// Frame `target` (frames come in order; a take shorter than the last one keeps its last frame).
        func frame(_ target: Int) -> CIImage? {
            while index < target, let sample = output.copyNextSampleBuffer() {
                index += 1
                if let pixels = CMSampleBufferGetImageBuffer(sample) { image = CIImage(cvPixelBuffer: pixels) }
            }
            return image
        }
    }

    /// The person cut-out of frame `i`: the mask, scaled to the picture and softened (feather ~4 px).
    static func mask(_ take: CloneTake, frame i: Int, feather: Double = 4) -> CIImage? {
        guard let data = take.mask(i), data.count == take.maskWidth * take.maskHeight else { return nil }
        let raw = CIImage(bitmapData: data, bytesPerRow: take.maskWidth,
                          size: CGSize(width: take.maskWidth, height: take.maskHeight), format: .L8, colorSpace: nil)
        let scaled = raw.transformed(by: CGAffineTransform(scaleX: CGFloat(take.width) / CGFloat(take.maskWidth),
                                                           y: CGFloat(take.height) / CGFloat(take.maskHeight)))
        // 4 Dec (PO's clone video: a white glow around the clone's hand, the can and the hoodie): the soft edge used
        // to reach OUT of the person and bring a ring of the wall with it. The mask is first pulled in a little, so
        // the soft edge falls on the person.
        let shrink = CIFilter.morphologyMinimum()
        shrink.inputImage = scaled.clampedToExtent()
        shrink.radius = Float(feather * 1.25)
        let blur = CIFilter.gaussianBlur()
        blur.inputImage = shrink.outputImage ?? scaled.clampedToExtent()
        blur.radius = Float(feather)
        return blur.outputImage?.cropped(to: CGRect(x: 0, y: 0, width: CGFloat(take.width), height: CGFloat(take.height)))
    }

    static func cutOut(_ image: CIImage, mask: CIImage) -> CIImage {
        let blend = CIFilter.blendWithMask()
        blend.inputImage = image
        blend.backgroundImage = CIImage.empty()
        blend.maskImage = mask
        return blend.outputImage ?? image
    }

    // MARK: Live clone (after each take)

    /// The take as a transparent video (only the person), half size, for the live preview.
    static func makeLiveClone(_ take: CloneTake) async throws {
        let reader = try await FrameReader(url: take.videoURL)
        let w = Int(take.width / 2), h = Int(take.height / 2)
        try? FileManager.default.removeItem(at: take.alphaURL)
        let writer = try AVAssetWriter(outputURL: take.alphaURL, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.hevcWithAlpha, AVVideoWidthKey: w, AVVideoHeightKey: h,
            AVVideoColorPropertiesKey: colorProperties])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h])
        guard writer.canAdd(input) else { throw RenderError.writer }
        writer.add(input)
        guard writer.startWriting() else { throw RenderError.writer }
        writer.startSession(atSourceTime: .zero)
        let half = CGAffineTransform(scaleX: 0.5, y: 0.5)
        for i in take.frames.indices {
            let still = Date()
            while !input.isReadyForMoreMediaData {
                if writer.status == .failed { throw writer.error ?? RenderError.writer }
                if Date().timeIntervalSince(still) > 20 { throw RenderError.stalled }
                try await Task.sleep(nanoseconds: 2_000_000)
            }
            // 3 Dec: one autorelease pool per frame (images and buffers piled up over a long take).
            let ok: Bool = autoreleasepool {
                guard let image = reader.frame(i), let mask = CloneRender.mask(take, frame: i),
                      let pool = adaptor.pixelBufferPool else { return true }
                var buffer: CVPixelBuffer?
                CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer)
                guard let buffer else { return true }
                let cut = cutOut(image, mask: mask).transformed(by: half)
                context.render(cut, to: buffer, bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: videoColorSpace)
                return adaptor.append(buffer, withPresentationTime: CMTime(seconds: take.frames[i].t, preferredTimescale: 90_000))
            }
            if !ok { throw writer.error ?? RenderError.writer }
        }
        input.markAsFinished()
        await writer.finishWriting()
        guard writer.status == .completed else { throw writer.error ?? RenderError.writer }
    }

    // MARK: Final video

    /// Output: 1080 x 1920 portrait (the 3:4 sensor picture turned upright and its centre cut to 9:16).
    static let outputSize = CGSize(width: 1080, height: 1920)

    static func portrait(_ landscape: CIImage, width: CGFloat, height: CGFloat) -> CIImage {
        // Sensor picture (landscape) -> upright portrait.
        let upright = landscape.oriented(.right)
        let w = height, h = width                   // portrait size
        let scale = outputSize.height / h
        let scaled = upright.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let cropX = (w * scale - outputSize.width) / 2
        return scaled.transformed(by: CGAffineTransform(translationX: -cropX - scaled.extent.minX, y: -scaled.extent.minY))
            .cropped(to: CGRect(origin: .zero, size: outputSize))
    }

    /// Average colour of a picture (for matching the takes' light and colour).
    static func average(_ image: CIImage) -> SIMD3<Float> {
        let filter = CIFilter.areaAverage()
        filter.inputImage = image
        filter.extent = image.extent
        guard let out = filter.outputImage else { return SIMD3<Float>(0.5, 0.5, 0.5) }
        var pixel = [UInt8](repeating: 0, count: 4)
        context.render(out, toBitmap: &pixel, rowBytes: 4, bounds: CGRect(x: 0, y: 0, width: 1, height: 1),
                       format: .RGBA8, colorSpace: nil)
        return SIMD3<Float>(Float(pixel[0]), Float(pixel[1]), Float(pixel[2])) / 255
    }

    /// Average colour of the room only (the person cut away); nil without a usable mask.
    static func backgroundAverage(_ image: CIImage, mask: CIImage?) -> SIMD3<Float>? {
        guard let mask else { return nil }
        let room = CIFilter.blendWithMask()
        room.inputImage = CIImage.empty()           // where the person is: nothing
        room.backgroundImage = image                // everywhere else: the room
        room.maskImage = mask
        guard let roomOnly = room.outputImage?.cropped(to: image.extent) else { return nil }
        let personShare = average(mask.cropped(to: image.extent)).x     // 0...1 of the frame covered by the person
        let roomShare = max(0.05, 1 - personShare)
        guard personShare < 0.9 else { return nil }
        return average(roomOnly) / roomShare
    }

    static func matched(_ image: CIImage, gain: SIMD3<Float>) -> CIImage {
        let f = CIFilter.colorMatrix()
        f.inputImage = image
        f.rVector = CIVector(x: CGFloat(gain.x), y: 0, z: 0, w: 0)
        f.gVector = CIVector(x: 0, y: CGFloat(gain.y), z: 0, w: 0)
        f.bVector = CIVector(x: 0, y: 0, z: CGFloat(gain.z), w: 0)
        return f.outputImage ?? image
    }

    /// One earlier take, cut out and placed into the last take's camera.
    static func placed(_ clone: CIImage, mask: CIImage, take: CloneTake, frame i: Int,
                       target: CloneMath.Camera, gain: SIMD3<Float>) -> CIImage? {
        guard let corners = CloneMath.cornersInTarget(clone: take.camera(i), anchor: take.anchorPoint, target: target)
        else { return nil }
        let h = CGFloat(target.height)
        func ci(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x, y: h - p.y) }   // Core Image: origin at the bottom
        let warp = CIFilter.perspectiveTransform()
        warp.inputImage = cutOut(matched(clone, gain: gain), mask: mask)
        warp.topLeft = ci(corners[0]); warp.topRight = ci(corners[1])
        warp.bottomRight = ci(corners[2]); warp.bottomLeft = ci(corners[3])
        return warp.outputImage?.cropped(to: CGRect(x: 0, y: 0, width: CGFloat(target.width), height: h))
    }

    /// The final Clon video. `progress` 0...1 on the main queue.
    static func render(_ takes: [CloneTake], progress: @escaping @Sendable (Double) -> Void) async throws -> URL {
        guard let last = takes.last else { throw RenderError.noTakes }
        let started = Date()
        let earlier = Array(takes.dropLast())
        let background = try await FrameReader(url: last.videoURL)
        matchColour(to: background)
        var readers: [FrameReader] = []
        for take in earlier { readers.append(try await FrameReader(url: take.videoURL)) }

        // Light / colour: each earlier take matched to the last one (gain per channel, kept gentle).
        // 3 Dec (PO: "la piel cambia mucho, uno sale marrón"): measured on the BACKGROUND only (the room is the
        // same in every take); the whole-frame average changed with where the person stood and pushed skin
        // towards brown. Without a mask, no correction at all rather than a wrong one.
        var gains: [SIMD3<Float>] = []
        if let ref = background.frame(0) {
            let target = backgroundAverage(ref, mask: CloneRender.mask(last, frame: 0))
            for (k, reader) in readers.enumerated() {
                guard let target, let image = reader.frame(0),
                      let mean = backgroundAverage(image, mask: CloneRender.mask(earlier[k], frame: 0)) else {
                    gains.append(SIMD3<Float>(repeating: 1)); continue
                }
                // 4 Dec (PO: the clones' colour still "nothing like" what was recorded): one brightness factor for
                // the three colours together, never a different one per colour (that tints skin), at most ±5 %.
                // Exposure and white balance are already locked between takes.
                let luma = SIMD3<Float>(0.2126, 0.7152, 0.0722)
                let ratio = simd_dot(target, luma) / max(simd_dot(mean, luma), 0.02)
                gains.append(SIMD3<Float>(repeating: min(max(ratio, 0.95), 1.05)))
            }
        }

        let url = try persistentMediaURL(extension: "mov")
        try? FileManager.default.removeItem(at: url)
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let w = Int(outputSize.width), h = Int(outputSize.height)
        let videoIn = AVAssetWriterInput(mediaType: .video, outputSettings: [
            // 3 Dec: H.264 (was HEVC). In the end-to-end test the HEVC encoder took the first 8 pictures and then
            // nothing for 30 s; H.264 is the codec every phone and TikTok take, and is lighter to make.
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h,
            AVVideoColorPropertiesKey: colorProperties,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 10_000_000,
                                              AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                                              AVVideoAllowFrameReorderingKey: false]])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: videoIn, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h])
        let audioIn = AVAssetWriterInput(mediaType: .audio, outputSettings: [
            AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 48_000, AVNumberOfChannelsKey: 1,
            AVEncoderBitRateKey: 128_000])
        guard writer.canAdd(videoIn), writer.canAdd(audioIn) else { throw RenderError.writer }
        writer.add(videoIn); writer.add(audioIn)
        guard writer.startWriting() else { throw writer.error ?? RenderError.writer }
        writer.startSession(atSourceTime: .zero)

        // Sound first (small): every take from 0 s, same loudness, as long as the last take.
        let sound = try await mixedSound(takes)

        // Pictures and sound.
        // 3 Dec (PO on device: stuck at 14-17 %, then "We couldn't create your clones"; reproduced in the
        // simulator as a writer that stopped taking data): the writer interleaves sound and pictures and decides
        // which one it wants next. Writing them from one loop in turns could wait for the one it did not want.
        // Now each one is pulled by the writer itself on its own queue (Apple's pattern), every picture is made
        // in its own autorelease pool (memory no longer piles up), and if nothing moves for 30 s the writer is
        // cancelled and the error is logged instead of waiting forever.
        let frameCount = last.frames.count
        var made = 0
        let video = ClonePump(input: videoIn, label: "clone.video") {
            if made >= frameCount { return .done }
            let i = made
            let status: FrameStatus = autoreleasepool {
                frameInto(i, t: last.frames[i].t, last: last, earlier: earlier, background: background,
                          readers: readers, gains: gains, adaptor: adaptor)
            }
            switch status {
            case .noPicture:
                if i < frameCount - 1 {
                    CutSellDiagnostics.log("clone_render_short", ["frame": "\(i)", "of": "\(frameCount)",
                                                                  "reader": background.failure ?? "end"])
                }
                return .done
            case .skipped where writer.status == .failed:
                return .failed
            default:
                made += 1
                if i < 3 || i % 15 == 0 {
                    CutSellDiagnostics.log("clone_render_frame", ["frame": "\(i)", "of": "\(frameCount)",
                                                                  "s": String(format: "%.1f", Date().timeIntervalSince(started))])
                }
                if i % 15 == 0 {
                    let p = Double(i) / Double(max(1, frameCount))
                    DispatchQueue.main.async { progress(p) }
                }
                return .appended
            }
        }
        let audio = ClonePump(input: audioIn, label: "clone.audio") {
            if sound.written >= sound.samples.count { return .done }
            return appendChunk(sound, limit: sound.samples.count, input: audioIn) ? .appended : .failed
        }
        let watchdog = Task {
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                let waiting = [video, audio].filter { !$0.isFinished }
                if waiting.isEmpty { return }
                if waiting.allSatisfy({ $0.idle > 30 }) {
                    CutSellDiagnostics.log("clone_render_stalled", [
                        "frame": "\(made)", "of": "\(frameCount)",
                        "sound_s": String(format: "%.2f", Double(sound.written) / sampleRate),
                        "video_done": "\(video.isFinished)", "audio_done": "\(audio.isFinished)",
                        "writer": "\(writer.status.rawValue)"])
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
        if writer.status == .cancelled { throw RenderError.stalled }
        if writer.status == .failed || video.failed || audio.failed { throw writer.error ?? RenderError.writer }
        await writer.finishWriting()
        guard writer.status == .completed else { throw writer.error ?? RenderError.writer }
        CutSellDiagnostics.log("clone_render", [
            "takes": "\(takes.count)", "seconds": String(format: "%.1f", last.duration),
            "render_s": String(format: "%.1f", Date().timeIntervalSince(started))])
        return url
    }

    enum FrameStatus { case written, skipped, noPicture }

    /// One output frame: the last take's picture with the earlier takes' clones placed in it, appended to the writer.
    /// Runs inside an autorelease pool (see `render`).
    private static func frameInto(_ i: Int, t: Double, last: CloneTake, earlier: [CloneTake], background: FrameReader,
                                  readers: [FrameReader], gains: [SIMD3<Float>],
                                  adaptor: AVAssetWriterInputPixelBufferAdaptor) -> FrameStatus {
        guard let original = background.frame(i) else { return .noPicture }
        var picture = original
        let target = last.camera(i)
        // Farthest clone first; the real you of the last take stays in front of clones behind you.
        let order = CloneMath.drawOrder(anchors: earlier.map(\.anchorPoint), target: target)
        let youDepth = CloneMath.depth(of: last.anchorPoint, from: target)
        var youOnTop = false
        for k in order {
            let take = earlier[k]
            let j = CloneMath.frameIndex(at: t, frameTimes: take.frameTimes)
            if !youOnTop, CloneMath.depth(of: take.anchorPoint, from: target) < youDepth,
               let mask = CloneRender.mask(last, frame: i) {
                // From here on clones are in front of you: put you back over the farther ones first.
                picture = cutOut(original, mask: mask).composited(over: picture)
                youOnTop = true
            }
            guard let image = readers[k].frame(j), let cut = CloneRender.mask(take, frame: j),
                  let placedClone = placed(image, mask: cut, take: take, frame: j, target: target,
                                           gain: k < gains.count ? gains[k] : SIMD3<Float>(repeating: 1))
            else { continue }
            picture = placedClone.composited(over: picture)
        }
        if !youOnTop, let mask = CloneRender.mask(last, frame: i),
           order.contains(where: { CloneMath.depth(of: earlier[$0].anchorPoint, from: target) > youDepth }) {
            picture = cutOut(original, mask: mask).composited(over: picture)
        }
        let out = portrait(picture, width: CGFloat(last.width), height: CGFloat(last.height))
        guard let pool = adaptor.pixelBufferPool else { return .skipped }
        var buffer: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer)
        guard let buffer else { return .skipped }
        context.render(out, to: buffer, bounds: CGRect(origin: .zero, size: outputSize), colorSpace: videoColorSpace)
        return adaptor.append(buffer, withPresentationTime: CMTime(seconds: t, preferredTimescale: 90_000)) ? .written : .skipped
    }

    /// One piece of sound (0.1 s at most) up to sample `limit`. false = the writer refused it.
    static func appendChunk(_ sound: SoundCursor, limit: Int, input: AVAssetWriterInput) -> Bool {
        let count = min(4_800, limit - sound.written)
        guard count > 0 else { return true }
        guard let buffer = sampleBuffer(Array(sound.samples[sound.written..<(sound.written + count)]),
                                        at: sound.written) else { sound.written += count; return true }
        guard input.append(buffer) else { return false }
        sound.written += count
        return true
    }

    /// Feeds one writer input when the writer asks for data (on its own queue), until `step` says done or failed.
    final class ClonePump: @unchecked Sendable {
        enum Step { case appended, done, failed }
        let input: AVAssetWriterInput
        let queue: DispatchQueue
        let step: () -> Step
        private let lock = NSLock()
        private var finished = false
        private var lastMove = Date()
        private var continuation: CheckedContinuation<Void, Never>?
        private(set) var failed = false

        init(input: AVAssetWriterInput, label: String, step: @escaping () -> Step) {
            self.input = input; self.queue = DispatchQueue(label: label); self.step = step
        }

        var isFinished: Bool { lock.lock(); defer { lock.unlock() }; return finished }
        /// Seconds since this input last took data (0 once finished).
        var idle: Double { lock.lock(); defer { lock.unlock() }; return finished ? 0 : Date().timeIntervalSince(lastMove) }

        func run() async {
            await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                lock.lock(); continuation = c; let done = finished; lock.unlock()
                if done { finish(failed: false); return }
                input.requestMediaDataWhenReady(on: queue) { [self] in
                    while !isFinished && input.isReadyForMoreMediaData {
                        switch step() {
                        case .appended:
                            lock.lock(); lastMove = Date(); lock.unlock()
                        case .done:
                            finish(failed: false); return
                        case .failed:
                            finish(failed: true); return
                        }
                    }
                }
            }
        }

        /// The watchdog gave up (the writer was cancelled).
        func stop() { finish(failed: true) }

        private func finish(failed: Bool) {
            lock.lock()
            let first = !finished
            finished = true
            if failed { self.failed = true }
            let c = continuation; continuation = nil
            lock.unlock()
            if first { input.markAsFinished() }
            c?.resume()
        }
    }

    // MARK: Sound

    final class SoundCursor {
        let samples: [Float]
        var written = 0
        init(_ samples: [Float]) { self.samples = samples }
    }

    static let sampleRate = 48_000.0

    static func mixedSound(_ takes: [CloneTake]) async throws -> SoundCursor {
        var all: [[Float]] = []
        for take in takes { all.append(try await readSound(take.videoURL, seconds: takes.last?.duration ?? take.duration)) }
        let gains = all.map { CloneMath.gain(rms: CloneMath.rms($0)) }
        return SoundCursor(CloneMath.mix(takes: all, gains: gains))
    }

    /// A take's sound as mono 48 kHz floats (silence if it has none).
    static func readSound(_ url: URL, seconds: Double) async throws -> [Float] {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .audio).first else {
            return [Float](repeating: 0, count: Int(seconds * sampleRate))
        }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: sampleRate, AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsNonInterleaved: false,
            AVLinearPCMIsBigEndianKey: false])
        guard reader.canAdd(output) else { throw RenderError.reader }
        reader.add(output)
        guard reader.startReading() else { throw RenderError.reader }
        var out: [Float] = []
        while let sample = output.copyNextSampleBuffer(), let block = CMSampleBufferGetDataBuffer(sample) {
            let length = CMBlockBufferGetDataLength(block)
            var chunk = [Float](repeating: 0, count: length / 4)
            chunk.withUnsafeMutableBytes { raw in
                _ = CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: length, destination: raw.baseAddress!)
            }
            out.append(contentsOf: chunk)
        }
        return out
    }

    /// Floats -> an audio sample buffer (mono 48 kHz) starting at sample `start`.
    static func sampleBuffer(_ samples: [Float], at start: Int) -> CMSampleBuffer? {
        var asbd = AudioStreamBasicDescription(mSampleRate: sampleRate, mFormatID: kAudioFormatLinearPCM,
                                               mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
                                               mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4,
                                               mChannelsPerFrame: 1, mBitsPerChannel: 32, mReserved: 0)
        var format: CMAudioFormatDescription?
        guard CMAudioFormatDescriptionCreate(allocator: nil, asbd: &asbd, layoutSize: 0, layout: nil, magicCookieSize: 0,
                                             magicCookie: nil, extensions: nil, formatDescriptionOut: &format) == noErr,
              let format else { return nil }
        let bytes = samples.count * 4
        var block: CMBlockBuffer?
        guard CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: bytes, blockAllocator: nil,
                                                 customBlockSource: nil, offsetToData: 0, dataLength: bytes,
                                                 flags: kCMBlockBufferAssureMemoryNowFlag,
                                                 blockBufferOut: &block) == kCMBlockBufferNoErr, let block else { return nil }
        let copied = samples.withUnsafeBytes { raw in
            CMBlockBufferReplaceDataBytes(with: raw.baseAddress!, blockBuffer: block, offsetIntoDestination: 0, dataLength: bytes)
        }
        guard copied == kCMBlockBufferNoErr else { return nil }
        var sample: CMSampleBuffer?
        guard CMAudioSampleBufferCreateReadyWithPacketDescriptions(
            allocator: nil, dataBuffer: block, formatDescription: format, sampleCount: samples.count,
            presentationTimeStamp: CMTime(value: CMTimeValue(start), timescale: CMTimeScale(sampleRate)),
            packetDescriptions: nil, sampleBufferOut: &sample) == noErr else { return nil }
        return sample
    }
}
