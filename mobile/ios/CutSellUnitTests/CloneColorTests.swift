import AVFoundation
import CoreImage
import XCTest
@testable import CutSell

/// PO 4 Dec 2026: "la piel se pone roja cuando se unen los videos en Clon". A take of one known skin colour,
/// recorded like the iPhone camera does (H.264, BT.709), must come out of the Clon pipeline with the same colour.
final class CloneColorTests: XCTestCase {
    static let skin: (r: UInt8, g: UInt8, b: UInt8) = (200, 150, 120)

    /// A short 709-tagged video, every pixel the same BGRA colour.
    static func makeSkinVideo(width: Int = 192, height: Int = 108, frames: Int = 6) async throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("skin-\(UUID().uuidString).mov")
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoColorPropertiesKey: [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                                        AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]])
        input.expectsMediaDataInRealTime = false
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height])
        writer.add(input)
        XCTAssertTrue(writer.startWriting())
        writer.startSession(atSourceTime: .zero)
        for i in 0..<frames {
            while !input.isReadyForMoreMediaData { try await Task.sleep(nanoseconds: 5_000_000) }
            var buffer: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &buffer)
            let pixels = buffer!
            CVPixelBufferLockBaseAddress(pixels, [])
            let base = CVPixelBufferGetBaseAddress(pixels)!.assumingMemoryBound(to: UInt8.self)
            let row = CVPixelBufferGetBytesPerRow(pixels)
            for y in 0..<height { for x in 0..<width {
                let p = base + y * row + x * 4
                p[0] = skin.b; p[1] = skin.g; p[2] = skin.r; p[3] = 255
            } }
            CVPixelBufferUnlockBaseAddress(pixels, [])
            adaptor.append(pixels, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: 30))
        }
        input.markAsFinished()
        await writer.finishWriting()
        XCTAssertEqual(writer.status, .completed)
        return url
    }

    /// The middle pixel of the first frame, as iOS decodes it (BGRA, no Core Image in between).
    static func middlePixel(_ url: URL) async throws -> (r: Int, g: Int, b: Int) {
        let asset = AVURLAsset(url: url)
        let track = try await asset.loadTracks(withMediaType: .video).first!
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        reader.add(output)
        reader.startReading()
        let sample = output.copyNextSampleBuffer()!
        let pixels = CMSampleBufferGetImageBuffer(sample)!
        CVPixelBufferLockBaseAddress(pixels, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        let base = CVPixelBufferGetBaseAddress(pixels)!.assumingMemoryBound(to: UInt8.self)
        let p = base + (CVPixelBufferGetHeight(pixels) / 2) * CVPixelBufferGetBytesPerRow(pixels)
            + (CVPixelBufferGetWidth(pixels) / 2) * 4
        return (Int(p[2]), Int(p[1]), Int(p[0]))
    }

    func testSkinKeepsItsColourThroughClon() async throws {
        executionTimeAllowance = 240
        let take = try await Self.makeSkinVideo()
        defer { try? FileManager.default.removeItem(at: take) }
        let before = try await Self.middlePixel(take)
        // The same path as the Clon background and every clone: read the take, turn it upright, write it.
        let reader = try await CloneRender.FrameReader(url: take)
        CloneRender.matchColour(to: reader)
        let out = try await CloneLayers.write(size: CloneRender.outputSize, frameTimes: (0..<6).map { Double($0) / 30 },
                                              sound: CloneRender.SoundCursor([Float](repeating: 0, count: 4_800)),
                                              label: "color-test", progress: { _ in }) { i in
            reader.frame(i).map { CloneRender.portrait($0, width: 192, height: 108) }
        }
        defer { try? FileManager.default.removeItem(at: out) }
        let after = try await Self.middlePixel(out)
        print("clone-color before \(before) after \(after) space \(String(describing: CloneRender.videoColorSpace.name))")
        XCTAssertEqual(after.r, before.r, accuracy: 6, "red changed: \(before) -> \(after)")
        XCTAssertEqual(after.g, before.g, accuracy: 6, "green changed: \(before) -> \(after)")
        XCTAssertEqual(after.b, before.b, accuracy: 6, "blue changed: \(before) -> \(after)")
    }
}
