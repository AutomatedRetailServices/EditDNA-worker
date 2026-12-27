import AVFoundation
import CoreImage
import XCTest
@testable import CutSell

/// 27 Dec (PO: "no puedo mover el video de green screen").
@MainActor
final class GreenScreenMoveTests: XCTestCase {
    override func tearDown() {
        GreenScreenLive.editor.person = nil
        GreenScreenLive.editor.saved = nil
    }

    func testTheMoveStaysAfterLettingGo() {
        var here = PersonPlacement(); here.x = 0.3
        var there = PersonPlacement(); there.x = -0.2
        let live = GreenScreenLive.editor
        live.saved = here
        XCTAssertEqual(live.placement, here)
        live.person = there                      // her finger
        XCTAssertEqual(live.placement, there)
        live.saved = there; live.person = nil    // she lets go
        XCTAssertEqual(live.placement, there)
    }

    /// Counts the frames the player asks for.
    final class Counter: NSObject, AVVideoCompositing {
        nonisolated(unsafe) static var frames = 0
        let sourcePixelBufferAttributes: [String: Any]? = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        let requiredPixelBufferAttributesForRenderContext: [String: Any] = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        func renderContextChanged(_ newRenderContext: AVVideoCompositionRenderContext) {}
        func startRequest(_ request: AVAsynchronousVideoCompositionRequest) {
            Self.frames += 1
            if let out = request.renderContext.newPixelBuffer() { request.finish(withComposedVideoFrame: out) }
            else { request.finish(with: NSError(domain: "test", code: 1)) }
        }
    }

    func testThePausedFrameIsDrawnAgain() async throws {
        let asset = AVURLAsset(url: try await MixSelfTest.makeMovie(seconds: 2))
        let track = try await asset.loadTracks(withMediaType: .video)[0]
        let length = try await asset.load(.duration)
        let layer = AVMutableVideoCompositionLayerInstruction(assetTrack: track)
        let instruction = AVMutableVideoCompositionInstruction()
        instruction.timeRange = CMTimeRange(start: .zero, duration: length)
        instruction.layerInstructions = [layer]
        let composition = AVMutableVideoComposition()
        composition.customVideoCompositorClass = Counter.self
        composition.renderSize = try await track.load(.naturalSize)
        composition.frameDuration = CMTime(value: 1, timescale: 30)
        composition.instructions = [instruction]
        let item = AVPlayerItem(asset: asset)
        item.videoComposition = composition
        let player = AVPlayer(playerItem: item)
        let screen = AVPlayerLayer(player: player)
        screen.frame = CGRect(x: 0, y: 0, width: 90, height: 160)
        let window = UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.keyWindow }.first
        window?.layer.addSublayer(screen)
        defer { screen.removeFromSuperlayer() }
        func settle() async { try? await Task.sleep(nanoseconds: 2_000_000_000) }
        for _ in 0..<15 where Counter.frames == 0 || item.status != .readyToPlay { await settle() }
        try XCTSkipIf(Counter.frames == 0, "this Mac draws no video")
        await settle()
        let first = Counter.frames
        await player.seek(to: player.currentTime(), toleranceBefore: .zero, toleranceAfter: .zero)
        await settle()
        let afterSeek = Counter.frames
        DraftPlaybackController.drawAgain(item)
        for _ in 0..<5 where Counter.frames == afterSeek { await settle() }
        print("REDRAW first \(first) seek \(afterSeek) again \(Counter.frames)")
        XCTAssertGreaterThan(Counter.frames, afterSeek)
    }
}
