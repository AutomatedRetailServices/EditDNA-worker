import AVFoundation
import XCTest
@testable import CutSell

/// PO 3 Dec 2026 on device: Clon stopped at 14-17 % and then "We couldn't create your clones". The whole render
/// (two synthetic takes with sound, a person mask) must finish, with pictures and sound, and never hang.
final class CloneRenderEndToEndTests: XCTestCase {
    private func makeTake(seconds: Double) async throws -> CloneTake {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("clone-e2e-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let video = try await SyntheticVideo.make(seconds: seconds)
        let frames = (0..<Int(seconds * 30)).map { i -> CloneTake.Frame in
            var f = CloneFrontMath.camera(width: 192, height: 108)
            f.t = Double(i) / 30
            return f
        }
        let take = CloneTake(folder: folder, width: 192, height: 108, maskWidth: 8, maskHeight: 8,
                             frames: frames, anchor: CloneFrontMath.anchor, duration: seconds)
        try FileManager.default.moveItem(at: video, to: take.videoURL)
        // A "person" in the middle of every frame.
        var mask = [UInt8](repeating: 0, count: 64)
        for y in 2..<6 { for x in 3..<5 { mask[y * 8 + x] = 255 } }
        try Data((0..<frames.count).flatMap { _ in mask }).write(to: take.masksURL)
        return take
    }

    func testTwoTakesRenderToTheEndWithSound() async throws {
        // The simulator draws with the CPU (no GPU): slow, so short takes and up to 4 minutes.
        executionTimeAllowance = 240
        let a = try await makeTake(seconds: 1.5)
        let b = try await makeTake(seconds: 1.5)
        defer { [a, b].forEach { try? FileManager.default.removeItem(at: $0.folder) } }
        let started = Date()
        let url = try await CloneRender.render([a, b]) { p in
            print("clone-e2e progress \(Int(p * 100)) % after \(String(format: "%.1f", Date().timeIntervalSince(started))) s")
        }
        print("clone-e2e done in \(String(format: "%.1f", Date().timeIntervalSince(started))) s")
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertLessThan(Date().timeIntervalSince(started), 180, "the render must not hang")
        let asset = AVURLAsset(url: url)
        let seconds = CMTimeGetSeconds(try await asset.load(.duration))
        XCTAssertEqual(seconds, 1.5, accuracy: 0.3)
        let videoTracks = try await asset.loadTracks(withMediaType: .video)
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        XCTAssertEqual(videoTracks.count, 1)
        XCTAssertEqual(audioTracks.count, 1)
    }
}
