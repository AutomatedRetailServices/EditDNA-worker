import CoreImage
import XCTest
@testable import CutSell

/// Clon in layers (PO 4 Dec 2026): each clone is its own line in Edit.
final class CloneLayersTests: XCTestCase {
    func testCloneFileHoldsPictureAndMatteSideBySide() {
        XCTAssertEqual(CloneLayers.packedSize.width, CloneRender.outputSize.width * 2)
        XCTAssertEqual(CloneLayers.packedSize.height, CloneRender.outputSize.height)
    }

    func testMatteFromServerIsReadAndKeptOnEdit() {
        let style = OverlayStyle(["matte": .string("side_by_side"), "layer": .number(2), "edge": .string("soft")])
        XCTAssertTrue(style.matte)
        XCTAssertEqual(style.layer, 2)
        XCTAssertFalse(OverlayStyle(["matte": .string("")]).matte)
        // Changing the look writes into the same overlay: the matte key the server set stays.
        var object: [String: JSONValue] = ["matte": .string("side_by_side")]
        var changed = style
        changed.muted = true
        changed.write(into: &object)
        XCTAssertEqual(object["matte"]?.stringValue, "side_by_side")
    }

    /// Only the person (white in the matte) shows; the rest is clear.
    @MainActor
    func testKeyedShowsOnlyThePerson() {
        executionTimeAllowance = 240   // whichever test does the first GPU render on the CI simulator can take > 60 s
        let w: CGFloat = 40, h: CGFloat = 40
        let red = CIImage(color: CIColor(red: 1, green: 0, blue: 0)).cropped(to: CGRect(x: 0, y: 0, width: w, height: h))
        let black = CIImage(color: .black).cropped(to: CGRect(x: w, y: 0, width: w, height: h))
        // The person: the top half of the matte is white.
        let white = CIImage(color: .white).cropped(to: CGRect(x: w, y: h / 2, width: w, height: h / 2))
        let packed = white.composited(over: black).composited(over: red)
        let keyed = MatteSyncedVideo.keyed(packed, edge: .sharp, size: CGSize(width: w, height: h))
        XCTAssertEqual(keyed.extent.width, w, accuracy: 0.5)
        // One small render on the CPU (the simulator's first GPU render can take minutes on CI).
        let context = CIContext(options: [.useSoftwareRenderer: true, .workingColorSpace: NSNull()])
        var pixels = [UInt8](repeating: 0, count: Int(w * h) * 4)
        context.render(keyed, toBitmap: &pixels, rowBytes: Int(w) * 4, bounds: CGRect(x: 0, y: 0, width: w, height: h),
                       format: .RGBA8, colorSpace: nil)
        // Half the frame is the person (opaque, red), the other half is clear.
        var opaque = 0, clear = 0
        for i in stride(from: 0, to: pixels.count, by: 4) {
            if pixels[i + 3] > 200 { opaque += 1; XCTAssertGreaterThan(pixels[i], 200) }
            if pixels[i + 3] < 20 { clear += 1 }
        }
        XCTAssertEqual(opaque, 800, accuracy: 40)
        XCTAssertEqual(clear, 800, accuracy: 40)
    }

    @MainActor
    func testLayersAreKeptUntilTheVideoIsSent() {
        let video = URL(fileURLWithPath: "/tmp/clon-video.mov")
        let output = CloneLayers.Output(background: URL(fileURLWithPath: "/tmp/bg.mov"),
                                        clones: [URL(fileURLWithPath: "/tmp/c1.mov")])
        CloneLayersStore.shared.put(output, for: video)
        XCTAssertEqual(CloneLayersStore.shared.take(for: video)?.clones.count, 1)
        XCTAssertNil(CloneLayersStore.shared.take(for: video))
    }

    func testCloneJobBodyMatchesTheServer() throws {
        let body = CutSubmitter.CloneJobBody(
            project_id: "p", user_id: "u",
            background: .init(uri: "s3://b/bg.mov", original_name: "Clon video", duration_sec: 9),
            clones: [.init(uri: "s3://b/c1.mov", original_name: "Clone", duration_sec: 9)])
        let json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(body)) as? [String: Any]
        XCTAssertEqual((json?["background"] as? [String: Any])?["uri"] as? String, "s3://b/bg.mov")
        XCTAssertEqual((json?["clones"] as? [[String: Any]])?.count, 1)
    }
}
