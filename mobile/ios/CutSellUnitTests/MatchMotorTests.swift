import XCTest
@testable import CutSell

/// Match motor (5 Dec): the iPhone draws the knobs, curves and transitions with the SAME numbers as the server
/// (values below come from cutsell_worker/keyframes.py and transitions.py).
final class MatchMotorTests: XCTestCase {
    func testCurvesMatchTheServer() {
        let control = [0.1, 1.4, 0.3, 1.0]
        let expected: [(KeyframeCurve, [Double])] = [
            (.bounce, [0.3025, 0.76562, 0.94]),
            (.overshoot, [0.7058, 1.0877, 1.04645]),
            (.bezier, [0.93657, 1.04803, 1.01102]),
        ]
        for (curve, values) in expected {
            for (u, value) in zip([0.2, 0.5, 0.8], values) {
                XCTAssertEqual(curve.apply(u, control: control), value, accuracy: 2e-4, "\(curve) at \(u)")
            }
        }
        XCTAssertEqual(KeyframeCurve.hold.apply(0.99), 0)
        XCTAssertEqual(KeyframeCurve.hold.apply(1), 1)
        XCTAssertEqual(KeyframeCurve.allCases.count, 4, "the Curve menu keeps its four choices")
    }

    func testWhipTransitionMatchesTheServer() {
        let item: [String: JSONValue] = ["transition_id": .string("t"), "after_clip_id": .string("c0"),
                                         "style": .string("whip_left"), "duration": .number(0.4)]
        let track = MatchMotor.effectTrack([item], cuts: [("c0", 0, 3), ("c1", 3, 6)])
        let expected: [(Double, Double, Double, Double)] = [   // time, x, blur, scale
            (2.85, -0.0175, 0.0625, 1.0375), (2.95, -0.1575, 0.5625, 1.3375), (3.0, -0.28, 1.0, 1.6),
            (3.05, 0.15756, 0.56273, 1.33764),
        ]
        for (time, x, blur, scale) in expected {
            let v = KeyframeMath.value(track, at: time)
            XCTAssertEqual(v.x, x, accuracy: 2e-4, "x at \(time)")
            XCTAssertEqual(v.blur, blur, accuracy: 2e-4, "blur at \(time)")
            XCTAssertEqual(v.scale, scale, accuracy: 2e-4, "scale at \(time)")
        }
        XCTAssertTrue(KeyframeMath.value(track, at: 2.5).isIdentity, "neutral outside its window")
        XCTAssertTrue(MatchMotor.effectTrack([item], cuts: [("c0", 0, 3)]).isEmpty, "no transition after the last part")
    }

    func testComposeLayersTheTransitionOnHerFraming() {
        var base = TransformValue(scale: 1.2, x: 0.05)
        base.opacity = 0.8
        var fx = TransformValue(scale: 1.5, x: 0.1)
        fx.blur = 0.7; fx.opacity = 0.5; fx.brightness = 0.3
        let v = MatchMotor.compose(base, fx)
        XCTAssertEqual(v.scale, 1.8, accuracy: 1e-9)
        XCTAssertEqual(v.x, 0.15, accuracy: 1e-9)
        XCTAssertEqual(v.opacity, 0.4, accuracy: 1e-9)
        XCTAssertEqual(v.blur, 0.7, accuracy: 1e-9)
        XCTAssertEqual(v.brightness, 0.3, accuracy: 1e-9)
    }

    func testKnobsRoundTripAndNeutralOnesAreLeftOut() {
        let object: [String: JSONValue] = ["keyframe_id": .string("k"), "target": .string("video"),
                                           "source_asset_id": .string("a"), "source_time": .number(1), "scale": .number(1.2),
                                           "tilt_y": .number(12), "blur": .number(0.5), "shake": .number(0.4),
                                           "curve": .string("bezier"), "bezier": .array([.number(0.1), .number(1.4), .number(0.3), .number(1)])]
        guard let key = TransformKeyframe(object) else { return XCTFail("parsed") }
        XCTAssertEqual(key.curve, .bezier)
        XCTAssertEqual(key.value.tiltY, 12)
        let json = key.json
        XCTAssertEqual(json["tilt_y"]?.doubleValue, 12)
        XCTAssertEqual(json["blur"]?.doubleValue, 0.5)
        XCTAssertNil(json["opacity"], "neutral knobs are not written")
        XCTAssertEqual(json["bezier"]?.arrayValue?.count, 4)
        let plain = TransformKeyframe(["keyframe_id": .string("p"), "target": .string("video"), "scale": .number(1.1)])!
        XCTAssertNil(plain.json["tilt_x"])
        XCTAssertFalse(plain.value.hasEffects)
    }

    func testShakeAndCubeParsing() {
        var v = TransformValue()
        v.shake = 1; v.shakeSpeed = 8
        let s = MatchMotor.shake(v, at: 0.1)
        XCTAssertEqual(s.cover, 1.06, accuracy: 1e-9)
        XCTAssertEqual(s.dx, 0.02 * sin(2 * .pi * 8 * 0.1), accuracy: 1e-9)
        let rows = Array(repeating: "0.5 0.4 0.3", count: 8).joined(separator: "\n")
        XCTAssertEqual(MatchMotor.cubeData("LUT_3D_SIZE 2\n\(rows)\n")?.size, 2)
        XCTAssertNil(MatchMotor.cubeData("LUT_3D_SIZE 2\n0 0 0\n"))
        XCTAssertNil(MatchMotor.cubeData("LUT_1D_SIZE 4\n"))
    }

    func testTiltMovesTheNearSideOut() {
        var v = TransformValue()
        v.tiltY = 30
        let left = MatchMotor.tilt(CGPoint(x: -100, y: 0), v, long: 1920)
        let right = MatchMotor.tilt(CGPoint(x: 100, y: 0), v, long: 1920)
        XCTAssertNotEqual(abs(left.x), abs(right.x), accuracy: 0.5)
    }

    /// Her kit font is described like CutSell's own faces (same metrics the catalogue holds for Anton).
    func testKitFontRegistersWithItsOwnMetrics() throws {
        let url = try XCTUnwrap(Bundle.main.url(forResource: "Anton-Regular", withExtension: "ttf"))
        let spec = try XCTUnwrap(KitCaptionFonts.register(data: try Data(contentsOf: url), key: "kit:test"))
        let anton = CaptionFontCatalog.spec(for: "anton")
        XCTAssertEqual(spec.postScriptName, anton.postScriptName)
        XCTAssertEqual(spec.renderSize, 96)
        XCTAssertEqual(spec.unitsPerEm, anton.unitsPerEm)
        XCTAssertEqual(spec.winAscent, anton.winAscent)
        XCTAssertEqual(spec.winDescent, anton.winDescent)
        XCTAssertNil(KitCaptionFonts.register(data: Data("not a font".utf8), key: "kit:bad"))
        XCTAssertEqual(CaptionFontCatalog.spec(for: "kit:unknown").key, CaptionFontCatalog.defaultKey)
    }

    func testColorAdjustNeutralLeavesThePicture() {
        XCTAssertTrue(ColorAdjustValues().isNeutral)
        var warm = ColorAdjustValues(); warm.temperature = 0.5
        XCTAssertFalse(warm.isNeutral)
    }

    /// Two-shot transitions: same fitting as transitions.cross_cuts, and the frames ffmpeg's xfade draws.
    func testCrossCutsAndFrames() {
        let items: [[String: JSONValue]] = [
            ["transition_id": .string("t1"), "after_clip_id": .string("a"), "style": .string("crossfade"), "duration": .number(0.6)],
            ["transition_id": .string("t2"), "after_clip_id": .string("b"), "style": .string("whip_left"), "duration": .number(0.4)],
        ]
        let cuts = MatchMotor.crossCuts(items, cuts: [("a", 0, 2), ("b", 2, 4), ("c", 4, 6)])
        XCTAssertEqual(cuts, [MatchMotor.CrossCut(afterIndex: 0, cut: 2, half: 0.3, style: "crossfade")])
        XCTAssertTrue(MatchMotor.effectTrack(items, cuts: [("a", 0, 2), ("b", 2, 4), ("c", 4, 6)]).allSatisfy { $0.time > 3 })

        let box = CGRect(x: 0, y: 0, width: 4, height: 4)
        let red = CIImage(color: CIColor(red: 1, green: 0, blue: 0)).cropped(to: box)
        let blue = CIImage(color: CIColor(red: 0, green: 0, blue: 1)).cropped(to: box)
        let context = CIContext()
        func pixel(_ image: CIImage, x: Int, y: Int) -> (UInt8, UInt8) {
            var rgba = [UInt8](repeating: 0, count: 4)
            context.render(image, toBitmap: &rgba, rowBytes: 4, bounds: CGRect(x: x, y: y, width: 1, height: 1),
                           format: .RGBA8, colorSpace: nil)
            return (rgba[0], rgba[2])
        }
        let half = MatchMotor.crossFrame(out: red, next: blue, style: "crossfade", progress: 0.5, box: box)
        XCTAssertEqual(Double(pixel(half, x: 1, y: 1).0), 128, accuracy: 20)
        let wipe = MatchMotor.crossFrame(out: red, next: blue, style: "wipe_left", progress: 0.25, box: box)
        XCTAssertEqual(pixel(wipe, x: 3, y: 1).1, 255)          // the next part in from the right
        XCTAssertEqual(pixel(wipe, x: 0, y: 1).0, 255)
        let up = MatchMotor.crossFrame(out: red, next: blue, style: "wipe_up", progress: 0.25, box: box)
        XCTAssertEqual(pixel(up, x: 1, y: 0).1, 255)            // from the bottom (Core Image y up)
        let slide = MatchMotor.crossFrame(out: red, next: blue, style: "slide_left", progress: 0.5, box: box)
        XCTAssertEqual(pixel(slide, x: 0, y: 1).0, 255)
        XCTAssertEqual(pixel(slide, x: 3, y: 1).1, 255)
    }

    /// Green screen: a colour backdrop fills the box; with no person found the picture stays hers.
    func testGreenScreenBackdropAndNoPerson() {
        let box = CGRect(x: 0, y: 0, width: 64, height: 64)
        let backdrop = GreenScreen.backdrop(photo: nil, colorHex: "00FF00", box: box)
        XCTAssertEqual(backdrop?.extent, box)
        XCTAssertNil(GreenScreen.backdrop(photo: nil, colorHex: "zz", box: box))
        let photo = CIImage(color: CIColor(red: 1, green: 0, blue: 0)).cropped(to: CGRect(x: 0, y: 0, width: 32, height: 16))
        XCTAssertEqual(GreenScreen.backdrop(photo: photo, colorHex: nil, box: box)?.extent, box)
        let plain = CIImage(color: CIColor(red: 0, green: 0, blue: 1)).cropped(to: box)
        let out = GreenScreen.apply(plain, backdrop: backdrop!, box: box)
        XCTAssertEqual(out.extent, box)
    }
}
