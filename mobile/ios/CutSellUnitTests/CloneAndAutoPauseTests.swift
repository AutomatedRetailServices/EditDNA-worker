import AVFoundation
import CoreImage
import simd
import XCTest
import SwiftUI
import UIKit
@testable import CutSell

/// Clon AR + auto-pause + B-roll (PO 8 Nov 2026). Every input is synthetic and made here; nothing is stored in the
/// repo. AR, camera and microphone themselves need a real iPhone.
final class CloneMathTests: XCTestCase {
    private func camera(at position: SIMD3<Float>, yaw: Float = 0) -> CloneMath.Camera {
        var t = simd_float4x4(simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0)))
        t.columns.3 = SIMD4<Float>(position, 1)
        return CloneMath.Camera(transform: t, fx: 1500, fy: 1500, cx: 960, cy: 720, width: 1920, height: 1440)
    }

    private func close(_ a: CGPoint, _ b: CGPoint, _ tol: CGFloat = 0.5, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(a.x, b.x, accuracy: tol, file: file, line: line)
        XCTAssertEqual(a.y, b.y, accuracy: tol, file: file, line: line)
    }

    func testProjectAndUnprojectAgree() {
        let cam = camera(at: SIMD3<Float>(0.3, 1.4, 0.2), yaw: 0.4)
        for p in [CGPoint(x: 100, y: 50), CGPoint(x: 960, y: 720), CGPoint(x: 1800, y: 1300)] {
            close(CloneMath.project(CloneMath.unproject(p, depth: 2.3, cam), cam)!, p)
        }
    }

    /// The anchor stays where it is in the room while the camera moves: its pixel follows the camera exactly.
    func testAnchorProjectionWithAMovingCamera() {
        let anchor = SIMD3<Float>(0, 1.4, -2)                  // 2 m in front of the start position
        let start = camera(at: SIMD3<Float>(0, 1.4, 0))
        close(CloneMath.project(anchor, start)!, CGPoint(x: 960, y: 720))
        // 0.5 m to the right: the anchor moves left by fx * 0.5 / 2 = 375 px.
        let right = camera(at: SIMD3<Float>(0.5, 1.4, 0))
        close(CloneMath.project(anchor, right)!, CGPoint(x: 960 - 375, y: 720))
        // 1 m closer: twice as far from the centre for points beside it, the centre itself stays.
        let closer = camera(at: SIMD3<Float>(0, 1.4, -1))
        close(CloneMath.project(anchor, closer)!, CGPoint(x: 960, y: 720))
        XCTAssertEqual(CloneMath.depth(of: anchor, from: closer), 1, accuracy: 1e-4)
        // Turned 90 degrees away: behind the camera, nothing to draw.
        XCTAssertNil(CloneMath.project(anchor, camera(at: SIMD3<Float>(0, 1.4, 0), yaw: .pi)))
    }

    func testCornersInTheSameCameraAreTheImageCorners() {
        let cam = camera(at: SIMD3<Float>(0, 1.4, 0))
        let corners = CloneMath.cornersInTarget(clone: cam, anchor: SIMD3<Float>(0, 1.4, -2), target: cam)!
        close(corners[0], CGPoint(x: 0, y: 0)); close(corners[1], CGPoint(x: 1920, y: 0))
        close(corners[2], CGPoint(x: 1920, y: 1440)); close(corners[3], CGPoint(x: 0, y: 1440))
    }

    /// A clone recorded from one spot, seen from another: its anchor lands where the room says it should.
    func testCloneIsPlacedAtItsAnchorFromTheNewCamera() {
        let anchor = SIMD3<Float>(-0.6, 1.4, -2.5)
        let cloneCam = camera(at: SIMD3<Float>(-0.6, 1.4, 0))   // looked straight at it
        let target = camera(at: SIMD3<Float>(0.4, 1.4, 0.3), yaw: 0.2)
        let corners = CloneMath.cornersInTarget(clone: cloneCam, anchor: anchor, target: target)!
        // The clone image centre (where the anchor was) maps to the anchor's pixel in the target camera:
        // diagonals of the projected quad meet at the projected centre (the plane is flat).
        let expected = CloneMath.project(anchor, target)!
        let centre = Self.intersection(corners[0], corners[2], corners[1], corners[3])
        close(centre, expected, 1.0)
        let plane = CloneMath.plane(clone: cloneCam, anchor: anchor)
        XCTAssertEqual(plane.width, 1920 / 1500 * 2.5, accuracy: 1e-3)
        XCTAssertEqual(plane.height, 1440 / 1500 * 2.5, accuracy: 1e-3)
        let c = plane.transform.columns.3
        XCTAssertLessThan(simd_distance(SIMD3<Float>(c.x, c.y, c.z), anchor), 1e-3)
    }

    func testFartherClonesAreDrawnFirst() {
        let target = camera(at: SIMD3<Float>(0, 1.4, 0))
        let order = CloneMath.drawOrder(anchors: [SIMD3<Float>(0, 1.4, -1), SIMD3<Float>(0.5, 1.4, -3),
                                                  SIMD3<Float>(-0.5, 1.4, -2)], target: target)
        XCTAssertEqual(order, [1, 2, 0])
    }

    static func intersection(_ a: CGPoint, _ b: CGPoint, _ c: CGPoint, _ d: CGPoint) -> CGPoint {
        let d1 = CGPoint(x: b.x - a.x, y: b.y - a.y), d2 = CGPoint(x: d.x - c.x, y: d.y - c.y)
        let den = d1.x * d2.y - d1.y * d2.x
        let t = ((c.x - a.x) * d2.y - (c.y - a.y) * d2.x) / den
        return CGPoint(x: a.x + t * d1.x, y: a.y + t * d1.y)
    }

    // MARK: Mask, duration, sound

    /// The person mask keeps the person's pixels and makes the rest transparent.
    func testMaskCutsThePersonOut() {
        let red = CIImage(color: CIColor(red: 1, green: 0, blue: 0)).cropped(to: CGRect(x: 0, y: 0, width: 8, height: 8))
        // Left half white (person), right half black.
        let white = CIImage(color: .white).cropped(to: CGRect(x: 0, y: 0, width: 4, height: 8))
        let mask = white.composited(over: CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 8, height: 8)))
        let out = CloneRender.cutOut(red, mask: mask)
        var px = [UInt8](repeating: 0, count: 8 * 8 * 4)
        CloneRender.context.render(out, toBitmap: &px, rowBytes: 32, bounds: CGRect(x: 0, y: 0, width: 8, height: 8),
                                   format: .RGBA8, colorSpace: nil)
        let row = 4                                      // any row
        XCTAssertEqual(px[(row * 8 + 1) * 4 + 3], 255)   // person: opaque
        XCTAssertGreaterThan(px[(row * 8 + 1) * 4 + 0], 200)
        XCTAssertEqual(px[(row * 8 + 6) * 4 + 3], 0)     // not the person: transparent
    }

    func testDurationIsTheLastTakeAndShortTakesHoldTheirLastFrame() {
        XCTAssertEqual(CloneMath.finalDuration(takeDurations: [12, 30, 21]), 21)
        let short = [0.0, 0.0333, 0.0667, 0.1]
        XCTAssertEqual(CloneMath.frameIndex(at: 0, frameTimes: short), 0)
        XCTAssertEqual(CloneMath.frameIndex(at: 0.05, frameTimes: short), 1)
        XCTAssertEqual(CloneMath.frameIndex(at: 5, frameTimes: short), 3)   // holds the last frame
    }

    func testSoundIsMixedFromZeroAtTheSameLoudnessAndNeverClips() {
        let rate = 48_000
        let quiet = (0..<rate).map { Float(sin(Double($0) * 0.05)) * 0.02 }      // 1 s, quiet
        let loud = (0..<(2 * rate)).map { Float(sin(Double($0) * 0.07)) * 0.6 }  // 2 s, loud (the last take)
        let gains = [quiet, loud].map { CloneMath.gain(rms: CloneMath.rms($0)) }
        XCTAssertEqual(gains[0], 3, accuracy: 1e-4)                       // raised (capped at x3)
        XCTAssertLessThan(gains[1], 1)                                    // lowered
        let mix = CloneMath.mix(takes: [quiet, loud], gains: gains)
        XCTAssertEqual(mix.count, loud.count)                             // as long as the last take
        XCTAssertLessThanOrEqual(mix.map { abs($0) }.max()!, 1)
        // The first take starts at 0 s: sample 10 has both.
        XCTAssertEqual(mix[10], quiet[10] * gains[0] + loud[10] * gains[1], accuracy: 1e-4)
        // After the first take ended only the last one is heard.
        XCTAssertEqual(mix[rate + 10], loud[rate + 10] * gains[1], accuracy: 1e-4)
    }

    /// d) Inside Clon the auto-pause is off: takes are kept whole and in sync.
    func testAutoPauseIsOffInsideClone() {
        XCTAssertFalse(CloneMath.autoPauseInsideClone)
        XCTAssertEqual(CloneMath.maxTakes, 4)
    }
}

/// Ranges equal to the millisecond.
func assertRanges(_ a: [AutoPausePlan.Range], _ b: [AutoPausePlan.Range], file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertEqual(a.count, b.count, "\(a) vs \(b)", file: file, line: line)
    for (x, y) in zip(a, b) {
        XCTAssertEqual(x.start, y.start, accuracy: 1e-3, file: file, line: line)
        XCTAssertEqual(x.end, y.end, accuracy: 1e-3, file: file, line: line)
    }
}

final class AutoPauseTests: XCTestCase {
    private typealias R = AutoPausePlan.Range

    /// The 0.3 s before the voice is kept: the first word is never cut.
    func testTheFirstWordIsNeverCut() {
        let keep = AutoPausePlan.keep(mode: .talk, voice: [R(start: 2, end: 3)], duration: 5)
        XCTAssertEqual(keep.count, 1)
        XCTAssertEqual(keep[0].start, 1.7, accuracy: 1e-9)
        XCTAssertEqual(keep[0].end, 3.3, accuracy: 1e-9)
    }

    func testShortPausesAreKeptWhole() {
        let keep = AutoPausePlan.keep(mode: .talk, voice: [R(start: 1, end: 2), R(start: 2.7, end: 4)], duration: 6)
        assertRanges(keep, [R(start: 0.7, end: 4.3)])
    }

    func testAutoStopsAfterOneMinuteWithoutVoice() {
        XCTAssertFalse(AutoPausePlan.shouldAutoStop(mode: .talk, now: 59, lastVoice: nil))
        XCTAssertTrue(AutoPausePlan.shouldAutoStop(mode: .talk, now: 60, lastVoice: nil))
        XCTAssertFalse(AutoPausePlan.shouldAutoStop(mode: .talk, now: 90, lastVoice: 40))
        XCTAssertTrue(AutoPausePlan.shouldAutoStop(mode: .talk, now: 100.5, lastVoice: 40))
    }

    func testNoVoiceAtAllKeepsTheWholeVideo() {
        assertRanges(AutoPausePlan.keep(mode: .talk, voice: [], duration: 20), [R(start: 0, end: 20)])
    }

    func testTheBadgeSaysRecOrWaiting() {
        XCTAssertTrue(AutoPausePlan.isSavingNow(mode: .talk, now: 5, lastVoice: 4.6))
        XCTAssertFalse(AutoPausePlan.isSavingNow(mode: .talk, now: 5, lastVoice: 3))
        XCTAssertTrue(AutoPausePlan.isSavingNow(mode: .broll, now: 5, lastVoice: nil))
    }

    /// The kept parts are joined into one file without re-encoding (a synthetic 4 s video with sound).
    func testKeptPartsAreJoinedIntoOneVideo() async throws {
        executionTimeAllowance = 180           // real video encoding is slow on the CI simulator
        let source = try await SyntheticVideo.make(seconds: 4)
        defer { try? FileManager.default.removeItem(at: source) }
        let out = try await AutoPauseRecorder.join(asset: AVURLAsset(url: source),
                                                   ranges: [R(start: 0, end: 1), R(start: 2.5, end: 3.5)])
        defer { try? FileManager.default.removeItem(at: out) }
        let asset = AVURLAsset(url: out)
        let seconds = try await asset.load(.duration).seconds
        XCTAssertEqual(seconds, 2, accuracy: 0.15)
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        XCTAssertFalse(audioTracks.isEmpty)
        let size = try await asset.loadTracks(withMediaType: .video).first!.load(.naturalSize)
        XCTAssertEqual(size, CGSize(width: 192, height: 108))         // same size: not re-encoded
    }

    /// The voice path is the same for the back and the front camera: the microphone's 16-bit and float sound give
    /// the same level.
    func testBackAndFrontCameraSoundIsReadTheSame() throws {
        let samples = (0..<4_800).map { Float(sin(Double($0) * 0.1)) * 0.5 }
        let float = try XCTUnwrap(CloneRender.sampleBuffer(samples, at: 0))
        let pcm = try XCTUnwrap(AutoPauseRecorder.pcmBuffer(from: float))
        XCTAssertEqual(Int(pcm.frameLength), samples.count)
        let int16 = try XCTUnwrap(SyntheticVideo.int16Buffer(samples))
        let pcm16 = try XCTUnwrap(AutoPauseRecorder.pcmBuffer(from: int16))
        XCTAssertEqual(AutoPauseRecorder.rmsDB(pcm), AutoPauseRecorder.rmsDB(pcm16), accuracy: 0.2)
        XCTAssertGreaterThan(AutoPauseRecorder.rmsDB(pcm), -26)            // loud enough to count as voice
    }
}

/// PO 9 Nov 2026: two clear modes, nothing guessed (no face / person detection).
final class BrollModeTests: XCTestCase {
    private typealias R = AutoPausePlan.Range

    /// a) A clip recorded in B-roll mode with no voice is NOT trimmed, and B-roll never auto-stops.
    func testBrollClipWithoutVoiceIsNotTrimmed() {
        assertRanges(AutoPausePlan.keep(mode: .broll, voice: [], duration: 120), [R(start: 0, end: 120)])
        // Even with a little sound and long silences: B-roll keeps everything.
        assertRanges(AutoPausePlan.keep(mode: .broll, voice: [R(start: 50, end: 51)], duration: 120),
                     [R(start: 0, end: 120)])
        XCTAssertFalse(AutoPausePlan.shouldAutoStop(mode: .broll, now: 600, lastVoice: nil))
        XCTAssertFalse(AutoPausePlan.applies(mode: .broll, autoPauseOn: true))    // auto-pause OFF in B-roll
    }

    /// b) A clip recorded in Talk mode with a long silence IS trimmed.
    func testTalkClipWithLongSilenceIsTrimmed() {
        let keep = AutoPausePlan.keep(mode: .talk, voice: [R(start: 1, end: 2), R(start: 10, end: 11)], duration: 12)
        assertRanges(keep, [R(start: 0.7, end: 2.3), R(start: 9.7, end: 11.3)])
        XCTAssertEqual(AutoPausePlan.savedSeconds(keep), 3.2, accuracy: 1e-9)
        XCTAssertTrue(AutoPausePlan.applies(mode: .talk, autoPauseOn: true))
        XCTAssertFalse(AutoPausePlan.applies(mode: .talk, autoPauseOn: false))    // switch off = Record as before
    }

    /// c) Gallery clips the user marked B-roll are marked in their metadata (sent with the cut); the others not.
    func testGalleryClipsMarkedBrollCarryTheMark() throws {
        let file = URL(fileURLWithPath: "/tmp/clip.mov")
        let video = LocalVideo(url: file, name: "clip.mov", duration: 8, contentType: "video/quicktime")
        let marked = ClipMark.marked(video, assetID: "A", brollIDs: ["A", "C"])
        let plain = ClipMark.marked(video, assetID: "B", brollIDs: ["A", "C"])
        XCTAssertTrue(marked.isBroll)
        XCTAssertFalse(plain.isBroll)
        let meta = ClipMark.sourceMetadata(["album_hint": "CeraVe"], broll: marked.isBroll)
        XCTAssertEqual(meta?["clip_type"], "broll")
        XCTAssertEqual(meta?["album_hint"], "CeraVe")
        XCTAssertNil(ClipMark.sourceMetadata(nil, broll: plain.isBroll))
        // What goes to the server: the source's JSON carries clip_type "broll".
        let source = SourceInput(originalName: "clip.mov", uri: "s3://x/clip.mov", sourceOrder: 0, durationSec: 8,
                                 metadata: ClipMark.sourceMetadata(nil, broll: true))
        let json = String(data: try JSONEncoder().encode(source), encoding: .utf8) ?? ""
        XCTAssertTrue(json.contains("\"clip_type\":\"broll\""), json)
    }

    /// The B-roll mark written into a video file is read back (same item the camera writes in B-roll mode).
    func testBrollMarkIsWrittenInTheFile() async throws {
        executionTimeAllowance = 180           // real video encoding is slow on the CI simulator
        let source = try await SyntheticVideo.make(seconds: 2)
        defer { try? FileManager.default.removeItem(at: source) }
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("broll-\(UUID().uuidString).mov")
        defer { try? FileManager.default.removeItem(at: out) }
        let export = try XCTUnwrap(AVAssetExportSession(asset: AVURLAsset(url: source),
                                                        presetName: AVAssetExportPresetPassthrough))
        export.outputURL = out
        export.outputFileType = .mov
        export.metadata = [ClipMark.fileItem()]
        await export.export()
        XCTAssertEqual(export.status, .completed, "\(String(describing: export.error))")
        let isBroll = await ClipMark.isBroll(file: out)
        XCTAssertTrue(isBroll)
        let plain = await ClipMark.isBroll(file: source)
        XCTAssertFalse(plain)
    }
}

/// PO 9 Nov: with all the rail buttons (Flip … Auto-pause, Clon, Script, Speed) and the Talk / B-roll chips the Record camera must
/// still fit the phone, or "Choose your style" slides up only part way (its Create button hidden below the screen).
@MainActor
final class CameraLayoutTests: XCTestCase {
    private func height(on size: CGSize) -> CGFloat {
        // The Create tab's Record camera, with the "+ B-roll" switch (PO 10 Nov 2026).
        let host = UIHostingController(rootView: CreateCameraView(onBack: {}, onUpload: {}, onRecorded: { _ in },
                                                                  previewMode: true, allowsClone: true,
                                                                  onRecordedWithBroll: { _, _, _, _ in }))
        return host.sizeThatFits(in: size).height
    }

    func testCameraFitsABigIPhone() {
        let screen = CGSize(width: 440, height: 956)          // Pro Max
        XCTAssertLessThanOrEqual(height(on: screen), screen.height + 0.5)
    }

    func testCameraFitsTheSmallestIPhone() {
        let screen = CGSize(width: 375, height: 667)          // iPhone SE
        XCTAssertLessThanOrEqual(height(on: screen), screen.height + 0.5)
    }
}

/// B-roll after STOP (PO 10 Nov 2026, Figma E1–E4).
final class BrollAfterStopTests: XCTestCase {
    private func video(_ name: String) -> LocalVideo {
        LocalVideo(url: URL(fileURLWithPath: "/tmp/\(name).mov"), name: name, duration: 24,
                   contentType: "video/quicktime")
    }

    /// a) Switch off: after STOP → "Choose your style", and the recording goes as before (one video, no tag).
    func testSwitchOffKeepsTodaysFlow() {
        XCTAssertEqual(BrollAfterStop.afterStop(brollAfter: false), .chooseStyle)
        let plain = video("talk")
        XCTAssertFalse(plain.isBroll)
        XCTAssertFalse(plain.isPrimaryVoice)
        XCTAssertNil(ClipMark.sourceMetadata(nil, broll: plain.isBroll, primary: plain.isPrimaryVoice))
        XCTAssertEqual(CreateJob(mode: .single, source: .recorded(plain), style: StyleChoice()).brollShots.count, 0)
    }

    /// b) Switch on: after STOP → the B-roll camera.
    func testSwitchOnOpensTheBrollCamera() {
        XCTAssertEqual(BrollAfterStop.afterStop(brollAfter: true), .brollCamera)
    }

    /// c) The shots are tagged "broll", the talking part "primary"; one project, voice first.
    func testShotsAreTaggedBroll() throws {
        let videos = BrollAfterStop.uploadVideos(talk: video("talk"), shots: [video("a"), video("b")])
        XCTAssertEqual(videos.count, 3)
        XCTAssertEqual(videos.map(\.name), ["talk", "a", "b"])
        let tags = videos.map { ClipMark.sourceMetadata(nil, broll: $0.isBroll, primary: $0.isPrimaryVoice)?["clip_type"] }
        XCTAssertEqual(tags, ["primary", "broll", "broll"])
        // The same tag as the gallery's per-clip "B-roll" switch.
        let gallery = ClipMark.marked(video("g"), assetID: "G", brollIDs: ["G"])
        XCTAssertEqual(ClipMark.sourceMetadata(nil, broll: gallery.isBroll)?["clip_type"], tags[1])
        // What the server receives.
        let source = SourceInput(originalName: "a.mov", uri: "s3://x/a.mov", sourceOrder: 1, durationSec: 3,
                                 metadata: ClipMark.sourceMetadata(["album_hint": "CeraVe"], broll: videos[1].isBroll,
                                                                   primary: videos[1].isPrimaryVoice))
        let json = String(data: try JSONEncoder().encode(source), encoding: .utf8) ?? ""
        XCTAssertTrue(json.contains("\"clip_type\":\"broll\""), json)
        XCTAssertTrue(json.contains("\"album_hint\":\"CeraVe\""), json)
    }

    /// c) A clip picked with Upload on the B-roll camera is a B-roll shot too.
    func testPickedClipIsBroll() async throws {
        executionTimeAllowance = 180
        let url = try await SyntheticVideo.make(seconds: 2)
        defer { try? FileManager.default.removeItem(at: url) }
        let clip = await LocalVideo.brollClip(url: url)
        XCTAssertTrue(clip.isBroll)
        XCTAssertFalse(clip.isPrimaryVoice)
        XCTAssertEqual(clip.duration, 2, accuracy: 0.2)
    }

    /// The texts of E3 / E4.
    func testTexts() {
        XCTAssertEqual(BrollAfterStop.shotPill(taken: 2, seconds: 3.4), "● Shot 3 · 0:03")
        XCTAssertEqual(BrollAfterStop.talkingLine(seconds: 24.9), "Talking · 0:24")
        XCTAssertEqual(BrollAfterStop.shotsTitle(3), "B-roll · 3 shots")
        XCTAssertEqual(BrollAfterStop.shotsTitle(1), "B-roll · 1 shot")
        XCTAssertEqual(BrollAfterStop.clock(75), "1:15")
    }

    /// The summary fits the smallest iPhone with 6 shots.
    @MainActor
    func testSummaryFitsTheSmallestIPhone() {
        let shots = (0..<6).map { BrollAfterStop.shot(video("s\($0)")) }
        let host = UIHostingController(rootView: BrollSummaryView(
            talks: [BrollAfterStop.talk(video("talk"))], fromGallery: false, silencesRemoved: true,
            shots: .constant(shots), keepOrder: .constant(true),
            onBack: {}, onAddMore: {}, onContinue: {}))
        let screen = CGSize(width: 375, height: 667)
        XCTAssertLessThanOrEqual(host.sizeThatFits(in: screen).height, screen.height + 0.5)
    }
}

/// B-roll v2 (PO 11 Nov 2026, Figma F1–F4): Upload with B-roll, order 1-2-3, photos.
final class BrollV2Tests: XCTestCase {
    private func video(_ name: String, seconds: Double = 20) -> LocalVideo {
        LocalVideo(url: URL(fileURLWithPath: "/tmp/\(name).mov"), name: name, duration: seconds,
                   contentType: "video/quicktime")
    }
    private func photo(_ name: String) -> LocalVideo {
        LocalVideo(url: URL(fileURLWithPath: "/tmp/\(name).jpg"), name: name, duration: 0, contentType: "image/jpeg")
    }

    /// a) Upload with B-roll on: F2 (talking, numbered in tap order) → "Next: add B-roll" → F3 (shots) → add.
    func testUploadGoesTalkingThenShots() {
        var pick = BrollGalleryPick()
        XCTAssertEqual(pick.step, .talking)
        XCTAssertFalse(pick.canGoOn)                 // "Next" waits for a video
        pick.toggle("v2"); pick.toggle("v1"); pick.toggle("v3")
        XCTAssertEqual(pick.number(of: "v2"), 1)
        XCTAssertEqual(pick.number(of: "v3"), 3)
        pick.toggle("v1")                            // un-pick: the numbers after it move up
        XCTAssertEqual(pick.talking, ["v2", "v3"])
        XCTAssertEqual(pick.number(of: "v3"), 2)
        pick.next()
        XCTAssertEqual(pick.step, .shots)
        XCTAssertFalse(pick.canGoOn)                 // "Add N shots" waits for a shot
        pick.toggle("p1"); pick.toggle("s1")
        XCTAssertEqual(pick.shots, ["p1", "s1"])
        XCTAssertTrue(pick.canGoOn)
        // ✕ on step 2 goes back to step 1 with the talking videos kept; ✕ on step 1 closes.
        XCTAssertFalse(pick.close())
        XCTAssertEqual(pick.step, .talking)
        XCTAssertEqual(pick.talking, ["v2", "v3"])
        XCTAssertTrue(pick.close())
        XCTAssertEqual(BrollAfterStop.selectedText(3, shots: false), "3 videos selected")
        XCTAssertEqual(BrollAfterStop.selectedText(3, shots: true), "3 shots selected")
        XCTAssertEqual(BrollAfterStop.addShotsTitle(3), "Add 3 shots")
    }

    /// b) Several talking videos are sent first, in the order picked, all tagged "primary".
    func testSeveralTalkingVideosKeepTheirOrder() {
        let videos = BrollAfterStop.uploadVideos(talks: [video("t1", seconds: 30), video("t2", seconds: 50)],
                                                 shots: [video("s1")], keepOrder: true)
        XCTAssertEqual(videos.map(\.name), ["t1", "t2", "s1"])
        XCTAssertEqual(videos.map { $0.clipTags["clip_type"] }, ["primary", "primary", "broll"])
        XCTAssertNil(videos[0].clipTags["broll_order"])
        XCTAssertEqual(BrollAfterStop.talkingLine([video("t1", seconds: 30), video("t2", seconds: 50)]),
                       "Talking · 2 clips · 1:20")
        XCTAssertEqual(BrollAfterStop.talkingLine([video("t1", seconds: 24)]), "Talking · 0:24")
    }

    /// PO 14 Nov (Figma E4s): B-roll is silent by default; a video whose speaker is on sends broll_sound "1";
    /// a photo never does; turning the speaker off removes it; the tag survives a lighter copy.
    func testBrollSoundIsOffByDefaultAndOnlyForVideos() {
        var loud = video("v")
        loud.keepsSound = true
        var photoShot = photo("p")
        photoShot.keepsSound = true
        let out = BrollAfterStop.uploadVideos(talks: [video("t")], shots: [video("quiet"), loud, photoShot], keepOrder: true)
        XCTAssertNil(out[1].clipTags["broll_sound"])
        XCTAssertEqual(out[2].clipTags["broll_sound"], "1")
        XCTAssertNil(out[3].clipTags["broll_sound"])
        XCTAssertNil(out[0].clipTags["broll_sound"])
        XCTAssertEqual(ClipMark.sourceMetadata(nil, tags: out[2].clipTags)?["broll_sound"], "1")
        XCTAssertEqual(out[2].movedTo(URL(fileURLWithPath: "/tmp/light.mov"), contentType: "video/quicktime")
            .clipTags["broll_sound"], "1")
        loud.keepsSound = false
        XCTAssertNil(loud.clipTags["broll_sound"])
        // Unmarking B-roll clears the sound tag too.
        var unmarked = out[2]
        unmarked.isBroll = false
        XCTAssertNil(unmarked.clipTags["broll_sound"])
    }

    /// c) Photos and videos are B-roll with their kind and order, and "Keep this order".
    func testShotsCarryKindOrderAndKeepOrder() throws {
        let on = BrollAfterStop.uploadVideos(talks: [video("t")], shots: [photo("p"), video("v"), photo("q")],
                                             keepOrder: true)
        XCTAssertEqual(on.dropFirst().map { $0.clipTags["clip_type"] }, ["broll", "broll", "broll"])
        XCTAssertEqual(on.dropFirst().map { $0.clipTags["broll_kind"] }, ["photo", "video", "photo"])
        XCTAssertEqual(on.dropFirst().map { $0.clipTags["broll_order"] }, ["1", "2", "3"])
        XCTAssertEqual(on.dropFirst().map { $0.clipTags["broll_keep_order"] }, ["1", "1", "1"])
        let off = BrollAfterStop.uploadVideos(talks: [video("t")], shots: [photo("p")], keepOrder: false)
        XCTAssertEqual(off[1].clipTags["broll_keep_order"], "0")
        XCTAssertTrue(off[1].isPhoto)
        // What the server receives.
        let meta = ClipMark.sourceMetadata(["album_hint": "CeraVe"], tags: on[1].clipTags)
        XCTAssertEqual(meta?["broll_kind"], "photo")
        XCTAssertEqual(meta?["album_hint"], "CeraVe")
        let source = SourceInput(originalName: "p.jpg", uri: "s3://x/p.jpg", sourceOrder: 1, durationSec: 0, metadata: meta)
        let json = String(data: try JSONEncoder().encode(source), encoding: .utf8) ?? ""
        XCTAssertTrue(json.contains("\"broll_order\":\"1\""), json)
    }

    /// d) Hold and drag changes the order; the numbers follow.
    func testDragChangesTheOrder() {
        let shots = [video("a"), video("b"), video("c")]
        let moved = BrollAfterStop.moved(shots, from: 0, to: 2)
        XCTAssertEqual(moved.map(\.name), ["b", "c", "a"])
        let sent = BrollAfterStop.uploadVideos(talks: [video("t")], shots: moved, keepOrder: true)
        XCTAssertEqual(sent.dropFirst().map { "\($0.name)=\($0.clipTags["broll_order"] ?? "")" }, ["b=1", "c=2", "a=3"])
        XCTAssertEqual(BrollAfterStop.moved(shots, from: 1, to: 1).map(\.name), ["a", "b", "c"])
        XCTAssertEqual(BrollAfterStop.moved(shots, from: 5, to: 0).map(\.name), ["a", "b", "c"])
    }

    /// h) A B-roll photo zooms in slowly over its time, from 1.0 to 1.08 (same as the server's export).
    func testPhotoZoom() {
        XCTAssertEqual(KenBurns.scale(time: 2, start: 2, end: 5, from: 1, to: 1.08), 1, accuracy: 1e-9)
        XCTAssertEqual(KenBurns.scale(time: 5, start: 2, end: 5, from: 1, to: 1.08), 1.08, accuracy: 1e-9)
        let mid = KenBurns.scale(time: 3.5, start: 2, end: 5, from: 1, to: 1.08)
        XCTAssertEqual(mid, 1.04, accuracy: 1e-9)
        XCTAssertEqual(KenBurns.scale(time: 9, start: 2, end: 5, from: 1, to: 1), 1)   // no zoom on video overlays
    }

    /// Build 79 lost the tags when a clip was made lighter or an upload resumed: they are kept now.
    func testTagsSurviveALighterCopyAndAResume() {
        var clip = video("s")
        clip.albumHint = "Dior"
        clip = BrollAfterStop.uploadVideos(talks: [video("t")], shots: [clip], keepOrder: false)[1]
        let lighter = clip.movedTo(URL(fileURLWithPath: "/tmp/light.mp4"), contentType: "video/mp4")
        XCTAssertEqual(lighter.clipTags, clip.clipTags)
        XCTAssertEqual(lighter.albumHint, "Dior")
        let pending = PendingCutVideo(filePath: "/tmp/light.mp4", name: "s", duration: 20, contentType: "video/mp4",
                                      clipTags: lighter.clipTags, albumHint: lighter.albumHint)
        XCTAssertEqual(pending.localVideo.clipTags["clip_type"], "broll")
        XCTAssertEqual(pending.localVideo.clipTags["broll_keep_order"], "0")
        XCTAssertEqual(pending.localVideo.albumHint, "Dior")
    }

    /// j) With B-roll off nothing is tagged: the clip goes as today.
    func testNoBrollNoTags() {
        let plain = video("talk")
        XCTAssertTrue(plain.clipTags.isEmpty)
        XCTAssertNil(ClipMark.sourceMetadata(nil, tags: plain.clipTags))
        XCTAssertEqual(ClipMark.sourceMetadata(["album_hint": "X"], tags: plain.clipTags), ["album_hint": "X"])
    }

    /// A photo picked for B-roll is a photo shot.
    func testPickedPhotoIsAPhotoShot() async {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("p-\(UUID().uuidString).jpg")
        let clip = await LocalVideo.brollClip(url: url)
        XCTAssertTrue(clip.isBroll)
        XCTAssertTrue(clip.isPhoto)
        XCTAssertEqual(clip.contentType, "image/jpeg")
    }

    /// The gallery-path summary (F4) fits the smallest iPhone.
    @MainActor
    func testGallerySummaryFitsTheSmallestIPhone() {
        let host = UIHostingController(rootView: BrollSummaryView(
            talks: [video("a"), video("b"), video("c")], fromGallery: true, silencesRemoved: false,
            shots: .constant([photo("p"), video("v"), photo("q")]), keepOrder: .constant(true),
            onBack: {}, onAddMore: {}, onContinue: {}))
        let screen = CGSize(width: 375, height: 667)
        XCTAssertLessThanOrEqual(host.sizeThatFits(in: screen).height, screen.height + 0.5)
    }
}

/// Small synthetic media, made in the test and deleted after it.
enum SyntheticVideo {
    static func make(seconds: Double) async throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("synthetic-\(UUID().uuidString).mov")
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let video = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 192, AVVideoHeightKey: 108,
            AVVideoCompressionPropertiesKey: [AVVideoAllowFrameReorderingKey: false]])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: video, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: 192, kCVPixelBufferHeightKey as String: 108])
        let audio = AVAssetWriterInput(mediaType: .audio, outputSettings: [
            AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 48_000, AVNumberOfChannelsKey: 1])
        // Live mode, like the camera: the writer does not hold one track back waiting for the other.
        video.expectsMediaDataInRealTime = true
        audio.expectsMediaDataInRealTime = true
        writer.add(video); writer.add(audio)
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)
        let frames = Int(seconds * 30)
        let total = Int(seconds * 48_000)
        var written = 0
        let deadline = Date().addingTimeInterval(30)
        // Waits for the writer; fails instead of hanging if the writer broke or got stuck.
        func ready(_ input: AVAssetWriterInput) async throws {
            while !input.isReadyForMoreMediaData {
                if writer.status == .failed { throw writer.error ?? CloneRender.RenderError.writer }
                if Date() > deadline { throw CloneRender.RenderError.writer }
                try await Task.sleep(nanoseconds: 1_000_000)
            }
        }
        // Pictures and sound interleaved (the writer waits for both).
        for i in 0..<frames {
            try await ready(video)
            var buffer: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &buffer)
            let shade = CIImage(color: CIColor(red: CGFloat(i % 30) / 30, green: 0.4, blue: 0.6))
                .cropped(to: CGRect(x: 0, y: 0, width: 192, height: 108))
            CloneRender.context.render(shade, to: buffer!)
            adaptor.append(buffer!, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: 30))
            let upTo = min(total, (i + 1) * 1_600)
            while written < upTo {
                try await ready(audio)
                let n = min(1_600, upTo - written)
                let chunk = (written..<(written + n)).map { Float(sin(Double($0) * 0.05)) * 0.3 }
                audio.append(CloneRender.sampleBuffer(chunk, at: written)!)
                written += n
            }
        }
        video.markAsFinished()
        audio.markAsFinished()
        await writer.finishWriting()
        if writer.status != .completed { throw writer.error ?? CloneRender.RenderError.writer }
        return url
    }

    static func int16Buffer(_ samples: [Float]) -> CMSampleBuffer? {
        var asbd = AudioStreamBasicDescription(mSampleRate: 48_000, mFormatID: kAudioFormatLinearPCM,
                                               mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
                                               mBytesPerPacket: 2, mFramesPerPacket: 1, mBytesPerFrame: 2,
                                               mChannelsPerFrame: 1, mBitsPerChannel: 16, mReserved: 0)
        var format: CMAudioFormatDescription?
        CMAudioFormatDescriptionCreate(allocator: nil, asbd: &asbd, layoutSize: 0, layout: nil, magicCookieSize: 0,
                                       magicCookie: nil, extensions: nil, formatDescriptionOut: &format)
        let ints = samples.map { Int16(max(-1, min(1, $0)) * 32767) }
        let bytes = ints.count * 2
        var block: CMBlockBuffer?
        CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: bytes, blockAllocator: nil,
                                           customBlockSource: nil, offsetToData: 0, dataLength: bytes,
                                           flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &block)
        guard let block, let format else { return nil }
        _ = ints.withUnsafeBytes { CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: block,
                                                                 offsetIntoDestination: 0, dataLength: bytes) }
        var sample: CMSampleBuffer?
        CMAudioSampleBufferCreateReadyWithPacketDescriptions(allocator: nil, dataBuffer: block, formatDescription: format,
                                                             sampleCount: ints.count, presentationTimeStamp: .zero,
                                                             packetDescriptions: nil, sampleBufferOut: &sample)
        return sample
    }
}

/// Clon with the front camera (PO 14 Nov 2026): the phone stays still, so every take has the same camera and
/// the clones are drawn exactly where they were filmed.
final class CloneFrontTests: XCTestCase {
    private func take(_ frame: CloneTake.Frame) -> CloneTake {
        CloneTake(folder: URL(fileURLWithPath: "/tmp/x"), width: 1920, height: 1080, maskWidth: 4, maskHeight: 4,
                  frames: [frame], anchor: CloneFrontMath.anchor, duration: 1)
    }

    func testFrontTakesKeepTheirPlace() {
        let a = take(CloneFrontMath.camera(width: 1920, height: 1080))
        let b = take(CloneFrontMath.camera(width: 1920, height: 1080))
        let corners = CloneMath.cornersInTarget(clone: a.camera(0), anchor: a.anchorPoint, target: b.camera(0))!
        let expected = [CGPoint(x: 0, y: 0), CGPoint(x: 1920, y: 0), CGPoint(x: 1920, y: 1080), CGPoint(x: 0, y: 1080)]
        for (c, e) in zip(corners, expected) {
            XCTAssertEqual(c.x, e.x, accuracy: 0.5); XCTAssertEqual(c.y, e.y, accuracy: 0.5)
        }
    }

    func testTheAnchorIsInFrontOfTheCamera() {
        let cam = take(CloneFrontMath.camera(width: 1920, height: 1080)).camera(0)
        let p = CloneMath.project(SIMD3<Float>(CloneFrontMath.anchor[0], CloneFrontMath.anchor[1], CloneFrontMath.anchor[2]), cam)
        XCTAssertNotNil(p)
        XCTAssertEqual(p!.x, 960, accuracy: 0.5); XCTAssertEqual(p!.y, 540, accuracy: 0.5)
    }

    func testFrontPreviewFillsAPortraitScreen() {
        let fill = CloneFrontLayout.fill(screen: CGSize(width: 390, height: 844))
        XCTAssertEqual(fill.height, 844, accuracy: 0.01)
        XCTAssertEqual(fill.width, 844 * 9 / 16, accuracy: 0.01)
        XCTAssertGreaterThanOrEqual(fill.width, 390)
        // Landscape video turned upright and mirrored: width and height swap, x flips.
        let t = CloneFrontLayout.uprightMirrored
        let r = CGRect(x: -100, y: -50, width: 200, height: 100).applying(t)
        XCTAssertEqual(r.width, 100, accuracy: 0.01); XCTAssertEqual(r.height, 200, accuracy: 0.01)
        let p = CGPoint(x: 100, y: 0).applying(t)            // right end of the landscape row
        XCTAssertEqual(p.x, 0, accuracy: 0.01); XCTAssertEqual(p.y, 100, accuracy: 0.01)
    }
}

/// Smart zoom (PO 16 Nov 2026): the engine's punch-in / slow push-in / reveal and its aim at her face or the
/// product reach the editor the same way the export draws them (keyframes.zoom_to_keyframes on the server).
final class SmartZoomTests: XCTestCase {
    private func zoom(_ extra: [String: JSONValue]) -> [String: JSONValue] {
        var base: [String: JSONValue] = ["source_time": .number(1), "duration": .number(1), "scale": .number(1.2),
                                         "keyframe_id": .string("z1"), "source_asset_id": .string("s1")]
        base.merge(extra) { $1 }
        return base
    }

    func testOldZoomsStayTheSame() {
        let keys = KeyframeMath.keyframes(fromZoom: zoom(["duration": .number(1.5)]))
        XCTAssertEqual(keys.map(\.sourceTime), [1, 1.4, 2.1, 2.5])
        XCTAssertTrue(keys.allSatisfy { $0.value.x == 0 && $0.value.y == 0 })
    }

    func testPunchInUsesItsRampsAndAim() {
        let keys = KeyframeMath.keyframes(fromZoom: zoom(["ramp_in": .number(0.08), "ramp_out": .number(0.25),
                                                          "x": .number(0.5), "y": .number(-0.05)]))
        XCTAssertEqual(keys.map(\.sourceTime), [1, 1.08, 1.75, 2])
        XCTAssertEqual(keys.map(\.value.y), [0, -0.05, -0.05, 0])
        XCTAssertEqual(keys[1].value.x, 0.1, accuracy: 1e-9)          // never past what the zoom allows
    }

    func testRampsNeverPassEachOther() {
        let (rIn, rOut) = KeyframeMath.zoomRamps(duration: 1, rampIn: 0.8, rampOut: 0.8)
        XCTAssertEqual(rIn, 0.5, accuracy: 1e-9)
        XCTAssertEqual(rOut, 0.5, accuracy: 1e-9)
    }
}
