import AVFoundation
import CoreImage
import XCTest
@testable import CutSell

/// Green screen v3 (PO 8 Dec 2026; Figma 3221:2 camera, 3223:2 / 3223:60 editor, 3226:2 Export).
final class GreenScreenV3Tests: XCTestCase {
    func testWhereSheIsStaysInsideWhatTheServerKeeps() {
        let wild = PersonPlacement(x: 3, y: -3, scale: 9, rotation: 270).clamped()
        XCTAssertEqual(wild, PersonPlacement(x: 1, y: -1, scale: 3, rotation: -90))
        XCTAssertTrue(PersonPlacement().isIdentity)
        let moved = PersonPlacement(x: 0.2, y: -0.1, scale: 1.4, rotation: 12.5)
        XCTAssertEqual(PersonPlacement(json: moved.json), moved, "the draft value reads back the same")
        XCTAssertEqual(PersonPlacement(json: nil), PersonPlacement())
    }

    func testMovingHerOnlyMovesHerCentre() {
        let box = CGRect(x: 0, y: 0, width: 100, height: 200)
        let right = PersonPlacement(x: 0.25, y: 0, scale: 1, rotation: 0).transform(in: box)
        XCTAssertEqual(CGPoint(x: 50, y: 100).applying(right).x, 75, accuracy: 0.001)
        let down = PersonPlacement(x: 0, y: 0.1, scale: 1, rotation: 0).transform(in: box)
        XCTAssertEqual(CGPoint(x: 50, y: 100).applying(down).y, 80, accuracy: 0.001, "down on screen = lower y in Core Image")
        let bigger = PersonPlacement(x: 0, y: 0, scale: 2, rotation: 0).transform(in: box)
        XCTAssertEqual(CGPoint(x: 60, y: 100).applying(bigger).x, 70, accuracy: 0.001)
        let turned = PersonPlacement(x: 0, y: 0, scale: 1, rotation: 90).transform(in: box)
        let p = CGPoint(x: 50, y: 110).applying(turned)       // 10 above the centre (Core Image y up)
        XCTAssertEqual(p.x, 60, accuracy: 0.001, "a clockwise turn takes the top to the right")
        XCTAssertEqual(p.y, 100, accuracy: 0.001)
    }

    func testVideoBackgroundDraftValue() {
        var video = GreenScreenChoice.Pick(kind: "video", file: "bgv_x.mov", color: nil, name: "Beach", seconds: 12)
        XCTAssertNil(GreenScreenChoice.draftValue(video), "a video needs its uploaded uri")
        XCTAssertNil(GreenScreenChoice.draftValue(video, uri: "s3://m/overlay-assets/u/p/x.gif"))
        video.sound = true
        video.sharpEdge = true
        let value = GreenScreenChoice.draftValue(video, uri: "s3://m/overlay-assets/u/p/x.mov")
        XCTAssertEqual(value?["kind"]?.stringValue, "video")
        XCTAssertEqual(value?["sound"]?.boolValue, true)
        XCTAssertEqual(value?["edge"]?.stringValue, "sharp")
        XCTAssertEqual(GreenScreenChoice.clock(72.4), "▶ 1:12")
    }

    func testOldPicksStillDecode() throws {
        let old = #"[{"kind":"photo","file":"bg_1.jpg","name":"Photo 1"}]"#.data(using: .utf8)!
        let picks = try JSONDecoder().decode([GreenScreenChoice.Pick].self, from: old)
        XCTAssertEqual(picks.first?.kind, "photo")
        XCTAssertNil(picks.first?.seconds)
    }

    func testProjectsMadeInGreenScreenHaveNoCaptionsButton() {
        GreenScreenChoice.markProject("gs-test")
        XCTAssertTrue(GreenScreenChoice.isProject("gs-test"))
        XCTAssertFalse(GreenScreenChoice.isProject("other"))
        XCTAssertEqual(EditorTool.row(.main), [.edit, .sound, .text, .captions, .overlay, .greenScreen, .style],
                       "Figma 3223:2: its own Green screen button")
        XCTAssertFalse(EditorTool.row(.main, captions: false).contains(.captions))
        XCTAssertEqual(EditorTool.greenScreen.title, "Green screen")
    }

    /// Only she moves: with her moved right, the left edge shows the background, not her room.
    func testMovedPersonShowsTheBackgroundWhereSheWas() {
        let box = CGRect(x: 0, y: 0, width: 8, height: 8)
        let backdrop = CIImage(color: CIColor(red: 0, green: 1, blue: 0)).cropped(to: box)
        let plain = CIImage(color: CIColor(red: 0, green: 0, blue: 1)).cropped(to: box)   // no person in it
        let out = GreenScreen.apply(plain, backdrop: backdrop, box: box, person: PersonPlacement(x: 0.5))
        XCTAssertEqual(out.extent, box)
        let context = CIContext()
        var pixel = [UInt8](repeating: 0, count: 4)
        context.render(out, toBitmap: &pixel, rowBytes: 4, bounds: CGRect(x: 0, y: 4, width: 1, height: 1),
                       format: .RGBA8, colorSpace: nil)
        XCTAssertEqual(pixel[1], 255, "no person found and she was moved: the background, never her room")
    }

    func testVideoBackgroundLoops() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gs-loop-\(UUID().uuidString).mov")
        try await Self.writeColourVideo(to: url, seconds: 1)
        let video = try await XCTUnwrapAsync(await VideoBackdrop.load(url: url))
        XCTAssertEqual(video.duration, 1, accuracy: 0.1)
        XCTAssertNotNil(video.image(at: 0.2))
        XCTAssertNotNil(video.image(at: 2.5), "past its end it plays again from the start")
        XCTAssertNotNil(video.image(at: 0.1), "and back again")
        try? FileManager.default.removeItem(at: url)
    }

    private func XCTUnwrapAsync<T>(_ value: T?) async throws -> T { try XCTUnwrap(value) }

    static func writeColourVideo(to url: URL, seconds: Int) async throws {
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264,
                                                                           AVVideoWidthKey: 64, AVVideoHeightKey: 64])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: 64,
            kCVPixelBufferHeightKey as String: 64])
        writer.add(input)
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)
        for i in 0..<(seconds * 10) {
            while !input.isReadyForMoreMediaData { try await Task.sleep(nanoseconds: 2_000_000) }
            var buffer: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &buffer)
            adaptor.append(buffer!, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: 10))
        }
        input.markAsFinished()
        await writer.finishWriting()
    }
}
