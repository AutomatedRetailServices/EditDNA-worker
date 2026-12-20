import UIKit
import XCTest
@testable import CutSell

/// Editor v6.1 (PO 19 Dec 2026): toolbar rows by selection, Adjust values, Extract windows, Cover store.
final class EditorV6Tests: XCTestCase {
    func testSelectionShowsItsOwnToolsWithDeleteFixed() {
        let video: (String) -> Bool = { $0 == "v" }
        XCTAssertNil(SelectedRow(nil, isVideoOverlay: video))
        XCTAssertEqual(SelectedRow(.video("c1"), isVideoOverlay: video), .video)
        XCTAssertEqual(SelectedRow(.voiceOver("a"), isVideoOverlay: video), .audio)
        XCTAssertEqual(SelectedRow(.sound("s"), isVideoOverlay: video), .audio)
        XCTAssertEqual(SelectedRow(.overlay("v", isText: false), isVideoOverlay: video), .videoOverlay)
        XCTAssertEqual(SelectedRow(.overlay("p", isText: false), isVideoOverlay: video), .photo)
        XCTAssertEqual(SelectedRow(.overlay("t", isText: true), isVideoOverlay: video), .text)
        XCTAssertEqual(EditorTool.row(.selected(.video)), [.split, .captions, .volume, .mute, .speed, .duplicate, .mirror, .rotate])
        XCTAssertEqual(EditorTool.row(.selected(.audio)), [.details, .volume, .mute, .split])
        XCTAssertEqual(EditorTool.row(.selected(.photo)), [.details, .split, .front])
        XCTAssertEqual(EditorTool.row(.selected(.videoOverlay)), [.details, .split, .volume, .mute, .front])
        // Delete is drawn fixed at the right of every selected row, never inside the sliding part
        for row in [SelectedRow.video, .audio, .photo, .videoOverlay, .text, .other] {
            XCTAssertFalse(EditorTool.row(.selected(row)).contains(.delete))
        }
        XCTAssertEqual(EditorTool.extract.title, "Extract")
        XCTAssertEqual(EditorTool.adjust.title, "Adjust")
    }

    func testAdjustKnobsRoundTripAndStayInRange() {
        for knob in AdjustKnob.all {
            for shown in [-100, -37, 0, 24, 100] {
                let expected = knob.centered ? shown : max(0, shown)
                XCTAssertEqual(knob.shown(knob.value(shown)), expected, knob.key)
            }
            XCTAssertEqual(knob.shown(knob.value(250)), 100)
        }
        var values = ColorAdjustValues()
        XCTAssertNil(values.draftObject, "nothing changed = no color_adjust on the draft")
        AdjustKnob.all[0].write(AdjustKnob.all[0].value(24), into: &values)
        XCTAssertEqual(values.exposure, 0.144, accuracy: 1e-9)
        guard case .object(let object)? = values.draftObject else { return XCTFail("object") }
        XCTAssertEqual(object["exposure"]?.doubleValue ?? 0, 0.144, accuracy: 1e-9)
        XCTAssertNil(object["contrast"])
    }

    func testExtractFollowsTheEditsWindows() {
        let clips: [[String: JSONValue]] = [
            ["source_asset_id": .string("a"), "start": .number(1), "end": .number(3)],
            ["source_asset_id": .string("a"), "start": .number(5), "end": .number(5.02)],   // too short: skipped
            ["source_asset_id": .string("b"), "start": .number(0), "end": .number(4), "speed": .number(2),
             "audio_muted": .bool(true)],
        ]
        let windows = VideoSoundExtractor.windows(clips)
        XCTAssertEqual(windows.count, 2)
        XCTAssertEqual(windows[0].played, 2, accuracy: 1e-9)
        XCTAssertFalse(windows[0].muted)
        XCTAssertEqual(windows[1].sourceID, "b")
        XCTAssertTrue(windows[1].muted, "a muted clip stays silent in the extracted sound")
    }

    func testCoverIsKeptPerCut() {
        let id = "cover-test-\(UUID().uuidString)"
        defer { CoverStore.remove(id) }
        XCTAssertNil(CoverStore.image(id))
        let image = UIGraphicsImageRenderer(size: CGSize(width: 9, height: 16)).image { context in
            UIColor.red.setFill(); context.fill(CGRect(x: 0, y: 0, width: 9, height: 16))
        }
        XCTAssertTrue(CoverStore.save(image, kind: .frame, time: 2.5, projectID: id))
        XCTAssertNotNil(CoverStore.image(id))
        XCTAssertEqual(CoverStore.kind(id), .frame)
        XCTAssertEqual(CoverStore.time(id) ?? -1, 2.5, accuracy: 1e-9)
        let frame = CoverStore.frame(CoverStore.image(id)!, size: CGSize(width: 1080, height: 1920))
        XCTAssertEqual(frame?.extent.size, CGSize(width: 1080, height: 1920))
        CoverStore.save(image, kind: .photo, time: nil, projectID: id)
        XCTAssertNil(CoverStore.time(id))
        XCTAssertEqual(CoverStore.kind(id), .photo)
    }
}
