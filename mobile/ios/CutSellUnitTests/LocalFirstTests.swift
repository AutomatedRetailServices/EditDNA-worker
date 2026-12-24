import XCTest
@testable import CutSell

/// Selly Editor opens with the iPhone's own video (PO 23 Dec); the edits join the server's draft later.
final class LocalFirstTests: XCTestCase {
    private func base(_ seconds: Double = 12.345) -> DraftSnapshot {
        LocalDraft.snapshot(projectID: "p1", userID: "u1", uri: "s3://b/u1/p1/a.mov", file: URL(fileURLWithPath: "/tmp/a.mov"), duration: seconds)
    }

    /// The same id the server gives (value taken from cutsell_worker/source_identity.py).
    func testSourceIDIsTheServers() {
        XCTAssertEqual(LocalDraft.sourceID(projectID: "p1"), "src_fde1110f6110fd13b3dc")
        XCTAssertEqual(base().draft["selected"]?.arrayValue?.first?.objectValue?["source_asset_id"]?.stringValue, "src_fde1110f6110fd13b3dc")
    }

    func testNothingEditedKeepsTheServersDraft() {
        let start = base().draft, server = base(12.3).draft
        XCTAssertEqual(LocalDraft.merge(local: start, base: start, server: server), server)
    }

    func testOnlyHerChangesGoOverTheServers() {
        let start = base().draft
        var mine = start.objectValue!
        mine["caption_font"] = .string("poppins")
        mine["green_screen"] = .object(["kind": .string("photo")])
        var server = base(12.3).draft.objectValue!
        server["diagnostics"] = .object(["engine": .string("clone")])
        let out = LocalDraft.merge(local: .object(mine), base: start, server: .object(server))
        XCTAssertEqual(out["caption_font"]?.stringValue, "poppins")
        XCTAssertNotNil(out["green_screen"])
        XCTAssertEqual(out["diagnostics"]?.objectValue?["engine"]?.stringValue, "clone")
        XCTAssertEqual(out["selected"]?.arrayValue?.first?.objectValue?["end"]?.doubleValue, 12.3)
    }

    /// A split made on the phone: both halves stay, and none runs past the length the server measured.
    func testSplitClipsNeverPassTheRealLength() {
        let start = base().draft
        var clip = start["selected"]!.arrayValue!.first!.objectValue!, second = clip
        clip["end"] = .number(5); second["clip_id"] = .string("clone-001-b"); second["start"] = .number(5)
        var mine = start.objectValue!
        mine["selected"] = .array([.object(clip), .object(second)])
        let clips = LocalDraft.merge(local: .object(mine), base: start, server: base(12.3).draft)["selected"]!.arrayValue!.compactMap(\.objectValue)
        XCTAssertEqual(clips.count, 2)
        XCTAssertEqual(clips[0]["end"]?.doubleValue, 5)
        XCTAssertEqual(clips[1]["end"]?.doubleValue, 12.3)
    }

    func testTheLineSaysWhatHappens() {
        XCTAssertEqual(LocalFirstBanner.text(.init(fraction: 0.4)), "Saving your video · 40 %")
        XCTAssertTrue(LocalFirstBanner.text(.init(fraction: 0.4, waiting: true)).hasPrefix("No connection"))
    }

    func testSpanish() {
        for text in ["Tap a video to open it in Selly Editor", "Saving your video · {} %"] { XCTAssertNotNil(L10nES.table[text], text) }
        XCTAssertNil(L10nES.table["Edit it myself"])
    }
}
