import XCTest
@testable import CutSell

/// Voiceover, part 1 (PO 28 Dec): several clips open in the editor in her order; she records over them.
final class VoiceoverTests: XCTestCase {
    private func base() -> DraftSnapshot {
        LocalDraft.snapshot(projectID: "p1", userID: "u1", uri: "s3://b/u1/p1/a.mov", file: URL(fileURLWithPath: "/tmp/a.mov"), duration: 18)
    }

    @MainActor private func opened() -> DraftSnapshot {
        LocalDraft.adding([("broll_b", "s3://b/u1/p1/b.mov", "b.mov", 9), ("broll_c", "s3://b/u1/p1/c.mov", "c.mov", 12.5)], to: base())
    }

    @MainActor func testClipsKeepHerOrderAndTheirWholeLength() {
        let clips = opened().draft["selected"]!.arrayValue!.compactMap(\.objectValue)
        XCTAssertEqual(clips.map { $0["clip_id"]!.stringValue! }, ["clone-001", "broll_b", "broll_c"])
        XCTAssertEqual(clips.map { $0["end"]!.doubleValue! }, [18, 9, 12.5])
        XCTAssertEqual(DraftEditorViewModel.cutLength(clips), 39.5)
        XCTAssertEqual(opened().draft["video_volume"]?.doubleValue, 0, "only her voice is heard")
        let sources = opened().draft["broll_sources"]!.arrayValue!.compactMap(\.objectValue)
        XCTAssertEqual(sources.map { $0["uri"]!.stringValue! }, ["s3://b/u1/p1/b.mov", "s3://b/u1/p1/c.mov"])
    }

    /// The server only knows the first clip: the others must still be there after saving, also when she edited nothing.
    @MainActor func testEveryClipReachesTheServersDraft() {
        let server = LocalDraft.snapshot(projectID: "p1", userID: "u1", uri: "s3://b/u1/p1/a.mov", file: URL(fileURLWithPath: "/tmp/a.mov"), duration: 17.9).draft
        let out = LocalDraft.merge(local: opened().draft, base: base().draft, server: server)
        let clips = out["selected"]!.arrayValue!.compactMap(\.objectValue)
        XCTAssertEqual(clips.map { $0["end"]!.doubleValue! }, [17.9, 9, 12.5])
        XCTAssertEqual(out["broll_sources"]?.arrayValue?.count, 2)
        XCTAssertEqual(out["video_volume"]?.doubleValue, 0)
    }

    func testSellysAnswerKeepsWhatSheDidToEachClip() {
        let selected: [JSONValue] = [
            .object(["clip_id": .string("a"), "start": .number(0), "end": .number(20), "mirror": .bool(true), "speed": .number(2)]),
            .object(["clip_id": .string("b"), "start": .number(1), "end": .number(9)]),
        ]
        let answer = JSONValue.object(["pieces": .array([
            .object(["clip_id": .string("b"), "start": .number(5), "end": .number(8)]),
            .object(["clip_id": .string("a"), "start": .number(1), "end": .number(4)]),
            .object(["clip_id": .string("a"), "start": .number(9), "end": .number(12)]),
            .object(["clip_id": .string("a"), "start": .number(9), "end": .number(9)]),      // empty: ignored
        ])])
        let pieces = VoiceoverPiece.list(answer)
        XCTAssertEqual(pieces.count, 3)
        let out = VoiceoverPiece.apply(pieces, to: selected)!.compactMap(\.objectValue)
        XCTAssertEqual(out.map { $0["clip_id"]!.stringValue! }, ["b", "a", "a_vo2"])
        XCTAssertEqual(out.map { $0["start"]!.doubleValue! }, [5, 1, 9])
        XCTAssertEqual(out[2]["mirror"]?.boolValue, true)
        XCTAssertNil(out[1]["speed"])
        XCTAssertNil(VoiceoverPiece.apply([VoiceoverPiece(clipID: "gone", start: 0, end: 1)], to: selected))
        XCTAssertNil(VoiceoverPiece.apply([], to: selected))
    }

    func testMissingVideo() {
        XCTAssertEqual(VoiceoverMath.missing(voiceEnd: 54, cut: 46), 8)
        XCTAssertEqual(VoiceoverMath.missing(voiceEnd: 46.6, cut: 46), 1)
        XCTAssertNil(VoiceoverMath.missing(voiceEnd: 46.4, cut: 46))
        XCTAssertNil(VoiceoverMath.missing(voiceEnd: 20, cut: 46))
        XCTAssertEqual(VoiceoverMath.missingText(1), "You need 1 more second")
        XCTAssertEqual(VoiceoverMath.missingText(8), "You need 8 more seconds")
    }

    func testProgressCountsEveryClip() {
        XCTAssertEqual(LocalFirst.whole([100, 300], sent: 0, part: 0.5), 0.125, accuracy: 0.0001)
        XCTAssertEqual(LocalFirst.whole([100, 300], sent: 1, part: 1), 1, accuracy: 0.0001)
        XCTAssertEqual(LocalFirst.whole([100], sent: 0, part: 0.4), 0.4, accuracy: 0.0001)
        XCTAssertEqual(LocalFirst.whole([], sent: 0, part: 1), 0)
    }

    func testOnlyVoiceoverProjectsShowIt() {
        let id = "test-\(UUID().uuidString)"
        XCTAssertFalse(VoiceoverProjects.contains(id))
        VoiceoverProjects.add(id)
        XCTAssertTrue(VoiceoverProjects.contains(id))
    }

    func testTexts() {
        XCTAssertEqual(VoiceoverMath.nextTitle(0), "Next")
        XCTAssertEqual(VoiceoverMath.nextTitle(4), "Next · 4 clips")
        for text in ["Record your voice", "Add a clip", "Tap your clips in the order you want.", "You need {} more seconds", "Choose your clips"] {
            XCTAssertNotNil(L10nES.table[text], text)
        }
    }
}
