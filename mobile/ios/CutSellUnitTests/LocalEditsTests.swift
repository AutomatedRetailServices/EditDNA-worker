import XCTest
@testable import CutSell

/// Selly Editor works on the iPhone (PO 30 Dec): the video, what she adds and every edit stay here.
final class LocalEditsTests: XCTestCase {
    private let id = "test_\(UUID().uuidString.prefix(8))"
    override func tearDown() { LocalEdits.remove(id) }

    private func file(_ text: String = "video") throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).mov")
        try Data(text.utf8).write(to: url)
        return url
    }

    func testAFileKeptHereIsFoundByItsAddressEverywhere() throws {
        let uri = try XCTUnwrap(LocalEdits.keep(try file(), projectID: id, name: "clip_a.mov", move: true))
        XCTAssertEqual(uri, "phone://\(id)/clip_a.mov")
        XCTAssertNotNil(LocalEdits.url(forURI: uri))
        XCTAssertEqual(SourceVideoCache.localURL(forURI: uri), LocalEdits.url(forURI: uri))
        XCTAssertNil(LocalEdits.url(forURI: "s3://b/\(id)/clip_a.mov"))
        XCTAssertNil(LocalEdits.url(forURI: "phone://\(id)/../\(id)/clip_a.mov"))
        XCTAssertNil(LocalEdits.url(forURI: "phone://\(id)/gone.mov"))
    }

    /// Closing CutSell: the same edits and a path that works now.
    func testTheEditsAreThereWhenSheComesBack() throws {
        let uri = try XCTUnwrap(LocalEdits.keep(try file(), projectID: id, name: "video.mov"))
        let base = LocalDraft.snapshot(projectID: id, userID: "u1", uri: uri, file: LocalEdits.url(forURI: uri)!, duration: 12.5)
        XCTAssertTrue(LocalEdits.save(.init(projectID: id, userID: "u1", uri: uri, duration: 12.5, draft: base.draft)))
        var edited = base.draft.objectValue!
        edited["rotation"] = .number(90)
        LocalEdits.update(id, draft: .object(edited))
        let back = try XCTUnwrap(LocalEdits.snapshot(id))
        XCTAssertEqual(back.draft["rotation"]?.doubleValue, 90)
        XCTAssertEqual(back.draft["selected"], base.draft["selected"])
        XCTAssertEqual(back.sources, base.sources)
        LocalEdits.remove(id)
        XCTAssertFalse(LocalEdits.has(id))
        XCTAssertNil(LocalEdits.snapshot(id))
    }

    /// Going online: every address of this iPhone, wherever it is in the draft, becomes the server's.
    func testEveryAddressChangesWhenItGoesOnline() {
        let clip = "phone://p/clip_1.mov", voice = "phone://p/voice_1.m4a", photo = "phone://p/background_1.jpg"
        let draft = JSONValue.object([
            "broll_sources": .array([.object(["uri": .string(clip), "source_asset_id": .string("src_1")])]),
            "audio_clips": .array([.object(["asset_id": .string(voice)])]),
            "background": .object(["uri": .string(photo)]), "caption_font": .string("montserrat"),
        ])
        XCTAssertEqual(LocalEdits.refs(in: draft), [clip, voice, photo])
        let some = LocalEdits.replacing([clip: "s3://b/1.mov"], in: draft)
        XCTAssertEqual(LocalEdits.refs(in: some), [voice, photo])
        let all = LocalEdits.replacing([clip: "s3://b/1.mov", voice: "ast_1", photo: "s3://b/1.jpg"], in: draft)
        XCTAssertTrue(LocalEdits.refs(in: all).isEmpty)
        XCTAssertEqual(all["audio_clips"]?.arrayValue?.first?["asset_id"]?.stringValue, "ast_1")
        XCTAssertEqual(all["caption_font"]?.stringValue, "montserrat")
    }

    /// The white space at the end of a long clip: the frames always cover the whole clip.
    func testFramesCoverTheWholeClip() {
        for width in [10, 42, 300, 673, 1_100, 2_520, 9_000] as [CGFloat] {
            let tiles = ClipTiles.layout(width: width)
            XCTAssertGreaterThanOrEqual(CGFloat(tiles.count) * tiles.width, width - 0.5, "\(width)")
            XCTAssertLessThanOrEqual(tiles.count, ClipTiles.most)
        }
        XCTAssertEqual(ClipTiles.layout(width: 1_100).width, 42)
    }

    func testSpanish() {
        XCTAssertNotNil(L10nES.table["Videos you are editing"])
        XCTAssertNotNil(L10nES.table["There isn't enough space on this iPhone for that video."])
    }
}
