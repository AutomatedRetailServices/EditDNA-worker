import XCTest
@testable import CutSell

/// Match with several videos (Figma 3236:121) and the suggestions when typing (Figma 3241:121), PO 12 Dec 2026.
final class MatchSourcesTests: XCTestCase {
    private func video(_ name: String, seconds: Double = 30) -> LocalVideo {
        LocalVideo(url: URL(fileURLWithPath: "/tmp/\(name).mov"), name: name, duration: seconds, contentType: "video/quicktime")
    }
    private func photo(_ name: String) -> LocalVideo {
        LocalVideo(url: URL(fileURLWithPath: "/tmp/\(name).jpg"), name: name, duration: 0, contentType: "image/jpeg")
    }

    func testOneTalkingVideoIsTheSingleCutAsBefore() {
        let upload = MatchSources.upload([MatchItem(video: video("a"), thumb: nil, broll: false)])
        XCTAssertEqual(upload.videos.count, 1)
        XCTAssertFalse(upload.multiple)
        XCTAssertFalse(upload.videos[0].isBroll)
    }

    func testTalkingFirstThenBrollTaggedAndNumberedPlacedFreely() {
        let items = [MatchItem(video: video("b1"), thumb: nil, broll: true),
                     MatchItem(video: video("t1"), thumb: nil, broll: false),
                     MatchItem(video: photo("p1"), thumb: nil, broll: true),
                     MatchItem(video: video("t2"), thumb: nil, broll: false)]
        let upload = MatchSources.upload(items)
        XCTAssertTrue(upload.multiple)
        XCTAssertEqual(upload.videos.map(\.name), ["t1", "t2", "b1", "p1"])
        XCTAssertEqual(upload.videos.map(\.isBroll), [false, false, true, true])
        XCTAssertEqual(upload.videos[2].clipTags[ClipMark.orderKey], "1")
        XCTAssertEqual(upload.videos[3].clipTags[ClipMark.kindKey], "photo")
        XCTAssertEqual(upload.videos[2].clipTags[ClipMark.keepOrderKey], "0")     // Selly places by meaning
    }

    func testSeveralTalkingVideosWithoutBrollAreJoined() {
        let upload = MatchSources.upload([MatchItem(video: video("a"), thumb: nil, broll: false),
                                          MatchItem(video: video("b"), thumb: nil, broll: false)])
        XCTAssertTrue(upload.multiple)
        XCTAssertEqual(upload.videos.map(\.name), ["a", "b"])
    }

    func testTitlesAndSummaryAndTalkingNeeded() {
        let items = [MatchItem(video: video("a", seconds: 48), thumb: nil, broll: false),
                     MatchItem(video: video("b"), thumb: nil, broll: false),
                     MatchItem(video: photo("p"), thumb: nil, broll: true)]
        XCTAssertEqual(MatchSources.titles(items), ["Video 1", "Video 2", "Photo 1"])
        XCTAssertEqual(MatchSources.summary(items), "3 videos · 1 B-roll")
        XCTAssertEqual(MatchSources.summary([items[0]]), "Video 0:48")
        XCTAssertNil(MatchSources.summary([]))
        XCTAssertTrue(MatchSources.hasTalking(items))
        XCTAssertFalse(MatchSources.hasTalking([items[2]]))
    }

    @MainActor
    func testAPhotoStaysBrollAndAVideoTagFlips() async {
        let chat = MatchChat()
        await chat.add(photo("p"), broll: false)
        await chat.add(video("v"), broll: false)
        XCTAssertTrue(chat.items[0].broll)                 // a photo is always B-roll
        chat.toggleTag(chat.items[0].id)
        XCTAssertTrue(chat.items[0].broll)
        chat.toggleTag(chat.items[1].id)
        XCTAssertTrue(chat.items[1].broll)
        XCTAssertFalse(chat.canSend)                       // no talking video yet
        chat.toggleTag(chat.items[1].id)
        XCTAssertTrue(chat.canSend)
        chat.remove(chat.items[0].id)
        XCTAssertEqual(chat.items.count, 1)
    }

    func testSuggestionsOnlyWhenTypingAnEmptyBoxBeforeTheChat() {
        XCTAssertTrue(MatchSuggestions.show(typing: true, text: " ", started: false))
        XCTAssertFalse(MatchSuggestions.show(typing: false, text: "", started: false))
        XCTAssertFalse(MatchSuggestions.show(typing: true, text: "hola", started: false))
        XCTAssertFalse(MatchSuggestions.show(typing: true, text: "", started: true))
        XCTAssertEqual(MatchSuggestions.all.count, 2)
        // the duplicate suggestion is understood by the server's duplicate rule (same words as DuplicateHint)
        XCTAssertTrue(DuplicateHint.asks(MatchSuggestions.all[1].text))
        XCTAssertFalse(MatchSuggestions.all.contains { $0.text.lowercased().contains("ad") && $0.text.lowercased().contains("make") })
    }
}
