import XCTest
@testable import CutSell

/// PO 3 Dec 2026: menu v9 (Clean Cut "Start here", alphabetical modes, two tags) and Batch and Plan
/// (Single video | Multiple up to 10, then Plan my week with those videos).
@MainActor
final class MenuV9BatchPlanTests: XCTestCase {
    func testMenuNamesOrderAndTags() {
        XCTAssertEqual(CreateWithMode.create.title, "Clean Cut")
        XCTAssertEqual(CreateWithMode.weekPlan.title, "Batch and Plan")
        XCTAssertEqual(CreateWithMode.clon.title, "Split screen")
        // Alphabetical, Voiceover (not ready) last; Clean Cut is the big card on top, not in the grid.
        XCTAssertEqual(CreateWithMode.menuGrid.map(\.title),
                       ["B-roll", "Batch and Plan", "Green screen", "Shop board", "Voiceover"])
        XCTAssertEqual(Set(CreateWithMode.menuGrid + [.create, .salesMix, .clon]), Set(CreateWithMode.allCases), "every mode but Sales Mix and Split screen (off, PO 24 Dec)")
        let tags = Dictionary(uniqueKeysWithValues: CreateWithMode.allCases.compactMap { m in m.tag.map { (m, $0) } })
        XCTAssertEqual(tags, [.salesMix: "NEW", .greenScreen: "NEW", .clon: "NEW", .voiceover: "SOON"])
        XCTAssertEqual(CreateWithMode.weekPlan.homePhrase, "Clean cut many videos at once, then plan your week")
    }

    func testBatchPlanStepsAndLimit() {
        XCTAssertEqual(BatchPlanActions.maxVideos, 10)
        XCTAssertEqual(BatchPlanActions.stepTexts(multiple: true).first, "Pick up to 10 videos")
        XCTAssertEqual(BatchPlanActions.stepTexts(multiple: false).first, "Pick your video")
    }

    func testBatchPlanVideosAreFollowedAsOneGroupEvenWhenOne() throws {
        var single = CreateJob(mode: .single, source: .library([]), style: StyleChoice())
        XCTAssertNil(CreateFlowView.bulkGroup(for: single), "a plain Single is not a group")
        single.planAfter = true
        let group = try XCTUnwrap(CreateFlowView.bulkGroup(for: single))
        XCTAssertTrue(group.hasPrefix(ProcessingQueue.planGroupPrefix))
        XCTAssertNotEqual(GalleryRoute(mode: .bulk).id, GalleryRoute(mode: .bulk, planAfter: true).id)
    }

    func testSpanishWords() {
        XCTAssertEqual(L10nES.table["START HERE"], "EMPIEZA AQUÍ")
        XCTAssertEqual(L10nES.table["Multiple"], "Varios")
        XCTAssertEqual(L10nES.table["Plan week"], "Planear semana")
        let words = BatchPlanActions.stepTexts(multiple: true) + BatchPlanActions.stepTexts(multiple: false)
            + CreateWithMode.allCases.flatMap { [$0.title, $0.phrase, $0.homePhrase] } + ["One video, many, or combined"]
        for w in words { XCTAssertNotNil(L10nES.table[w], "missing Spanish for \(w)") }
    }
}
