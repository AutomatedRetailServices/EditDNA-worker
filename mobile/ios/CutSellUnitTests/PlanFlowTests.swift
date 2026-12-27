import Photos
import XCTest
@testable import CutSell

/// PO 27 Dec 2026: Plan, Batch and Single video on one system. Each video its own time, what is free to plan, what was not
/// posted on its day, joined clips next to single videos, and the Batch's one number.
@MainActor
final class PlanFlowTests: XCTestCase {
    private func slot(_ id: String, _ date: String, _ time: String, posted: Bool = false) -> PlanSlot {
        PlanSlot(date: date, time: time, projectID: id, pinned: true, product: nil, brand: nil, productID: nil, mixCode: nil, source: nil,
                 postedAt: posted ? "now" : nil, caption: nil, captionSource: nil, durationSec: nil)
    }
    private func pick(_ id: String, _ product: String = "") -> PlanPick { PlanPick(projectID: id, brand: nil, product: product) }
    private func clip(_ n: Int, _ seconds: Double = 10) -> YourClip { YourClip(id: "\(n)", source: .sample(n), isBroll: false, duration: seconds) }

    // MARK: Times

    func testEveryVideoOfADayHasItsOwnTime() {
        XCTAssertEqual(PlanRules.times(2, taken: []), ["09:00", "12:30"])
        XCTAssertEqual(PlanRules.times(3, taken: ["09:00"]), ["10:00", "12:30", "19:00"])
        let ten = PlanRules.times(10, taken: ["12:30", "19:00"])
        XCTAssertEqual(Set(ten).count, 10)
        XCTAssertTrue(Set(ten).isDisjoint(with: ["12:30", "19:00"]))
        XCTAssertEqual(ten, ten.sorted())
        XCTAssertEqual(PlanRules.times(0, taken: []), [])
    }

    func testStartAtAndToday() {
        XCTAssertEqual(PlanRules.times(3, taken: [], startAt: "10:15"), ["10:15", "12:30", "19:00"])
        XCTAssertEqual(PlanRules.times(1, taken: ["19:00"], startAt: "19:00"), ["20:00"], "taken: the next free one")
        XCTAssertEqual(PlanRules.times(2, taken: [], notBefore: PlanRules.minutes("18:30")), ["19:00", "20:00"], "today: only what is to come")
        XCTAssertLessThan(PlanRules.times(4, taken: [], notBefore: PlanRules.minutes("23:50")).count, 4, "the day is over: the pop-up says so")
        let noon = Calendar.current.date(bySettingHour: 12, minute: 0, second: 0, of: Date())!
        XCTAssertEqual(PlanRules.notBefore(day: "2026-12-27", today: "2026-12-27", now: noon), 721)
        XCTAssertEqual(PlanRules.notBefore(day: "2026-12-28", today: "2026-12-27", now: noon), 0)
    }

    func testWeeksGoOnOverTheYear() {
        XCTAssertEqual(PlanRules.days(from: "2026-12-27", week: 0), ["2026-12-27", "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31", "2027-01-01", "2027-01-02"])
        XCTAssertEqual(PlanRules.days(from: "2026-12-27", week: 1).first, "2027-01-03")
    }

    // MARK: Free and not posted

    func testFreeVideosAreTheReadyOnesWithoutADayNewFirst() {
        let picks = ["a", "b", "c", "d", "e"].map { pick($0) }
        let slots = [slot("a", "2026-12-28", "09:00"), slot("b", "2026-12-26", "09:00"), slot("c", "2026-12-20", "09:00", posted: true)]
        let free = PlanRules.free(picks, slots: slots, posted: ["d"], today: "2026-12-27", first: ["e"])
        XCTAssertEqual(free.map(\.projectID), ["e", "b"], "planned, posted and posted before are out; a missed one is free again")
    }

    func testNotPostedStaysUntilItIsPostedOrGetsAnotherDay() {
        let today = "2026-12-27"
        let first = PlanMissedLedger.updated([], slots: [slot("a", "2026-12-26", "19:00"), slot("b", today, "09:00")], today: today)
        XCTAssertEqual(first, [PlanMissed(projectID: "a", date: "2026-12-26", time: "19:00")])
        XCTAssertEqual(PlanMissedLedger.updated(first, slots: [slot("b", today, "09:00")], today: today), first, "the server forgets past days; it does not get lost")
        XCTAssertEqual(PlanMissedLedger.updated(first, slots: [slot("a", "2026-12-29", "09:00")], today: today), [], "another day")
        XCTAssertEqual(PlanMissedLedger.updated(first, slots: [slot("a", "2026-12-26", "19:00", posted: true)], today: today), [], "posted")
        XCTAssertEqual(PlanMissedLedger.updated(first, slots: [], today: "2027-01-05"), [], "older than a week")
    }

    func testFillItForMe() {
        let videos = [pick("a", "Bloom"), pick("b", "Bloom"), pick("c", "Lip"), pick("d", "Lip"), pick("e", "Tree")]
        let days = PlanRules.days(from: "2026-12-28", week: 0)
        let placed = PlanFillPop.place(videos, days: days, perDay: 2, slots: [slot("z", "2026-12-28", "09:00")], today: "2026-12-27")
        XCTAssertEqual(placed.map(\.date), ["2026-12-28", "2026-12-29", "2026-12-29", "2026-12-30", "2026-12-30"], "counts what is already there")
        XCTAssertEqual(Set(placed.map(\.projectID)).count, 5)
        XCTAssertEqual(Set(placed.map { $0.date + $0.time } + ["2026-12-2809:00"]).count, 6, "never two at the same time")
        XCTAssertNotEqual(placed[0].projectID == "a" ? "b" : "a", placed[1].projectID, "not the same product twice in a row")
    }

    // MARK: Batch

    func testSingleVideosAndJoinedClipsTogether() {
        var batch = BatchRules.adding([clip(1), clip(2)], to: [])
        XCTAssertEqual(batch.map(\.mode), [.single, .single])
        batch = BatchRules.joining([clip(3, 17), clip(4, 15), clip(5, 10)], entry: nil, in: batch)
        XCTAssertEqual(batch.map(\.mode), [.single, .single, .combine])
        XCTAssertEqual(batch[2].duration, 42)
        let id = batch[2].id
        batch = BatchRules.joining([clip(5), clip(3)], entry: id, in: batch)
        XCTAssertEqual(batch.count, 3)
        XCTAssertEqual(batch[2].clips.map(\.id), ["5", "3"], "the same video, in its new order")
        XCTAssertEqual(BatchRules.adding((10..<30).map { clip($0) }, to: batch).count, 10, "never more than ten")
        XCTAssertEqual([0, 1, 4].map(BatchRules.createTitle), ["Create videos", "Create 1 video", "Create 4 videos"])
        XCTAssertNil(BatchRules.job(batch, style: StyleChoice()), "nothing from Photos, nothing to upload")
    }

    func testABatchBecomesOneJobWithItsVideosAndProducts() throws {
        let one = PHAsset(), four = PHAsset(), two = PHAsset(), three = PHAsset()
        func entry(_ assets: [PHAsset], _ product: String?) -> BatchEntry {
            BatchEntry(clips: assets.enumerated().map { YourClip(id: "\($0.offset)", source: .asset($0.element), isBroll: false, duration: 5) },
                       product: product.map { PromotingChoice.Pick(productID: $0, brand: "B", product: $0) })
        }
        let job = try XCTUnwrap(BatchRules.job([entry([one, four], "p1"), entry([two, three], nil)], style: StyleChoice(overlapAudio: false, autoZoom: true)))
        XCTAssertEqual(job.mode, .bulk)
        XCTAssertTrue(job.planAfter)
        XCTAssertNil(job.promoting, "no product for the whole Batch")
        XCTAssertFalse(job.style.overlapAudio)
        XCTAssertEqual(CreateFlowView.entries(for: job).map(\.duration), [10, 10], "one row per video, joined or not")
        XCTAssertEqual(CreateFlowView.entries(for: job)[1].name, "2 clips")
        XCTAssertEqual(job.alone(1).mode, .combine, "its Retry sends the joined clips again")
        XCTAssertEqual(job.alone(0).batch.first?.product?.productID, "p1")
        let single = try XCTUnwrap(BatchRules.job([entry([two, three], nil)], style: StyleChoice()))
        XCTAssertEqual(single.mode, .combine)
        XCTAssertTrue(try XCTUnwrap(CreateFlowView.bulkGroup(for: single)).hasPrefix(ProcessingQueue.planGroupPrefix), "its notice opens Week Plan")
    }

    func testOneNumberForTheWholeBatch() {
        XCTAssertEqual(BatchRules.percent([]), 0)
        XCTAssertEqual(BatchRules.percent([.queued, .queued]), 0)
        XCTAssertEqual(BatchRules.percent([.uploading(100), .queued]), 15)
        XCTAssertEqual(BatchRules.percent([.ready, .processing(50)]), 82)
        XCTAssertEqual(BatchRules.percent([.ready, .failed("x")]), 100)
    }

    // MARK: Share

    /// A video changed in the editor is made again: the file of the night before is not posted.
    func testAFileMadeBeforeAnEditIsForgotten() throws {
        let folder = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("PostVideos", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data([1]).write(to: folder.appendingPathComponent("test-edited.mp4"))
        XCTAssertNotNil(PostExporter.shared.localFile("test-edited"))
        PostExporter.shared.forget("test-edited")
        XCTAssertNil(PostExporter.shared.localFile("test-edited"))
    }

    /// The share sheet: only an app that took the video asks "Did you post it?"; closing it, saving or copying does not.
    func testOnlyAnAppThatTookTheVideoCounts() {
        XCTAssertFalse(TikTokPoster.countsAsSent(nil))
        XCTAssertFalse(TikTokPoster.countsAsSent(.saveToCameraRoll))
        XCTAssertFalse(TikTokPoster.countsAsSent(.copyToPasteboard))
        XCTAssertTrue(TikTokPoster.countsAsSent(UIActivity.ActivityType("com.zhiliaoapp.musically.share")))
        XCTAssertEqual(PlanPoster.instagram("AB-1/L0/001")?.absoluteString, "instagram://library?LocalIdentifier=AB%2D1%2FL0%2F001")
    }

    /// Nothing is marked as posted by itself.
    func testAVideoThatCouldNotBeMadeIsNotPosted() async {
        let poster = PlanPoster()
        let done = await poster.share(slot("test-not-made", "2026-12-27", "09:00"), caption: nil, session: nil)
        XCTAssertFalse(done)
        XCTAssertFalse(PostedLedger.contains("test-not-made"))
        XCTAssertNotNil(poster.notice)
    }

    func testSpanish() {
        for text in ["Batch", "Single video", "Join clips", "Fill it for me", "Ready to post", "Which day?", "Not posted yesterday", "Selly is cutting {} videos",
                     "Another video is at that time.", "No videos ready yet", "Keep CutSell open while they upload"] {
            XCTAssertNotNil(L10nES.table[text], text)
        }
    }
}
