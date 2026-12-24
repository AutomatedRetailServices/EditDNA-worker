import XCTest
@testable import CutSell

/// PO 24 Dec 2026: the product of each video in a Batch.
final class VideoProductTests: XCTestCase {
    private let overview = CatalogOverview(
        brands: [CatalogBrand(brandID: "b", name: "Bloom", products: [
            CatalogProduct(productID: "p", name: "Sparkling Energy", category: nil, hasThumbnail: nil, ready: 1, drafts: 0, processing: 0, videos: 1)], videos: 1)],
        uncategorized: [CatalogUncategorized(projectID: "two", title: nil, suggestion: CatalogSuggestion(brand: "CeraVe", product: "Cleanser", category: nil, confidence: 0.5)),
                        CatalogUncategorized(projectID: "three", title: nil, suggestion: CatalogSuggestion(brand: "", product: nil, category: nil, confidence: 0.1))],
        videos: ["one": CatalogVideoLink(productID: "p", source: "ai")])

    func testWhatTheButtonSays() {
        XCTAssertEqual(VideoProduct.of(projectID: "one", pick: nil, overview: overview), .chosen(brand: "Bloom", product: "Sparkling Energy"))
        XCTAssertEqual(VideoProduct.of(projectID: "two", pick: nil, overview: overview), .suggested(brand: "CeraVe", product: "Cleanser"))
        XCTAssertEqual(VideoProduct.of(projectID: "three", pick: nil, overview: overview), .none, "a guess without a brand is not shown")
        XCTAssertEqual(VideoProduct.of(projectID: nil, pick: nil, overview: overview), .none)
        let pick = PromotingChoice.Pick(productID: "x", brand: "Dior", product: "Miss Dior")
        XCTAssertEqual(VideoProduct.of(projectID: nil, pick: pick, overview: overview), .chosen(brand: "Dior", product: "Miss Dior"), "chosen before it uploads")
    }

    func testOnlyAutomaticNamesChange() {
        for name in ["Cut 24 Dec", "Cut Dec 24", "Corte 24 dic", "Cut 14 Oct (2)", "Untitled Cut", "1DF48956-76BB-4ABB-9511", "v14044g50000dcfa49fog65lkt2"] {
            XCTAssertTrue(ProductNaming.isAutomatic(name), name)
        }
        for name in ["My best video", "Cut for Dior", "Cleanser review 2"] { XCTAssertFalse(ProductNaming.isAutomatic(name), name) }
    }

    func testRowNames() {
        XCTAssertEqual(ProductNaming.rowNames([("IMG_1.MOV", "Sparkling Energy"), ("v140g5.mp4", nil), ("Mine", "Sparkling Energy"), ("Cut 24 Dec", "Sparkling Energy")]),
                       ["Sparkling Energy", "Video 2", "Mine", "Sparkling Energy 2"])
        XCTAssertEqual(ProductNaming.next("A", taken: ["A", "A 2"]), "A 3")
    }

    @MainActor
    func testAProductChosenBeforeTheUploadWaitsForItsVideo() {
        let queue = ProcessingQueue.shared
        let id = queue.add([("a.mov", 5)])[0]
        defer { queue.remove(id) }
        queue.setProduct(.init(productID: "p", brand: "Bloom", product: "Sparkling Energy"), for: [id])
        XCTAssertEqual(queue.products[id]?.product, "Sparkling Energy")
        XCTAssertNil(queue.products[UUID()])
    }

    @MainActor
    func testDeletingAVideoWithoutVoiceLeavesItsBatchRight() {
        let queue = ProcessingQueue.shared
        let ids = queue.add([("a.mov", 5), ("b.mov", 5)], group: "test-delete")
        queue.update(ids[0], projectID: "test-a", state: .failed(ProcessingQueue.noSpeech))
        queue.deleted(projectID: "test-a")
        XCTAssertFalse(queue.items.contains { $0.id == ids[0] })
        XCTAssertEqual(queue.bulk(of: ids[1])?.group.total, 1)
        queue.update(ids[1], projectID: "test-b")
        queue.deleted(projectID: "test-b")
        XCTAssertFalse(queue.bulkGroups.contains { $0.id == "test-delete" })
    }

    /// PO 24 Dec (iPhone 17): its front camera is mounted upright (0°), the others need a quarter turn.
    func testCameraTurn() {
        XCTAssertEqual(CameraUpright.angle(uprightSensor: true), 0)
        XCTAssertEqual(CameraUpright.angle(uprightSensor: false), 90)
        XCTAssertFalse(CameraUpright.isMountedUpright(nil))
    }
}
