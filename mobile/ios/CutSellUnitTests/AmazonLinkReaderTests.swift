import XCTest
@testable import CutSell

/// "Paste your Amazon link" (PO 9 Dec 2026, test build). Only the pure helpers: no network, no pages.
final class AmazonLinkReaderTests: XCTestCase {
    func testSamePhotoInSeveralSizesIsOnePhotoAtTheLargestSize() throws {
        let json = """
        {"title":"  Christmas Pillow Covers  ","price":"$24.99","url":"https://www.amazon.com/dp/B0HCNFB3PV?tag=me-20","blocked":false,
         "images":["https://m.media-amazon.com/images/I/81abcDEF12L._AC_SX679_.jpg",
                   "https://m.media-amazon.com/images/I/81abcDEF12L._AC_SL1500_.jpg",
                   "https://m.media-amazon.com/images/I/71zzzYYY99L._AC_US40_.jpg",
                   "https://m.media-amazon.com/images/G/01/sprite.png",
                   "data:image/gif;base64,xx"]}
        """
        let (product, blocked) = try XCTUnwrap(AmazonPage.product(fromJSON: json))
        XCTAssertFalse(blocked)
        XCTAssertEqual(product.price, "$24.99")
        XCTAssertEqual(product.images.map(\.absoluteString), [
            "https://m.media-amazon.com/images/I/81abcDEF12L._AC_SL1500_.jpg",
            "https://m.media-amazon.com/images/I/71zzzYYY99L._AC_SL1500_.jpg",
        ])
        XCTAssertEqual(product.finalURL?.absoluteString, "https://www.amazon.com/dp/B0HCNFB3PV?tag=me-20")
    }

    func testRobotCheckIsReported() throws {
        let (_, blocked) = try XCTUnwrap(AmazonPage.product(fromJSON: #"{"title":"","price":"","images":[],"blocked":true}"#))
        XCTAssertTrue(blocked)
    }

    func testPhotoWithoutSizeCodeStaysAsIs() {
        let link = "https://m.media-amazon.com/images/I/81abcDEF12L.jpg"
        XCTAssertEqual(AmazonPage.largest(link), link)
        XCTAssertEqual(AmazonPage.photoKey(link), "81abcDEF12L")
    }

    /// 26 Dec: Amazon's "Continue shopping" is shown to her at once; a slow page after 12 s; never a dead end.
    func testWhatHappensWhileThePageLoads() {
        func step(_ photos: Int, seen: Int = 0, product: Bool = true, blocked: Bool = false, shown: Bool = false,
                  seconds: Double = 3, since: Double = 0) -> AmazonStep {
            AmazonStep.next(photos: photos, seen: seen, isProduct: product, blocked: blocked, shown: shown, seconds: seconds, sincePhoto: since)
        }
        XCTAssertEqual(step(0, product: false, blocked: true, seconds: 1), .show)
        XCTAssertEqual(step(0, product: false, blocked: true, shown: true), .wait)
        XCTAssertEqual(step(5, seen: 2), .wait)
        XCTAssertEqual(step(5, seen: 5), .done)
        XCTAssertEqual(step(1, seen: 1, since: 1), .wait)
        XCTAssertEqual(step(1, seen: 1, since: 4), .done)
        XCTAssertEqual(step(0, seconds: 12), .show)
        XCTAssertEqual(step(5, seen: 5, shown: true, seconds: 60), .done)
        XCTAssertEqual(step(9, seen: 9, product: false, shown: true, seconds: 60, since: 9), .wait)   // Amazon's home page
    }

    func testOnlyAProductPageCounts() {
        func page(_ link: String, title: String = "") -> Bool {
            AmazonProduct(title: title, price: "", images: [], finalURL: URL(string: link)).isProductPage
        }
        XCTAssertTrue(page("https://www.amazon.com/Some-Name/dp/B0HCNFB3PV?tag=me-20"))
        XCTAssertTrue(page("https://www.amazon.com/gp/product/B0HCNFB3PV"))
        XCTAssertTrue(page("https://www.amazon.com/x", title: "Pillow"))
        XCTAssertFalse(page("https://www.amazon.com/"))
        XCTAssertFalse(page("https://www.amazon.com/s?k=pillow"))
    }

    /// The white clock is only for Home at night: never over Plan, Edits or Tools.
    func testWhiteClockOnlyOnHome() {
        XCTAssertTrue(StatusBarInk.light(wanted: true, homeShown: true))
        XCTAssertFalse(StatusBarInk.light(wanted: true, homeShown: false))
        XCTAssertFalse(StatusBarInk.light(wanted: false, homeShown: true))
    }

    func testNotJSONGivesNothing() {
        XCTAssertNil(AmazonPage.product(fromJSON: "hello"))
    }

    @MainActor
    func testFromAmazonEachPhotoKeepsHerLink() {
        let model = ShopBoardModel()
        let link = URL(string: "https://amzn.to/4abcXYZ")!
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: 40, height: 40))
        let photo = renderer.image { ctx in UIColor.red.setFill(); ctx.fill(CGRect(x: 10, y: 10, width: 20, height: 20)) }
        model.addFromAmazon(link: link, name: "Pillow", images: [photo, photo])
        XCTAssertEqual(model.items.count, 2)
        XCTAssertTrue(model.items.allSatisfy { $0.source == .link && $0.affiliateLink == link && $0.name == "Pillow" })
        XCTAssertEqual(model.affiliateLink, link.absoluteString)
    }
}
