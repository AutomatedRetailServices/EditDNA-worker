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
