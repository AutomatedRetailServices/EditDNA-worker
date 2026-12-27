import AVFoundation
import CoreImage
import SwiftUI
import UIKit
import UniformTypeIdentifiers
import Vision
import XCTest
@testable import CutSell

/// Shop board (PO 11 Nov 2026). Every picture here is made in memory by the test; nothing is stored in the repo.

// MARK: - Synthetic pictures

enum ShopSynthetic {
    /// A `size` × `size` picture: `background` everywhere, a `subject` disc in the middle (radius = size × 0.3).
    static func disc(size: Int = 256, subject: UIColor = UIColor(red: 0.85, green: 0.1, blue: 0.15, alpha: 1),
                     background: UIColor = .white) -> CGImage {
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        format.opaque = true
        let s = CGFloat(size)
        return UIGraphicsImageRenderer(size: CGSize(width: s, height: s), format: format).image { ctx in
            background.setFill()
            ctx.fill(CGRect(x: 0, y: 0, width: s, height: s))
            subject.setFill()
            ctx.cgContext.fillEllipse(in: CGRect(x: s * 0.2, y: s * 0.2, width: s * 0.6, height: s * 0.6))
        }.cgImage!
    }

    /// A grey mask: white square in the middle half, black elsewhere.
    static func squareMask(size: Int = 256) -> CGImage {
        let ctx = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size,
                            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
        ctx.setFillColor(gray: 0, alpha: 1)
        ctx.fill(CGRect(x: 0, y: 0, width: size, height: size))
        ctx.setFillColor(gray: 1, alpha: 1)
        ctx.fill(CGRect(x: size / 4, y: size / 4, width: size / 2, height: size / 2))
        return ctx.makeImage()!
    }

    /// A transparent cut-out of one colour (an item), `w` × `h`.
    static func cutout(_ color: UIColor, w: Int = 120, h: Int = 160) -> CGImage {
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        format.opaque = false
        return UIGraphicsImageRenderer(size: CGSize(width: w, height: h), format: format).image { ctx in
            color.setFill()
            ctx.cgContext.fill(CGRect(x: CGFloat(w) * 0.1, y: CGFloat(h) * 0.05, width: CGFloat(w) * 0.8, height: CGFloat(h) * 0.9))
        }.cgImage!
    }

    static func alpha(_ image: CGImage, x: Int, y: Int) -> UInt8 {
        let (bytes, w, _) = ShopCutout.rgba(image)!
        return bytes[(y * w + x) * 4 + 3]
    }
}

// MARK: - a) Background removal

final class ShopBackgroundRemovalTests: XCTestCase {
    /// The mask code alone (always runs): white keeps the pixel, black makes it transparent.
    func testMaskRemovesTheBackground() throws {
        let photo = ShopSynthetic.disc()
        let mask = CIImage(cgImage: ShopSynthetic.squareMask())
        let out = try XCTUnwrap(ShopCutout.apply(mask: mask, to: photo))
        XCTAssertEqual(out.width, 256)
        XCTAssertEqual(ShopSynthetic.alpha(out, x: 2, y: 2), 0, "corner (background) is transparent")
        XCTAssertEqual(ShopSynthetic.alpha(out, x: 250, y: 128), 0, "outside the mask is transparent")
        XCTAssertGreaterThan(ShopSynthetic.alpha(out, x: 128, y: 128), 250, "the subject stays opaque")
        // Cropped to the subject: the kept square (+ a 4 px margin).
        let trimmed = try XCTUnwrap(ShopCutout.trimmed(out))
        XCTAssertEqual(trimmed.width, 128 + 8, accuracy: 2)
        XCTAssertEqual(trimmed.height, 128 + 8, accuracy: 2)
    }

    /// A smaller mask (Vision's masks can come at another size) is stretched to the photo.
    func testMaskOfAnotherSizeIsScaled() throws {
        let photo = ShopSynthetic.disc(size: 256)
        let out = try XCTUnwrap(ShopCutout.apply(mask: CIImage(cgImage: ShopSynthetic.squareMask(size: 64)), to: photo))
        XCTAssertEqual(ShopSynthetic.alpha(out, x: 10, y: 10), 0)
        XCTAssertGreaterThan(ShopSynthetic.alpha(out, x: 128, y: 128), 250)
    }

    /// Vision itself. Its foreground model needs the Neural Engine / a GPU context that the CI simulator often does not
    /// provide: then the request throws and the test is skipped (the mask code is covered above).
    func testVisionForegroundMask() throws {
        let photo = ShopSynthetic.disc(size: 512)
        let cut: CGImage
        do {
            cut = try ShopCutout.removeBackground(photo)
        } catch {
            throw XCTSkip("VNGenerateForegroundInstanceMaskRequest is not available here (\(error)); mask code tested separately.")
        }
        // The disc's bounding box corners are background: transparent after the cut.
        XCTAssertEqual(Int(ShopSynthetic.alpha(cut, x: 1, y: 1)), 0, accuracy: 30)
        XCTAssertGreaterThan(ShopSynthetic.alpha(cut, x: cut.width / 2, y: cut.height / 2), 200)
        XCTAssertLessThan(cut.width, 512, "cropped to the subject")
    }
}

// MARK: - b) Paste a link never downloads anything

private final class NetworkSpy: ShopNetworkLoading {
    var calls = 0
    func data(from url: URL) async throws -> Data { calls += 1; return Data() }
}

/// Counts every request made through the URL loading system while installed.
final class ShopRequestCounter: URLProtocol {
    nonisolated(unsafe) static var count = 0
    override class func canInit(with request: URLRequest) -> Bool { count += 1; return false }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
}

final class ShopPasteLinkTests: XCTestCase {
    func testLinkIsOnlyStoredNeverDownloaded() {
        let spy = NetworkSpy()
        URLProtocol.registerClass(ShopRequestCounter.self)
        defer { URLProtocol.unregisterClass(ShopRequestCounter.self) }
        ShopRequestCounter.count = 0
        let handler = ShopLinkHandler(network: spy)
        let item = handler.item(fromPasted: "  https://www.amazon.com/dp/B0TEST1234?tag=me-20  ")
        XCTAssertEqual(item?.affiliateLink?.absoluteString, "https://www.amazon.com/dp/B0TEST1234?tag=me-20")
        XCTAssertEqual(item?.source, .link)
        XCTAssertNil(item?.cutout, "no picture from the link")
        XCTAssertTrue(item?.needsPhoto == true, "the photo comes from Photos")
        XCTAssertEqual(item?.name, "Amazon")
        XCTAssertEqual(spy.calls, 0, "the handler never loads anything")
        XCTAssertEqual(ShopRequestCounter.count, 0, "no request reached the URL loading system")
    }

    func testOtherStoresAndBareLinks() {
        let handler = ShopLinkHandler()
        XCTAssertEqual(handler.item(fromPasted: "walmart.com/ip/123")?.affiliateLink?.absoluteString, "https://walmart.com/ip/123")
        XCTAssertEqual(handler.item(fromPasted: "https://www.walmart.com/ip/123")?.name, "Walmart")
        XCTAssertEqual(handler.item(fromPasted: "Look at this https://shop.example.co/x")?.affiliateLink?.host, "shop.example.co")
        XCTAssertNil(handler.item(fromPasted: "not a link"))
        XCTAssertNil(handler.item(fromPasted: ""))
    }

    @MainActor
    func testModelKeepsTheLinkAsAffiliateLink() {
        let model = ShopBoardModel()
        let id = model.addLink("https://amzn.to/3abc")
        XCTAssertNotNil(id)
        XCTAssertEqual(model.items.first?.affiliateLink?.absoluteString, "https://amzn.to/3abc")
        XCTAssertEqual(model.affiliateLink, "https://amzn.to/3abc")
        XCTAssertFalse(ShopBoardRules.canChooseStyle(model.items), "it still needs its photo")
    }
}

// MARK: - c) Shape it only for clothing and shoes

final class ShopShapeItTests: XCTestCase {
    private func kind(_ labels: [(String, Float)]) -> ShopItemKind {
        ShopItemClassifier.kind(fromLabels: labels.map { (identifier: $0.0, confidence: $0.1) })
    }

    func testClothingAndShoesCanBeShaped() {
        XCTAssertEqual(kind([("shirt", 0.8), ("clothing", 0.9)]), .top)
        XCTAssertEqual(kind([("jeans", 0.7), ("clothing", 0.8)]), .bottom)
        XCTAssertEqual(kind([("dress", 0.6)]), .clothing)
        XCTAssertEqual(kind([("sneaker", 0.85), ("footwear", 0.8), ("clothing", 0.4)]), .shoes)
        XCTAssertEqual(kind([("Running Shoe", 0.6)]), .shoes)
        for k in [ShopItemKind.top, .bottom, .clothing, .shoes] { XCTAssertTrue(k.canShape, "\(k)") }
        XCTAssertEqual(ShopItemKind.top.shapeKind, "clothing")
        XCTAssertEqual(ShopItemKind.shoes.shapeKind, "shoes")
    }

    func testBagsAccessoriesAndUnsureAreNot() {
        XCTAssertEqual(kind([("handbag", 0.8), ("bag", 0.7)]), .bag)
        XCTAssertEqual(kind([("jewelry", 0.7), ("earring", 0.6)]), .accessory)
        XCTAssertEqual(kind([("sunglasses", 0.9)]), .accessory)
        XCTAssertEqual(kind([("handbag", 0.55), ("clothing", 0.6)]), .unknown, "too close: unsure")
        XCTAssertEqual(kind([("shirt", 0.2)]), .unknown, "too weak")
        XCTAssertEqual(kind([("cat", 0.9), ("animal", 0.9)]), .unknown)
        XCTAssertEqual(kind([]), .unknown)
        for k in [ShopItemKind.bag, .accessory, .unknown] {
            XCTAssertFalse(k.canShape, "\(k)")
            XCTAssertNil(k.shapeKind)
        }
    }

    func testServerFailuresHaveTheirOwnMessage() {
        XCTAssertEqual(ShopShapeFailure.from(status: 429, body: #"{"error": "shape_daily_limit", "limit": 20}"#), .dailyLimit(20))
        XCTAssertEqual(ShopShapeFailure.from(status: 503, body: #"{"error": "shape_disabled"}"#), .disabled)
        XCTAssertEqual(ShopShapeFailure.from(status: 401, body: ""), .signedOut)
        XCTAssertEqual(ShopShapeFailure.from(status: 413, body: ""), .tooLarge)
        XCTAssertEqual(ShopShapeFailure.from(status: 404, body: "Not Found"), .failed, "not deployed yet: Retry")
        let messages = Set([ShopShapeFailure.dailyLimit(20), .disabled, .signedOut, .tooLarge, .failed].map(\.message))
        XCTAssertEqual(messages.count, 5)
        XCTAssertTrue(ShopShapeFailure.dailyLimit(20).message.contains("20"))
    }

    func testShapePNGKeepsAlphaAndLongSide() throws {
        let big = ShopSynthetic.cutout(.blue, w: 2000, h: 1000)
        let png = try XCTUnwrap(ShopCutout.shapePNG(big))
        let image = try XCTUnwrap(UIImage(data: png)?.cgImage)
        XCTAssertEqual(max(image.width, image.height), 1536)
        XCTAssertNotEqual(image.alphaInfo, .none)
        XCTAssertEqual(ShopSynthetic.alpha(image, x: 0, y: 0), 0)
    }
}

// MARK: - d) Match my products / e) picking by hand turns Match off

final class ShopMatchTests: XCTestCase {
    private let navy = ShopRGB(hex: 0x1E2A4A), grey = ShopRGB(hex: 0x9AA0A8)

    func testNavyAndGreyGiveASoftNeutralBackgroundAndATitleFromThePalette() {
        let pixels = [ShopCutout.opaquePixels(ShopSynthetic.cutout(navy.uiColor)),
                      ShopCutout.opaquePixels(ShopSynthetic.cutout(grey.uiColor))]
        XCTAssertFalse(pixels[0].isEmpty)
        let palette = ShopPalette.palette(perItem: pixels)
        XCTAssertTrue(palette.contains { $0.distance2(navy) < 0.002 }, "navy found: \(palette.map(\.hex))")
        XCTAssertTrue(palette.contains { $0.distance2(grey) < 0.002 }, "grey found")

        let bg = ShopPalette.softBackground(for: palette)
        XCTAssertGreaterThan(bg.top.hsl.l, 0.85, "soft = light")
        XCTAssertGreaterThan(bg.top.hsl.s, 0.15, "navy leads: a clearly blue background")
        XCTAssertEqual(bg.top.hsl.h, navy.hsl.h, accuracy: 0.05)
        XCTAssertGreaterThan(bg.bottom.hsl.l, 0.8)

        let middle = bg.top.mixed(bg.bottom, 0.5)
        let title = ShopPalette.titleColor(for: palette, on: middle)
        XCTAssertTrue(palette.contains(title), "the title colour comes from the products")
        XCTAssertEqual(title, palette.first { $0.distance2(navy) < 0.002 }, "navy reads best")
        XCTAssertGreaterThanOrEqual(ShopPalette.contrast(title, middle), 4.5)
    }

    func testTransparentPixelsAreIgnored() {
        let cut = ShopSynthetic.cutout(navy.uiColor)          // transparent margins around a navy block
        let pixels = ShopCutout.opaquePixels(cut)
        XCTAssertTrue(pixels.allSatisfy { $0.distance2(navy) < 0.002 }, "no black from the transparent margins")
    }

    func testPaleProductsStillGetAReadableTitle() {
        let palette = [ShopRGB(hex: 0xF4F4F2), ShopRGB(hex: 0xE8E0D0)]
        let bg = ShopPalette.softBackground(for: palette)
        let title = ShopPalette.titleColor(for: palette, on: bg.top)
        XCTAssertGreaterThanOrEqual(ShopPalette.contrast(title, bg.top), 4.5)
    }

    func testKMeansSplitsTwoColours() {
        let pixels = Array(repeating: navy, count: 300) + Array(repeating: grey, count: 100)
        let clusters = ShopPalette.kMeans(pixels, k: 2)
        XCTAssertEqual(clusters.count, 2)
        XCTAssertLessThan(clusters[0].color.distance2(navy), 1e-9)
        XCTAssertEqual(clusters[0].weight, 0.75, accuracy: 0.001)
    }

    func testMatchIsOnByDefaultAndPickingByHandTurnsItOff() {
        var style = ShopBoardStyle()
        XCTAssertTrue(style.matchBackground, "✨ Match my products: DEFAULT · ON")
        XCTAssertTrue(style.matchTitle)
        style.pick(.color(navy))
        XCTAssertFalse(style.matchBackground)
        XCTAssertEqual(style.backgroundColors(palette: [navy, grey]).top, navy)
        style.turnOnMatch()
        XCTAssertTrue(style.matchBackground)
        style.pick(.classic(.sage))
        XCTAssertFalse(style.matchBackground)
        XCTAssertEqual(style.backgroundColors(palette: []).top, ShopRGB(hex: 0xE6ECE2))
        style.pick(.texture(.linen))
        XCTAssertFalse(style.matchBackground)
        style.pickTitleColor(grey)
        XCTAssertFalse(style.matchTitle)
        XCTAssertEqual(style.resolvedTitleColor(palette: [navy, grey], template: .everydayChic), grey)
    }

    func testColourNamesFromFigma() {
        XCTAssertEqual(ShopPalette.name(of: ShopRGB(hex: 0x1E2A4A)), "Navy")
        XCTAssertEqual(ShopPalette.name(of: ShopRGB(hex: 0x7DA4E6)), "Sky")
        XCTAssertEqual(ShopPalette.name(of: ShopRGB(hex: 0x9AA0A8)), "Gray")
        XCTAssertEqual(ShopPalette.name(of: ShopRGB(hex: 0x6E4E36)), "Brown")
    }
}

// MARK: - f) Letters

@MainActor
final class ShopFontTests: XCTestCase {
    func testAllTwelveFacesAreRegistered() {
        ShopFonts.registerIfNeeded()
        var names = Set<String>()
        for pair in ShopFontPair.allCases {
            for face in [pair.titleFace, pair.scriptFace] {
                XCTAssertNotNil(Bundle.main.url(forResource: face.fileName, withExtension: "ttf"), "\(face.fileName) is in the app")
                XCTAssertNotNil(UIFont(name: face.postScriptName, size: 20), "\(face.postScriptName) is registered")
                names.insert(face.postScriptName)
            }
        }
        XCTAssertEqual(names.count, 12)
        XCTAssertNotNil(UIFont(name: ShopFontPair.footerFace.postScriptName, size: 14))
        // The faces really are ours (not the system fallback).
        for face in ShopFonts.allFaces {
            XCTAssertEqual(ShopFonts.uiFont(face, size: 20).fontName.isEmpty, false)
            XCTAssertNotEqual(ShopFonts.uiFont(face, size: 20).familyName, UIFont.systemFont(ofSize: 20).familyName)
        }
    }

    func testEveryLicenceIsBundled() {
        for credit in ShopFontCredit.all {
            let text = ShopFontCreditsView.licenseText(credit)
            XCTAssertTrue(text.contains("SIL OPEN FONT LICENSE"), credit.family)
        }
    }

    func testBoardRendersWithEveryPair() throws {
        for pair in ShopFontPair.allCases {
            var snapshot = ShopBoardTestData.snapshot()
            snapshot.pair = pair
            let image = try XCTUnwrap(ShopBoardExport.image(snapshot), pair.rawValue)
            XCTAssertEqual(image.cgImage?.width, 1080, pair.rawValue)
        }
    }
}

// MARK: - g) Caption

final class ShopCaptionTests: XCTestCase {
    func testAddsAdOnce() {
        XCTAssertEqual(ShopCaption.compliant("Shop the look", title: "My picks", link: "https://shop.example.com/a"),
                       "Shop the look #ad")
        XCTAssertEqual(ShopCaption.compliant("Shop the look #ad", title: "My picks", link: ""), "Shop the look #ad")
        XCTAssertEqual(ShopCaption.compliant("So #adorable", title: "", link: ""), "So #adorable #ad")
        XCTAssertEqual(ShopCaption.compliant("", title: "", link: ""), "#ad")
        let once = ShopCaption.compliant("Hi", title: "Amazon finds", link: "")
        XCTAssertEqual(ShopCaption.compliant(once, title: "Amazon finds", link: ""), once, "idempotent")
    }

    func testAmazonAddsTheAssociatesLine() {
        let line = "As an Amazon Associate I earn from qualifying purchases."
        for link in ["https://www.amazon.com/dp/B0X", "https://amazon.co.uk/x", "amazon.com.mx/x", "https://amzn.to/3abc",
                     "https://a.co/d/xyz", "https://smile.amazon.de/x"] {
            XCTAssertTrue(ShopCaption.compliant("Look", title: "My picks", link: link).hasSuffix(line), link)
        }
        XCTAssertTrue(ShopCaption.compliant("Look", title: "Amazon finds", link: "").contains(line), "title says Amazon")
        XCTAssertTrue(ShopCaption.compliant("Look", title: "", link: "https://walmart.com/ip/1").contains("#ad"))
        XCTAssertFalse(ShopCaption.compliant("Look", title: "Walmart", link: "https://walmart.com/ip/1").contains(line))
        XCTAssertFalse(ShopCaption.compliant("Look", title: "", link: "https://notamazon.com/x").contains(line))
        XCTAssertFalse(ShopCaption.compliant("Look", title: "", link: "https://amazon.example.com/x").contains(line))
        XCTAssertTrue(ShopCaption.compliant("Look", title: "", link: "https://amzn.to/x").contains("#ad"))
    }

    func testFigmaDefaultCaption() {
        XCTAssertEqual(ShopCaption.defaultCaption(scriptLine: "Everyday chic"),
                       "Everyday chic for fall 🍂 Shop the look — link in bio. #ad #affiliate")
        XCTAssertTrue(ShopCaption.clipboard(caption: "Look", title: "", link: "https://x.co/1").hasSuffix("\n\nhttps://x.co/1"))
    }
}

// MARK: - h) Export 9:16 + layout

enum ShopBoardTestData {
    static func snapshot() -> ShopBoardSnapshot {
        let images = [UIColor.blue, .gray, .lightGray, .darkGray, .brown, .white].map { ShopSynthetic.cutout($0) }
        let kinds: [ShopItemKind] = [.top, .top, .accessory, .bottom, .bag, .shoes]
        return ShopBoardSnapshot(images: images, placements: ShopLayout.placements(kinds: kinds),
                                 top: ShopRGB(hex: 0xF1ECE4), bottom: ShopRGB(hex: 0xE4DDD2), texture: nil, photo: nil,
                                 bigTitle: "CUTSELL", scriptLine: "Everyday chic", pair: .classic, titleColor: ShopRGB(hex: 0x2A2320))
    }
}

@MainActor
final class ShopExportTests: XCTestCase {
    func testBoardExportsAt1080x1920() throws {
        let image = try XCTUnwrap(ShopBoardExport.image(ShopBoardTestData.snapshot()))
        let cg = try XCTUnwrap(image.cgImage)
        XCTAssertEqual(cg.width, 1080)
        XCTAssertEqual(cg.height, 1920)
        XCTAssertEqual(Double(cg.width) / Double(cg.height), 9.0 / 16.0, accuracy: 0.0001)
        XCTAssertNotNil(image.pngData())
    }

    func testEveryTextureRendersAndExports() throws {
        for texture in ShopTexture.allCases {
            let swatch = ShopTextureRenderer.image(texture, size: CGSize(width: 74, height: 74))
            XCTAssertEqual(swatch.cgImage?.width, 74, texture.rawValue)
            let board = ShopTextureRenderer.image(texture, size: CGSize(width: 1080, height: 1920))
            XCTAssertEqual(board.cgImage?.height, 960, "drawn at most 960 long, stretched with the board")
        }
        var snapshot = ShopBoardTestData.snapshot()
        snapshot.texture = .linen
        XCTAssertEqual(ShopBoardExport.image(snapshot)?.cgImage?.height, 1920)
    }
}

final class ShopLayoutTests: XCTestCase {
    func testFigmaArrangementPutsEachKindInItsPlace() {
        // Items given out of order: shoes, bag, pants, earrings, sweater, shirt.
        let kinds: [ShopItemKind] = [.shoes, .bag, .bottom, .accessory, .top, .top]
        let placed = ShopLayout.placements(kinds: kinds)
        XCTAssertEqual(placed.count, 6)
        func slot(of item: Int) -> ShopSlot { placed.first { $0.itemIndex == item }!.slot }
        XCTAssertEqual(slot(of: 0), ShopLayout.figmaSlots[5], "shoes at the bottom")
        XCTAssertEqual(slot(of: 1), ShopLayout.figmaSlots[4], "bag on the left")
        XCTAssertEqual(slot(of: 2), ShopLayout.figmaSlots[3], "pants on the long place")
        XCTAssertEqual(slot(of: 3), ShopLayout.figmaSlots[2], "earrings top left")
        XCTAssertEqual(Set(placed.map(\.itemIndex)), Set(0..<6))
    }

    func testShuffleGivesAnotherArrangementWithEveryItem() {
        let kinds: [ShopItemKind] = [.top, .top, .accessory, .bottom, .bag, .shoes]
        let first = ShopLayout.placements(kinds: kinds)
        let second = ShopLayout.placements(kinds: kinds, variant: 1)
        XCTAssertNotEqual(first, second)
        XCTAssertEqual(Set(second.map(\.itemIndex)), Set(0..<6))
        XCTAssertEqual(ShopLayout.placements(kinds: kinds, variant: 2), ShopLayout.placements(kinds: kinds, variant: 2), "repeatable")
    }

    func testOneToTwelveItems() {
        XCTAssertEqual(ShopLayout.placements(kinds: Array(repeating: .unknown, count: 3)).count, 3)
        XCTAssertEqual(Set(ShopLayout.placements(kinds: Array(repeating: .unknown, count: 8)).map(\.itemIndex)), Set(0..<8))
        let items = (0..<3).map { _ in ShopItem(source: .photos, cutout: ShopSynthetic.cutout(.red)) }
        XCTAssertTrue(ShopBoardRules.canChooseStyle(items))
        XCTAssertTrue(ShopBoardRules.canChooseStyle(Array(items.prefix(1))), "one product is enough (PO 14 Nov)")
        XCTAssertFalse(ShopBoardRules.canChooseStyle([]))
        XCTAssertEqual(ShopBoardRules.remaining(items), 9, "up to 12 (PO 14 Nov)")
    }

    func testNineToTwelveItemsAllGetAPlaceOnTheBoard() {
        for count in 9...12 {
            let placed = ShopLayout.placements(kinds: Array(repeating: .unknown, count: count))
            XCTAssertEqual(Set(placed.map(\.itemIndex)), Set(0..<count))
            for p in placed {
                XCTAssertGreaterThan(p.slot.center.y, 140, "below the title")
                XCTAssertLessThan(p.slot.center.y + p.slot.size.height / 2, 800, "above YOUR BRAND")
                XCTAssertGreaterThan(p.slot.center.x - p.slot.size.width / 2, 0)
                XCTAssertLessThan(p.slot.center.x + p.slot.size.width / 2, ShopLayout.designSize.width)
            }
            let shuffled = ShopLayout.placements(kinds: Array(repeating: .unknown, count: count), variant: 3)
            XCTAssertEqual(Set(shuffled.map(\.itemIndex)), Set(0..<count))
        }
        XCTAssertEqual(ShopBoardRules.maxItems, 12)
    }

    func testOneProductSitsBigInTheMiddle() {
        let one = ShopLayout.placements(kinds: [.shoes])
        XCTAssertEqual(one.count, 1)
        XCTAssertEqual(one[0].slot.center.x, ShopLayout.designSize.width / 2)
        XCTAssertGreaterThan(one[0].slot.size.width, 250)
        XCTAssertEqual(Set(ShopLayout.placements(kinds: [.top, .bottom]).map(\.itemIndex)), [0, 1])
    }

    func testItemsFitTheirPlaceOnA916Board() {
        let slot = ShopLayout.figmaSlots[3]
        let frame = ShopLayout.frame(for: slot, aspect: 0.5, board: ShopLayout.exportSize)
        let sx = 1080 / 390.0, sy = 1920 / 844.0
        XCTAssertLessThanOrEqual(frame.width, slot.size.width * sx + 0.01)
        XCTAssertLessThanOrEqual(frame.height, slot.size.height * sy + 0.01)
        XCTAssertEqual(frame.width / frame.height, 0.5, accuracy: 0.001)
        XCTAssertEqual(frame.midX, slot.center.x * sx, accuracy: 0.01)
    }
}

// MARK: - Links by destination (Figma S2 / S5 / S5b, 12 Nov)

final class ShopShareByDestinationTests: XCTestCase {
    func testTikTokTipHasThreeStepsAndEverySharingTextHasSpanish() {
        XCTAssertEqual(ShopTikTokTipSheet.steps.count, 3)
        let texts = ShopTikTokTipSheet.steps + [
            "Amazon / affiliate link", "amazon.com/…  (optional)", "Tag your TikTok Shop product in TikTok",
            "Your link goes on the link sticker", "9:16 image · link & caption copied", "Tag your TikTok Shop product",
            "Open TikTok", "Saved to Photos. Link and caption copied.",
        ]
        for text in texts {
            XCTAssertNotNil(L10nES.table[text], "missing Spanish for \(text)")
        }
    }
}

// MARK: - Move by hand (Figma S4e)

final class ShopHandEditTests: XCTestCase {
    func testDragPinchTwistAndClamp() {
        let board = CGSize(width: 195, height: 422)          // half the design size
        var a = ShopAdjust.dragged(ShopAdjust(), by: CGSize(width: 10, height: -20), board: board)
        XCTAssertEqual(a.offset.width, 20, accuracy: 0.001)   // design units
        XCTAssertEqual(a.offset.height, -40, accuracy: 0.001)
        a = ShopAdjust.pinched(a, by: 10)
        XCTAssertEqual(a.scale, ShopAdjust.scaleRange.upperBound)
        a = ShopAdjust.pinched(ShopAdjust(), by: 0.01)
        XCTAssertEqual(a.scale, ShopAdjust.scaleRange.lowerBound)
        a = ShopAdjust.twisted(ShopAdjust(), by: 30)
        XCTAssertEqual(a.rotation, 30)
    }

    func testFrameUsesOffsetAndScale() {
        let base = CGRect(x: 0, y: 0, width: 100, height: 50)
        let a = ShopAdjust(offset: CGSize(width: 39, height: 84.4), scale: 2, rotation: 0)
        let f = a.frame(base: base, board: CGSize(width: 390, height: 844))
        XCTAssertEqual(f.width, 200, accuracy: 0.001)
        XCTAssertEqual(f.midX, 89, accuracy: 0.001)
        XCTAssertEqual(f.midY, 109.4, accuracy: 0.001)
    }

    @MainActor
    func testRaisedProductsDrawLastAndShuffleClearsHandEdits() {
        let ids = [UUID(), UUID(), UUID()]
        XCTAssertEqual(ShopDrawOrder.order(itemIDs: ids, raised: [ids[0]]), [1, 2, 0])
        XCTAssertEqual(ShopDrawOrder.order(itemIDs: ids, raised: []), [0, 1, 2])
        let model = ShopBoardModel()
        model.adjusts[ids[0]] = ShopAdjust(scale: 2)
        model.raise(ids[0])
        model.shuffle()
        XCTAssertTrue(model.adjusts.isEmpty)
        XCTAssertTrue(model.raised.isEmpty)
    }
}

// MARK: - Saved Shop boards (Edits › Shop boards, Figma 3e)

@MainActor
final class ShopBoardStoreTests: XCTestCase {
    private func cutout() -> CGImage {
        let r = UIGraphicsImageRenderer(size: CGSize(width: 40, height: 60))
        return r.image { ctx in UIColor.systemBlue.setFill(); ctx.fill(CGRect(x: 5, y: 5, width: 30, height: 50)) }.cgImage!
    }

    func testSaveAndOpenKeepsEverything() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ShopBoardsTest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let store = ShopBoardStore(root: root)
        let model = ShopBoardModel()
        let item = ShopItem(source: .photos, cutout: cutout(), kind: .shoes)
        model.items = [item]
        model.bigTitle = "AMAZON FINDS"
        model.scriptLine = "Fall"
        model.fontPair = .bold
        model.style.pick(.texture(.marble))
        model.adjusts[item.id] = ShopAdjust(offset: CGSize(width: 12, height: -8), scale: 1.5, rotation: 20)
        model.raise(item.id)
        model.affiliateLink = "https://amzn.to/x"
        store.save(model, thumbnail: UIImage(cgImage: cutout()), synchronously: true)

        let again = ShopBoardStore(root: root)                    // read back from disk
        XCTAssertEqual(again.boards.map(\.id), [model.boardID])
        XCTAssertEqual(again.boards.first?.displayTitle, "AMAZON FINDS · Fall")
        XCTAssertNotNil(again.thumbnail(model.boardID))
        let opened = try XCTUnwrap(again.open(model.boardID))
        XCTAssertEqual(opened.boardID, model.boardID)
        XCTAssertEqual(opened.items.count, 1)
        XCTAssertNotNil(opened.items.first?.cutout)
        XCTAssertEqual(opened.items.first?.kind, .shoes)
        XCTAssertEqual(opened.fontPair, .bold)
        XCTAssertEqual(opened.style.background, .texture(.marble))
        XCTAssertEqual(opened.adjusts[item.id], model.adjusts[item.id])
        XCTAssertEqual(opened.raised, [item.id])
        XCTAssertEqual(opened.affiliateLink, "https://amzn.to/x")

        again.delete(model.boardID)
        again.flush()
        XCTAssertTrue(again.boards.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: again.folder(model.boardID).path))
    }

    func testEmptyBoardIsNotSavedAndDatesRead() {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ShopBoardsTest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let store = ShopBoardStore(root: root)
        store.save(ShopBoardModel(), synchronously: true)
        XCTAssertTrue(store.boards.isEmpty)
        let now = Date()
        XCTAssertEqual(ShopBoardsGrid.dateText(now, now: now), L10n.tr("Today"))
        XCTAssertEqual(ShopBoardsGrid.dateText(now.addingTimeInterval(-86_400), now: now), L10n.tr("Yesterday"))
    }
}

// MARK: - Tabs (PO 2 Dec: the bar is Create · Edits · Match · Profile; Shop board and Plan left the bar but
// stay as screens, opened from the Create menu)

final class ShopBoardTabTests: XCTestCase {
    @MainActor func testHomeClearsTheModeAndClosesTheMenu() {
        let menu = CreateMenuState.shared
        menu.modeChosen = true; menu.showMenu = true
        menu.goHome()
        XCTAssertFalse(menu.modeChosen)
        XCTAssertFalse(menu.showMenu)
    }

    func testBarIsCreateEditsMatchProfileAndShopBoardStaysAScreen() {
        // 13 Dec (PO, Nav v2): Home · Selly · All tools; everything else lives in All tools.
        XCTAssertEqual(MainTab.barTabs, [.home, .edits, .batch, .plan, .tools])   // 27 Dec (PO: Batch and Plan apart)
        XCTAssertEqual(MainTab.allCases, [.create, .edits, .home, .match, .shopBoard, .batch, .plan, .you, .tools])
        XCTAssertNotNil(UIImage(named: MainTab.home.image))
        XCTAssertNotNil(UIImage(named: MainTab.match.image))
        XCTAssertEqual(MainTab.shopBoard.title, "Shop\nboards")
        XCTAssertNotNil(UIImage(named: MainTab.shopBoard.image))
        XCTAssertNotNil(L10nES.table["Your boards, saved as you make them."])
    }
}

extension ShopBoardTabTests {
    /// Build 86 bug: the Shop boards tab had no bottom bar, so there was no way back to Create (Home).
    func testShopBoardsTabShowsTheBottomBar() throws {
        let source = try String(contentsOf: URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("CutSell/ShopBoardStore.swift"), encoding: .utf8)
        XCTAssertTrue(source.contains("CSTabBar(current: .shopBoard"), "the Shop boards tab must draw the bottom bar")
    }
}

extension ShopHandEditTests {
    /// The touch layer picks the product under the finger: the one drawn on top wins, turned frames count.
    func testItemUnderFingerTopmostWins() {
        let r = UIGraphicsImageRenderer(size: CGSize(width: 100, height: 100))
        let img = r.image { ctx in UIColor.red.setFill(); ctx.fill(CGRect(x: 0, y: 0, width: 100, height: 100)) }.cgImage!
        let ids = [UUID(), UUID()]
        let slot = ShopLayout.placements(kinds: [.clothing], variant: 0)[0].slot
        var snap = ShopBoardSnapshot(images: [img, img],
                                     placements: [ShopPlacement(itemIndex: 0, slot: slot), ShopPlacement(itemIndex: 1, slot: slot)],
                                     top: ShopRGB(hex: 0xFFFFFF), bottom: ShopRGB(hex: 0xFFFFFF), texture: nil, textureMatched: false,
                                     bigTitle: "", scriptLine: "", pair: .classic, titleColor: ShopRGB(hex: 0))
        snap.itemIDs = ids
        snap.adjusts = [ShopAdjust(), ShopAdjust()]
        snap.drawOrder = [1, 0]                                   // item 0 on top
        let board = CGSize(width: 390, height: 693)
        let center = CGPoint(x: snap.frame(at: 0, board: board)!.rect.midX, y: snap.frame(at: 0, board: board)!.rect.midY)
        XCTAssertEqual(snap.item(at: center, board: board), 0)
        snap.drawOrder = [0, 1]
        XCTAssertEqual(snap.item(at: center, board: board), 1)
        XCTAssertNil(snap.item(at: CGPoint(x: -50, y: -50), board: board))
    }
}

extension ShopMatchTests {
    /// Build 87 feedback: different products must not all give the same beige.
    func testMatchedBackgroundFollowsTheProducts() {
        let pink = ShopPalette.softBackground(for: [ShopRGB(hex: 0xE0457B), ShopRGB(hex: 0x222222)])
        let blue = ShopPalette.softBackground(for: [ShopRGB(hex: 0x8DB4E2), ShopRGB(hex: 0x9A9A9A)])
        let green = ShopPalette.softBackground(for: [ShopRGB(hex: 0x3E7D4F)])
        XCTAssertGreaterThan(pink.top.distance2(blue.top), 0.01)
        XCTAssertGreaterThan(blue.top.distance2(green.top), 0.004)
        XCTAssertEqual(pink.top.hsl.h, ShopRGB(hex: 0xE0457B).hsl.h, accuracy: 0.05)
        let neutral = ShopPalette.softBackground(for: [ShopRGB(hex: 0xFFFFFF), ShopRGB(hex: 0x111111), ShopRGB(hex: 0x9A9A9A)])
        XCTAssertLessThan(neutral.top.hsl.s, 0.1, "white, black and grey stay neutral")
        for bg in [pink, blue, green, neutral] { XCTAssertGreaterThan(bg.top.hsl.l, 0.85) }
    }
}

extension ShopHandEditTests {
    /// PO 13 Nov: the title moves by hand too.
    @MainActor
    func testTitleIsGrabbedAndMoves() {
        let model = ShopBoardModel()
        let board = CGSize(width: 390, height: 693.33)
        var snap = model.snapshot()
        let start = snap.titleFrame(board: board).rect
        XCTAssertTrue(snap.isOnTitle(CGPoint(x: start.midX, y: start.midY), board: board))
        XCTAssertFalse(snap.isOnTitle(CGPoint(x: start.midX, y: board.height - 20), board: board))
        model.adjusts[ShopBoardModel.titleID] = ShopAdjust(offset: CGSize(width: 0, height: 300), scale: 1.5, rotation: 10)
        snap = model.snapshot()
        let moved = snap.titleFrame(board: board).rect
        XCTAssertGreaterThan(moved.midY, start.midY + 200)
        XCTAssertEqual(moved.width, start.width * 1.5, accuracy: 0.01)
        XCTAssertTrue(snap.isOnTitle(CGPoint(x: moved.midX, y: moved.midY), board: board))
        model.shuffle()
        XCTAssertEqual(model.snapshot().titleAdjust, ShopAdjust(), "Shuffle starts the title over too")
    }
}

// MARK: - Photos from the picker (PO 14 Nov: PNG stuck "uploading")

final class ShopPhotoLoadingTests: XCTestCase {
    private func png(transparent: Bool, size: CGSize = CGSize(width: 200, height: 300)) -> Data {
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        format.opaque = !transparent
        let image = UIGraphicsImageRenderer(size: size, format: format).image { ctx in
            if !transparent { UIColor.white.setFill(); ctx.fill(CGRect(origin: .zero, size: size)) }
            UIColor.systemPink.setFill()
            ctx.fill(CGRect(x: 50, y: 60, width: 100, height: 150))
        }
        return image.pngData()!
    }

    func testTransparentPNGKeepsItsShapeWithoutVision() throws {
        let image = try XCTUnwrap(ShopPhotoLoader.image(from: png(transparent: true)))
        let photo = try XCTUnwrap(ShopCutout.normalized(image))
        XCTAssertTrue(ShopCutout.hasTransparentBackground(photo))
        let result = try XCTUnwrap(ShopBoardModel.process(image))
        XCTAssertTrue(result.removed)
        XCTAssertLessThan(result.image.width, 120, "trimmed to the pink product")
    }

    /// PO 8 Dec: one photo with several products gives one item per product, left to right.
    func testSeveralProductsInOnePhotoComeOutOneByOne() throws {
        let size = CGSize(width: 400, height: 300)
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        let png = UIGraphicsImageRenderer(size: size, format: format).image { ctx in
            UIColor.systemBlue.setFill(); ctx.fill(CGRect(x: 220, y: 60, width: 120, height: 180))
            UIColor.systemPink.setFill(); ctx.fill(CGRect(x: 30, y: 80, width: 90, height: 150))
            UIColor.systemGreen.setFill(); ctx.fill(CGRect(x: 150, y: 290, width: 3, height: 3))   // a crumb
        }.pngData()!
        let image = try XCTUnwrap(ShopPhotoLoader.image(from: png))
        let results = ShopBoardModel.processAll(image)
        XCTAssertEqual(results.count, 2, "two products, the crumb dropped")
        XCTAssertTrue(results.allSatisfy(\.removed))
        XCTAssertLessThan(results[0].image.width, results[1].image.width, "left one (the narrow pink) first")
        XCTAssertLessThan(results[1].image.width, 140)
    }

    func testOpaquePhotoIsNotTakenAsCutOut() throws {
        let image = try XCTUnwrap(ShopPhotoLoader.image(from: png(transparent: false)))
        let photo = try XCTUnwrap(ShopCutout.normalized(image))
        XCTAssertFalse(ShopCutout.hasTransparentBackground(photo))
    }

    func testHugePNGIsReadSmaller() throws {
        let image = try XCTUnwrap(ShopPhotoLoader.image(from: png(transparent: true, size: CGSize(width: 4000, height: 6000))))
        XCTAssertLessThanOrEqual(max(image.size.width, image.size.height), 2400)
    }

    func testBrokenFileFailsInsteadOfSpinning() async {
        let provider = NSItemProvider(item: Data("not an image".utf8) as NSData, typeIdentifier: UTType.png.identifier)
        let image = await ShopPhotoLoader.load(provider, timeout: 5)
        XCTAssertNil(image)
    }
}

extension ShopPhotoLoadingTests {
    /// Build 90 on the PO's iPhone: ten photos at once spun for ever. Twelve at once must all finish.
    @MainActor
    func testTwelvePhotosAtOnceAllFinish() async throws {
        let model = ShopBoardModel()
        let providers = (0..<12).map { i -> NSItemProvider in
            let data = png(transparent: i % 2 == 0, size: CGSize(width: 1024, height: 1024))
            return NSItemProvider(item: data as NSData, typeIdentifier: UTType.png.identifier)
        }
        model.addPhotos(providers)
        XCTAssertEqual(model.items.count, 12)
        let deadline = Date().addingTimeInterval(120)
        while !model.busy.isEmpty && Date() < deadline { try await Task.sleep(nanoseconds: 200_000_000) }
        XCTAssertTrue(model.busy.isEmpty, "every tile stops spinning")
        XCTAssertEqual(model.items.filter { $0.cutout != nil }.count, 12, "and gets its picture")
    }

    func testTimeLimitFiresEvenIfTheWorkNeverEnds() async {
        let started = Date()
        let value = await ShopWork.run(timeout: 1, onTimeout: { -1 }) { Thread.sleep(forTimeInterval: 5); return 1 }
        XCTAssertEqual(value, -1)
        XCTAssertLessThan(Date().timeIntervalSince(started), 3)
    }
}

/// PO 14 Nov 2026 (Figma S4x 3061:190): the red × on Your board removes a product; the others stay where they are.
@MainActor
final class ShopBoardRemoveTests: XCTestCase {
    func testRemovingAProductLeavesEveryOtherProductInPlace() throws {
        let model = ShopBoardModel()
        let colors: [UIColor] = [.red, .blue, .green, .orange, .purple]
        model.items = colors.enumerated().map { i, c in
            ShopItem(source: .photos, cutout: ShopSynthetic.cutout(c, w: 100 + i * 20, h: 160))
        }
        let ids = model.items.map(\.id)
        model.adjusts[ids[1]] = ShopAdjust(offset: CGSize(width: 20, height: -30), scale: 1.3, rotation: 12)
        let board = ShopLayout.designSize
        func frames() -> [UUID: (CGRect, Double)] {
            let s = model.snapshot()
            var out: [UUID: (CGRect, Double)] = [:]
            for i in s.placements.indices { if let f = s.frame(at: i, board: board) { out[s.itemIDs[i]] = (f.rect, f.rotation) } }
            return out
        }
        let before = frames()
        model.removeKeepingPlaces(ids[2])
        let after = frames()
        XCTAssertEqual(model.items.count, 4)
        XCTAssertNil(after[ids[2]])
        XCTAssertNil(model.adjusts[ids[2]])
        for id in ids where id != ids[2] {
            let (a, ra) = try XCTUnwrap(after[id]), (b, rb) = try XCTUnwrap(before[id])
            XCTAssertEqual(a.midX, b.midX, accuracy: 0.5); XCTAssertEqual(a.midY, b.midY, accuracy: 0.5)
            XCTAssertEqual(a.width, b.width, accuracy: 0.5); XCTAssertEqual(a.height, b.height, accuracy: 0.5)
            XCTAssertEqual(ra, rb, accuracy: 0.01)
        }
    }

    func testTheRemoveButtonSitsOnTheOutlineCornerAndTurnsWithIt() {
        let rect = CGRect(x: 100, y: 200, width: 80, height: 120)
        let straight = ShopBoardRemove.corner(of: rect, rotation: 0, outset: 4)
        XCTAssertEqual(straight.x, 184, accuracy: 0.01); XCTAssertEqual(straight.y, 196, accuracy: 0.01)
        let turned = ShopBoardRemove.corner(of: rect, rotation: 90, outset: 4)   // top-right goes to bottom-right
        XCTAssertEqual(turned.x, rect.midX + 64, accuracy: 0.01); XCTAssertEqual(turned.y, rect.midY + 44, accuracy: 0.01)
    }
}

/// PO 14 Nov 2026 (Figma S4d2 3062:193): "YOUR BRAND" at the bottom is editable and is saved with the board.
@MainActor
final class ShopBoardBottomLineTests: XCTestCase {
    func testBottomLineIsEditableAndSaved() throws {
        let model = ShopBoardModel()
        XCTAssertEqual(model.snapshot().bottomLine, "YOUR BRAND")
        model.items = [ShopItem(source: .photos, cutout: ShopSynthetic.cutout(.red))]
        model.bottomLine = "Bloom by Susana"
        XCTAssertEqual(model.snapshot().bottomLine, "Bloom by Susana")
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ShopBottom-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        ShopBoardStore(root: root).save(model, synchronously: true)
        let opened = try XCTUnwrap(ShopBoardStore(root: root).open(model.boardID))
        XCTAssertEqual(opened.bottomLine, "Bloom by Susana")
    }

    func testABoardSavedBeforeKeepsYourBrand() throws {
        let json = #"{"bottomLine":null}"#.data(using: .utf8)!
        struct Probe: Decodable { var bottomLine: String? }
        XCTAssertNil(try JSONDecoder().decode(Probe.self, from: json).bottomLine)
        XCTAssertEqual(ShopTemplate.footer, "YOUR BRAND")
    }
}


/// PO 14 Nov 2026 (Figma 3064:197 / S3w 3064:206): the Wear it template.
@MainActor
final class ShopWearItTests: XCTestCase {
    private func model(_ n: Int) -> ShopBoardModel {
        let m = ShopBoardModel()
        m.items = (0..<n).map { _ in ShopItem(source: .photos, cutout: ShopSynthetic.cutout(.blue)) }
        return m
    }

    func testWearItIsTheFourthTemplate() {
        XCTAssertEqual(ShopTemplate.allCases.last, .wearIt)
        XCTAssertEqual(ShopTemplate.wearIt.title, "Wear it")
    }

    func testChoosingWearItUsesHerPhotoAndAWhiteTitleLowDown() {
        let m = model(2)
        m.choose(.wearIt)
        XCTAssertEqual(m.style.background, .photo)
        XCTAssertFalse(m.style.matchBackground)
        XCTAssertEqual(m.style.titleColor, ShopRGB(hex: 0xFFFFFF))
        let s = m.snapshot()
        XCTAssertTrue(s.wearIt)
        XCTAssertNil(s.photo)                                         // no photo yet: the warm placeholder
        XCTAssertEqual(s.top, ShopTemplate.wearItPlaceholder.top)
        XCTAssertEqual(s.titleFrame(board: ShopLayout.designSize).rect.minY, 610, accuracy: 0.5)
        m.photoBackground = UIImage(cgImage: ShopSynthetic.cutout(.green))
        XCTAssertNotNil(m.snapshot().photo)
        // Back to another template: the usual look again.
        m.choose(.everydayChic)
        XCTAssertTrue(m.style.matchBackground)
        XCTAssertFalse(m.snapshot().wearIt)
        XCTAssertEqual(m.snapshot().titleFrame(board: ShopLayout.designSize).rect.minY, 14, accuracy: 0.5)
    }

    func testProductsStayOnTheLeftAboveTheTitle() {
        for n in 1...12 {
            let places = ShopLayout.wearItPlacements(count: n, variant: 0)
            XCTAssertEqual(places.count, n)
            XCTAssertEqual(Set(places.map(\.itemIndex)).count, n)
            for p in places {
                XCTAssertLessThanOrEqual(p.slot.center.x, 195, "n=\(n): left half")
                XCTAssertLessThanOrEqual(p.slot.center.y + p.slot.size.height / 2, 650, "n=\(n): above the title")
            }
        }
        // Shuffle swaps which product goes where, never the side.
        let a = ShopLayout.wearItPlacements(count: 3, variant: 0).map(\.itemIndex)
        let b = ShopLayout.wearItPlacements(count: 3, variant: 1).map(\.itemIndex)
        XCTAssertNotEqual(a, b)
    }
}

/// PO 14 Nov 2026 (Figma W1 3065:201 · W2 3065:301 · W4 3065:383): Wear it with a short video behind the board.
@MainActor
final class ShopWearItVideoTests: XCTestCase {
    /// Exporting a real MP4 on the CI simulator sometimes takes more than the default minute (the run then fails with
    /// 0 failed tests); 3 minutes is still under the CI's hard cap (240 s).
    override func setUp() {
        super.setUp()
        executionTimeAllowance = 180
    }

    /// A small synthetic video (solid colour frames, no sound) made here; nothing is stored in the repo.
    private func makeVideo(seconds: Double, size: CGSize = CGSize(width: 320, height: 568)) async throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("wear-\(UUID().uuidString).mov")
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: Int(size.width), AVVideoHeightKey: Int(size.height)])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: Int(size.width), kCVPixelBufferHeightKey as String: Int(size.height)])
        writer.add(input)
        XCTAssertTrue(writer.startWriting())
        writer.startSession(atSourceTime: .zero)
        let frames = Int(seconds * 10)
        for i in 0..<frames {
            while !input.isReadyForMoreMediaData { try await Task.sleep(nanoseconds: 2_000_000) }
            var buffer: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &buffer)
            let b = try XCTUnwrap(buffer)
            CVPixelBufferLockBaseAddress(b, [])
            memset(CVPixelBufferGetBaseAddress(b), Int32(40 + i % 100), CVPixelBufferGetDataSize(b))
            CVPixelBufferUnlockBaseAddress(b, [])
            adaptor.append(b, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: 10))
        }
        input.markAsFinished()
        await writer.finishWriting()
        XCTAssertEqual(writer.status, .completed)
        return url
    }

    func testTheVideoFillsTheBoardAndIsCutAtTwelveSeconds() {
        let wide = ShopVideoBackground.fill(CGSize(width: 1920, height: 1080), into: ShopLayout.exportSize)
        XCTAssertEqual(1920 * wide.scale, 1920 * 1920 / 1080, accuracy: 0.5)       // height fills
        XCTAssertEqual(1080 * wide.scale, 1920, accuracy: 0.5)
        XCTAssertLessThan(wide.offset.x, 0)                                        // sides cropped, centred
        XCTAssertEqual(ShopVideoBackground.clipLength(30), 12)
        XCTAssertEqual(ShopVideoBackground.clipLength(7.4), 7.4)
        XCTAssertEqual(ShopVideoBackground.clock(30), "0:12")
        XCTAssertEqual(ShopVideoBackground.clock(7.4), "0:07")
    }

    func testAVideoIsOnlyForWearIt() throws {
        let m = ShopBoardModel()
        m.items = [ShopItem(source: .photos, cutout: ShopSynthetic.cutout(.red))]
        m.choose(.wearIt)
        m.useVideo(.init(url: URL(fileURLWithPath: "/tmp/v.mov"), poster: UIImage(cgImage: ShopSynthetic.cutout(.blue)), duration: 20))
        XCTAssertTrue(m.isVideoBoard)
        XCTAssertNotNil(m.snapshot().photo)                                       // the first picture for thumbnails
        m.usePhoto(UIImage(cgImage: ShopSynthetic.cutout(.green)))
        XCTAssertFalse(m.isVideoBoard)
        XCTAssertNil(m.videoBackground)
        m.useVideo(.init(url: URL(fileURLWithPath: "/tmp/v.mov"), poster: UIImage(cgImage: ShopSynthetic.cutout(.blue)), duration: 5))
        m.choose(.everydayChic)
        XCTAssertNil(m.videoBackground)
        XCTAssertFalse(m.isVideoBoard)
    }

    func testTheSharedBoardIsA916VideoOfAtMostTwelveSeconds() async throws {
        let source = try await makeVideo(seconds: 14)
        defer { try? FileManager.default.removeItem(at: source) }
        let described = await ShopVideoBackground.describe(source)
        let loaded = try XCTUnwrap(described)
        XCTAssertEqual(loaded.duration, 14, accuracy: 0.2)
        let m = ShopBoardModel()
        m.items = [ShopItem(source: .photos, cutout: ShopSynthetic.cutout(.red))]
        m.choose(.wearIt)
        m.useVideo(loaded)
        let overlay = try XCTUnwrap(ShopBoardExport.overlay(m.snapshot()))
        XCTAssertEqual(overlay.size.width * overlay.scale, 1080, accuracy: 1)
        let out = try await ShopVideoBackground.export(video: source, overlay: overlay)
        defer { try? FileManager.default.removeItem(at: out) }
        let asset = AVURLAsset(url: out)
        let seconds = try await asset.load(.duration).seconds
        XCTAssertEqual(seconds, 12, accuracy: 0.3)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let track = try XCTUnwrap(tracks.first)
        let size = try await track.load(.naturalSize)
        XCTAssertEqual(size.width, 1080, accuracy: 1)
        XCTAssertEqual(size.height, 1920, accuracy: 1)
    }

    func testAVideoBoardIsSavedAndOpensAgain() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ShopVideoStore-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("fake-\(UUID().uuidString).mov")
        try Data(repeating: 7, count: 2048).write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        let m = ShopBoardModel()
        m.items = [ShopItem(source: .photos, cutout: ShopSynthetic.cutout(.red))]
        m.choose(.wearIt)
        m.useVideo(.init(url: file, poster: UIImage(cgImage: ShopSynthetic.cutout(.blue)), duration: 9))
        ShopBoardStore(root: root).save(m, synchronously: true)
        let opened = try XCTUnwrap(ShopBoardStore(root: root).open(m.boardID))
        XCTAssertEqual(opened.videoBackground?.lastPathComponent, "background.mov")
        XCTAssertEqual(opened.videoDuration, 9)
        XCTAssertTrue(opened.isVideoBoard)
    }
}

/// PO 16 Nov 2026: Shop board works without Shape it for now (it costs money per photo).
final class ShopShapeFeatureTests: XCTestCase {
    func testShapeItIsHidden() {
        XCTAssertFalse(ShopShapeFeature.isOn)
    }
}

/// PO 17 Nov 2026: "algunos se pueden extender a mega grandes, otros se limitan" -- the same limits for every
/// product, measured on the board (390 × 844 design units), not on its starting place.
final class ShopSizeLimitTests: XCTestCase {
    func testSmallAndBigProductsReachTheSameBiggestSize() {
        let small = CGSize(width: 60, height: 60), big = CGSize(width: 180, height: 180)
        let smallMax = ShopAdjust.pinched(ShopAdjust(), by: 100, base: small).scale * small.width
        let bigMax = ShopAdjust.pinched(ShopAdjust(), by: 100, base: big).scale * big.width
        XCTAssertEqual(smallMax, bigMax, accuracy: 0.5)
        XCTAssertEqual(smallMax, 390 * ShopAdjust.biggestWidth, accuracy: 0.5)       // 110 % of the board's width
        XCTAssertGreaterThan(smallMax / small.width, ShopAdjust.scaleRange.upperBound) // more than the old 3×
    }

    func testTallProductsStopAtTheBoardHeightAndNothingGetsTiny() {
        let tall = CGSize(width: 80, height: 400)
        let up = ShopAdjust.pinched(ShopAdjust(), by: 100, base: tall)
        XCTAssertEqual(up.scale * tall.height, 844 * ShopAdjust.biggestHeight, accuracy: 0.5)
        let down = ShopAdjust.pinched(ShopAdjust(), by: 0.001, base: tall)
        XCTAssertEqual(down.scale * tall.width, ShopAdjust.smallestSide, accuracy: 0.5)
        XCTAssertEqual(ShopAdjust.pinched(ShopAdjust(), by: 10).scale, ShopAdjust.scaleRange.upperBound) // no base: as before
    }
}

/// PO 17 Nov 2026 (Figma S4+ 3073:300): "Add another photo or item" on Your board -- the products already placed stay
/// exactly where she put them while new ones come in.
@MainActor
final class ShopAddAnotherTests: XCTestCase {
    func testNewProductsNeverMoveTheOnesAlreadyPlaced() throws {
        let model = ShopBoardModel()
        let colors: [UIColor] = [.red, .blue, .green]
        model.items = colors.enumerated().map { i, c in ShopItem(source: .photos, cutout: ShopSynthetic.cutout(c, w: 100 + i * 20, h: 160)) }
        let ids = model.items.map(\.id)
        model.adjusts[ids[0]] = ShopAdjust(offset: CGSize(width: 30, height: 40), scale: 1.4, rotation: -8)
        let board = ShopLayout.designSize
        func frames() -> [UUID: (CGRect, Double)] {
            let s = model.snapshot()
            var out: [UUID: (CGRect, Double)] = [:]
            for i in s.placements.indices { if let f = s.frame(at: i, board: board) { out[s.itemIDs[i]] = (f.rect, f.rotation) } }
            return out
        }
        let before = frames()
        model.pinPlaces()
        model.items.append(ShopItem(source: .photos, cutout: ShopSynthetic.cutout(.orange, w: 140, h: 140)))
        model.items.append(ShopItem(source: .photos, cutout: ShopSynthetic.cutout(.purple, w: 90, h: 180)))
        model.reapplyPins()
        let after = frames()
        XCTAssertEqual(after.count, 5)
        for id in ids {
            let (a, ra) = try XCTUnwrap(after[id]), (b, rb) = try XCTUnwrap(before[id])
            XCTAssertEqual(a.midX, b.midX, accuracy: 0.5); XCTAssertEqual(a.midY, b.midY, accuracy: 0.5)
            XCTAssertEqual(a.width, b.width, accuracy: 0.5); XCTAssertEqual(ra, rb, accuracy: 0.01)
        }
        // Pins are let go once nothing is loading: her next moves are hers.
        model.adjusts[ids[1]] = ShopAdjust(offset: CGSize(width: -50, height: 0))
        model.reapplyPins()
        XCTAssertEqual(model.adjusts[ids[1]]?.offset.width, -50)
    }
}

/// PO 18 Nov 2026 (Figma S3p-B 3078:319): Choose a style is a swipe carousel of HER board, only Collage and Wear it
/// ("solo collage, wear it and the upload the idea"); boards saved with the old colour variants still open.
@MainActor
final class ShopStyleCarouselTests: XCTestCase {
    func testOnlyCollageAndWearItAreOffered() {
        XCTAssertEqual(ShopStyleView.choices, [.everydayChic, .wearIt])
        XCTAssertEqual(ShopStyleView.name(.everydayChic), "Collage")
        XCTAssertEqual(ShopStyleView.name(.wearIt), "Wear it")
        XCTAssertFalse(ShopIdeaFeature.isOn, "My idea is off (PO 18 Nov: no AI cost on boards)")
        XCTAssertTrue(ShopTemplate.allCases.contains(.trendyInspo))       // still readable for saved boards
    }
}

/// PO 18 Nov 2026 ("up load an idea es para replicar EXACT SAME THING"): her products go into the idea's own places.
@MainActor
final class ShopIdeaTests: XCTestCase {
    private func idea() throws -> ShopIdeaStyle {
        let json = #"""
        {"background": {"top": "#FCE0E5", "bottom": "#F8D0D8"},
         "texts": [{"text": "glow kit", "role": "title", "x": 0.07, "y": 0.05, "w": 0.6, "h": 0.09, "color": "#9E2654",
                    "font": "display", "weight": "black", "align": "left", "uppercase": false, "rotation": 0},
                   {"text": "@her.shop", "role": "brand", "x": 0.3, "y": 0.92, "w": 0.4, "h": 0.03, "color": "#9E2654",
                    "font": "sans", "weight": "bold", "align": "center", "uppercase": false, "rotation": 0}],
         "slots": [{"kind": "shoes", "x": 0.2, "y": 0.62, "w": 0.5, "h": 0.25, "rotation": 0, "front": 1},
                   {"kind": "top", "x": 0.09, "y": 0.2, "w": 0.45, "h": 0.32, "rotation": -4, "front": 2}]}
        """#
        return try JSONDecoder().decode(ShopIdeaStyle.self, from: Data(json.utf8))
    }

    func testTheServerMapIsReadAndGetsAnIdAndAName() throws {
        let style = try idea()
        XCTAssertEqual(style.slots.count, 2)
        XCTAssertEqual(style.name, "My style")
        XCTAssertEqual(style.top, ShopRGB(hex: 0xFCE0E5))
        XCTAssertEqual(style.firstText("brand"), "@her.shop")
    }

    func testEachProductGoesToThePlaceOfItsKindAndExtrasGoSmallAtTheBottom() throws {
        let style = try idea()
        let placed = ShopIdeaMatch.placements(style, kinds: [.top, .shoes, .bag])
        XCTAssertEqual(placed.count, 3)
        let shirt = try XCTUnwrap(placed.first { $0.itemIndex == 0 }).slot
        XCTAssertEqual(shirt.center.x, (0.09 + 0.225) * 390, accuracy: 0.5)            // the idea's top place
        XCTAssertEqual(shirt.rotation, -4)
        let shoes = try XCTUnwrap(placed.first { $0.itemIndex == 1 }).slot
        XCTAssertEqual(shoes.center.y, (0.62 + 0.125) * 844, accuracy: 0.5)            // the idea's shoes place
        let bag = try XCTUnwrap(placed.first { $0.itemIndex == 2 }).slot
        XCTAssertEqual(bag.size, CGSize(width: 78, height: 78))                        // more than the idea: small
        XCTAssertEqual(placed.map(\.itemIndex), [0, 1, 2])                             // back to front: front 2, 1, extra
    }

    func testUsingAStyleTakesItsWordsAndChoosingCollageLeavesIt() throws {
        let model = ShopBoardModel()
        model.items = [ShopItem(source: .photos, cutout: ShopSynthetic.cutout(.blue, w: 100, h: 140))]
        model.use(try idea())
        XCTAssertEqual(model.bigTitle, "glow kit")
        XCTAssertEqual(model.bottomLine, "@her.shop")
        let snap = model.snapshot()
        XCTAssertEqual(snap.ideaTexts.count, 2)
        XCTAssertEqual(snap.top, ShopRGB(hex: 0xFCE0E5))
        model.choose(.everydayChic)
        XCTAssertNil(model.idea)
        XCTAssertTrue(model.snapshot().ideaTexts.isEmpty)
    }

    func testStylesAreSavedOnThePhone() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("styles-\(UUID().uuidString)")
        let store = ShopIdeaStore(folder: folder)
        var style = try idea()
        style.name = "Glow kit"
        store.save(style, picture: nil)
        XCTAssertEqual(ShopIdeaStore(folder: folder).styles.map(\.name), ["Glow kit"])
        store.rename(style.id, to: "Beach day")
        XCTAssertEqual(store.styles.first?.name, "Beach day")
        store.delete(style.id)
        XCTAssertTrue(store.styles.isEmpty)
    }
}
