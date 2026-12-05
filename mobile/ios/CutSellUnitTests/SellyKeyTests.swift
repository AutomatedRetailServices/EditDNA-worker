import XCTest
import CoreImage
import UIKit
@testable import CutSell

/// PO 2 Dec 2026: the Selly videos' own background (a gradient with soft circles) is keyed out on Home, so only
/// Selly shows over the app backdrop. A frame with a vertical gradient, a faint circle and a solid "Selly" block:
/// the gradient and the faint circle go transparent, the block stays opaque.
final class SellyKeyTests: XCTestCase {
    private func frame() -> CIImage {
        let size = CGSize(width: 200, height: 150)
        let image = UIGraphicsImageRenderer(size: size).image { ctx in
            let c = ctx.cgContext
            for y in 0..<Int(size.height) {          // purple → blue, row by row
                let t = CGFloat(y) / size.height
                c.setFillColor(UIColor(red: (140 - 60 * t) / 255, green: (77 + 30 * t) / 255, blue: 1, alpha: 1).cgColor)
                c.fill(CGRect(x: 0, y: CGFloat(y), width: size.width, height: 1))
            }
            c.setFillColor(UIColor(white: 1, alpha: 0.02).cgColor)     // a faint "bubble" (≈ 4 steps lighter)
            c.fillEllipse(in: CGRect(x: 20, y: 20, width: 60, height: 60))
            c.setFillColor(UIColor(red: 0.92, green: 0.88, blue: 0.98, alpha: 1).cgColor)   // Selly's body
            c.fill(CGRect(x: 110, y: 50, width: 50, height: 60))
        }
        return CIImage(cgImage: image.cgImage!)
    }

    private func alpha(_ image: CIImage, x: Int, yFromTop: Int) -> CGFloat {
        let ctx = SellyKey.context
        guard let cg = ctx.createCGImage(image, from: image.extent) else { return -1 }
        var pixel = [UInt8](repeating: 0, count: 4)
        let space = CGColorSpaceCreateDeviceRGB()
        let bitmap = CGContext(data: &pixel, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 4, space: space,
                               bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        bitmap.draw(cg, in: CGRect(x: -x, y: -(cg.height - 1 - yFromTop), width: cg.width, height: cg.height))
        return CGFloat(pixel[3]) / 255
    }

    func testBackgroundAndBubblesGoSellyStays() {
        executionTimeAllowance = 240   // the first GPU render on the CI simulator takes ~70 s
        let source = frame()
        let keyed = SellyKey.keyed(source.transformed(by: CGAffineTransform(scaleX: 1, y: 1)))
        let scale = source.extent.width / 200
        XCTAssertLessThan(alpha(keyed, x: Int(100 * scale), yFromTop: Int(10 * scale)), 0.1, "gradient background is clear")
        XCTAssertLessThan(alpha(keyed, x: Int(50 * scale), yFromTop: Int(50 * scale)), 0.2, "a faint circle is clear")
        XCTAssertGreaterThan(alpha(keyed, x: Int(135 * scale), yFromTop: Int(80 * scale)), 0.9, "Selly stays")
    }

    /// PO 3 Dec (holes in the jeans on the iPhone): a colour with the background's brightness but another hue
    /// (light navy denim, brown leather) must stay opaque; only the background itself goes.
    func testSameBrightnessOtherColourStays() {
        XCTAssertNotNil(SellyKey.keyKernel, "the per-channel key kernel compiles")
        let size = CGSize(width: 200, height: 120)
        let bg = UIColor(red: 45 / 255, green: 117 / 255, blue: 238 / 255, alpha: 1)     // the board row's blue
        let image = UIGraphicsImageRenderer(size: size).image { ctx in
            let c = ctx.cgContext
            c.setFillColor(bg.cgColor); c.fill(CGRect(origin: .zero, size: size))
            c.setFillColor(UIColor(red: 70 / 255, green: 90 / 255, blue: 150 / 255, alpha: 1).cgColor)  // light-wash navy
            c.fill(CGRect(x: 40, y: 30, width: 40, height: 60))
            c.setFillColor(UIColor(red: 150 / 255, green: 100 / 255, blue: 70 / 255, alpha: 1).cgColor) // boot highlight
            c.fill(CGRect(x: 120, y: 30, width: 40, height: 60))
        }
        let source = CIImage(cgImage: image.cgImage!)
        let keyed = SellyKey.keyed(source)
        let scale = source.extent.width / 200
        XCTAssertLessThan(alpha(keyed, x: Int(100 * scale), yFromTop: Int(10 * scale)), 0.1, "background is clear")
        XCTAssertGreaterThan(alpha(keyed, x: Int(60 * scale), yFromTop: Int(60 * scale)), 0.9, "navy denim stays")
        XCTAssertGreaterThan(alpha(keyed, x: Int(140 * scale), yFromTop: Int(60 * scale)), 0.9, "brown leather stays")
    }
}
