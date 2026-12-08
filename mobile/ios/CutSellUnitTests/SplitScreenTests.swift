import CoreImage
import XCTest
@testable import CutSell

/// 7 Dec 2026 (PO): Split screen / Duet replaces Clon.
final class SplitScreenTests: XCTestCase {
    func testEveryLayoutTilesTheWholeFrame() {
        let size = CGSize(width: 1080, height: 1920)
        for layout in SplitLayout.allCases {
            let rects = (0..<layout.parts).map { layout.rect($0, in: size) }
            XCTAssertEqual(rects.reduce(0) { $0 + $1.width * $1.height }, size.width * size.height, accuracy: 1, "\(layout)")
            for (i, a) in rects.enumerated() { for b in rects[(i + 1)...] { XCTAssertFalse(a.intersection(b).width > 0.5 && a.intersection(b).height > 0.5) } }
        }
        XCTAssertEqual(SplitLayout.twoTop.rect(1, in: size), CGRect(x: 0, y: 960, width: 1080, height: 960))
        XCTAssertEqual(SplitLayout.four.rect(3, in: size), CGRect(x: 540, y: 960, width: 540, height: 960))
    }

    func testFillCropsTheMiddleAndKeepsTheShape() {
        let fit = SplitMath.fill(source: CGSize(width: 1080, height: 1920), box: CGSize(width: 540, height: 1920))
        XCTAssertEqual(fit.scale, 1, accuracy: 0.001)
        XCTAssertEqual(fit.crop, CGRect(x: 270, y: 0, width: 540, height: 1920))
        let top = SplitMath.fill(source: CGSize(width: 1080, height: 1920), box: CGSize(width: 1080, height: 960))
        XCTAssertEqual(top.crop.height, 960, accuracy: 0.5)
        XCTAssertEqual(SplitMath.duration([4.2, 6.0, 5.1]), 6.0)
    }
}

extension SplitScreenTests {
    /// The PO's reference (7 Dec): side by side is one room — part 2's strip is the right half of its own picture.
    func testSideBySideShowsEachPartsOwnStripOfTheSameRoom() {
        XCTAssertTrue(SplitLayout.twoSide.sameSpace)
        XCTAssertTrue(SplitLayout.three.sameSpace)
        XCTAssertFalse(SplitLayout.twoTop.sameSpace)
        let size = CGSize(width: 1080, height: 1920)
        let fit = SplitMath.fill(source: CGSize(width: 1080, height: 1920), box: size)
        let right = SplitMath.strip(SplitLayout.twoSide.rect(1, in: size), crop: fit.crop, scale: fit.scale)
        XCTAssertEqual(right, CGRect(x: 540, y: 0, width: 540, height: 1920))
    }
}

/// Split v2 (PO 8 Dec): a part moved with her fingers stays inside its own box.
final class SplitAdjustTests: XCTestCase {
    func testMovedPartStaysInItsBox() {
        let size = CGSize(width: 1080, height: 1920)
        let picture = CIImage(color: CIColor(red: 1, green: 0, blue: 0)).cropped(to: CGRect(x: 0, y: 0, width: 1080, height: 1920))
        let box = SplitLayout.four.rect(3, in: size)      // bottom right (top-left coordinates)
        let out = SplitCompose.moved(picture, box: box, move: PersonPlacement(x: 0.4, y: -0.3, scale: 2, rotation: 20),
                                     size: size, sameSpace: false)
        let ciBox = CGRect(x: box.minX, y: size.height - box.maxY, width: box.width, height: box.height)
        XCTAssertTrue(ciBox.contains(out.extent) || out.extent.isEmpty, "never over the other parts")
        let still = SplitCompose.moved(picture, box: box, move: PersonPlacement(), size: size, sameSpace: false)
        XCTAssertEqual(still.extent, ciBox, "unmoved, the part fills its box")
    }
}
