import XCTest
import SwiftUI
@testable import CutSell

/// Home v3 and the "New video" sheet (PO 22 Dec).
final class HomeV3Tests: XCTestCase {
    /// Every iPhone the app runs on: (width, height, top, bottom safe area).
    private let phones: [(CGFloat, CGFloat, CGFloat, CGFloat)] = [
        (375, 667, 20, 0), (375, 812, 50, 34), (390, 844, 47, 34), (393, 852, 59, 34), (402, 874, 62, 34),
        (414, 896, 48, 34), (430, 932, 59, 34), (440, 956, 62, 34),
    ]

    func testMascotAndPanelFitEveryPhone() {
        for (w, h, top, bottom) in phones {
            let l = HomeV3Layout(size: CGSize(width: w, height: h), safeTop: top, safeBottom: bottom)
            let s = l.clip.width / 1080
            XCTAssertLessThanOrEqual(l.clip.minX, 0.01, "\(w)x\(h): no gap on the left")
            XCTAssertGreaterThanOrEqual(l.clip.maxX, w - 0.01, "\(w)x\(h): no gap on the right")
            XCTAssertLessThanOrEqual(l.clip.minY, 0, "\(w)x\(h): the clip starts above the screen")
            XCTAssertEqual(l.clip.minY + HomeV3Layout.clipFloor * s, l.panelTop, accuracy: 0.01)
            XCTAssertGreaterThan(l.clip.minY + HomeV3Layout.clipHead * s, top + 55, "\(w)x\(h): the head is under the greeting")
            XCTAssertLessThan(l.panelTop + l.bigHeight + l.cardHeight, h - bottom - HomeV3Layout.barHeight)
            XCTAssertTrue(CGRect(x: 0, y: 0, width: w, height: l.panelTop + 1).contains(l.tapArea), "\(w)x\(h)")
        }
    }

    /// The approved picture: 390 x 844, panel at 418, clips 416 wide.
    func testDesignSize() {
        let l = HomeV3Layout(size: CGSize(width: 390, height: 844), safeTop: 47, safeBottom: 34)
        XCTAssertEqual(l.panelTop, 420, accuracy: 3)
        XCTAssertEqual(l.clip.width, 416, accuracy: 0.5)
        XCTAssertFalse(l.compact)
    }

    func testGreetingByTheClock() {
        var c = Calendar(identifier: .gregorian); c.timeZone = TimeZone(identifier: "America/New_York")!
        func at(_ h: Int) -> Date { c.date(from: DateComponents(year: 2026, month: 12, day: 22, hour: h))! }
        XCTAssertEqual(HomeV3Greeting.line(name: "Swanny", now: at(9), calendar: c), "Good morning, Swanny")
        XCTAssertEqual(HomeV3Greeting.line(name: "Swanny", now: at(14), calendar: c), "Good afternoon, Swanny")
        XCTAssertEqual(HomeV3Greeting.line(name: "", now: at(22), calendar: c), "Good evening")
        XCTAssertEqual(HomeV3Greeting.line(name: "Swanny", now: at(9), calendar: c, translate: { L10nES.table[$0] ?? $0 }), "Buenos días, Swanny")
    }

    /// Always one finished video; the three pictures are in the app and hold the 40 frames.
    func testNewVideoKinds() {
        XCTAssertEqual(NewVideoKind.allCases.map(\.title), ["One clip", "Many clips", "B-roll"])
        XCTAssertEqual(NewVideoKind.manyClips.galleryMode, .combine)
        XCTAssertEqual(NewVideoKind.oneClip.galleryMode, .single)
        XCTAssertEqual(NewVideoKind.broll.galleryMode, .single)
        // Batch and Plan (PO 23 Dec): the same style and icons, with its own Single video / Multiple.
        XCTAssertEqual(NewVideoKind.batch.map(\.batchTitle), ["Single video", "Multiple"])
        XCTAssertEqual(NewVideoKind.batch.map(\.batchMode), [.single, .bulk])
        for kind in NewVideoKind.batch { XCTAssertNotNil(L10nES.table[kind.batchPhrase]); XCTAssertNotNil(L10nES.table[kind.batchTitle]); XCTAssertNotNil(L10nES.table[kind.batchButton]) }
        for kind in NewVideoKind.allCases {
            let image = NewVideoIcon.image(kind.animation)
            XCTAssertEqual(image?.cgImage?.width, 304 * NewVideoIcon.columns, kind.animation)
            XCTAssertEqual(image?.cgImage?.height, 304 * NewVideoIcon.rows, kind.animation)
        }
        for name in ["HomeV3_camera", "HomeV3_edit", "HomeV3_selly"] { XCTAssertNotNil(UIImage(named: name), name) }
        XCTAssertEqual(NewVideoIcon.rect(0).origin, .zero)
        XCTAssertEqual(NewVideoIcon.rect(39).maxX, 1, accuracy: 0.0001)
        XCTAssertEqual(NewVideoIcon.rect(39).maxY, 1, accuracy: 0.0001)
    }
}
