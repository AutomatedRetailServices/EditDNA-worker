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
            XCTAssertGreaterThan(l.clip.minY + HomeV3Layout.clipHead * s, top + HomeV3Layout.headerHeight - 4, "\(w)x\(h): the head is under the greeting")
            XCTAssertLessThan(l.panelTop + l.bigHeight + l.cardHeight, h - bottom - HomeV3Layout.barHeight)
            XCTAssertTrue(CGRect(x: 0, y: 0, width: w, height: l.panelTop + 1).contains(l.tapArea), "\(w)x\(h)")
        }
    }

    /// The approved picture (25 Dec): 402 x 874, panel at 542.
    func testDesignSize() {
        let l = HomeV3Layout(size: CGSize(width: 402, height: 874), safeTop: 62, safeBottom: 34)
        XCTAssertEqual(l.panelTop, 542, accuracy: 1)
        XCTAssertEqual(l.clip.width, 402 * 416 / 390, accuracy: 0.5)
        XCTAssertFalse(l.compact)
    }

    func testGreetingByTheClock() {
        var c = Calendar(identifier: .gregorian); c.timeZone = TimeZone(identifier: "America/New_York")!
        func at(_ h: Int) -> Date { c.date(from: DateComponents(year: 2026, month: 12, day: 22, hour: h))! }
        for (hour, text) in [(5, "Early bird, Swanny 🐦"), (11, "Early bird, Swanny 🐦"), (12, "Afternoon, Swanny ☀️"), (17, "Afternoon, Swanny ☀️"),
                             (18, "Evening, Swanny 🌙"), (21, "Evening, Swanny 🌙"), (22, "Up late, Swanny 🦉"), (4, "Up late, Swanny 🦉")] {
            XCTAssertEqual(HomeV3Greeting.line(name: "Swanny", now: at(hour), calendar: c), text)
        }
        XCTAssertEqual(HomeV3Greeting.line(name: "", now: at(23), calendar: c), "Up late 🦉")
        XCTAssertEqual(HomeV3Greeting.line(name: "Swanny", now: at(9), calendar: c, translate: { L10nES.table[$0] ?? $0 }), "Madrugadora, Swanny 🐦")
        for key in HomeV3Greeting.named + HomeV3Greeting.plain { XCTAssertNotNil(L10nES.table[key], key) }
        // The line under it: the date's (holidays), and the late-night one.
        XCTAssertTrue(["Let's make your sale videos", "Ready for your holiday posts?"].contains(HomeV3Greeting.question(now: at(14), calendar: c)))
        XCTAssertEqual(HomeV3Greeting.question(now: at(23), calendar: c), "Quick edit before bed?")
        XCTAssertEqual(HomeV3Greeting.question(now: at(12), calendar: c), HomeV3Greeting.question(now: at(17), calendar: c))
        XCTAssertNotNil(L10nES.table[HomeV3Greeting.question(now: at(23), calendar: c)])
    }

    /// 25 Dec (PO): the blue all day (sunset too), another sky only at night. New York, 15 Dec: sunrise ~7:12, sunset ~16:29.
    func testSkyFollowsTheSun() {
        let ny = TimeZone(identifier: "America/New_York")!
        let f = ISO8601DateFormatter()
        func sky(_ s: String) -> HomeSky { HomeSky.at(f.date(from: s)!, in: ny) }
        XCTAssertEqual(sky("2026-12-15T06:00:00-05:00"), .night)
        XCTAssertEqual(sky("2026-12-15T08:00:00-05:00"), .day, "Early bird keeps the blue of the day")
        XCTAssertEqual(sky("2026-12-15T14:30:00-05:00"), .day)
        XCTAssertEqual(sky("2026-12-15T16:00:00-05:00"), .day)
        XCTAssertEqual(sky("2026-12-15T17:00:00-05:00"), .day, "sunset keeps the blue")
        XCTAssertEqual(sky("2026-12-15T17:30:00-05:00"), .night)
        XCTAssertEqual(sky("2026-06-15T17:30:00-04:00"), .day, "in summer the sunset comes later")
        XCTAssertEqual(sky("2026-06-15T20:00:00-04:00"), .day)
    }

    /// The names on R2: one clip per sky, the cutting screen's only by day.
    func testSkyFiles() {
        XCTAssertEqual(MascotClip.idle.file(.day), "mascot_v1_07_idle.mp4")
        XCTAssertEqual(MascotClip.idle.file(.night), "mascot_v1_07_idle_night.mp4")
        XCTAssertEqual(MascotClip.hide.file(.night), "mascot_v2_01_hide_night.mp4")
        XCTAssertEqual(MascotClip.editing.file(.night), MascotClip.editing.rawValue)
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
        for name in ["HomeV3_camera", "HomeV3_edit", "HomeV3_selly", "HomeV3_logo"] { XCTAssertNotNil(UIImage(named: name), name) }
        XCTAssertEqual(NewVideoIcon.rect(0).origin, .zero)
        XCTAssertEqual(NewVideoIcon.rect(39).maxX, 1, accuracy: 0.0001)
        XCTAssertEqual(NewVideoIcon.rect(39).maxY, 1, accuracy: 0.0001)
    }
}
