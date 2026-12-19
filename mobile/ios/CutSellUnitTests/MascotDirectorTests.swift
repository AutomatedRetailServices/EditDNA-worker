import XCTest
@testable import CutSell

/// 19 Dec (PO): which clip of the new mascot plays when.
final class MascotDirectorTests: XCTestCase {
    private let now = Date(timeIntervalSince1970: 1_800_000_000)
    private var calendar: Calendar = {
        var c = Calendar(identifier: .gregorian)
        c.timeZone = TimeZone(identifier: "America/New_York")!
        return c
    }()

    func testTenClipsAllDifferentFiles() {
        XCTAssertEqual(MascotClip.allCases.count, 10)
        XCTAssertEqual(Set(MascotClip.files).count, 10)
        XCTAssertTrue(MascotClip.files.allSatisfy { $0.hasPrefix("mascot_v1_") && $0.hasSuffix(".mp4") })
    }

    func testFirstLaunchWalksIn() {
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: nil, isNight: false), .enter)
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: nil, isNight: true), .enter)
    }

    func testBackSoonWavesBackAfterHoursWalksIn() {
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-120), isNight: false), .wave)
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-59 * 60), isNight: false), .wave)
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-60 * 60), isNight: false), .enter)
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-6 * 3600), isNight: false), .enter)
    }

    func testNightGetsUpButNotEveryFewMinutes() {
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-60), isNight: true), .wave)
        let clip = MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-3600), isNight: true, calendar: calendar)
        XCTAssertTrue([.nightA, .nightB].contains(clip))
        let next = MascotDirector.opening(now: now.addingTimeInterval(86_400), lastSeen: now, isNight: true, calendar: calendar)
        XCTAssertNotEqual(clip, next)   // the other take the next night
    }

    func testTapsCycleAndNeverRepeat() {
        var last: MascotClip? = nil
        var seen: [MascotClip] = []
        for _ in 0..<6 {
            let c = MascotDirector.tap(after: last)
            if let last { XCTAssertNotEqual(c, last) }
            seen.append(c); last = c
        }
        XCTAssertEqual(Set(seen), Set(MascotDirector.tapOrder))
        XCTAssertEqual(MascotDirector.tap(after: .wave), MascotDirector.tapOrder[0])   // not a tap clip: start over
    }

    func testEventsAndBusy() {
        XCTAssertEqual(MascotDirector.clip(for: .videoReady), .ready)
        XCTAssertEqual(MascotDirector.clip(for: .exported), .joy)
        XCTAssertFalse(MascotDirector.acceptsTap(busy: true))
        XCTAssertTrue(MascotDirector.acceptsTap(busy: false))
    }

    func testLayoutInsideTheScreen() {
        let r = MascotLayout.tapArea
        XCTAssertTrue(CGRect(x: 0, y: 0, width: 1, height: 1).contains(r))
        XCTAssertTrue((0...1).contains(MascotLayout.bubbleTip.x) && (0...1).contains(MascotLayout.bubbleTip.y))
    }
}
