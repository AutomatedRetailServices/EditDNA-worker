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

    func testClipsAllDifferentFiles() {
        XCTAssertEqual(MascotClip.allCases.count, 12)
        XCTAssertEqual(Set(MascotClip.files).count, 12)
        XCTAssertTrue(MascotClip.files.allSatisfy { $0.hasPrefix("mascot_v") && $0.hasSuffix(".mp4") })
    }

    func testFirstLaunchWalksIn() {
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: nil, isNight: false), .hide)
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: nil, isNight: true), .hide)
    }

    func testBackSoonWavesAfterAWhileGetsUpAfterADayWalksIn() {
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-120), isNight: false), .wave)
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-9 * 60), isNight: true), .wave)
        for away: TimeInterval in [600, 10_800, 82_800] {
            let c = MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-away), isNight: false, calendar: calendar)
            XCTAssertTrue([MascotClip.nightA, MascotClip.nightB].contains(c), "\(away)")
        }
        XCTAssertEqual(MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-25 * 3600), isNight: false), .hide)
    }

    func testNightGetsUpAndAlternatesTakes() {
        let clip = MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-3600), isNight: true, calendar: calendar)
        XCTAssertTrue([MascotClip.nightA, MascotClip.nightB].contains(clip))
        let next = MascotDirector.opening(now: now.addingTimeInterval(86_400), lastSeen: now.addingTimeInterval(86_400 - 3600), isNight: true, calendar: calendar)
        XCTAssertNotEqual(clip, next)   // the other take the next day
        // at night even after days away it gets up (it does not walk in)
        XCTAssertTrue([MascotClip.nightA, MascotClip.nightB].contains(MascotDirector.opening(now: now, lastSeen: now.addingTimeInterval(-3 * 86_400), isNight: true, calendar: calendar)))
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

    /// PO 20 Dec: the mascot is always doing something, every clip in turn, never the same one twice in a row.
    func testRotationUsesEveryClipAndNeverRepeats() {
        var index = -1
        var seen: [MascotClip] = []
        for _ in 0..<(MascotDirector.rotation.count * 2) {
            let next = MascotDirector.ambient(after: index)
            index = next.index
            if let last = seen.last { XCTAssertNotEqual(last, next.clip) }
            seen.append(next.clip)
        }
        XCTAssertEqual(Set(seen), Set(MascotClip.allCases).subtracting([.idle, .enter, .editing]), "every move plays (the loop is in between)")
        XCTAssertTrue(MascotDirector.idleNudge <= 2, "only a short breath between moves")
        XCTAssertEqual(MascotDirector.fadesIn, [.enter, .hide, .nightA, .nightB])
    }

    func testEveryLaunchOpensWithTheWalkIn() {
        XCTAssertEqual(MascotDirector.launchClip, .hide)
        XCTAssertTrue(MascotDirector.fadesIn.contains(MascotDirector.launchClip))
    }

    /// PO 22 Dec: Home opens peeking; the Selly screen, or a phone without the new clip yet, keeps the older walk-in.
    func testHideOnlyOnHomeAndOnlyOnceDownloaded() {
        XCTAssertEqual(MascotDirector.playable(.hide, home: true, has: { _ in true }), .hide)
        XCTAssertEqual(MascotDirector.playable(.hide, home: false, has: { _ in true }), .enter)
        XCTAssertEqual(MascotDirector.playable(.hide, home: true, has: { $0 != .hide }), .enter)
        XCTAssertEqual(MascotDirector.playable(.wave, home: false, has: { _ in false }), .wave)
    }
}
