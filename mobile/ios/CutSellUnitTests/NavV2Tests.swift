import XCTest
@testable import CutSell

/// Nav v2 (PO 13 Dec 2026, Figma 3256:121 / 3256:282 / 3256:316 / 3258:2): three buttons and the ChatGPT-like greeting.
final class NavV2Tests: XCTestCase {
    private var calendar: Calendar = {
        var c = Calendar(identifier: .gregorian)
        c.timeZone = TimeZone(identifier: "America/New_York")!
        return c
    }()

    private func date(_ y: Int, _ m: Int, _ d: Int, _ h: Int) -> Date {
        calendar.date(from: DateComponents(year: y, month: m, day: d, hour: h))!
    }

    func testBarLightsTheRightButton() {
        XCTAssertTrue(CSTabBar.lit(.home, current: .create, modeChosen: false))
        XCTAssertFalse(CSTabBar.lit(.tools, current: .create, modeChosen: false))
        XCTAssertTrue(CSTabBar.lit(.tools, current: .create, modeChosen: true))     // a tool picked from All tools
        XCTAssertTrue(CSTabBar.lit(.match, current: .match, modeChosen: true))
        for tab in [MainTab.edits, .plan, .shopBoard, .you, .tools] {
            XCTAssertTrue(CSTabBar.lit(.tools, current: tab, modeChosen: false), "\(tab)")
            XCTAssertFalse(CSTabBar.lit(.home, current: tab, modeChosen: false))
        }
    }

    func testAllToolsKeepsEveryFunction() {
        let modes = Set(AllToolsView.Tool.allCases.compactMap(\.mode))
        XCTAssertEqual(modes, Set(CreateWithMode.allCases))           // every Create mode is in All tools
        XCTAssertEqual(AllToolsView.Tool.cleanCut.tag, "START HERE")
        XCTAssertEqual(AllToolsView.Tool.voiceover.tag, "SOON")
        XCTAssertTrue(AllToolsView.Tool.allCases.contains(.edits))
        XCTAssertTrue(AllToolsView.Tool.allCases.contains(.myKit))
    }

    func testGreetingFollowsSaleDateThenDayThenHour() {
        // 2026: Thanksgiving Thu 26 Nov -> Black Friday 27 Nov, Cyber Monday 30 Nov.
        XCTAssertEqual(SellyGreeting.saleDay(date(2026, 11, 22, 10), calendar: calendar), .blackFridaySoon)
        XCTAssertEqual(SellyGreeting.saleDay(date(2026, 11, 27, 10), calendar: calendar), .blackFridaySoon)
        XCTAssertEqual(SellyGreeting.saleDay(date(2026, 11, 30, 10), calendar: calendar), .cyberMonday)
        XCTAssertEqual(SellyGreeting.saleDay(date(2026, 12, 20, 10), calendar: calendar), .holidays)
        XCTAssertEqual(SellyGreeting.saleDay(date(2027, 1, 2, 10), calendar: calendar), .newYear)
        XCTAssertNil(SellyGreeting.saleDay(date(2026, 12, 9, 10), calendar: calendar))
        XCTAssertEqual(SellyGreeting.firstOptions(date(2026, 12, 20, 9), name: "Swanny", calendar: calendar), ["Happy holidays 🎄"])   // a Sunday: the sale date wins
        XCTAssertEqual(SellyGreeting.firstOptions(date(2026, 12, 7, 9), name: "Swanny", calendar: calendar), ["Happy Monday 💪"])
        XCTAssertEqual(SellyGreeting.firstOptions(date(2026, 12, 9, 9), name: "", calendar: calendar),
                       ["Good morning ☕", "Rise and shine ☀️"])                   // no name -> no {name} lines
        XCTAssertTrue(SellyGreeting.firstOptions(date(2026, 12, 9, 23), name: "Swanny", calendar: calendar)
            .contains("Night owl mode 🦉"))
        XCTAssertTrue(SellyGreeting.secondOptions(date(2026, 12, 9, 23), calendar: calendar).contains("Quick edit before bed?"))
        XCTAssertTrue(SellyGreeting.secondOptions(date(2026, 12, 11, 12), calendar: calendar)
            .contains("Let's get your weekend videos ready"))                        // Friday
    }

    func testGreetingNeverRepeatsTheLastOneAndFillsTheName() {
        let now = date(2026, 12, 9, 9)
        let first = SellyGreeting.lines(now: now, name: "Swanny", firstTime: false, last: nil, calendar: calendar, pick: { _ in 0 })
        XCTAssertEqual(first.first, "Morning, Swanny ✌️")
        let next = SellyGreeting.lines(now: now, name: "Swanny", firstTime: false, last: first, calendar: calendar, pick: { _ in 0 })
        XCTAssertNotEqual(next, first)
        let hello = SellyGreeting.lines(now: now, name: "Swanny", firstTime: true, last: nil, calendar: calendar)
        XCTAssertEqual(hello.first, "Hi, I'm Selly 👋")
        let es = SellyGreeting.lines(now: now, name: "Swanny", firstTime: false, last: nil, calendar: calendar,
                                     translate: { L10nES.table[$0] ?? $0 }, pick: { _ in 0 })
        XCTAssertEqual(es.first, "Buenos días, Swanny ✌️")
        // never a sales promise
        let all = SellyGreeting.anyDay + SellyGreeting.secondOptions(date(2026, 11, 27, 9), calendar: calendar)
        XCTAssertFalse(all.contains { $0.lowercased().contains("sell more") })
    }
}

final class NavV3Tests: XCTestCase {
    /// Nav v3 (PO 13 Dec, "exactooo"): the fading backdrop is the default; the deep one stays for the chat.
    func testFadeIsTheDefaultBackdrop() {
        XCTAssertEqual(String(describing: HomeV2Backdrop().style), "fade")
        XCTAssertEqual(String(describing: HomeV2Backdrop(style: .deep).style), "deep")
        XCTAssertFalse(SellyGreetingView(name: "").onLight)
    }
}

final class NavV5Tests: XCTestCase {
    /// Nav v5 (PO 13 Dec, Figma 3267:2 / 3267:133): the greeting measured from ChatGPT, readable on the blue.
    func testGreetingLikeChatGPT() {
        XCTAssertEqual(SellyGreetingView.size, 20)
        XCTAssertEqual(SellyGreetingView.lineGap + 24, 29)
        XCTAssertEqual(SellyGreetingView.secondColor, 0xBFC6EE)
    }
}

final class DomeBackdropTests: XCTestCase {
    /// 14 Dec (PO): the fade is ChatGPT's dome (solid blue, then a smooth edge to white), in her blue.
    func testDomeFadesSmoothlyToWhite() {
        let edge = HomeV2Backdrop.domeEdge
        XCTAssertEqual(edge.first?.opacity, 1)
        XCTAssertEqual(edge.last?.opacity, 0)
        XCTAssertEqual(edge.last?.location, 1)
        for (a, b) in zip(edge, edge.dropFirst()) {
            XCTAssertLessThanOrEqual(b.opacity, a.opacity)
            XCTAssertGreaterThan(b.location, a.location)
        }
        XCTAssertEqual(HomeV2Backdrop.domeStops.count, edge.count)
    }
}
