import XCTest
import SwiftUI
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

    /// 22 Dec (PO, Home v3): Home · Videos · Plan · Tools; exactly one is lit on every screen.
    func testBarLightsTheRightButton() {
        func lit(_ current: MainTab, _ mode: Bool = false) -> [MainTab] {
            MainTab.barTabs.filter { CSTabBar.lit($0, current: current, modeChosen: mode) }
        }
        XCTAssertEqual(lit(.create), [.home])
        XCTAssertEqual(lit(.create, true), [.tools])        // a tool picked from Tools
        XCTAssertEqual(lit(.match, true), [.home])          // Selly opens from Home
        XCTAssertEqual(lit(.edits), [.edits])
        XCTAssertEqual(lit(.plan), [.plan])
        XCTAssertEqual(lit(.batch), [.batch])
        for tab in [MainTab.shopBoard, .you, .tools] { XCTAssertEqual(lit(tab), [.tools], "\(tab)") }
        XCTAssertEqual(MainTab.barTabs.map(CSTabBar.title), ["Home", "Edits", "Batch", "Plan", "Tools"])
    }

    func testAllToolsKeepsEveryFunction() {
        let modes = Set(AllToolsView.Tool.allCases.compactMap(\.mode))
        XCTAssertEqual(modes, Set(CreateWithMode.allCases).subtracting([.salesMix, .clon, .voiceover]))   // off: Sales Mix (PO 24 Dec), Voiceover (PO 27 Dec)
        XCTAssertEqual(AllToolsView.Tool.cleanCut.tag, "START HERE")
        XCTAssertFalse(AllToolsView.Tool.allCases.contains { $0.tag == "SOON" }, "nothing unfinished is shown (App Review 2.1)")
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

final class NavV7Tests: XCTestCase {
    private let ny = TimeZone(identifier: "America/New_York")!

    private func date(_ text: String) -> Date {
        let f = ISO8601DateFormatter(); f.timeZone = ny
        return f.date(from: text)!
    }

    /// 15 Dec (PO): dark from sunset to sunrise. New York on 15 Dec: sunrise ~7:12, sunset ~16:29.
    func testSunTimesNewYork() {
        let place = SunClock.coordinates(for: ny)
        let (rise, set) = SunClock.sunTimes(on: date("2026-12-15T12:00:00-05:00"), latitude: place.lat, longitude: place.lon, zone: ny)!
        var c = Calendar(identifier: .gregorian); c.timeZone = ny
        XCTAssertEqual(c.component(.hour, from: rise), 7)
        XCTAssertEqual(c.component(.hour, from: set), 16)
        XCTAssertEqual(Double(c.component(.minute, from: set)), 29, accuracy: 2)
    }

    func testNightFollowsTheSun() {
        XCTAssertFalse(SunClock.isNight(at: date("2026-12-15T12:00:00-05:00"), in: ny))
        XCTAssertTrue(SunClock.isNight(at: date("2026-12-15T17:00:00-05:00"), in: ny))   // after the 16:29 sunset
        XCTAssertTrue(SunClock.isNight(at: date("2026-12-15T06:30:00-05:00"), in: ny))   // before the 7:12 sunrise
        XCTAssertFalse(SunClock.isNight(at: date("2026-06-15T19:30:00-04:00"), in: ny))  // summer: still light at 7:30 pm
    }

    func testUnknownZoneUsesItsOffset() {
        let zone = TimeZone(secondsFromGMT: -5 * 3600)!
        XCTAssertEqual(SunClock.coordinates(for: zone).lon, -75, accuracy: 0.01)
    }

    /// Figma 3271:2: the cart's wheels at 55.2 % of the screen, 62 % of its width, the face in the middle.
    func testCartPlacement() {
        let size = CGSize(width: 402, height: 874)
        let box = SellyPlacement<EmptyView, EmptyView>.cartFrame(in: size)
        let wheels = box.minY + box.height * 830 / 1280
        XCTAssertEqual(wheels, 0.552 * 874, accuracy: 0.5)
        XCTAssertEqual(box.width * 440 / 720, 0.62 * 402, accuracy: 0.5)
        let faceX = box.midX + 0.06 * 0.62 * 402
        XCTAssertEqual(faceX, 201, accuracy: 0.5)
        XCTAssertEqual(SellyPlacement<EmptyView, EmptyView>.greetingLine1, 0.649)
    }

    func testCartChainAndBubble() {
        XCTAssertEqual(CartShow.chain, ["selly_cart3.mp4", "selly_cart4.mp4", "selly_cart2.mp4"])
        XCTAssertEqual(CartShow.greeting(name: "Swanny"), L10n.tr("Hey") + " Swanny!")
        XCTAssertEqual(CartShow.greeting(name: ""), L10n.tr("Hi, I'm Selly 👋"))
    }

    func testNightBarOnlyOnTheBlueScreens() {
        XCTAssertFalse(CSTabBar.dark(current: .create, night: true))      // Home v3 is always light
        XCTAssertTrue(CSTabBar.dark(current: .match, night: true))
        XCTAssertFalse(CSTabBar.dark(current: .edits, night: true))
        XCTAssertFalse(CSTabBar.dark(current: .create, night: false))
    }

    func testNightDomeGoesToBlack() {
        XCTAssertEqual(HomeV2Backdrop.nightEdge.first?.color, 0x152047)
        XCTAssertEqual(HomeV2Backdrop.nightEdge.last?.color, 0x050406)
        for (a, b) in zip(HomeV2Backdrop.nightEdge, HomeV2Backdrop.nightEdge.dropFirst()) { XCTAssertLessThanOrEqual(a.location, b.location) }
    }
}

final class HomeShowTests: XCTestCase {
    /// 16 Dec (PO): pinta la pantalla → etiqueta → historia de compras → flotando (stays).
    func testOrder() {
        XCTAssertEqual(HomeShow.files, ["home_show_1_paint.mp4", "home_show_2_tag.mp4", "home_show_3_shopping.mp4", "home_show_4_float.mp4"])
    }
    /// Day is the left half, night the right half.
    func testHalves() {
        let size = CGSize(width: 1080, height: 1170)
        XCTAssertEqual(HomeShow.half(night: false, size: size), CGRect(x: 0, y: 0, width: 540, height: 1170))
        XCTAssertEqual(HomeShow.half(night: true, size: size), CGRect(x: 540, y: 0, width: 540, height: 1170))
    }
    /// v3 (17 Dec): tag, shopping without the selfie, Dot-style loop last.
    func testV3Files() {
        XCTAssertEqual(HomeShow.v3Files, ["home3_1_tag.mp4", "home3_2_shopping.mp4", "home3_3_dot4k.mp4"])
        XCTAssertEqual(HomeShow.nightName("home3_3_dot.mp4"), "home3_3_dot_night.mp4")
    }
    /// v2: one full-size file for day and one for night, same order.
    func testDayNightFiles() {
        XCTAssertEqual(HomeShow.files(night: false), ["home_show_1_paint_day.mp4", "home_show_2_tag_day.mp4", "home_show_3_shopping_day.mp4", "home_show_4_float_day.mp4"])
        XCTAssertEqual(HomeShow.files(night: true), ["home_show_1_paint_night.mp4", "home_show_2_tag_night.mp4", "home_show_3_shopping_night.mp4", "home_show_4_float_night.mp4"])
    }
}

final class NavV8Tests: XCTestCase {
    /// 16 Dec (PO, Figma 3274:2): every tool has its colour icon; the search finds by name.
    func testToolsHaveIconsAndSearch() {
        for tool in AllToolsView.Tool.allCases { XCTAssertNotNil(UIImage(named: tool.icon), tool.icon) }
        XCTAssertEqual(AllToolsView.matching("").count, AllToolsView.Tool.allCases.count)
        XCTAssertEqual(AllToolsView.matching("roll"), [.broll])
        XCTAssertTrue(AllToolsView.matching("shop").contains(.shopBoard))
    }

    /// Create with: the same plain cards, Clean Cut first, an icon for every mode (no robot pictures).
    func testCreateWithOrderAndIcons() {
        XCTAssertEqual(CreateWithMenu.order.first, .create)
        XCTAssertEqual(Set(CreateWithMenu.order), Set(CreateWithMode.allCases).subtracting([.salesMix, .clon]))   // off, PO 24 Dec
        for mode in CreateWithMode.allCases { XCTAssertNotNil(UIImage(named: mode.toolIcon), mode.toolIcon) }
    }
}
