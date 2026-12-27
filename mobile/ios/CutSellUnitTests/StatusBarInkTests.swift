import XCTest
@testable import CutSell

final class StatusBarInkTests: XCTestCase {
    /// The white clock is only for Home at night: never over Plan, Edits or Tools.
    func testWhiteClockOnlyOnHome() {
        XCTAssertTrue(StatusBarInk.light(wanted: true, homeShown: true))
        XCTAssertFalse(StatusBarInk.light(wanted: true, homeShown: false))
        XCTAssertFalse(StatusBarInk.light(wanted: false, homeShown: true))
    }
}
