import XCTest
@testable import CutSell

/// PO 3 Dec 2026: Typing 2, 3 and 4 join the Audio panel; each switches to its long file past 3 s.
final class SfxTypingTests: XCTestCase {
    func testFourTypingSoundsEachWithItsLongFile() {
        let ids = SfxLibrary.buttons.map(\.id)
        XCTAssertEqual(Array(ids.suffix(4)), ["typing", "typing2", "typing3", "typing4"])
        XCTAssertEqual(SfxLibrary.longID(of: "typing3"), "typing3_long")
        XCTAssertEqual(SfxLibrary.longID(of: "typing4_long"), "typing4_long")
        XCTAssertNil(SfxLibrary.longID(of: "tap"))
        XCTAssertEqual(SfxLibrary.shortID(ofLong: "typing2_long"), "typing2")
        XCTAssertEqual(SfxLibrary.name(of: "typing2_long"), "Typing 2")
        XCTAssertEqual(SfxLibrary.duration(of: "typing4_long"), 6.5)
        XCTAssertEqual(Set(SfxLibrary.allIDs).count, 12)
    }
}
