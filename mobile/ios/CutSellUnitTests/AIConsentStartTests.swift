import XCTest
@testable import CutSell

final class AIConsentStartTests: XCTestCase {
    func testAskedOnceWhenEntering() {
        XCTAssertTrue(AIConsentCenter.asksAtStart(agreed: false, askedBefore: false, environment: [:]))
        XCTAssertFalse(AIConsentCenter.asksAtStart(agreed: true, askedBefore: false, environment: [:]))
        XCTAssertFalse(AIConsentCenter.asksAtStart(agreed: false, askedBefore: true, environment: [:]), "Not now: asked again only when creating")
    }

    func testProbesSkipIt() {
        XCTAssertFalse(AIConsentCenter.asksAtStart(agreed: false, askedBefore: false, environment: ["CUTSELL_X": "1"]))
        XCTAssertTrue(AIConsentCenter.asksAtStart(agreed: true, askedBefore: true, environment: ["CUTSELL_CONSENT_START": "1"]))
    }

    /// "Not now" must never count as permission: a cut still has to ask.
    @MainActor func testNotNowIsNotPermission() {
        let defaults = UserDefaults.standard
        let before = defaults.object(forKey: AIConsentCenter.key)
        defer { defaults.set(before, forKey: AIConsentCenter.key) }
        defaults.removeObject(forKey: AIConsentCenter.key)
        AIConsentCenter.shared.answer(false)
        XCTAssertFalse(AIConsentCenter.shared.agreed)
        XCTAssertFalse(AIConsentCenter.shared.startPending)
    }
}
