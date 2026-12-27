import XCTest
@testable import CutSell

/// 27 Dec: a tap whose change is not drawn puts the editor's screen in again; one that is drawn does not.
@MainActor
final class EditorPartsTests: XCTestCase {
    private func pause() async { try? await Task.sleep(nanoseconds: 400_000_000) }

    func testAChangeNotDrawnAsksForTheScreenAgain() async {
        let parts = EditorParts(patience: 0.05)
        var asked = 0
        // The new screen sets something while it opens, as the editor does.
        parts.onStuck = { asked += 1; parts.ui.toast = nil }
        parts.ui.toolMenu = .sound
        for _ in 0..<20 where asked == 0 { await pause() }      // a slow CI Mac
        XCTAssertEqual(asked, 1, "state \(UIApplication.shared.applicationState.rawValue) changes \(parts.changes)")
        await pause()
        XCTAssertEqual(asked, 1, "once per change, never in a loop")
    }

    func testAChangeDrawnAsksForNothing() async {
        let parts = EditorParts(patience: 0.05)
        var asked = 0
        parts.onStuck = { asked += 1 }
        parts.ui.card = .background
        parts.drew()
        await pause()
        XCTAssertEqual(asked, 0)
    }

    func testNothingWhileAnotherScreenIsOver() async {
        let parts = EditorParts(patience: 0.05)
        var asked = 0
        parts.onStuck = { asked += 1 }
        parts.ui.showExport = true
        await pause()
        XCTAssertEqual(asked, 0)
    }
}
