import XCTest

/// PO 22 Dec: taps every tool of the editor (sample cut, no server) and checks that something opens.
final class EditorTapsUITests: XCTestCase {
    private var app: XCUIApplication!
    private var step = 0
    private var bad: [String] = []
    private func el(_ id: String) -> XCUIElement { app.descendants(matching: .any).matching(identifier: id).firstMatch }
    private func shot(_ n: String) {
        step += 1
        let dir = ProcessInfo.processInfo.environment["TAPS_OUT"] ?? NSTemporaryDirectory()
        try? XCUIScreen.main.screenshot().pngRepresentation.write(to: URL(fileURLWithPath: dir).appendingPathComponent(String(format: "%02d_%@.png", step, n)))
    }
    private func check(_ ok: Bool, _ n: String) { print("TAPS \(ok ? "PASS" : "FAIL") \(n)"); if !ok { bad.append(n) } }
    private func open(_ screen: String) {
        app = XCUIApplication(); let stuck = screen.hasSuffix("_stuck"); app.launchArguments = ["-CutSellScreen", stuck ? String(screen.dropLast(6)) : screen] + (stuck ? ["-CutSellEditorStuck"] : []); app.launch()
        if screen.hasSuffix("_pushed") { let b = el("openHeavy"); _ = b.waitForExistence(timeout: 40); b.tap() }
        _ = el("tool_split").waitForExistence(timeout: 40); sleep(3)
    }
    private func tapTool(_ n: String) {
        let e = el("tool_\(n)")
        let w = app.frame.width
        for _ in 0..<4 where e.frame.maxX > w || e.frame.minX < 0 {
            let y = (el("tool_split").frame.midY) / app.frame.height
            let a = app.coordinate(withNormalizedOffset: CGVector(dx: 0.85, dy: y)), b = app.coordinate(withNormalizedOffset: CGVector(dx: 0.2, dy: y))
            a.press(forDuration: 0.05, thenDragTo: b); sleep(1)
        }
        print("TAPS tool \(n) frame=\(e.frame)")
        // a real touch at its place (not an accessibility activation)
        app.coordinate(withNormalizedOffset: CGVector(dx: e.frame.midX / w, dy: e.frame.midY / app.frame.height)).tap()
        sleep(2); shot(n)
    }
    /// Home v3: New video opens the sheet with the three cards; the ✕ (tap outside) closes it.
    func home() {
        app = XCUIApplication(); app.launchArguments = ["-CutSellScreen", "home_v2"]; app.launch()
        let new = el("homeNewVideo"); check(new.waitForExistence(timeout: 40), "home newVideo button"); sleep(2); shot("home")
        new.tap(); check(el("newVideo_oneClip").waitForExistence(timeout: 5), "home sheet opens"); sleep(1); shot("home_sheet")
        check(el("newVideo_manyClips").isHittable && el("newVideo_broll").isHittable, "home three cards")
        el("newVideo_broll").tap(); sleep(1); check(!el("newVideo_oneClip").exists, "home card closes the sheet")
        for id in ["homeEditMyself", "homeAskSelly", "homeProfile", "tab_edits", "tab_plan", "tab_tools"] { check(el(id).isHittable, "home \(id)") }
    }
    func testTools() {
        continueAfterFailure = true

        let screens = (ProcessInfo.processInfo.environment["TAPS_SCREEN"] ?? "").split(separator: " ").map(String.init)
        for screen in screens {
            open(screen); shot("start_\(screen)")
            print("TAPS ids", app.buttons.allElementsBoundByIndex.map(\.identifier).filter { $0.hasPrefix("tool") || $0.hasPrefix("row") })
            tapTool("adjust"); check(el("adjustPanel").exists, "\(screen) adjust")
            open(screen); tapTool("edit"); check(el("toolBack").exists, "\(screen) edit")
            open(screen); tapTool("greenScreen"); check(el("greenScreenPanel").exists || !el("tool_adjust").isHittable || app.staticTexts["Green screen"].exists, "\(screen) greenScreen")
            open(screen); tapTool("style")
            open(screen); tapTool("captions"); check(!el("tool_split").exists, "\(screen) captions")
            open(screen); let v = el("rowVideoSound"); let before = v.value as? String
            if v.exists { v.tap() }; sleep(2); shot("sound")
            check((el("rowVideoSound").value as? String) != before, "\(screen) sound \(before ?? "nil")")
        }
        XCTAssertTrue(bad.isEmpty, bad.joined(separator: ","))
    }
}
