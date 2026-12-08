import UIKit
import XCTest
@testable import CutSell

/// 6 Dec 2026 (PO): Green screen mode -- the background picked before the video travels with the project.
final class GreenScreenFlowTests: XCTestCase {
    func testDraftValueMatchesWhatTheServerAccepts() {
        let colour = GreenScreenChoice.Pick(kind: "color", file: nil, color: "1B46FA", name: "Blue")
        XCTAssertEqual(GreenScreenChoice.draftValue(colour), .object(["kind": .string("color"), "color": .string("1B46FA")]))
        let photo = GreenScreenChoice.Pick(kind: "photo", file: "bg_x.jpg", color: nil, name: "Photo 1")
        XCTAssertNil(GreenScreenChoice.draftValue(photo), "a photo needs its uploaded uri")
        XCTAssertNil(GreenScreenChoice.draftValue(photo, uri: "s3://m/overlay-assets/u/p/x.png"), "the server takes .jpg only")
        XCTAssertEqual(GreenScreenChoice.draftValue(photo, uri: "s3://m/overlay-assets/u/p/x.jpg")?["kind"]?.stringValue, "photo")
    }

    func testPhotoIsSavedAsJpgAndPendingIsPerProject() async throws {
        let image = UIGraphicsImageRenderer(size: CGSize(width: 3000, height: 1500)).image { ctx in
            UIColor.orange.setFill(); ctx.fill(CGRect(x: 0, y: 0, width: 3000, height: 1500))
        }
        let png = try XCTUnwrap(image.pngData())
        let added = await GreenScreenChoice.addPhoto(png, name: "Beach")
        let pick = try XCTUnwrap(added)
        let url = try XCTUnwrap(pick.localURL)
        XCTAssertTrue(url.lastPathComponent.hasSuffix(".jpg"))
        let saved = try XCTUnwrap(UIImage(contentsOfFile: url.path))
        XCTAssertLessThanOrEqual(max(saved.size.width, saved.size.height) * saved.scale, 1920)
        XCTAssertEqual(GreenScreenChoice.library.first, pick)

        GreenScreenChoice.place(projectID: "p-test", pick: pick)
        GreenScreenChoice.place(projectID: "p-none", pick: nil)
        XCTAssertEqual(GreenScreenChoice.pending["p-test"], pick)
        XCTAssertNil(GreenScreenChoice.pending["p-none"])
        GreenScreenChoice.pending["p-test"] = nil
        try? FileManager.default.removeItem(at: url)
    }

    @MainActor
    func testChoosingAnotherModeForgetsTheBackground() {
        GreenScreenChoice.current = GreenScreenChoice.Pick(kind: "color", file: nil, color: "FFFFFF", name: "White")
        CreateMenuState.shared.mode = .greenScreen
        XCTAssertNotNil(GreenScreenChoice.current)
        CreateMenuState.shared.mode = .create
        XCTAssertNil(GreenScreenChoice.current)
        XCTAssertNil(CreateJob(mode: .single, source: .library([]), style: StyleChoice()).greenScreen)
    }
}
