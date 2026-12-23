import SwiftUI
import UIKit
import XCTest
@testable import CutSell

/// The create-video flow v6 (PO 23 Dec): one gallery, "Your video", the cutting screen.
final class FlowV6Tests: XCTestCase {
    private func clip(_ id: String, broll: Bool = false, seconds: Double = 10) -> YourClip {
        YourClip(id: id, source: .sample(0), isBroll: broll, duration: seconds)
    }
    private func video(_ name: String, broll: Bool = false) -> LocalVideo {
        var v = LocalVideo(url: URL(fileURLWithPath: "/tmp/\(name).mov"), name: name, duration: 5, contentType: "video/quicktime")
        v.isBroll = broll
        return v
    }

    func testSubtitles() {
        XCTAssertEqual(YourVideoRules.subtitle([clip("a")]), "1 clip · 0:10")
        XCTAssertEqual(YourVideoRules.subtitle([clip("a"), clip("b", seconds: 35)]), "2 clips · 0:45")
        XCTAssertEqual(YourVideoRules.subtitle([clip("a"), clip("b", broll: true), clip("c", broll: true)]), "1 talking · 2 B-roll")
    }

    func testGalleryLines() {
        XCTAssertEqual(YourVideoRules.galleryTitle(talking: 1, broll: 0), "1 clip selected")
        XCTAssertEqual(YourVideoRules.galleryTitle(talking: 3, broll: 0), "3 clips selected")
        XCTAssertEqual(YourVideoRules.galleryTitle(talking: 1, broll: 3), "1 talking · 3 B-roll")
    }

    /// Moving or removing a shot never touches the talking clips' places.
    func testShotsChangeOnlyAmongThemselves() {
        let all = [clip("s1", broll: true), clip("t1"), clip("s2", broll: true), clip("t2"), clip("s3", broll: true)]
        let shots = all.filter(\.isBroll)
        let moved = YourVideoRules.moved(shots, from: "s3", to: "s1")
        XCTAssertEqual(moved.map(\.id), ["s3", "s1", "s2"])
        XCTAssertEqual(YourVideoRules.replacingShots(all, with: moved).map(\.id), ["s3", "t1", "s1", "t2", "s2"])
        XCTAssertEqual(YourVideoRules.replacingShots(all, with: [shots[0]]).map(\.id), ["s1", "t1", "t2"])
        XCTAssertEqual(YourVideoRules.moved(shots, from: "x", to: "s1").map(\.id), ["s1", "s2", "s3"])
    }

    /// From the gallery: voice first, the shots numbered in her order; nothing changes without B-roll.
    @MainActor
    func testGalleryBrollGoesLikeTheCameras() {
        var loud = video("b2", broll: true); loud.keepsSound = true
        let out = CreateFlowView.withBroll([video("b1", broll: true), video("t"), loud], keepOrder: true)
        XCTAssertEqual(out.map(\.name), ["t", "b1", "b2"])
        XCTAssertTrue(out[0].isPrimaryVoice)
        XCTAssertEqual(out[2].clipTags[ClipMark.orderKey], "2")
        XCTAssertTrue(out[2].keepsSound)
        let plain = CreateFlowView.withBroll([video("a"), video("b")], keepOrder: true)
        XCTAssertEqual(plain.map(\.name), ["a", "b"])
        XCTAssertFalse(plain[0].isPrimaryVoice)
    }

    func testWhichGalleriesAreTheFlow() {
        XCTAssertTrue(GalleryRoute(mode: .single, kind: .oneClip).isFlow)
        XCTAssertTrue(GalleryRoute(mode: .combine, kind: .manyClips).isFlow)
        XCTAssertFalse(GalleryRoute(mode: .bulk).isFlow)
        XCTAssertFalse(GalleryRoute(mode: .single, planAfter: true).isFlow)
        XCTAssertFalse(GalleryRoute(mode: .single, editMyself: true).isFlow)
    }

    func testCuttingWords() {
        let up = CutTracker.Stage(step: 1, title: "Uploading your video", percent: 30)
        let cut = CutTracker.Stage(step: 5, title: "Cutting your video…", percent: 60)
        XCTAssertEqual(SellyCuttingView.subtitle(stage: up, cutting: true, queued: false, uploading: true), "Uploading your video")
        XCTAssertEqual(SellyCuttingView.subtitle(stage: cut, cutting: true, queued: false, uploading: false), "Removing mistakes and silences")
        XCTAssertEqual(SellyCuttingView.title(cutting: false, queued: false), "Getting your video ready")
    }

    /// The %, the bar and the button fit under Selly on every iPhone, and her head stays under the title.
    func testCuttingFitsEveryIPhone() {
        for size in [CGSize(width: 375, height: 667), .init(width: 375, height: 812), .init(width: 390, height: 844),
                     .init(width: 402, height: 874), .init(width: 440, height: 956)] {
            let clip = SellyCuttingView.clip(in: size), scale = size.width / 1080
            XCTAssertLessThanOrEqual(clip.minY + HomeV3Layout.clipFloor * scale + 330, size.height + 0.5, "\(size)")
            XCTAssertGreaterThanOrEqual(clip.minY + HomeV3Layout.clipHead * scale, 85, "\(size)")
        }
    }

    @MainActor
    func testYourVideoFitsTheSmallestIPhone() {
        for count in [1, 4, 15] {
            let clips = (0..<count).map { clip("c\($0)", broll: $0 > 0) }
            let host = UIHostingController(rootView: YourVideoView(clips: .constant(clips), keepOrder: .constant(true), corner: .add,
                                                                   onBack: {}, onCorner: {}, onCreate: { _ in }))
            let screen = CGSize(width: 375, height: 667)
            XCTAssertLessThanOrEqual(host.sizeThatFits(in: screen).height, screen.height + 0.5)
        }
    }

    func testSpanish() {
        for text in ["Selly is cutting your video", "Removing mistakes and silences", "Create video", "Talking", "Tap more to join them",
                     "In the order you tap", "You can leave. We will tell you when it is ready.", "{} talking · {} B-roll", "None"] {
            XCTAssertNotNil(L10nES.table[text], "missing Spanish for \(text)")
        }
    }
}
