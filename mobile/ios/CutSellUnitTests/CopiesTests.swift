import XCTest
@testable import CutSell

/// Duplícate con Selly (PO 10 Dec): who speaks when, and every copy drawn over the room.
final class CopiesTests: XCTestCase {
    private func scene(_ speakers: [(Double, Int)], copies: Int = 2) -> CopiesScene {
        CopiesScene(copies: (0..<copies).map { _ in CopiesScene.Copy(person: PersonPlacement(), idle: nil) },
                    speakers: speakers.map { (start: $0.0, copy: $0.1) })
    }

    func testTheCopySpeakingFollowsTheClips() {
        let s = scene([(0, 0), (3.5, 1), (7, 0)])
        XCTAssertEqual(s.speaker(at: 0), 0)
        XCTAssertEqual(s.speaker(at: 3.49), 0)
        XCTAssertEqual(s.speaker(at: 3.5), 1)
        XCTAssertEqual(s.speaker(at: 6.9), 1)
        XCTAssertEqual(s.speaker(at: 12), 0)
    }

    func testAnUnknownCopyNumberStaysInsideTheRoom() {
        let s = scene([(0, 5)])
        XCTAssertEqual(s.speaker(at: 1), 1)
        XCTAssertEqual(scene([(0, -2)]).speaker(at: 1), 0)
    }

    func testMatchKnowsWhenSheAsksToBeDuplicated() {
        for text in ["Duplicate me like the reference", "duplícame", "pon dos copias mías", "two of me talking to each other"] {
            XCTAssertTrue(DuplicateHint.asks(text), text)
        }
        XCTAssertFalse(DuplicateHint.asks("make the captions bigger"))
    }
}
