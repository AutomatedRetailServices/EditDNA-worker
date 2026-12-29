import AVFoundation
import XCTest
@testable import CutSell

/// Voiceover, part 1 (PO 28 Dec): several clips open in the editor in her order; she records over them.
final class VoiceoverTests: XCTestCase {
    private func base() -> DraftSnapshot {
        LocalDraft.snapshot(projectID: "p1", userID: "u1", uri: "s3://b/u1/p1/a.mov", file: URL(fileURLWithPath: "/tmp/a.mov"), duration: 18)
    }

    @MainActor private func opened() -> DraftSnapshot {
        LocalDraft.adding([("broll_b", "s3://b/u1/p1/b.mov", "b.mov", 9), ("broll_c", "s3://b/u1/p1/c.mov", "c.mov", 12.5)], to: base())
    }

    @MainActor func testClipsKeepHerOrderAndTheirWholeLength() {
        let clips = opened().draft["selected"]!.arrayValue!.compactMap(\.objectValue)
        XCTAssertEqual(clips.map { $0["clip_id"]!.stringValue! }, ["clone-001", "broll_b", "broll_c"])
        XCTAssertEqual(clips.map { $0["end"]!.doubleValue! }, [18, 9, 12.5])
        XCTAssertEqual(DraftEditorViewModel.cutLength(clips), 39.5)
        XCTAssertEqual(opened().draft["video_volume"]?.doubleValue, 0, "only her voice is heard")
        let sources = opened().draft["broll_sources"]!.arrayValue!.compactMap(\.objectValue)
        XCTAssertEqual(sources.map { $0["uri"]!.stringValue! }, ["s3://b/u1/p1/b.mov", "s3://b/u1/p1/c.mov"])
    }

    /// The server only knows the first clip: the others must still be there after saving, also when she edited nothing.
    @MainActor func testEveryClipReachesTheServersDraft() {
        let server = LocalDraft.snapshot(projectID: "p1", userID: "u1", uri: "s3://b/u1/p1/a.mov", file: URL(fileURLWithPath: "/tmp/a.mov"), duration: 17.9).draft
        let out = LocalDraft.merge(local: opened().draft, base: base().draft, server: server)
        let clips = out["selected"]!.arrayValue!.compactMap(\.objectValue)
        XCTAssertEqual(clips.map { $0["end"]!.doubleValue! }, [17.9, 9, 12.5])
        XCTAssertEqual(out["broll_sources"]?.arrayValue?.count, 2)
        XCTAssertEqual(out["video_volume"]?.doubleValue, 0)
    }

    func testSellysAnswerKeepsWhatSheDidToEachClip() {
        let selected: [JSONValue] = [
            .object(["clip_id": .string("a"), "start": .number(0), "end": .number(20), "mirror": .bool(true), "speed": .number(2)]),
            .object(["clip_id": .string("b"), "start": .number(1), "end": .number(9)]),
        ]
        let answer = JSONValue.object(["pieces": .array([
            .object(["clip_id": .string("b"), "start": .number(5), "end": .number(8)]),
            .object(["clip_id": .string("a"), "start": .number(1), "end": .number(4)]),
            .object(["clip_id": .string("a"), "start": .number(9), "end": .number(12)]),
            .object(["clip_id": .string("a"), "start": .number(9), "end": .number(9)]),      // empty: ignored
        ])])
        let pieces = VoiceoverPiece.list(answer)
        XCTAssertEqual(pieces.count, 3)
        let out = VoiceoverPiece.apply(pieces, to: selected)!.compactMap(\.objectValue)
        XCTAssertEqual(out.map { $0["clip_id"]!.stringValue! }, ["b", "a", "a_vo2"])
        XCTAssertEqual(out.map { $0["start"]!.doubleValue! }, [5, 1, 9])
        XCTAssertEqual(out[2]["mirror"]?.boolValue, true)
        XCTAssertNil(out[1]["speed"])
        XCTAssertNil(VoiceoverPiece.apply([VoiceoverPiece(clipID: "gone", start: 0, end: 1)], to: selected))
        XCTAssertNil(VoiceoverPiece.apply([], to: selected))
    }

    func testSellySaysWhenThereWasNothingToCut() {
        let selected: [JSONValue] = [.object(["clip_id": .string("a"), "start": .number(0), "end": .number(4)]),
                                     .object(["clip_id": .string("b"), "start": .number(1), "end": .number(6)])]
        let whole = [VoiceoverPiece(clipID: "a", start: 0, end: 4), VoiceoverPiece(clipID: "b", start: 1, end: 6.004)]
        XCTAssertTrue(VoiceoverPiece.same(VoiceoverPiece.apply(whole, to: selected)!, selected))
        let shorter = [VoiceoverPiece(clipID: "a", start: 0, end: 4), VoiceoverPiece(clipID: "b", start: 1, end: 5)]
        XCTAssertFalse(VoiceoverPiece.same(VoiceoverPiece.apply(shorter, to: selected)!, selected))
        XCTAssertNotNil(L10nES.table[VoiceoverOutcome.unchanged.message])
    }

    func testMissingVideo() {
        XCTAssertEqual(VoiceoverMath.missing(voiceEnd: 54, cut: 46), 8)
        XCTAssertEqual(VoiceoverMath.missing(voiceEnd: 46.6, cut: 46), 1)
        XCTAssertNil(VoiceoverMath.missing(voiceEnd: 46.4, cut: 46))
        XCTAssertNil(VoiceoverMath.missing(voiceEnd: 20, cut: 46))
        XCTAssertEqual(VoiceoverMath.missingText(1), "You need 1 more second")
        XCTAssertEqual(VoiceoverMath.missingText(8), "You need 8 more seconds")
    }

    func testProgressCountsEveryClip() {
        XCTAssertEqual(LocalFirst.whole([100, 300], sent: 0, part: 0.5), 0.125, accuracy: 0.0001)
        XCTAssertEqual(LocalFirst.whole([100, 300], sent: 1, part: 1), 1, accuracy: 0.0001)
        XCTAssertEqual(LocalFirst.whole([100], sent: 0, part: 0.4), 0.4, accuracy: 0.0001)
        XCTAssertEqual(LocalFirst.whole([], sent: 0, part: 1), 0)
    }

    func testOnlyVoiceoverProjectsShowIt() {
        let id = "test-\(UUID().uuidString)"
        XCTAssertFalse(VoiceoverProjects.contains(id))
        VoiceoverProjects.add(id)
        XCTAssertTrue(VoiceoverProjects.contains(id))
    }

    func testTexts() {
        XCTAssertEqual(VoiceoverMath.nextTitle(0), "Next")
        XCTAssertEqual(VoiceoverMath.nextTitle(4), "Next · 4 clips")
        for text in ["Add your voice", "Tap a video to use its sound", "Taking its sound…", "Use only audio you own or have rights to.", VoiceFromVideo.failed, "Add a clip", "Tap your clips in the order you want.", "You need {} more seconds", "Choose your clips"] {
            XCTAssertNotNil(L10nES.table[text], text)
        }
    }

    // MARK: Her voice from a video or a file

    /// Two seconds of a 220 Hz tone (or of silence).
    private func sound(_ level: Float, name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(name)-\(UUID().uuidString).wav")
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 1))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 88_200))
        buffer.frameLength = 88_200
        for i in 0..<88_200 { buffer.floatChannelData![0][i] = level * sinf(Float(i) * 2 * .pi * 220 / 44_100) }
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        try file.write(from: buffer)
        return url
    }

    func testTheSoundIsTakenAndASilentVideoSaysSo() async throws {
        let voice = try await VoiceFromVideo.sound(of: sound(0.5, name: "tone"))
        XCTAssertEqual(voice.pathExtension, "m4a")
        let seconds = await PendingVoiceOverStore.duration(of: voice)
        XCTAssertEqual(seconds, 2, accuracy: 0.15)
        do {
            _ = try await VoiceFromVideo.sound(of: sound(0, name: "silence"))
            XCTFail("a silent video gave a voice")
        } catch VoiceFromVideo.Failure.noSound {}
    }

    func testAnAudioFileBecomesAnM4a() async throws {
        let made = await MusicImport.m4a(from: try sound(0.5, name: "file"))
        let voice = try XCTUnwrap(made)
        XCTAssertEqual(voice.pathExtension, "m4a")
        let seconds = await PendingVoiceOverStore.duration(of: voice)
        XCTAssertEqual(seconds, 2, accuracy: 0.15)
    }

    func testTheThreePlacesHaveSpanish() {
        XCTAssertEqual(VoiceSource.allCases.map(\.title), ["Record now", "From a video", "Audio file"])
        for source in VoiceSource.allCases {
            XCTAssertNotNil(L10nES.table[source.title], source.title)
            XCTAssertNotNil(L10nES.table[source.detail], source.detail)
        }
    }
}
