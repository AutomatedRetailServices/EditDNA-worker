import AVFoundation
import XCTest
@testable import CutSell

/// PO 28 Dec (build 179): "si pongo el video en mute los audios añadidos no se escuchan". What the preview and the export
/// really mix: a voice, a music file and nothing else, with the video's own sound on, off, and off clip by clip.
@MainActor
final class MutedVideoSoundTests: XCTestCase {
    override func setUp() {
        super.setUp()
        executionTimeAllowance = 240            // GitHub's slow Macs take 20 s just to make the test video
    }

    private func tone(_ seconds: Double) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("added-\(UUID().uuidString).m4a")
        let settings: [String: Any] = [AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 44_100.0, AVNumberOfChannelsKey: 1]
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 1))
        let count = Int(seconds * 44_100)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
        buffer.frameLength = AVAudioFrameCount(count)
        for i in 0..<count { buffer.floatChannelData![0][i] = 0.3 * sinf(Float(i) * 2 * .pi * 660 / 44_100) }
        let file = try AVAudioFile(forWriting: url, settings: settings)
        try file.write(from: buffer)
        return url
    }

    private func model(video: URL, voice: URL, kind: String, volume: Double, clipsMuted: Bool, voiceSeconds: Double,
                       user: String = "u") -> DraftEditorViewModel {
        let id = "mute-\(UUID().uuidString.prefix(8))"
        let assetID = "asset-\(id)"
        VoiceOverStore.save(voice, assetID: assetID)
        let base = LocalDraft.snapshot(projectID: id, userID: "u", uri: "s3://none/\(id).mov", file: video, duration: 4)
        var draft = base.draft.objectValue!
        let whole = draft["selected"]!.arrayValue![0].objectValue!
        draft["selected"] = .array([(0.0, 2.0), (2.0, 4.0)].enumerated().map { i, part in
            var clip = whole
            clip["clip_id"] = .string("c\(i)"); clip["start"] = .number(part.0); clip["end"] = .number(part.1)
            clip["audio_muted"] = .bool(clipsMuted)
            return .object(clip)
        })
        if volume != 1 { draft["video_volume"] = .number(volume) }
        draft["audio_clips"] = .array([.object([
            "audio_id": .string("a1"), "kind": .string(kind), "asset_id": .string(assetID),
            "start": .number(0), "source_in": .number(0), "source_out": .number(voiceSeconds), "volume": .number(1),
        ])])
        let model = DraftEditorViewModel(project: Project(projectID: id, userID: "u", title: "t", state: "draft_ready", latestJobID: nil,
                                                          sourceCount: 1, updatedAt: nil),
                                         session: CutSellSession(userID: user, accessToken: "none"))
        model.snapshot = DraftSnapshot(projectID: id, userID: "u", revision: 1, draft: .object(draft), sources: base.sources)
        return model
    }

    /// The same volumes without the meter taps: reading a mix with a tap offline never finishes on the simulator. What goes
    /// through the taps is checked by really playing (PlaybackMeter).
    private func volumesOnly(_ mix: AVAudioMix?) -> AVAudioMix? {
        guard let copy = mix?.mutableCopy() as? AVMutableAudioMix else { return nil }
        copy.inputParameters = copy.inputParameters.map { input in
            guard let plain = input.mutableCopy() as? AVMutableAudioMixInputParameters else { return input }
            plain.audioTapProcessor = nil
            return plain
        }
        return copy
    }

    func testAddedAudioIsHeardWithTheVideoMuted() async throws {
        let video = try await SyntheticVideo.make(seconds: 4)
        for (kind, volume, clipsMuted, seconds) in [("voice", 1.0, false, 3.0), ("voice", 0, false, 3), ("voice", 0, false, 9),
                                                    ("music", 0, false, 3), ("voice", 1, true, 3), ("music", 1, true, 3)] {
            let name = "\(kind) video=\(volume) clipsMuted=\(clipsMuted) \(seconds)s"
            let model = model(video: video, voice: try tone(seconds), kind: kind, volume: volume, clipsMuted: clipsMuted, voiceSeconds: seconds)
            XCTAssertEqual(model.previewVoices.count, 1, name)
            let playback = DraftPlaybackController()
            await playback.rebuild(from: model)
            let item = try XCTUnwrap(playback.player.currentItem, name)
            let heard = await MixSelfTest.loudness(of: item.asset, mix: volumesOnly(item.audioMix))
            XCTAssertGreaterThanOrEqual(heard.count, 3, name)
            XCTAssertGreaterThan(heard.dropFirst().first ?? -120, -30, "preview: \(name) \(heard)")
            if volume == 0 || clipsMuted, seconds < 4 { XCTAssertLessThan(heard[3], -60, "the video is off: \(name) \(heard)") }

            let source = try XCTUnwrap(model.selectedClips.first?["source_asset_id"]?.stringValue)
            let export = try await ExportTimeline.build(model: model, assets: [source: AVURLAsset(url: video)])
            let exported = await MixSelfTest.loudness(of: export.composition, mix: export.audioMix)
            XCTAssertGreaterThan(exported.dropFirst().first ?? -120, -30, "export: \(name) \(exported)")

            // Really playing: the level that goes through the player (when this machine has a sound output).
            playback.togglePlayback()
            try await Task.sleep(nanoseconds: 1_500_000_000)
            playback.pause()
            let played = PlaybackMeter.shared.heard()
            print("MUTED-TEST \(name) preview=\(heard) export=\(exported) playing=\(played)")
            if let level = played["a1"] { XCTAssertGreaterThan(level, -30, "playing: \(name)") }
        }
    }

    /// The tap she makes: added first, then the video's sound off and on with the speaker button.
    func testTheSpeakerButtonOnlyTouchesTheVideo() async throws {
        let video = try await SyntheticVideo.make(seconds: 4)
        // "sample": the edit stays (with no server the save fails and the tap is taken back; a slow Mac saw that).
        let model = model(video: video, voice: try tone(3), kind: "voice", volume: 1, clipsMuted: false, voiceSeconds: 3, user: "sample")
        let playback = DraftPlaybackController()
        await playback.rebuild(from: model)
        for off in [true, false, true] {
            XCTAssertEqual(model.toggleVideoSound(), off)
            XCTAssertEqual(model.previewVoices.first?.volume, 1)
            await playback.rebuild(from: model)
            let item = try XCTUnwrap(playback.player.currentItem)
            let heard = await MixSelfTest.loudness(of: item.asset, mix: volumesOnly(item.audioMix))
            XCTAssertGreaterThan(heard.dropFirst().first ?? -120, -30, "off=\(off) \(heard)")
        }
    }

    /// After recording over the silent video the player has its sound back.
    func testRecordingLeavesThePlayerWithSound() async throws {
        let video = try await SyntheticVideo.make(seconds: 4)
        let model = model(video: video, voice: try tone(3), kind: "voice", volume: 0, clipsMuted: false, voiceSeconds: 3)
        let playback = DraftPlaybackController()
        await playback.rebuild(from: model)
        playback.playSilently(from: 0)
        XCTAssertTrue(playback.player.isMuted)
        await playback.rebuild(from: model)
        playback.stopSilentPlay()
        XCTAssertFalse(playback.player.isMuted)
        playback.playSilently(from: 9)              // more voice than video
        playback.stopSilentPlay()
        XCTAssertFalse(playback.player.isMuted)
    }
}
