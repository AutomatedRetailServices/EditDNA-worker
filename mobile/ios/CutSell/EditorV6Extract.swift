import AVFoundation
import Foundation

// MARK: - Extract (Editor v6.1, PO 19 Dec 2026, like CutAI's "Extract")
//
// The video's own sound, as the edit plays it (its cuts, its speed, a muted clip silent), becomes one clip on the
// sounds row, and the video's own sound is turned off -- so the sound can be moved, trimmed, split or turned down
// on its own. Made on this iPhone from the copy kept here (or the uploaded one); nothing is paid for.

enum VideoSoundExtractor {
    enum Failure: LocalizedError {
        case noSound
        case failed(String)
        var errorDescription: String? {
            switch self {
            case .noSound: return "This video has no sound to extract."
            case .failed(let detail): return "The sound couldn't be extracted (\(detail))."
            }
        }
    }

    /// The windows of the edit, in order: which source, from where to where, at which speed, silent or not.
    struct Window: Equatable {
        let sourceID: String
        let start: Double
        let end: Double
        let speed: Double
        let muted: Bool
        var played: Double { max(0, end - start) / speed }
    }

    static func windows(_ clips: [[String: JSONValue]]) -> [Window] {
        clips.compactMap { clip in
            guard let id = clip["source_asset_id"]?.stringValue else { return nil }
            let start = max(0, clip["start"]?.doubleValue ?? 0)
            let end = max(start, clip["end"]?.doubleValue ?? start)
            guard end - start >= 0.05 else { return nil }
            return Window(sourceID: id, start: start, end: end, speed: ClipSpeed.of(clip),
                          muted: clip["audio_muted"]?.boolValue ?? false)
        }
    }

    /// Writes the edit's own sound to an .m4a and returns it.
    @MainActor
    static func extract(model: DraftEditorViewModel) async throws -> URL {
        let parts = windows(model.selectedClips)
        guard !parts.isEmpty else { throw Failure.noSound }
        var assets: [String: AVAsset] = [:]
        for id in Set(parts.map(\.sourceID)) {
            guard let uri = DeviceExport.uri(of: id, in: model) else { continue }
            if let local = DeviceExport.localFile(forURI: uri) {
                assets[id] = AVURLAsset(url: local)
            } else if let remote = DeviceExport.playbackURL(of: id, in: model) {
                let (temp, _) = try await URLSession.shared.download(from: remote)
                let kept = FileManager.default.temporaryDirectory.appendingPathComponent("cutsell-x-\(UUID().uuidString).mp4")
                try? FileManager.default.moveItem(at: temp, to: kept)
                assets[id] = AVURLAsset(url: kept)
            }
        }
        let composition = AVMutableComposition()
        guard let track = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            throw Failure.failed("no track")
        }
        var cursor = CMTime.zero
        var heard = false
        for part in parts {
            let range = CMTimeRange(start: CMTime(seconds: part.start, preferredTimescale: 600),
                                    duration: CMTime(seconds: part.end - part.start, preferredTimescale: 600))
            let played = CMTime(seconds: part.played, preferredTimescale: 600)
            if !part.muted, let asset = assets[part.sourceID],
               let sound = try? await asset.loadTracks(withMediaType: .audio).first,
               (try? track.insertTimeRange(range, of: sound, at: cursor)) != nil {
                heard = true
                if part.speed != 1 { track.scaleTimeRange(CMTimeRange(start: cursor, duration: range.duration), toDuration: played) }
            } else {
                track.insertEmptyTimeRange(CMTimeRange(start: cursor, duration: played))
            }
            cursor = CMTimeAdd(cursor, played)
        }
        guard heard else { throw Failure.noSound }
        guard let session = AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetAppleM4A) else {
            throw Failure.failed("no exporter")
        }
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("cutsell-sound-\(UUID().uuidString).m4a")
        session.outputURL = out
        session.outputFileType = .m4a
        session.audioTimePitchAlgorithm = .spectral
        await session.export()
        guard session.status == .completed else {
            throw Failure.failed(session.error?.localizedDescription ?? "export")
        }
        return out
    }
}
