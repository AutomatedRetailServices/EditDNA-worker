import SwiftUI
import AVKit
import AVFoundation

struct DraftPlaybackView: View {
    @ObservedObject var model: DraftEditorViewModel
    /// While the Captions panel is open the caption on the video can be
    /// tapped (the clip it belongs to is handed back to fix its words),
    /// dragged and pinched (position and size for the whole video).
    var onCaptionTap: ((String) -> Void)? = nil
    @StateObject private var playback = DraftPlaybackController()

    var body: some View {
        VStack(spacing: 10) {
            VideoPlayer(player: playback.player)
                .aspectRatio(9.0 / 16.0, contentMode: .fit)
                .frame(maxHeight: 430)
                .overlay {
                    if model.captionsEnabled {
                        // Captions as the export will burn them in. The export
                        // fits every video into a 9:16 frame and places captions
                        // on that frame, which is exactly this 9:16 box.
                        let cue = playback.captionCue(at: playback.currentTime)
                        CaptionOverlayView(
                            cue: cue,
                            time: playback.currentTime,
                            preset: model.captionPreset,
                            fontKey: model.captionDrawFont,
                            x: model.captionX,
                            y: model.captionY,
                            scale: model.captionScale,
                            style: model.captionStyle,
                            animation: model.captionAnimation,
                            editing: editing(for: cue)
                        )
                    }
                }
                .background(.black, in: RoundedRectangle(cornerRadius: 16))
                .clipShape(RoundedRectangle(cornerRadius: 16))

            HStack(spacing: 12) {
                Button {
                    playback.togglePlayback()
                } label: {
                    Image(systemName: playback.isPlaying ? "pause.fill" : "play.fill")
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.borderedProminent)
                .disabled(!playback.isReady)

                Slider(
                    value: Binding(
                        get: { playback.currentTime },
                        set: { playback.seek(to: $0) }
                    ),
                    in: 0...max(0.01, playback.duration)
                )
                .disabled(!playback.isReady)

                Text(L10n.tr("\(time(playback.currentTime)) / \(time(playback.duration))"))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .frame(minWidth: 84, alignment: .trailing)
            }

            if playback.isBuilding {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(L10n.tr("Preparing preview…"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } else if let message = playback.message {
                Text(L10n.tr(message))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal)
        .onChange(of: playback.currentTime) { _, time in
            if abs(model.playheadTime - time) >= 0.1 || time == 0 { model.playheadTime = time }
        }
        .task(id: model.snapshot?.revision) {
            await playback.rebuild(from: model)
        }
        .onDisappear { playback.pause() }
    }

    @MainActor
    private func editing(for cue: CaptionPreviewCue?) -> CaptionEditing? {
        guard let onCaptionTap, let cue else { return nil }
        let controller = playback
        let draft = model
        // Moving and resizing only exist for the short timed captions; the
        // server draws a whole-clip caption in a fixed place.
        let movable = cue.isTimed
        return CaptionEditing(
            onTap: {
                controller.pause()
                onCaptionTap(cue.clipID)
            },
            onBegin: { controller.pause() },
            onLayoutChange: { x, y, scale in
                guard movable else { return }
                draft.applyCaptionSettings(x: x, y: y, scale: scale)
            }
        )
    }

    private func time(_ seconds: Double) -> String {
        let value = max(0, Int(seconds.rounded(.down)))
        return String(format: "%d:%02d", value / 60, value % 60)
    }
}

@MainActor
final class DraftPlaybackController: ObservableObject {
    @Published private(set) var player = AVPlayer()
    #if DEBUG
    /// `-CutSellMixTest`: the loudness (dBFS) of each second of the preview's mix, for the probe.
    @Published var mixTestLoudness = ""
    #endif
    @Published private(set) var isPlaying = false
    @Published private(set) var isBuilding = false
    @Published private(set) var isReady = false
    @Published private(set) var currentTime = 0.0
    @Published private(set) var duration = 0.0
    @Published private(set) var message: String?
    /// Captions of the whole preview, in timeline order (`CaptionPreviewRules`).
    @Published private(set) var captionCues: [CaptionPreviewCue] = []

    private var timeObserver: Any?
    /// Where each clip sits on the preview timeline (same order and same
    /// skipped clips as the composition built below).
    private var clipWindows: [CaptionClipWindow] = []
    private var compositionSignature: String?
    private var compositionBuiltAt: Date?
    /// How long the video links of the current composition can be trusted.
    private var compositionReuseSec = 0.0

    private var endObserver: NSObjectProtocol?
    /// Playing when a rebuild started (a rebuild replaced by a newer one hands this on).
    private var resumeAfterBuild = false

    init() {
        CaptionFontLoader.registerIfNeeded()
        installTimeObserver()
        endObserver = NotificationCenter.default.addObserver(
            forName: AVPlayerItem.didPlayToEndTimeNotification, object: nil, queue: .main
        ) { [weak self] note in
            Task { @MainActor in
                guard let self, (note.object as? AVPlayerItem) === self.player.currentItem else { return }
                self.stopAtEnd()
            }
        }
    }

    func captionCue(at time: Double) -> CaptionPreviewCue? {
        captionCues.first { time >= $0.start && time < $0.end }
    }

    /// Clip under the playhead, if any.
    func clipID(at time: Double) -> String? {
        clipWindows.first { time >= $0.timelineStart && time < $0.timelineStart + $0.duration }?.clipID
    }

    private func refreshCaptionCues(from model: DraftEditorViewModel) {
        captionCues = CaptionPreviewRules.cues(
            clips: model.selectedClips,
            windows: clipWindows,
            engine: model.draftEngine,
            maxWords: model.captionWordsAtATime
        )
    }

    /// Everything the picture and sound of the preview depend on. A change
    /// that leaves this untouched (caption style, typeface, text, position)
    /// keeps the player where it is instead of rebuilding it from zero.
    private static func signature(for model: DraftEditorViewModel, sourceURLs: [String: URL]) -> String {
        var parts: [String] = []
        for clip in model.selectedClips {
            let clipID: String = clip["clip_id"]?.stringValue ?? ""
            let sourceID: String = clip["source_asset_id"]?.stringValue ?? ""
            let start: Double = clip["start"]?.doubleValue ?? 0
            let end: Double = clip["end"]?.doubleValue ?? 0
            let muted: Bool = clip["audio_muted"]?.boolValue ?? false
            let volume: Double = clip["audio_volume"]?.doubleValue ?? 1
            let playable: Bool = sourceURLs[sourceID] != nil
            let speed: Double = ClipSpeed.of(clip)
            parts.append("\(clipID)|\(sourceID)|\(start)|\(end)|\(muted)|\(volume)|\(playable)|\(speed)")
        }
        for voice in model.previewVoices {
            parts.append("vo|\(voice.key)|\(voice.start)|\(voice.sourceIn)|\(voice.sourceOut)|\(voice.volume)|\(voice.ducksVideo)|\(voice.url.lastPathComponent)")
        }
        // Build 17: Clean up (which clips play a cleaned copy that is ready) and the whole video's volume.
        for clip in model.selectedClips where model.clipPlaysCleaned(clip) {
            let source = clip["source_asset_id"]?.stringValue ?? ""
            let ready = CleanAudioCenter.shared.localURL(.source(source), project: model.project) != nil
            parts.append("clean|\(clip["clip_id"]?.stringValue ?? "")|\(ready)")
        }
        parts.append("master|\(model.masterVolume)|\(model.masterMuted)")
        // Mi kit colour filter: which one, and whether its table is on this iPhone yet.
        if let uri = model.colorFilterURI { parts.append("lut|\(uri)|\(ColorFilterStore.shared.cube(for: uri) != nil)") }
        if !model.colorAdjust.isNeutral { parts.append("grade|\(model.colorAdjust.signature)") }
        if let bg = model.displayDraft?["background"]?.objectValue {      // green screen (and whether its photo is here)
            let uri = bg["uri"]?.stringValue ?? ""
            parts.append("bg|\(bg["color"]?.stringValue ?? "")|\(uri)|\(BackgroundStore.shared.image(for: uri) != nil)")
        }
        let crosses = (model.displayDraft?["transitions"]?.arrayValue ?? []).compactMap(\.objectValue)
            .filter { MatchMotor.crossStyles.contains($0["style"]?.stringValue ?? "") }
            .map { "\($0["after_clip_id"]?.stringValue ?? "")|\($0["style"]?.stringValue ?? "")|\($0["duration"]?.doubleValue ?? 0)" }
        if !crosses.isEmpty { parts.append("cross|" + crosses.joined(separator: ",")) }
        for overlay in model.overlaysOnScreen where overlay.kind == .video && !overlay.style.muted {
            parts.append("ova|\(overlay.id)|\(overlay.start)|\(overlay.end)|\(overlay.sourceStart)|\(overlay.style.volume)")
        }
        parts.append("vovol|\(model.voiceOverVolume)|vv|\(model.videoVolume)")
        return parts.joined(separator: ";")
    }

    /// Video links are signed and expire; reuse a composition only for half
    /// of the shortest lifetime the server announced (5 minutes if unknown).
    private static func reuseWindow(for snapshot: DraftSnapshot?) -> Double {
        var shortest: Double?
        for source in snapshot?.sources ?? [] {
            guard let seconds = source["playback_expires_in"]?.doubleValue, seconds > 0 else { continue }
            shortest = min(shortest ?? seconds, seconds)
        }
        return (shortest ?? 600) / 2
    }

    /// One opened video per source, reused by every rebuild while its link is still valid, so an
    /// edit does not reopen every clip over the network (it used to, once per clip, one by one).
    private struct LoadedSource {
        /// Kept alive with its tracks: a track whose asset is gone cannot be inserted (black preview).
        let asset: AVURLAsset
        let video: AVAssetTrack
        let audio: AVAssetTrack?
        let transform: CGAffineTransform
        let naturalSize: CGSize
        let openedAt: Date
    }
    private var sourceCache: [String: LoadedSource] = [:]
    /// Cleaned copies used by the current composition (kept alive with it).
    private var retainedCleanAssets: [AVURLAsset] = []

    private func loadSources(_ urls: [String: URL], needed: Set<String>, validFor: Double) async -> [String: LoadedSource] {
        var result: [String: LoadedSource] = [:]
        var missing: [String: URL] = [:]
        for id in needed {
            let wanted = urls[id]
            let reusable: Bool = {
                guard let hit = sourceCache[id] else { return false }
                if hit.asset.url.isFileURL { return hit.asset.url == wanted }        // local copy: never expires
                if wanted?.isFileURL == true { return false }                       // a local copy is ready now
                return Date().timeIntervalSince(hit.openedAt) < validFor            // signed link still valid
            }()
            if reusable, let hit = sourceCache[id] { result[id] = hit }
            else if let url = urls[id] { missing[id] = url }
        }
        await withTaskGroup(of: (String, LoadedSource?).self) { group in
            for (id, url) in missing {
                group.addTask {
                    let asset = AVURLAsset(url: url)
                    guard let video = try? await asset.loadTracks(withMediaType: .video).first else { return (id, nil) }
                    let audio = try? await asset.loadTracks(withMediaType: .audio).first
                    let transform = (try? await video.load(.preferredTransform)) ?? .identity
                    let natural = (try? await video.load(.naturalSize)) ?? .zero
                    return (id, LoadedSource(asset: asset, video: video, audio: audio, transform: transform,
                                             naturalSize: natural, openedAt: Date()))
                }
            }
            for await (id, loaded) in group {
                if let loaded { result[id] = loaded; sourceCache[id] = loaded }
            }
        }
        return result
    }

    /// Each rebuild's number: a newer one makes an older one (still waiting on a file or the
    /// network) stop before it replaces the player -- otherwise the older mix could win and play
    /// without the sound just added, or with the video's sound back on (build 17 on a real iPhone).
    private var buildGeneration = 0
    /// Audio files (voices, sounds, overlay videos) used by the current composition. They must stay
    /// alive: a track whose asset is gone is not inserted (try? hid it), and an optimized build frees
    /// a temporary asset at once -- the sounds were silent on the iPhone while the Debug Simulator
    /// build still played them.
    private var audioAssetCache: [String: AVURLAsset] = [:]

    /// The same opened file for the same file version (a voice recorded again at the same place is
    /// a new version: its modification date changes).
    private func audioAsset(for url: URL, used: inout Set<String>) -> AVURLAsset {
        let modified = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate] as? Date)?
            .timeIntervalSince1970 ?? 0
        let key = "\(url.path)|\(modified)"
        #if DEBUG
        // Build 18 probe only: build 17's way (a temporary asset nobody keeps), to show the difference
        // in an optimized build.
        if ProcessInfo.processInfo.environment["CUTSELL_PROBE_TEMP_ASSET"] == "1" { return AVURLAsset(url: url) }
        #endif
        used.insert(key)
        if let hit = audioAssetCache[key] { return hit }
        let asset = AVURLAsset(url: url)
        audioAssetCache[key] = asset
        return asset
    }

    /// One sound / voice / overlay sound put on its own track, where the timeline says, cut to what
    /// its file really holds (an AAC file can be a few ms shorter than the length the draft gives).
    private func insertAudio(_ url: URL, from sourceIn: Double, to sourceOut: Double, at start: Double, cutEnd: Double,
                             composition: AVMutableComposition, entry: inout EditorMixEntry,
                             used: inout Set<String>) async -> AVMutableCompositionTrack? {
        let asset = audioAsset(for: url, used: &used)
        guard let source = try? await asset.loadTracks(withMediaType: .audio).first else {
            entry.problem = "no sound in the file"
            return nil
        }
        let range = (try? await source.load(.timeRange)) ?? CMTimeRange(start: .zero, duration: .zero)
        entry.fileSeconds = CMTimeGetSeconds(range.duration)
        let fileStart = max(0, CMTimeGetSeconds(range.start))
        let fileEnd = CMTimeGetSeconds(range.end)
        let from = max(sourceIn, fileStart)
        let to = min(sourceOut, fileEnd)
        let at = start + (from - sourceIn)
        let length = min(to - from, cutEnd - at)
        guard length > 0.02 else {
            entry.problem = at >= cutEnd ? "after the end of the cut" : "empty range"
            return nil
        }
        guard let track = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            entry.problem = "no track"
            return nil
        }
        do {
            try track.insertTimeRange(CMTimeRange(start: CMTime(seconds: from, preferredTimescale: 44_100),
                                                  duration: CMTime(seconds: length, preferredTimescale: 44_100)),
                                      of: source, at: CMTime(seconds: at, preferredTimescale: 44_100))
        } catch {
            entry.problem = "insert failed (\((error as NSError).code))"
            composition.removeTrack(track)
            CutSellDiagnostics.log("preview_audio_insert_failed", ["kind": entry.kind.rawValue, "code": String((error as NSError).code)])
            return nil
        }
        // What the composition really holds (not what was asked).
        entry.insertedSeconds = track.segments.filter { !$0.isEmpty }.reduce(0) { $0 + CMTimeGetSeconds($1.timeMapping.target.duration) }
        return track
    }

    func rebuild(from model: DraftEditorViewModel) async {
        if let uri = model.colorFilterURI, ColorFilterStore.shared.cube(for: uri) == nil, let link = model.colorFilterLink {
            await ColorFilterStore.shared.load(uri: uri, from: link)
        }
        await model.loadKitCaptionFont()                  // her Mi kit caption font, before the captions are drawn
        await model.loadGreenScreen()                     // her background photo (green screen)
        EditorDiagnostics.shared.keyframeCount = model.transformKeyframes.count
        EditorDiagnostics.shared.aiKeyframeCount = model.transformKeyframes.filter(\.isAI).count
        let sourceURLs = sourceURLCatalog(sources: model.allSources)
        let signature = Self.signature(for: model, sourceURLs: sourceURLs)
        if isReady, !isBuilding, signature == compositionSignature, let builtAt = compositionBuiltAt,
           Date().timeIntervalSince(builtAt) < compositionReuseSec {
            refreshCaptionCues(from: model)
            showPlacements(from: model)
            return
        }
        buildGeneration += 1
        let generation = buildGeneration
        func superseded() -> Bool { generation != buildGeneration }
        let resumeAt = currentTime
        let wasPlaying = isPlaying || resumeAfterBuild
        resumeAfterBuild = wasPlaying
        compositionSignature = nil
        pause()
        isBuilding = true
        message = nil
        defer { if !superseded() { isBuilding = false; resumeAfterBuild = false } }

        guard !model.selectedClips.isEmpty else {
            player.replaceCurrentItem(with: nil)
            isReady = false
            message = "No selected clips to preview."
            return
        }

        do {
            let composition = AVMutableComposition()
            guard let videoCompositionTrack = composition.addMutableTrack(
                withMediaType: .video,
                preferredTrackID: kCMPersistentTrackID_Invalid
            ) else {
                throw DraftPlaybackError.compositionTrackUnavailable
            }
            // The video's own sound and the voice-over are separate tracks, each with its volume.
            let audioCompositionTrack = composition.addMutableTrack(
                withMediaType: .audio,
                preferredTrackID: kCMPersistentTrackID_Invalid
            )
            let audioParameters = audioCompositionTrack.map { AVMutableAudioMixInputParameters(track: $0) }
            var mixInputs: [AVMutableAudioMixInputParameters] = []

            let needed = Set(model.selectedClips.compactMap { $0["source_asset_id"]?.stringValue })
            let sources = await loadSources(sourceURLs, needed: needed, validFor: Self.reuseWindow(for: model.snapshot))
            if superseded() { return }

            var cursor = CMTime.zero
            var insertedVideo = false
            var setVideoTransform = false
            var windows: [CaptionClipWindow] = []
            /// Each clip's place and its own source's turn (PO 19 Nov: clips from a video filmed the other way showed
            /// sideways: the one track carried the first source's turn for every clip).
            var turns: [PreviewOrientation.Segment] = []
            /// The video's own sound per clip on the played timeline: (start, end, volume).
            var baseLevels: [(start: Double, end: Double, level: Double)] = []
            let master = model.masterMuted ? 0 : model.masterVolume
            let videoGain = max(0, min(2, model.videoVolume)) * master
            /// Cleaned copies of the sources (Clean up voice), opened once per rebuild.
            var cleanTracks: [String: AVAssetTrack] = [:]
            var cleanAssets: [AVURLAsset] = []

            for (clipIndex, clip) in model.selectedClips.enumerated() {
                guard let sourceID = clip["source_asset_id"]?.stringValue,
                      let source = sources[sourceID] else {
                    continue
                }
                let startSeconds = max(0, clip["start"]?.doubleValue ?? 0)
                let endSeconds = max(startSeconds, clip["end"]?.doubleValue ?? startSeconds)
                let clipDuration = endSeconds - startSeconds
                guard clipDuration >= 0.05 else { continue }

                let start = CMTime(seconds: startSeconds, preferredTimescale: 600)
                let durationTime = CMTime(seconds: clipDuration, preferredTimescale: 600)
                let range = CMTimeRange(start: start, duration: durationTime)
                // Speed: the clip plays (end - start) / speed seconds, like the export.
                let speed = ClipSpeed.of(clip)
                let played = CMTime(seconds: clipDuration / speed, preferredTimescale: 600)
                try videoCompositionTrack.insertTimeRange(range, of: source.video, at: cursor)
                insertedVideo = true
                turns.append(PreviewOrientation.Segment(start: cursor, transform: source.transform, naturalSize: source.naturalSize))

                windows.append(CaptionClipWindow(
                    clipIndex: clipIndex,
                    clipID: clip["clip_id"]?.stringValue ?? "",
                    timelineStart: CMTimeGetSeconds(cursor),
                    duration: clipDuration / speed,
                    speed: speed
                ))

                if !setVideoTransform {
                    videoCompositionTrack.preferredTransform = source.transform
                    setVideoTransform = true
                }

                if let audioCompositionTrack {
                    var sound = source.audio
                    if model.clipPlaysCleaned(clip),
                       let cleanURL = CleanAudioCenter.shared.localURL(.source(sourceID), project: model.project) {
                        if cleanTracks[sourceID] == nil {
                            let asset = AVURLAsset(url: cleanURL)
                            cleanAssets.append(asset)   // a track whose asset is gone can't be inserted
                            cleanTracks[sourceID] = try? await asset.loadTracks(withMediaType: .audio).first
                            if superseded() { return }
                        }
                        sound = cleanTracks[sourceID] ?? sound
                    }
                    if let sound { try audioCompositionTrack.insertTimeRange(range, of: sound, at: cursor) }
                }
                if speed != 1 {
                    composition.scaleTimeRange(CMTimeRange(start: cursor, duration: durationTime), toDuration: played)
                }
                let muted = clip["audio_muted"]?.boolValue ?? false
                let level = max(0, min(2, clip["audio_volume"]?.doubleValue ?? 1)) * videoGain
                baseLevels.append((CMTimeGetSeconds(cursor), CMTimeGetSeconds(cursor) + clipDuration / speed, muted ? 0 : level))
                cursor = CMTimeAdd(cursor, played)
            }

            guard insertedVideo, CMTimeGetSeconds(cursor) > 0 else {
                player.replaceCurrentItem(with: nil)
                isReady = false
                message = "Preview video is temporarily unavailable."
                CutSellDiagnostics.log("playback_failed", ["reason": "no_playable_clips"])
                return
            }
            let cutSeconds = CMTimeGetSeconds(cursor)
            // The video's own sound: each clip's volume, lowered (-12 dB, short ramps) while a
            // voice-over with "Lower video sound" plays -- the same as the export.
            if let audioParameters {
                let ducks = model.previewVoices.filter(\.ducksVideo).map { ($0.start, $0.start + ($0.sourceOut - $0.sourceIn)) }
                // Above 100 % (up to 200 %, like the export) the extra gain comes from a tap on the track.
                let peak = baseLevels.map(\.level).max() ?? 1
                let tapGain = max(1, peak)
                if tapGain > 1.001, let tap = AudioGainTap.make(gain: tapGain) { audioParameters.audioTapProcessor = tap }
                let clips = baseLevels.map { (start: $0.start, end: $0.end, volume: Float($0.level / tapGain)) }
                Self.applyBaseVolumes(audioParameters, clips: clips, ducks: ducks)
                mixInputs.append(audioParameters)
            }

            // Voices, music and CutSell sounds: each on its own track, where the timeline says. A
            // sound's file must be on this iPhone (SfxLibrary); when it arrives the preview rebuilds.
            var usedAudio: Set<String> = []
            var report = EditorMixReport()
            PlaybackMeter.shared.reset()
            var measured: [(index: Int, track: AVMutableCompositionTrack, start: Double, length: Double, volume: Double)] = []
            for placement in model.previewVoices {
                let effective = max(0, min(2, placement.volume)) * master
                var entry = EditorMixEntry(id: placement.key, kind: EditorMixEntry.Kind(rawValue: placement.kind) ?? .voice,
                                           label: placement.label, start: placement.start,
                                           length: max(0, placement.sourceOut - placement.sourceIn),
                                           fileOnPhone: FileManager.default.fileExists(atPath: placement.url.path),
                                           fileSeconds: nil, insertedSeconds: 0, volume: effective)
                let track = await insertAudio(placement.url, from: placement.sourceIn, to: placement.sourceOut, at: placement.start,
                                              cutEnd: cutSeconds, composition: composition, entry: &entry, used: &usedAudio)
                if superseded() { return }
                if let track {
                    let parameters = AVMutableAudioMixInputParameters(track: track)
                    AudioGainTap.apply(effective, to: parameters, meter: placement.key)
                    mixInputs.append(parameters)
                    measured.append((report.entries.count, track, entry.start, entry.insertedSeconds, effective))
                }
                report.entries.append(entry)
            }
            // Sounds on the timeline whose file is not on this iPhone yet (shown in Diagnostics).
            for clip in model.soundClips where clip.sfxID.flatMap({ SfxLibrary.localURL($0) }) == nil {
                report.entries.append(EditorMixEntry(id: clip.id, kind: .sound, label: SfxLibrary.name(of: clip.sfxID ?? ""),
                                                     start: clip.start, length: clip.length, fileOnPhone: false, fileSeconds: nil,
                                                     insertedSeconds: 0, volume: clip.muted ? 0 : clip.volume,
                                                     problem: "waiting for the download"))
            }

            // Video overlays with their sound on.
            for overlay in model.overlaysOnScreen where overlay.kind == .video && !overlay.style.muted {
                guard let url = overlay.url, url.isFileURL else { continue }
                let effective = max(0, min(2, overlay.style.volume)) * master
                var entry = EditorMixEntry(id: overlay.id, kind: .overlay, label: "Video overlay", start: overlay.start,
                                           length: overlay.end - overlay.start, fileOnPhone: true, fileSeconds: nil,
                                           insertedSeconds: 0, volume: effective)
                let track = await insertAudio(url, from: overlay.sourceStart, to: overlay.sourceStart + (overlay.end - overlay.start),
                                              at: overlay.start, cutEnd: cutSeconds, composition: composition, entry: &entry,
                                              used: &usedAudio)
                if superseded() { return }
                if let track {
                    let parameters = AVMutableAudioMixInputParameters(track: track)
                    AudioGainTap.apply(effective, to: parameters)
                    mixInputs.append(parameters)
                }
            }

            // The preview is the CUT: nothing past its last clip (a source track can run longer than
            // the ranges taken from it; the build-11 preview kept playing ~19 s of the original).
            let cutEnd = cursor
            if composition.duration > cutEnd {
                composition.removeTimeRange(CMTimeRange(start: cutEnd, end: composition.duration))
            }
            // Green screen v3 (8 Dec): her background (a photo, a colour or a video in a loop) and where she is.
            var look = (model.hasGreenScreen || model.hasCopies) ? await model.greenScreenLook() : nil
            look?.live = GreenScreenLive.editor
            showPlacements(from: model)
            if superseded() { return }
            if let soundFile = model.greenScreenSoundFile,
               let track = await GreenScreenSound.insert(soundFile, into: composition, length: CMTimeGetSeconds(cutEnd)) {
                if superseded() { return }
                let parameters = AVMutableAudioMixInputParameters(track: track)
                parameters.setVolume(GreenScreenSound.level * Float(master), at: .zero)
                mixInputs.append(parameters)
            }
            let item = AVPlayerItem(asset: composition)
            // Two-shot transitions (crossfade, wipes, slides): a second track with the other part's frames, blended
            // like the export (ExportFrameRenderer / MatchMotor.crossFrame).
            let crossCuts = MatchMotor.crossCuts(model.displayDraft?["transitions"]?.arrayValue?.compactMap(\.objectValue) ?? [],
                                                 cuts: windows.map { ($0.clipID, $0.timelineStart, $0.timelineStart + $0.duration) })
            var crossComposition: AVVideoComposition?
            if !crossCuts.isEmpty, turns.count == windows.count,
               let crossTrack = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid) {
                var crosses: [ExportCross] = []
                for cross in crossCuts {
                    let wa = windows[cross.afterIndex], wb = windows[cross.afterIndex + 1]
                    let clipA = model.selectedClips[wa.clipIndex], clipB = model.selectedClips[wb.clipIndex]
                    guard let a = clipA["source_asset_id"]?.stringValue.flatMap({ sources[$0] }),
                          let b = clipB["source_asset_id"]?.stringValue.flatMap({ sources[$0] }) else { continue }
                    let aEnd = clipA["end"]?.doubleValue ?? 0, bStart = clipB["start"]?.doubleValue ?? 0
                    let lead = min(cross.half * wb.speed, bStart)
                    if lead > 0.01 {
                        let at = CMTime(seconds: cross.cut - lead / wb.speed, preferredTimescale: 600)
                        let range = CMTimeRange(start: CMTime(seconds: bStart - lead, preferredTimescale: 600),
                                                duration: CMTime(seconds: lead, preferredTimescale: 600))
                        if (try? crossTrack.insertTimeRange(range, of: b.video, at: at)) != nil, wb.speed != 1 {
                            crossTrack.scaleTimeRange(CMTimeRange(start: at, duration: range.duration),
                                                      toDuration: CMTime(seconds: lead / wb.speed, preferredTimescale: 600))
                        }
                    }
                    let aSourceEnd = CMTimeGetSeconds((try? await a.video.load(.timeRange))?.end ?? .zero)
                    let tail = min(cross.half * wa.speed, max(0, aSourceEnd - aEnd))
                    if tail > 0.01 {
                        let at = CMTime(seconds: cross.cut, preferredTimescale: 600)
                        let range = CMTimeRange(start: CMTime(seconds: aEnd, preferredTimescale: 600),
                                                duration: CMTime(seconds: tail, preferredTimescale: 600))
                        if (try? crossTrack.insertTimeRange(range, of: a.video, at: at)) != nil, wa.speed != 1 {
                            crossTrack.scaleTimeRange(CMTimeRange(start: at, duration: range.duration),
                                                      toDuration: CMTime(seconds: tail / wa.speed, preferredTimescale: 600))
                        }
                    }
                    crosses.append(ExportCross(cut: cross.cut, half: cross.half, style: cross.style,
                                               before: turns[cross.afterIndex].transform, after: turns[cross.afterIndex + 1].transform))
                }
                if superseded() { return }
                if crosses.isEmpty {
                    composition.removeTrack(crossTrack)
                } else {
                    let first = turns[0]
                    let upright = PreviewOrientation.upright(first.naturalSize, first.transform)
                    crossComposition = PreviewCross.videoComposition(
                        turns: turns, crosses: crosses, mainTrack: videoCompositionTrack.trackID, crossTrack: crossTrack.trackID,
                        duration: cutEnd, cube: model.colorFilterURI.flatMap { ColorFilterStore.shared.cube(for: $0) },
                        grade: model.colorAdjust, look: look)
                }
            }
            if crossComposition == nil, let look, !turns.isEmpty {
                // Green screen without two-shot transitions: the same compositor, her cut out over the backdrop.
                crossComposition = PreviewCross.videoComposition(
                    turns: turns, crosses: [], mainTrack: videoCompositionTrack.trackID, crossTrack: nil,
                    duration: cutEnd, cube: model.colorFilterURI.flatMap { ColorFilterStore.shared.cube(for: $0) },
                    grade: model.colorAdjust, look: look)
            }
            if let crossComposition {
                item.videoComposition = crossComposition
            } else if let turned = PreviewOrientation.videoComposition(for: turns, track: videoCompositionTrack, duration: cutEnd) {
                item.videoComposition = turned
            } else if (model.colorFilterURI.flatMap { ColorFilterStore.shared.cube(for: $0) }) != nil || !model.colorAdjust.isNeutral {
                // Mi kit colour filter + colour adjustments on the preview (the export draws the same). A turned clip
                // keeps its own composition; the colour then shows only in the export.
                let cube = model.colorFilterURI.flatMap { ColorFilterStore.shared.cube(for: $0) }
                let grade = model.colorAdjust
                item.videoComposition = try? await AVMutableVideoComposition.videoComposition(with: composition) { request in
                    var out = request.sourceImage
                    if let cube, let filter = MatchMotor.colorFilter(cube: cube) {
                        filter.setValue(out.clampedToExtent(), forKey: kCIInputImageKey)
                        out = filter.outputImage?.cropped(to: request.sourceImage.extent) ?? out
                    }
                    request.finish(with: grade.apply(out), context: nil)
                }
            }
            // Sped-up / slowed clips keep the voice's pitch (no chipmunk), like the export's atempo.
            item.audioTimePitchAlgorithm = .spectral
            item.forwardPlaybackEndTime = cutEnd
            let mix = AVMutableAudioMix()
            mix.inputParameters = mixInputs
            item.audioMix = mix
            #if DEBUG
            if MixSelfTest.enabled {
                let measured = composition.copy() as! AVComposition
                let levels = await MixSelfTest.loudness(of: measured, mix: mix)
                mixTestLoudness = levels.enumerated().map { "\($0.offset):\($0.element)" }.joined(separator: " ")
                CutSellDiagnostics.log("mix_test", ["loudness": mixTestLoudness])
            }
            #endif
            player.replaceCurrentItem(with: item)
            retainedCleanAssets = cleanAssets
            audioAssetCache = audioAssetCache.filter { usedAudio.contains($0.key) }   // files the new mix no longer uses
            duration = max(0, cutSeconds)
            isReady = true
            clipWindows = windows
            compositionSignature = signature
            compositionBuiltAt = Date()
            compositionReuseSec = sourceURLs.values.allSatisfy(\.isFileURL) ? .greatestFiniteMagnitude : Self.reuseWindow(for: model.snapshot)
            refreshCaptionCues(from: model)
            // Stay where the creator was (an edit no longer jumps back to the start).
            seek(to: min(resumeAt, max(0, duration - 0.05)))
            if wasPlaying { togglePlayback() }

            report.videoLevels = baseLevels
            report.videoVolume = model.videoVolume
            report.duration = duration
            EditorDiagnostics.shared.mix = report
            let inMix = report.entries.filter(\.inMix).count
            CutSellDiagnostics.log("playback_ready", ["duration_s": String(format: "%.2f", duration),
                                                     "sounds": String(report.entries.count), "in_mix": String(inMix),
                                                     "missing": String(report.entries.filter { !$0.fileOnPhone }.count),
                                                     "video_volume": String(format: "%.2f", model.videoVolume)])
            for entry in report.entries where !entry.inMix && entry.volume > 0.001 {
                CutSellDiagnostics.log("preview_sound_not_in_mix", ["kind": entry.kind.rawValue, "problem": entry.problem ?? "unknown"])
            }
            // Measure what each sound's track really carries in its window (Diagnostics, probe).
            let frozen = composition.copy() as? AVComposition ?? composition
            let frozenTracks = measured.map { item in frozen.track(withTrackID: item.track.trackID) }
            let jobs = measured
            Task { [weak self] in
                var levels: [Int: Double] = [:]
                for (job, track) in zip(jobs, frozenTracks) {
                    guard let track else { continue }
                    let window = min(job.length, 2.0)
                    if let db = await EditorDiagnostics.measure(asset: frozen, tracks: [track], start: job.start, end: job.start + window) {
                        levels[job.index] = job.volume > 0.0001 ? db + 20 * log10(job.volume) : -120
                    }
                }
                guard let self, generation == self.buildGeneration else { return }
                var updated = EditorDiagnostics.shared.mix
                for (index, db) in levels where index < updated.entries.count { updated.entries[index].measuredDB = db }
                EditorDiagnostics.shared.mix = updated
                #if DEBUG
                NSLog("CUTSELLB18 %@", updated.summary)
                #endif
            }
        } catch {
            if superseded() { return }
            player.replaceCurrentItem(with: nil)
            isReady = false
            message = "Preview is temporarily unavailable. The draft is still safe."
            CutSellDiagnostics.log("playback_failed", ["reason": String(describing: type(of: error))])
        }
    }

    /// Base sound volume over time: each clip's level, with a -12 dB dip (0.12 s ramps) under every
    /// ducking voice.
    ///
    /// Every stretch is written as an explicit ramp over its own time range (a constant level is a ramp
    /// from v to v). Bare `setVolume(_:at:)` points are NOT steps on iOS: the mix glides from one point
    /// to the next, so a muted part faded up from silence to full volume across its whole length and
    /// the creator still heard it (PO 27 Oct, iPhone recording; measured by testVolumeMixAudio).
    static func applyBaseVolumes(_ parameters: AVMutableAudioMixInputParameters,
                                 clips: [(start: Double, end: Double, volume: Float)],
                                 ducks: [(Double, Double)]) {
        let dip: Float = 0.25   // -12 dB
        let ramp = 0.12
        func cm(_ seconds: Double) -> CMTime { CMTime(seconds: max(0, seconds), preferredTimescale: 44_100) }
        // The ducking factor over time (1 = not ducked), linear inside each ramp.
        let shapes: [(start: Double, down: Double, up: Double, end: Double)] = ducks.compactMap { start, end in
            guard end - start > 0.05 else { return nil }
            let r = min(ramp, (end - start) / 2)
            return (start, start + r, max(start + r, end - ramp), end)
        }
        func duck(_ t: Double) -> Float {
            var factor: Float = 1
            for shape in shapes where t >= shape.start && t <= shape.end {
                let f: Float
                if t < shape.down { f = 1 - (1 - dip) * Float((t - shape.start) / max(0.0001, shape.down - shape.start)) }
                else if t <= shape.up { f = dip }
                else { f = dip + (1 - dip) * Float((t - shape.up) / max(0.0001, shape.end - shape.up)) }
                factor = min(factor, f)
            }
            return factor
        }
        let sorted = clips.sorted { $0.start < $1.start }
        guard let first = sorted.first, let last = sorted.last else { return }
        func level(_ t: Double) -> Float { sorted.last { t >= $0.start }?.volume ?? first.volume }
        // Every point where the level or the ducking can change; between two of them the volume is a line.
        var points = Set<Double>()
        for clip in sorted { points.insert(clip.start); points.insert(clip.end) }
        for shape in shapes { [shape.start, shape.down, shape.up, shape.end].forEach { points.insert($0) } }
        let times = points.filter { $0 >= first.start && $0 <= last.end }.sorted()
        for (a, b) in zip(times, times.dropFirst()) where b - a > 0.0005 {
            let base = level((a + b) / 2)
            parameters.setVolumeRamp(fromStartVolume: base * duck(a), toEndVolume: base * duck(b),
                                     timeRange: CMTimeRange(start: cm(a), end: cm(b)))
        }
    }

    func togglePlayback() {
        guard isReady else { return }
        if isPlaying {
            pause()
        } else {
            if duration > 0, currentTime >= duration - 0.05 {
                seek(to: 0)
            }
            EditorAudio.preparePlayback()
            player.play()
            isPlaying = true
        }
    }

    /// Voiceover: the video runs without sound while she records, so the microphone hears only her. It does not touch
    /// the audio session (that one belongs to the recording).
    func playSilently(from seconds: Double) {
        guard isReady else { return }
        player.isMuted = true
        guard seconds < duration - 0.05 else { return }      // more voice than video: the last picture stays
        seek(to: seconds)
        player.play()
        isPlaying = true
    }

    func stopSilentPlay() {
        guard player.isMuted else { return }
        if isPlaying { pause() }
        player.isMuted = false
    }

    func pause() {
        player.pause()
        isPlaying = false
        recordHeardLevels()
    }

    /// Diagnostics: what each sound / voice really sounded like while the preview played.
    private func recordHeardLevels() {
        let heard = PlaybackMeter.shared.heard()
        guard !heard.isEmpty else { return }
        var report = EditorDiagnostics.shared.mix
        var changed = false
        for index in report.entries.indices {
            if let db = heard[report.entries[index].id], report.entries[index].heardDB != db {
                report.entries[index].heardDB = db
                changed = true
            }
        }
        guard changed else { return }
        EditorDiagnostics.shared.mix = report
        let levels = report.entries.compactMap(\.heardDB)
        CutSellDiagnostics.log("sounds_heard", ["played": String(levels.count),
                                                "quietest_db": String(format: "%.1f", levels.min() ?? -120),
                                                "loudest_db": String(format: "%.1f", levels.max() ?? -120)])
    }

    /// End of the cut: stop the player (not just the button) and stay on the last frame.
    private func stopAtEnd() {
        player.pause()
        isPlaying = false
        recordHeardLevels()
        currentTime = duration
    }

    func seek(to seconds: Double) {
        guard isReady else { return }
        let target = max(0, min(duration, seconds))
        player.seek(to: CMTime(seconds: target, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
        currentTime = target
    }

    /// Where she (and each copy of her) is in the draft now: after a move, Undo or Reset.
    private func showPlacements(from model: DraftEditorViewModel) {
        let person = model.hasGreenScreen ? model.greenScreenPerson : nil
        let copies = model.hasCopies ? (0..<model.copiesCount).map { model.copyPerson($0) } : []
        guard GreenScreenLive.editor.saved != person || CopiesLive.editor.saved != copies else { return }
        GreenScreenLive.editor.saved = person
        CopiesLive.editor.saved = copies
        redrawFrame()
    }

    private var redrawing: Task<Void, Never>?

    /// Draws the paused frame again (27 Dec: going to the same moment does not, so nothing moved under her fingers).
    /// At most 20 times a second; the last call always shows.
    func redrawFrame() {
        guard redrawing == nil else { return }
        redrawing = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 50_000_000)
            guard let self else { return }
            self.redrawing = nil
            guard !self.isPlaying else { return }       // the next frame shows it
            Self.drawAgain(self.player.currentItem)
        }
    }

    /// The same composition, given again: the player asks its compositor for the current frame.
    static func drawAgain(_ item: AVPlayerItem?) {
        guard let item, let same = item.videoComposition?.mutableCopy() as? AVMutableVideoComposition else { return }
        item.videoComposition = same
    }

    private func installTimeObserver() {
        timeObserver = player.addPeriodicTimeObserver(
            // Often enough for a three-word caption (and the word being
            // spoken in the Highlight look) to change on time.
            forInterval: CMTime(seconds: 1.0 / 30.0, preferredTimescale: 600),
            queue: .main
        ) { [weak self] time in
            guard let self else { return }
            Task { @MainActor in
                let seconds = max(0, CMTimeGetSeconds(time))
                // Never past the end of the cut (the timeline stops there too).
                self.currentTime = self.duration > 0 ? min(seconds, self.duration) : seconds
                if self.isPlaying, self.duration > 0, seconds >= self.duration - 0.03 {
                    self.stopAtEnd()
                }
            }
        }
    }

    /// The video of each source: the copy on this iPhone when there is one (no download, no expiry),
    /// else the signed link -- and that one is downloaded in the background for next time.
    private func sourceURLCatalog(from snapshot: DraftSnapshot?) -> [String: URL] {
        sourceURLCatalog(sources: snapshot?.sources.compactMap(\.objectValue) ?? [])
    }

    /// `sources`: the cut's originals plus full-screen B-roll videos added in the editor.
    private func sourceURLCatalog(sources: [[String: JSONValue]]) -> [String: URL] {
        var output: [String: URL] = [:]
        for object in sources {
            guard let sourceID = object["source_asset_id"]?.stringValue else { continue }
            let uri = object["uri"]?.stringValue
            // The 720p copy of the whole original first (lighter, and a stretched clip has its
            // hidden material), then the original kept on this iPhone (the copy is made from it).
            if let uri, let proxy = PreviewProxyCache.localURL(forURI: uri) {
                output[sourceID] = proxy
                continue
            }
            if let uri, let local = SourceVideoCache.localURL(forURI: uri) {
                output[sourceID] = local
                Task.detached(priority: .utility) { await PreviewProxyCache.shared.ensure(uri: uri, original: local) }
                continue
            }
            guard let rawURL = object["playback_url"]?.stringValue, let url = URL(string: rawURL) else { continue }
            output[sourceID] = url
            if let uri { Task.detached(priority: .utility) { await SourceVideoCache.shared.prefetch(uri: uri, remote: url) } }
        }
        return output
    }

    /// Where the preview's video comes from (for the probe and diagnostics).
    func sourcesAreLocal(_ snapshot: DraftSnapshot?) -> Bool {
        let urls = sourceURLCatalog(from: snapshot)
        return !urls.isEmpty && urls.values.allSatisfy(\.isFileURL)
    }
}

enum DraftPlaybackError: Error {
    case compositionTrackUnavailable
}


/// Clips from videos filmed in different orientations (or sizes) in one preview (PO 19 Nov 2026: "la imagen está
/// distorsionada, girada"). A composition track has one preferredTransform, so the preview turned every clip like the
/// first one. Now each clip gets its own source's turn, fitted to the first clip's upright frame (the export already
/// turned each clip on its own: ExportSegment.transform).
enum PreviewOrientation {
    struct Segment {
        let start: CMTime
        let transform: CGAffineTransform
        let naturalSize: CGSize
    }

    /// The upright size of a source.
    static func upright(_ natural: CGSize, _ t: CGAffineTransform) -> CGSize {
        let r = CGRect(origin: .zero, size: natural).applying(t)
        return CGSize(width: abs(r.width), height: abs(r.height))
    }

    /// The source turned upright, filling `render` (centred, like the export's aspect fill).
    static func fitted(_ segment: Segment, render: CGSize) -> CGAffineTransform {
        let r = CGRect(origin: .zero, size: segment.naturalSize).applying(segment.transform)
        guard r.width > 0, r.height > 0 else { return segment.transform }
        let upright = segment.transform.concatenating(CGAffineTransform(translationX: -r.minX, y: -r.minY))
        let scale = max(render.width / r.width, render.height / r.height)
        let dx = (render.width - r.width * scale) / 2, dy = (render.height - r.height * scale) / 2
        return upright.concatenating(CGAffineTransform(scaleX: scale, y: scale))
            .concatenating(CGAffineTransform(translationX: dx, y: dy))
    }

    /// nil when every clip comes from a source turned and sized like the first (the track's own turn is enough).
    static func videoComposition(for segments: [Segment], track: AVCompositionTrack, duration: CMTime) -> AVVideoComposition? {
        guard let first = segments.first else { return nil }
        let same = segments.allSatisfy { $0.transform == first.transform && $0.naturalSize == first.naturalSize }
        guard !same else { return nil }
        let render = upright(first.naturalSize, first.transform)
        guard render.width > 0, render.height > 0 else { return nil }
        let layer = AVMutableVideoCompositionLayerInstruction(assetTrack: track)
        for segment in segments { layer.setTransform(fitted(segment, render: render), at: segment.start) }
        let instruction = AVMutableVideoCompositionInstruction()
        instruction.timeRange = CMTimeRange(start: .zero, duration: duration)
        instruction.layerInstructions = [layer]
        let composition = AVMutableVideoComposition()
        composition.renderSize = CGSize(width: render.width.rounded(), height: render.height.rounded())
        composition.frameDuration = CMTime(value: 1, timescale: 30)
        composition.instructions = [instruction]
        return composition
    }
}


/// 6 Dec: the preview of two-shot transitions -- every frame upright and filling the frame (as the export does),
/// blended with the other part's frame from the cross track inside each transition, colour filter + adjustments on top.
enum PreviewCross {
    final class Instruction: NSObject, AVVideoCompositionInstructionProtocol {
        let timeRange: CMTimeRange
        let enablePostProcessing = false
        let containsTweening = true
        let requiredSourceTrackIDs: [NSValue]?
        let passthroughTrackID = kCMPersistentTrackID_Invalid
        let mainTrack: CMPersistentTrackID
        let crossTrack: CMPersistentTrackID?
        let look: GreenScreenLook?
        let turns: [PreviewOrientation.Segment]
        let crosses: [ExportCross]
        let renderSize: CGSize
        let cube: (size: Int, data: Data)?
        let grade: ColorAdjustValues

        init(duration: CMTime, mainTrack: CMPersistentTrackID, crossTrack: CMPersistentTrackID?, turns: [PreviewOrientation.Segment],
             crosses: [ExportCross], renderSize: CGSize, cube: (size: Int, data: Data)?, grade: ColorAdjustValues,
             look: GreenScreenLook?) {
            timeRange = CMTimeRange(start: .zero, duration: duration)
            self.mainTrack = mainTrack; self.crossTrack = crossTrack; self.turns = turns; self.crosses = crosses
            self.renderSize = renderSize; self.cube = cube; self.grade = grade; self.look = look
            requiredSourceTrackIDs = [NSNumber(value: mainTrack)] + (crossTrack.map { [NSNumber(value: $0)] } ?? [])
        }

        func picture(_ buffer: CVPixelBuffer, _ transform: CGAffineTransform) -> CIImage {
            let box = CGRect(origin: .zero, size: renderSize)
            var image = CIImage(cvPixelBuffer: buffer).oriented(ExportFrameRenderer.orientation(of: transform))
            image = image.transformed(by: CGAffineTransform(translationX: -image.extent.minX, y: -image.extent.minY))
            let w = image.extent.width, h = image.extent.height
            guard w > 0, h > 0 else { return image }
            let fill = max(box.width / w, box.height / h)
            image = image.transformed(by: CGAffineTransform(scaleX: fill, y: fill))
                .transformed(by: CGAffineTransform(translationX: (box.width - w * fill) / 2, y: (box.height - h * fill) / 2))
            if let cube, let filter = MatchMotor.colorFilter(cube: cube) {
                filter.setValue(image.clampedToExtent(), forKey: kCIInputImageKey)
                image = filter.outputImage ?? image
            }
            return grade.apply(image.cropped(to: box))
        }
    }

    final class Compositor: NSObject, AVVideoCompositing {
        let sourcePixelBufferAttributes: [String: Any]? = [
            kCVPixelBufferPixelFormatTypeKey as String: [kCVPixelFormatType_32BGRA, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                                         kCVPixelFormatType_420YpCbCr8BiPlanarFullRange],
        ]
        let requiredPixelBufferAttributesForRenderContext: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ]
        private let context = CIContext(options: [.cacheIntermediates: false])
        private let queue = DispatchQueue(label: "cutsell.preview.cross")

        func renderContextChanged(_ newRenderContext: AVVideoCompositionRenderContext) {}

        func startRequest(_ request: AVAsynchronousVideoCompositionRequest) {
            queue.async { [context] in
                guard let instruction = request.videoCompositionInstruction as? Instruction,
                      let output = request.renderContext.newPixelBuffer() else {
                    request.finish(with: NSError(domain: "CutSellPreview", code: 1))
                    return
                }
                let time = CMTimeGetSeconds(request.compositionTime)
                let box = CGRect(origin: .zero, size: instruction.renderSize)
                var image = CIImage(color: .black).cropped(to: box)
                if let main = request.sourceFrame(byTrackID: instruction.mainTrack) {
                    let turn = instruction.turns.last { CMTimeGetSeconds($0.start) <= time + 0.0001 } ?? instruction.turns.first
                    var picture = instruction.picture(main, turn?.transform ?? .identity).composited(over: image)
                    if let cross = instruction.crosses.first(where: { time >= $0.cut - $0.half && time < $0.cut + $0.half }),
                       let crossTrack = instruction.crossTrack, let other = request.sourceFrame(byTrackID: crossTrack) {
                        let second = instruction.picture(other, time < cross.cut ? cross.after : cross.before).composited(over: image)
                        let progress = (time - (cross.cut - cross.half)) / (2 * cross.half)
                        picture = time < cross.cut
                            ? MatchMotor.crossFrame(out: picture, next: second, style: cross.style, progress: progress, box: box)
                            : MatchMotor.crossFrame(out: second, next: picture, style: cross.style, progress: progress, box: box)
                    }
                    if let look = instruction.look {
                        // PO 10 Dec: .fast like the camera's live view, so play keeps up (30 frames a second) and the
                        // sound never stutters; the exported video keeps .accurate.
                        picture = look.apply(picture, at: time, box: box, quality: .fast)
                    }
                    image = picture
                }
                context.render(image, to: output)
                request.finish(withComposedVideoFrame: output)
            }
        }

        func cancelAllPendingVideoCompositionRequests() {}
    }

    static func videoComposition(turns: [PreviewOrientation.Segment], crosses: [ExportCross], mainTrack: CMPersistentTrackID,
                                 crossTrack: CMPersistentTrackID?, duration: CMTime, cube: (size: Int, data: Data)?,
                                 grade: ColorAdjustValues, look: GreenScreenLook? = nil) -> AVVideoComposition? {
        guard let first = turns.first else { return nil }
        let upright = PreviewOrientation.upright(first.naturalSize, first.transform)
        guard upright.width > 0, upright.height > 0 else { return nil }
        let composition = AVMutableVideoComposition()
        composition.customVideoCompositorClass = Compositor.self
        // PO 10 Dec: with a green screen the preview draws at most 1280 px tall (the screen shows it smaller anyway),
        // so each frame is ready in time; the exported video keeps its full size.
        var size = CGSize(width: upright.width.rounded(), height: upright.height.rounded())
        let long = max(size.width, size.height)
        if look != nil, long > 1280 {
            let k = 1280 / long
            size = CGSize(width: (size.width * k / 2).rounded() * 2, height: (size.height * k / 2).rounded() * 2)
        }
        composition.renderSize = size
        composition.frameDuration = CMTime(value: 1, timescale: 30)
        composition.instructions = [Instruction(duration: duration, mainTrack: mainTrack, crossTrack: crossTrack, turns: turns,
                                                crosses: crosses, renderSize: composition.renderSize, cube: cube, grade: grade,
                                                look: look)]
        return composition
    }
}
