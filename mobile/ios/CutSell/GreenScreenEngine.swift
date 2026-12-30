@preconcurrency import AVFoundation
import CoreImage
import Foundation
import Vision

// MARK: - Green screen v3 (PO 8 Dec 2026; Figma 3221:2 camera, 3223:2 / 3223:60 editor)
//
// What is behind her (a photo, a colour, or a video playing in a loop) and where she is after moving herself with
// her fingers (drag, pinch, turn). Everything is drawn on the iPhone (camera, preview, export): free.

/// Where she is over the background: her centre moved by `x`, `y` (fractions of the frame, right / down positive),
/// made bigger or smaller by `scale`, turned by `rotation` degrees (clockwise). The draft's `background.person`.
struct PersonPlacement: Equatable, Sendable {
    var x = 0.0, y = 0.0, scale = 1.0, rotation = 0.0

    static let limits = (offset: 1.0, minScale: 0.3, maxScale: 3.0)

    var isIdentity: Bool { abs(x) < 1e-4 && abs(y) < 1e-4 && abs(scale - 1) < 1e-4 && abs(rotation) < 0.01 }

    /// Kept inside what the server accepts (serde._background_person).
    func clamped() -> PersonPlacement {
        var out = self
        out.x = min(Self.limits.offset, max(-Self.limits.offset, x))
        out.y = min(Self.limits.offset, max(-Self.limits.offset, y))
        out.scale = min(Self.limits.maxScale, max(Self.limits.minScale, scale))
        var r = rotation.truncatingRemainder(dividingBy: 360)
        if r > 180 { r -= 360 } else if r < -180 { r += 360 }
        out.rotation = r
        return out
    }

    init(x: Double = 0, y: Double = 0, scale: Double = 1, rotation: Double = 0) {
        self.x = x; self.y = y; self.scale = scale; self.rotation = rotation
    }

    init(json: JSONValue?) {
        let o = json?.objectValue ?? [:]
        self.init(x: o["x"]?.doubleValue ?? 0, y: o["y"]?.doubleValue ?? 0, scale: o["scale"]?.doubleValue ?? 1,
                  rotation: o["rotation"]?.doubleValue ?? 0)
        self = clamped()
    }

    var json: JSONValue {
        let r = { (v: Double) in (v * 10_000).rounded() / 10_000 }
        let c = clamped()
        return .object(["x": .number(r(c.x)), "y": .number(r(c.y)), "scale": .number(r(c.scale)),
                        "rotation": .number(r(c.rotation))])
    }

    /// Core Image (y up) transform of her picture inside `box`: about the box's centre, turn, size, then move.
    func transform(in box: CGRect) -> CGAffineTransform {
        let cx = box.midX, cy = box.midY
        return CGAffineTransform(translationX: -cx, y: -cy)
            .concatenating(CGAffineTransform(rotationAngle: -rotation * .pi / 180))   // clockwise on screen
            .concatenating(CGAffineTransform(scaleX: scale, y: scale))
            .concatenating(CGAffineTransform(translationX: cx + x * box.width, y: cy - y * box.height))
    }
}

/// A background video played in a loop, frame by frame, for the camera, the preview and the export. Frames are
/// read in order (fast); a jump back (the loop, a seek) starts reading again from there.
final class VideoBackdrop: @unchecked Sendable {
    let url: URL
    let duration: Double
    private let asset: AVURLAsset
    private let track: AVAssetTrack
    private let orientation: CGImagePropertyOrientation
    private let maxSide: CGFloat
    private let lock = NSLock()
    private var reader: AVAssetReader?
    private var output: AVAssetReaderTrackOutput?
    private var lastTime = -1.0
    private var lastImage: CIImage?

    private init(url: URL, asset: AVURLAsset, track: AVAssetTrack, duration: Double, transform: CGAffineTransform,
                 maxSide: CGFloat) {
        self.url = url; self.asset = asset; self.track = track; self.duration = duration; self.maxSide = maxSide
        orientation = ExportFrameRenderer.orientation(of: transform)
    }

    static func load(url: URL, maxSide: CGFloat = 1920) async -> VideoBackdrop? {
        let asset = AVURLAsset(url: url)
        guard let track = try? await asset.loadTracks(withMediaType: .video).first,
              let seconds = try? await asset.load(.duration).seconds, seconds > 0.05,
              let transform = try? await track.load(.preferredTransform) else { return nil }
        return VideoBackdrop(url: url, asset: asset, track: track, duration: seconds, transform: transform, maxSide: maxSide)
    }

    /// The upright frame shown at `time` seconds of the edit (the video loops).
    func image(at time: Double) -> CIImage? {
        lock.lock(); defer { lock.unlock() }
        let local = max(0, time.truncatingRemainder(dividingBy: duration))
        if reader == nil || local + 0.001 < lastTime || local > lastTime + 1.0 { restart(at: local) }
        while let output, let sample = output.copyNextSampleBuffer() {
            guard let buffer = CMSampleBufferGetImageBuffer(sample) else { continue }
            let pts = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample))
            lastImage = upright(CIImage(cvPixelBuffer: buffer))
            lastTime = pts
            if pts + 1.0 / 60 >= local { break }
        }
        if reader?.status == .completed { reader = nil }   // the next call starts again from the loop point
        return lastImage
    }

    private func restart(at seconds: Double) {
        reader?.cancelReading()
        reader = nil; output = nil
        guard let next = try? AVAssetReader(asset: asset) else { return }
        let settings: [String: Any] = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        let trackOutput = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        trackOutput.alwaysCopiesSampleData = false
        guard next.canAdd(trackOutput) else { return }
        next.add(trackOutput)
        next.timeRange = CMTimeRange(start: CMTime(seconds: max(0, seconds - 0.05), preferredTimescale: 600),
                                     end: CMTime(seconds: duration, preferredTimescale: 600))
        guard next.startReading() else { return }
        reader = next; output = trackOutput; lastTime = -1
    }

    private func upright(_ image: CIImage) -> CIImage {
        var out = image.oriented(orientation)
        out = out.transformed(by: CGAffineTransform(translationX: -out.extent.minX, y: -out.extent.minY))
        let long = max(out.extent.width, out.extent.height)
        if long > maxSide { out = out.transformed(by: CGAffineTransform(scaleX: maxSide / long, y: maxSide / long)) }
        return out
    }
}

/// What is behind her and where she is: everything the camera, the preview and the export need to draw a frame.
struct GreenScreenLook: @unchecked Sendable {
    /// `mainVideo` (Duplícate, 11 Dec): no background -- her main take is the room.
    enum Source { case still(CIImage), video(VideoBackdrop), mainVideo }

    let source: Source
    var person = PersonPlacement()
    /// The camera's Edge switch: a crisper outline (less soft edge on the mask).
    var sharpEdge = false
    /// The editor preview only: while her fingers move her, the frame is drawn where they are now.
    var live: GreenScreenLive?
    /// Duplícate con Selly (10 Dec): several copies of her in the room (the background is the room photo).
    var copies: CopiesScene?

    /// The background filling `box` at `time` (aspect fill).
    func backdrop(at time: Double, box: CGRect) -> CIImage? {
        switch source {
        case .still(let image): return GreenScreen.backdrop(photo: image, colorHex: nil, box: box)
        case .video(let video): return video.image(at: time).flatMap { GreenScreen.backdrop(photo: $0, colorHex: nil, box: box) }
        case .mainVideo: return nil
        }
    }

    /// Her (cut out of `picture`) over the background at `time`.
    func apply(_ picture: CIImage, at time: Double, box: CGRect,
               quality: VNGeneratePersonSegmentationRequest.QualityLevel, live: LiveSegmentation? = nil) -> CIImage {
        if let copies {
            return copies.draw(speaking: picture, at: time, over: backdrop(at: time, box: box), box: box, quality: quality,
                               sharpEdge: sharpEdge, moving: self.live == nil ? nil : CopiesLive.editor.moving,
                               saved: self.live == nil ? [] : CopiesLive.editor.saved)
        }
        guard let backdrop = backdrop(at: time, box: box) else { return picture }
        return GreenScreen.apply(picture, backdrop: backdrop, box: box, quality: quality,
                                 person: self.live?.placement ?? person, sharpEdge: sharpEdge, live: live)
    }
}

/// While she moves herself with her fingers in the editor: where she is right now (read by the preview's
/// compositor on its own queue), until the move is saved to the draft.
final class GreenScreenLive: @unchecked Sendable {
    static let editor = GreenScreenLive()
    private let lock = NSLock()
    private var value: PersonPlacement?

    var person: PersonPlacement? {
        get { lock.lock(); defer { lock.unlock() }; return value }
        set { lock.lock(); value = newValue; lock.unlock() }
    }

    private var kept: PersonPlacement?
    /// 27 Dec (PO: "no puedo mover"): where the draft has her now. The preview is not built again for a move, so without
    /// this the picture went back to where she was when it was built.
    var saved: PersonPlacement? {
        get { lock.lock(); defer { lock.unlock() }; return kept }
        set { lock.lock(); kept = newValue; lock.unlock() }
    }
    var placement: PersonPlacement? { lock.lock(); defer { lock.unlock() }; return value ?? kept }
}

/// Background videos on this iPhone (just picked, or downloaded once from the draft's signed link).
final class BackdropVideoStore: @unchecked Sendable {
    static let shared = BackdropVideoStore()
    private let lock = NSLock()
    private var files: [String: URL] = [:]

    func file(for uri: String) -> URL? {
        if let file = LocalEdits.url(forURI: uri) { return file }            // Selly Editor: the video is on this iPhone
        lock.lock(); defer { lock.unlock() }
        return files[uri]
    }

    func put(uri: String, file: URL) { lock.lock(); files[uri] = file; lock.unlock() }

    func load(uri: String, from link: URL) async {
        guard file(for: uri) == nil else { return }
        do {
            let (temporary, response) = try await URLSession.shared.download(from: link)
            guard (response as? HTTPURLResponse)?.statusCode == 200 else { return }
            let suffix = (uri as NSString).pathExtension.isEmpty ? "mp4" : (uri as NSString).pathExtension
            let kept = GreenScreenChoice.folder.appendingPathComponent("dl_\(abs(uri.hashValue)).\(suffix)")
            try? FileManager.default.removeItem(at: kept)
            try FileManager.default.moveItem(at: temporary, to: kept)
            put(uri: uri, file: kept)
        } catch {
            CutSellDiagnostics.log("background_video_download_failed", Retry.fields(error, [:]))
        }
    }
}

extension DraftEditorViewModel {
    /// Green screen v3: the draft's background, ready to draw (a video background is read from its file on this
    /// iPhone); nil = her own background, or the file is not here yet.
    func greenScreenLook() async -> GreenScreenLook? {
        guard hasCopies else { return await backgroundLook() }
        // Duplícate: a room photo when she picked one, else her main take is the room.
        var look = await backgroundLook() ?? GreenScreenLook(source: .mainVideo)
        look.copies = await copiesScene()
        return look
    }

    private func backgroundLook() async -> GreenScreenLook? {
        guard let bg = displayDraft?["background"]?.objectValue else { return nil }
        let person = PersonPlacement(json: bg["person"])
        let sharp = bg["edge"]?.stringValue == "sharp"
        switch bg["kind"]?.stringValue {
        case "color":
            guard let hex = bg["color"]?.stringValue,
                  let colour = GreenScreen.backdrop(photo: nil, colorHex: hex, box: CGRect(x: 0, y: 0, width: 16, height: 16))
            else { return nil }
            return GreenScreenLook(source: .still(colour), person: person, sharpEdge: sharp)
        case "video":
            guard let uri = bg["uri"]?.stringValue else { return nil }
            if BackdropVideoStore.shared.file(for: uri) == nil, let link = bg["preview_url"]?.stringValue.flatMap(URL.init(string:)) {
                await BackdropVideoStore.shared.load(uri: uri, from: link)
            }
            guard let file = BackdropVideoStore.shared.file(for: uri), let video = await VideoBackdrop.load(url: file) else { return nil }
            return GreenScreenLook(source: .video(video), person: person, sharpEdge: sharp)
        default:
            guard let uri = bg["uri"]?.stringValue, let photo = BackgroundStore.shared.image(for: uri) else { return nil }
            return GreenScreenLook(source: .still(photo), person: person, sharpEdge: sharp)
        }
    }

    /// Where she is now (draft `background.person`).
    var greenScreenPerson: PersonPlacement { PersonPlacement(json: displayDraft?["background"]?["person"]) }

    /// The background video's own sound plays under hers (draft `background.sound`, the camera's BG sound).
    var greenScreenSoundFile: URL? {
        guard let bg = displayDraft?["background"]?.objectValue, bg["kind"]?.stringValue == "video",
              bg["sound"]?.boolValue == true, let uri = bg["uri"]?.stringValue else { return nil }
        return BackdropVideoStore.shared.file(for: uri)
    }

    /// Saves where she moved herself (one undo step); identity removes it (Reset).
    func setGreenScreenPerson(_ person: PersonPlacement) async {
        guard var bg = displayDraft?["background"]?.objectValue else { return }
        let clamped = person.clamped()
        if clamped.isIdentity { bg.removeValue(forKey: "person") } else { bg["person"] = clamped.json }
        bg.removeValue(forKey: "preview_url")
        await setDraftValue("background", .object(bg))
    }
}

/// The background video's sound, looped under the whole edit (preview and export), at a lower level than her voice.
enum GreenScreenSound {
    static let level: Float = 0.6

    /// Adds a track with the video's sound repeated until `length` seconds; nil when the file has no sound.
    static func insert(_ file: URL, into composition: AVMutableComposition, length: Double) async -> AVMutableCompositionTrack? {
        let asset = AVURLAsset(url: file)
        guard length > 0.05, let source = try? await asset.loadTracks(withMediaType: .audio).first,
              let seconds = try? await asset.load(.duration).seconds, seconds > 0.05,
              let track = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)
        else { return nil }
        var at = 0.0
        while at < length - 0.01 {
            let piece = min(seconds, length - at)
            let range = CMTimeRange(start: .zero, duration: CMTime(seconds: piece, preferredTimescale: 600))
            guard (try? track.insertTimeRange(range, of: source, at: CMTime(seconds: at, preferredTimescale: 600))) != nil else { break }
            at += piece
        }
        if at < 0.05 { composition.removeTrack(track); return nil }
        return track
    }
}
