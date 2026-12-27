@preconcurrency import AVFoundation
import CoreImage
import Foundation
import Vision

// MARK: - Duplícate con Selly (PO 10 Dec 2026; Figma 3234:121 Match, 3234:219 editor)
//
// She records one raw video with the phone still (2 s of the empty room first, then each role one after the other).
// Selly makes a project where she appears several times in the same room: the room is the draft's `background`
// (a photo, like green screen), and each copy is cut out of her video and placed where she (or Selly) put it.
//
// Draft:
//   background: {kind: "photo", uri: the empty room}                     (green screen's own field)
//   copies: {people: [{person: {x, y, scale, rotation}, start_person: {...},
//                      idle: {uri: a short .mp4 of that role listening, preview_url}}, ...]}   (2 to 4)
//   each selected clip: copy = which copy is speaking in it (0 when missing)
//
// A frame: the room, then every copy cut out and placed -- the one speaking from the edit itself, the others from
// their "listening" loop. Drawn on the iPhone (preview and export), free.

/// Who is in the room, where each one is, and who speaks when (or which copy the edit shows).
struct CopiesScene: @unchecked Sendable {
    struct Copy {
        var person: PersonPlacement
        /// That role listening, played in a loop while another copy speaks.
        var idle: VideoBackdrop?
    }

    var copies: [Copy]
    /// (start on the edit's timeline, copy) of each clip, in order.
    let speakers: [(start: Double, copy: Int)]

    func speaker(at time: Double) -> Int {
        var who = speakers.first?.copy ?? 0
        for item in speakers where item.start <= time + 0.0001 { who = item.copy }
        return min(max(0, who), max(0, copies.count - 1))
    }

    /// Every copy cut out of its own picture and placed over `room`, in order (copy 1 at the back).
    /// `room` nil (11 Dec): her main take is the room -- the copy it shows is already there, the others are pasted
    /// on it where she stood (identity) or where she moved them.
    func draw(speaking picture: CIImage, at time: Double, over room: CIImage?, box: CGRect,
              quality: VNGeneratePersonSegmentationRequest.QualityLevel, sharpEdge: Bool,
              moving: (index: Int, person: PersonPlacement)?, saved: [PersonPlacement] = []) -> CIImage {
        var canvas = room ?? picture
        let speaking = speaker(at: time)
        for (index, copy) in copies.enumerated() {
            if room == nil, index == speaking { continue }
            let frame: CIImage?
            if index == speaking {
                frame = picture
            } else {
                frame = copy.idle?.image(at: time).flatMap { GreenScreen.backdrop(photo: $0, colorHex: nil, box: box) }
            }
            guard let frame else { continue }
            let placement = (moving?.index == index ? moving?.person : nil) ?? (index < saved.count ? saved[index] : copy.person)
            canvas = GreenScreen.apply(frame, backdrop: canvas, box: box, quality: quality, person: placement,
                                       sharpEdge: sharpEdge)
        }
        return canvas
    }
}

/// While her fingers move one copy in the editor: which one and where it is now (read by the preview's compositor).
final class CopiesLive: @unchecked Sendable {
    static let editor = CopiesLive()
    private let lock = NSLock()
    private var value: (index: Int, person: PersonPlacement)?

    var moving: (index: Int, person: PersonPlacement)? {
        get { lock.lock(); defer { lock.unlock() }; return value }
        set { lock.lock(); value = newValue; lock.unlock() }
    }

    private var kept: [PersonPlacement] = []
    /// Where the draft has each copy now (see GreenScreenLive.saved).
    var saved: [PersonPlacement] {
        get { lock.lock(); defer { lock.unlock() }; return kept }
        set { lock.lock(); kept = newValue; lock.unlock() }
    }
}

extension DraftEditorViewModel {
    private var copiesPeople: [[String: JSONValue]] {
        (displayDraft?["copies"]?["people"]?.arrayValue ?? []).compactMap(\.objectValue)
    }

    /// A Duplícate project (2 to 4 copies in the same room).
    var hasCopies: Bool { copiesPeople.count >= 2 }

    /// Her main take is the room (no room photo): the copy shown by the edit stays where she recorded it.
    var copiesRoomIsVideo: Bool { !hasGreenScreen }

    /// A copy her fingers cannot move: with her video as the room, the copy shown by the edit IS the room.
    func copyIsFixed(_ index: Int) -> Bool {
        copiesRoomIsVideo && selectedClips.contains { copyOf($0) == index }
    }

    var copiesCount: Int { copiesPeople.count }

    /// Where copy `index` is now.
    func copyPerson(_ index: Int) -> PersonPlacement {
        let people = copiesPeople
        guard people.indices.contains(index) else { return PersonPlacement() }
        return PersonPlacement(json: people[index]["person"])
    }

    /// Which copy speaks in this clip.
    func copyOf(_ clip: [String: JSONValue]) -> Int {
        Int(clip["copy"]?.doubleValue ?? 0)
    }

    /// The copy speaking in the clip under the timeline's cursor.
    func copySpeaking(at time: Double) -> Int {
        let windows = EditorTracks.clipWindows(self)
        guard let window = windows.last(where: { $0.start <= time + 0.0001 }) ?? windows.first,
              let clip = selectedClips.first(where: { $0["clip_id"]?.stringValue == window.clipID }) else { return 0 }
        return copyOf(clip)
    }

    /// Saves where copy `index` was moved (one undo step).
    func setCopyPerson(_ index: Int, _ person: PersonPlacement) async {
        guard var copies = displayDraft?["copies"]?.objectValue, var people = copies["people"]?.arrayValue,
              people.indices.contains(index), var one = people[index].objectValue else { return }
        let clamped = person.clamped()
        if clamped.isIdentity { one.removeValue(forKey: "person") } else { one["person"] = clamped.json }
        people[index] = .object(one)
        copies["people"] = .array(people)
        await setDraftValue("copies", .object(copies))
    }

    /// Reset: copy `index` back where Selly put it.
    func resetCopyPerson(_ index: Int) async {
        let people = copiesPeople
        guard people.indices.contains(index) else { return }
        await setCopyPerson(index, PersonPlacement(json: people[index]["start_person"]))
    }

    /// The sound of copy `index` = the sound of the clips where it speaks (the first one's value).
    func copyVolume(_ index: Int) -> Double {
        guard let clip = selectedClips.first(where: { copyOf($0) == index }) else { return 1 }
        if clip["audio_muted"]?.boolValue == true { return 0 }
        return clip["audio_volume"]?.doubleValue ?? 1
    }

    @discardableResult
    func setCopyVolume(_ index: Int, _ volume: Double) -> Task<Void, Never> {
        let value = (min(2, max(0, volume)) * 100).rounded() / 100
        return applyDraftChange { object in
            Self.mapClips(&object) { clips in clips.map { clip in
                guard Int(clip["copy"]?.doubleValue ?? 0) == index else { return clip }
                var clip = clip
                clip["audio_volume"] = .number(value)
                clip["audio_muted"] = .bool(value <= 0.001)
                return clip
            } }
        }
    }

    /// The copies ready to draw (each listening loop read from its file on this iPhone, downloaded once).
    func copiesScene() async -> CopiesScene? {
        let people = copiesPeople
        guard people.count >= 2 else { return nil }
        var copies: [CopiesScene.Copy] = []
        for one in people.prefix(4) {
            var idle: VideoBackdrop?
            if let uri = one["idle"]?["uri"]?.stringValue {
                if BackdropVideoStore.shared.file(for: uri) == nil,
                   let link = one["idle"]?["preview_url"]?.stringValue.flatMap(URL.init(string:)) {
                    await BackdropVideoStore.shared.load(uri: uri, from: link)
                }
                if let file = BackdropVideoStore.shared.file(for: uri) { idle = await VideoBackdrop.load(url: file, maxSide: 1280) }
            }
            copies.append(CopiesScene.Copy(person: PersonPlacement(json: one["person"]), idle: idle))
        }
        let windows = EditorTracks.clipWindows(self)
        let byID = Dictionary(selectedClips.compactMap { clip in clip["clip_id"]?.stringValue.map { ($0, clip) } },
                              uniquingKeysWith: { first, _ in first })
        let speakers = windows.map { (start: $0.start, copy: byID[$0.clipID].map(copyOf) ?? 0) }
        return CopiesScene(copies: copies, speakers: speakers)
    }
}
