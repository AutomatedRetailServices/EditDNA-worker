import AVFoundation
import Foundation
import MediaToolbox

// MARK: - Build 17: keyframes, per-clip volume / mute, Clean up voice
//
// Draft fields (the server's names, cutsell_worker/keyframes.py · serde.py):
//   keyframes[]      keyframe_id · target video|overlay · source_asset_id + source_time (video) ·
//                    overlay_id + time (overlay) · scale · x · y · rotation · origin ai|user · kind · group
//   audio_clips[]    muted
//   selected[]       clean_voice
//   draft            master_volume (0–2) · master_muted
//
// Interpolation is the server's (21 Oct, CapCut): the video keyframes are ONE track over the whole edited
// video (each sits where its source moment plays), so the picture moves smoothly across joins; an
// overlay's keyframes are its own track. The value is held before the first and after the last, and
// between two keyframes it moves with the first one's curve (ease in-out by default, or linear /
// ease in / ease out). Video pans are limited to what the zoom allows (|x| <= (scale - 1) / 2).

/// A framing: zoom, position (fractions of the frame) and a clockwise turn in degrees.
struct TransformValue: Equatable {
    var scale: Double = 1
    var x: Double = 0
    var y: Double = 0
    var rotation: Double = 0
    // Match motor (5 Dec, keyframes.py): the other knobs. Neutral = nothing changes.
    var tiltX: Double = 0          // degrees, -60...60 (leans back / forward)
    var tiltY: Double = 0          // degrees, -60...60 (turns left / right)
    var blur: Double = 0           // 0...1 (1 = sigma 2.5 % of the frame width)
    var opacity: Double = 1        // 0...1 (0 = black)
    var brightness: Double = 0     // -1...1 (+1 = white flash)
    var shake: Double = 0          // 0...1
    var shakeSpeed: Double = 8     // shakes per second
    /// bezier curve's control points [x1, y1, x2, y2] (only for curve .bezier); not interpolated.
    var curveControl: [Double]? = nil

    static let identity = TransformValue()
    var isIdentity: Bool { abs(scale - 1) < 0.0005 && abs(x) < 0.0005 && abs(y) < 0.0005 && abs(rotation) < 0.01 && !hasEffects }
    /// Some knob beyond zoom / pan / turn is in use (tilt, blur, opacity, brightness, shake).
    var hasEffects: Bool {
        abs(tiltX) > 0.01 || abs(tiltY) > 0.01 || blur > 0.0005 || opacity < 0.9995 || abs(brightness) > 0.0005 || shake > 0.0005
    }

    /// The video can't be zoomed out below 100 % nor panned past its edges at that zoom.
    var clampedForVideo: TransformValue {
        var value = self.clampedKnobs
        value.scale = min(5, max(1, scale))
        let room = (value.scale - 1) / 2
        value.x = min(room, max(-room, x))
        value.y = min(room, max(-room, y))
        value.rotation = min(720, max(-720, rotation))
        return value
    }

    var clampedKnobs: TransformValue {
        var value = self
        value.tiltX = min(60, max(-60, tiltX)); value.tiltY = min(60, max(-60, tiltY))
        value.blur = min(1, max(0, blur)); value.opacity = min(1, max(0, opacity))
        value.brightness = min(1, max(-1, brightness)); value.shake = min(1, max(0, shake))
        value.shakeSpeed = min(30, max(1, shakeSpeed))
        return value
    }

    var clampedForOverlay: TransformValue {
        var value = self
        value.scale = min(5, max(0.2, scale))
        value.x = min(1, max(-1, x))
        value.y = min(1, max(-1, y))
        value.rotation = min(720, max(-720, rotation))
        return value
    }
}

/// How the value moves from a keyframe to the next one (keyframes.CURVES on the server).
enum KeyframeCurve: String, CaseIterable, Identifiable {
    case easeInOut = "ease_in_out", linear, easeIn = "ease_in", easeOut = "ease_out"
    // Match motor (5 Dec): curves Selly / a reference may use; the Curve menu keeps the four above.
    case hold, bounce, overshoot, bezier
    static var allCases: [KeyframeCurve] { [.easeInOut, .linear, .easeIn, .easeOut] }
    var id: String { rawValue }
    var title: String {
        switch self {
        case .linear: return "Linear"
        case .easeIn: return "Ease in"
        case .easeOut: return "Ease out"
        case .easeInOut: return "Ease in-out"
        case .hold: return "Hold"
        case .bounce: return "Bounce"
        case .overshoot: return "Overshoot"
        case .bezier: return "Custom"
        }
    }
    /// keyframes._ease on the server (same numbers).
    func apply(_ u: Double, control: [Double]? = nil) -> Double {
        let v = max(0, min(1, u))
        switch self {
        case .linear: return v
        case .easeIn: return v * v
        case .easeOut: return v * (2 - v)
        case .easeInOut: return v * v * (3 - 2 * v)
        case .hold: return v < 1 ? 0 : 1
        case .bounce:
            let n = 7.5625, d = 2.75
            if v < 1 / d { return n * v * v }
            if v < 2 / d { let w = v - 1.5 / d; return n * w * w + 0.75 }
            if v < 2.5 / d { let w = v - 2.25 / d; return n * w * w + 0.9375 }
            let w = v - 2.625 / d; return n * w * w + 0.984375
        case .overshoot:
            let c = 1.70158, w = v - 1
            return 1 + (c + 1) * w * w * w + c * w * w
        case .bezier:
            let samples = Self.bezierSamples(control ?? [0.42, 0, 0.58, 1])
            for (a, b) in zip(samples, samples.dropFirst()) where v <= b.0 {
                return a.1 + (b.1 - a.1) * (v - a.0) / max(1e-9, b.0 - a.0)
            }
            return samples.last?.1 ?? v
        }
    }

    /// keyframes.bezier_samples: 9 (u, value) points, x(s) = u by bisection.
    static func bezierSamples(_ c: [Double]) -> [(Double, Double)] {
        guard c.count == 4 else { return [(0, 0), (1, 1)] }
        func coord(_ s: Double, _ a: Double, _ b: Double) -> Double {
            3 * a * s * (1 - s) * (1 - s) + 3 * b * s * s * (1 - s) + s * s * s
        }
        return (0...8).map { i in
            let u = Double(i) / 8
            var lo = 0.0, hi = 1.0
            for _ in 0..<40 { let mid = (lo + hi) / 2; if coord(mid, c[0], c[2]) < u { lo = mid } else { hi = mid } }
            return (u, coord((lo + hi) / 2, c[1], c[3]))
        }
    }
}

struct TransformKeyframe: Identifiable, Equatable {
    enum Target: String { case video, overlay }

    let id: String
    var target: Target
    var sourceAssetID = ""
    var sourceTime = 0.0
    var overlayID = ""
    var time = 0.0
    var value = TransformValue.identity
    var origin = "user"
    var kind = "key"
    var group = ""
    var curve = KeyframeCurve.easeInOut

    var isAI: Bool { origin == "ai" }

    init(id: String, target: Target, value: TransformValue) {
        self.id = id
        self.target = target
        self.value = value
    }

    init?(_ object: [String: JSONValue]) {
        guard let id = object["keyframe_id"]?.stringValue,
              let target = Target(rawValue: object["target"]?.stringValue ?? "video") else { return nil }
        self.id = id
        self.target = target
        value = TransformValue(scale: object["scale"]?.doubleValue ?? 1, x: object["x"]?.doubleValue ?? 0,
                               y: object["y"]?.doubleValue ?? 0, rotation: object["rotation"]?.doubleValue ?? 0,
                               tiltX: object["tilt_x"]?.doubleValue ?? 0, tiltY: object["tilt_y"]?.doubleValue ?? 0,
                               blur: object["blur"]?.doubleValue ?? 0, opacity: object["opacity"]?.doubleValue ?? 1,
                               brightness: object["brightness"]?.doubleValue ?? 0, shake: object["shake"]?.doubleValue ?? 0,
                               shakeSpeed: object["shake_speed"]?.doubleValue ?? 8,
                               curveControl: object["bezier"]?.arrayValue?.compactMap(\.doubleValue))
        origin = object["origin"]?.stringValue == "ai" ? "ai" : "user"
        kind = object["kind"]?.stringValue ?? "key"
        group = object["group"]?.stringValue ?? ""
        curve = KeyframeCurve(rawValue: object["curve"]?.stringValue ?? "") ?? .easeInOut
        if target == .video {
            sourceAssetID = object["source_asset_id"]?.stringValue ?? ""
            sourceTime = object["source_time"]?.doubleValue ?? 0
        } else {
            guard let overlay = object["overlay_id"]?.stringValue else { return nil }
            overlayID = overlay
            time = object["time"]?.doubleValue ?? 0
        }
    }

    var json: [String: JSONValue] {
        func r(_ value: Double, _ places: Double) -> JSONValue { .number((value * places).rounded() / places) }
        let v = target == .video ? value.clampedForVideo : value.clampedForOverlay
        var object: [String: JSONValue] = [
            "keyframe_id": .string(id), "target": .string(target.rawValue),
            "scale": r(v.scale, 10_000), "x": r(v.x, 10_000), "y": r(v.y, 10_000), "rotation": r(v.rotation, 100),
            "origin": .string(origin), "kind": .string(kind),
        ]
        if !group.isEmpty { object["group"] = .string(group) }
        if curve != .easeInOut { object["curve"] = .string(curve.rawValue) }
        if curve == .bezier, let control = value.curveControl, control.count == 4 { object["bezier"] = .array(control.map { .number($0) }) }
        // Match knobs: only when not neutral, so an edited old draft stays as it was.
        let knobs = v.clampedKnobs
        for (key, number, neutral, places) in [("tilt_x", knobs.tiltX, 0.0, 100.0), ("tilt_y", knobs.tiltY, 0, 100),
                                               ("blur", knobs.blur, 0, 10_000), ("opacity", knobs.opacity, 1, 10_000),
                                               ("brightness", knobs.brightness, 0, 10_000), ("shake", knobs.shake, 0, 10_000),
                                               ("shake_speed", knobs.shakeSpeed, 8, 100)] where abs(number - neutral) > 1e-9 {
            object[key] = r(number, places)
        }
        if target == .video {
            object["source_asset_id"] = .string(sourceAssetID)
            object["source_time"] = r(sourceTime, 1000)
        } else {
            object["overlay_id"] = .string(overlayID)
            object["time"] = r(max(0, time), 1000)
        }
        return object
    }
}

enum KeyframeMath {
    static func ease(_ u: Double) -> Double {
        let v = max(0, min(1, u))
        return v * v * (3 - 2 * v)
    }

    /// The server's keyframes.value_at, for all four values at once.
    static func value(_ points: [(time: Double, value: TransformValue)], at time: Double) -> TransformValue {
        value(points.map { ($0.time, $0.value, KeyframeCurve.easeInOut) }, at: time)
    }

    /// The same with each keyframe's curve (the curve of the keyframe a move starts from).
    static func value(_ points: [(time: Double, value: TransformValue, curve: KeyframeCurve)], at time: Double) -> TransformValue {
        guard let first = points.first, let last = points.last else { return .identity }
        if time <= first.time { return first.value }
        if time >= last.time { return last.value }
        for (a, b) in zip(points, points.dropFirst()) where a.time <= time && time <= b.time {
            let span = b.time - a.time
            let e = span <= 1e-9 ? 0 : a.curve.apply((time - a.time) / span, control: a.value.curveControl)
            func mix(_ p: Double, _ q: Double) -> Double { p + (q - p) * e }
            return TransformValue(scale: mix(a.value.scale, b.value.scale), x: mix(a.value.x, b.value.x),
                                  y: mix(a.value.y, b.value.y), rotation: mix(a.value.rotation, b.value.rotation),
                                  tiltX: mix(a.value.tiltX, b.value.tiltX), tiltY: mix(a.value.tiltY, b.value.tiltY),
                                  blur: mix(a.value.blur, b.value.blur), opacity: mix(a.value.opacity, b.value.opacity),
                                  brightness: mix(a.value.brightness, b.value.brightness),
                                  shake: mix(a.value.shake, b.value.shake), shakeSpeed: mix(a.value.shakeSpeed, b.value.shakeSpeed))
        }
        return last.value
    }

    /// One Auto Zoom AI push-in (the cut engine's `zoom_keyframes` item) as its four keyframes: the
    /// same curve the export always drew (keyframes.zoom_to_keyframes on the server).
    /// Smart zoom (16 Nov 2026): `ramp_in` / `ramp_out` (how fast it zooms in and back: a punch-in, a slow
    /// push-in, a reveal) and the pan `x` / `y` towards her face or the product. Missing = the old 0.4 s, centred.
    static func keyframes(fromZoom zoom: [String: JSONValue]) -> [TransformKeyframe] {
        guard let t = zoom["source_time"]?.doubleValue else { return [] }
        let d = zoom["duration"]?.doubleValue ?? 1.5
        let s = zoom["scale"]?.doubleValue ?? 1.08
        let base = zoom["keyframe_id"]?.stringValue ?? "z\(Int(t * 1000))"
        let (rIn, rOut) = zoomRamps(duration: d, rampIn: zoom["ramp_in"]?.doubleValue, rampOut: zoom["ramp_out"]?.doubleValue)
        let room = max(0, (s - 1) / 2)          // never an empty edge
        let x = min(room, max(-room, zoom["x"]?.doubleValue ?? 0))
        let y = min(room, max(-room, zoom["y"]?.doubleValue ?? 0))
        let steps: [(Double, TransformValue)] = [
            (t, TransformValue(scale: 1)), (t + rIn, TransformValue(scale: s, x: x, y: y)),
            (t + d - rOut, TransformValue(scale: s, x: x, y: y)), (t + d, TransformValue(scale: 1)),
        ]
        return steps.enumerated().map { index, step in
            var key = TransformKeyframe(id: "\(base)-\(index + 1)", target: .video, value: step.1)
            key.sourceAssetID = zoom["source_asset_id"]?.stringValue ?? ""
            key.sourceTime = (step.0 * 1000).rounded() / 1000
            key.origin = zoom["origin"]?.stringValue == "user" ? "user" : "ai"
            key.kind = zoom["kind"]?.stringValue ?? "key"
            key.group = base
            return key
        }
    }

    /// Seconds to zoom in and to come back (keyframes.zoom_ramps on the server: same rule).
    static func zoomRamps(duration: Double, rampIn: Double?, rampOut: Double?) -> (Double, Double) {
        let d = max(0, duration)
        let standard = min(0.4, d / 3)
        var rIn = min(max(0, (rampIn ?? 0) > 0 ? rampIn! : standard), d)
        var rOut = min(max(0, (rampOut ?? 0) > 0 ? rampOut! : standard), d)
        if rIn + rOut > d, rIn + rOut > 0 {
            let k = d / (rIn + rOut)
            rIn *= k
            rOut *= k
        }
        return (rIn, rOut)
    }
}

/// What a keyframe belongs to: a video clip or an overlay.
enum KeyframeTarget: Equatable {
    case video(String)
    case overlay(String)

    /// For Diagnostics (no ids).
    var logName: String { if case .video = self { return "video_clip" } else { return "overlay" } }
}

/// A ◇ on the timeline.
struct KeyframeMark: Identifiable, Equatable {
    let id: String
    /// Where it is on the edited timeline.
    let time: Double
    let target: KeyframeTarget
    let isAI: Bool
}

/// What the Volume panel works on (Figma 1119:990: "Selected clip" or "Whole video").
enum VolumeTarget: Equatable {
    case whole
    case video(String)
    case audio(String)
    case overlay(String)

    /// For Diagnostics (no ids).
    var logName: String {
        switch self {
        case .whole: return "whole_video"
        case .video: return "video_clip"
        case .audio: return "audio_clip"
        case .overlay: return "video_overlay"
        }
    }
}

extension DraftEditorViewModel {
    // MARK: Keyframes

    /// The draft carries the keyframes list (it then replaces the legacy `zoom_keyframes`).
    var keyframesSet: Bool { displayDraft?["keyframes"]?.arrayValue != nil }

    var transformKeyframes: [TransformKeyframe] {
        displayDraft?["keyframes"]?.arrayValue?.compactMap(\.objectValue).compactMap(TransformKeyframe.init) ?? []
    }

    /// The keyframes that are drawn: the creator's always, the AI's only with Auto Zoom AI on.
    var activeKeyframes: [TransformKeyframe] {
        let auto = autoZoomEnabled
        return transformKeyframes.filter { !$0.isAI || auto }
    }

    /// A cut made by the engine has its Auto Zoom AI push-ins as `zoom_keyframes`: they become
    /// normal keyframes once (one save), so the creator can move, edit or delete them like any other.
    /// 21 Oct: a draft that already had keyframes (the creator's, or adopted earlier) still gets the AI
    /// push-ins it does not carry yet -- "Keyframes: 0 (0 from Auto Zoom AI)" came from this guard.
    /// A push-in the creator deleted (`zoom_removed`) never comes back.
    func adoptLegacyZoomKeyframes() {
        let zooms = displayDraft?["zoom_keyframes"]?.arrayValue?.compactMap(\.objectValue) ?? []
        guard !zooms.isEmpty else { return }
        let have = Set(transformKeyframes.map(\.group).filter { !$0.isEmpty })
        let removed = displayDraft?["zoom_removed"]?.arrayValue?.compactMap(\.objectValue) ?? []
        let live = zooms.filter { zoom in
            let source = zoom["source_asset_id"]?.stringValue ?? ""
            let time = zoom["source_time"]?.doubleValue ?? -99
            let group = zoom["keyframe_id"]?.stringValue ?? "z\(Int(time * 1000))"
            return !have.contains(group) && !removed.contains { ($0["source_asset_id"]?.stringValue ?? "") == source
                && abs(($0["source_time"]?.doubleValue ?? -1) - time) <= 0.25 }
        }
        let keys = live.flatMap(KeyframeMath.keyframes(fromZoom:))
        guard !keys.isEmpty || !keyframesSet else { return }
        applyDraftChange { object in Self.setKeyframes(&object) { $0 + keys } }
        #if DEBUG
        NSLog("CUTSELLB17 adopt_ai_zooms zooms=%d keyframes=%d marks=%d auto_zoom=%@", zooms.count, keys.count,
              videoKeyframeMarks.count, autoZoomEnabled ? "on" : "off")
        #endif
    }

    private static func setKeyframes(_ object: inout [String: JSONValue], _ transform: ([TransformKeyframe]) -> [TransformKeyframe]) {
        let items = object["keyframes"]?.arrayValue?.compactMap(\.objectValue).compactMap(TransformKeyframe.init) ?? []
        object["keyframes"] = .array(transform(items).map { .object($0.json) })
    }

    private func clip(_ clipID: String) -> [String: JSONValue]? {
        selectedClips.first { $0["clip_id"]?.stringValue == clipID }
    }

    /// The keyframes of one video clip (its source window), sorted.
    func videoKeyframes(clipID: String, active: Bool = true) -> [TransformKeyframe] {
        guard let clip = clip(clipID) else { return [] }
        let source = clip["source_asset_id"]?.stringValue ?? ""
        let start = clip["start"]?.doubleValue ?? 0
        let end = clip["end"]?.doubleValue ?? start
        return (active ? activeKeyframes : transformKeyframes)
            .filter { $0.target == .video && ($0.sourceAssetID.isEmpty || $0.sourceAssetID == source)
                && $0.sourceTime >= start - 1e-6 && $0.sourceTime <= end + 1e-6 }
            .sorted { $0.sourceTime < $1.sourceTime }
    }

    func overlayKeyframes(overlayID: String) -> [TransformKeyframe] {
        transformKeyframes.filter { $0.target == .overlay && $0.overlayID == overlayID }.sorted { $0.time < $1.time }
    }

    /// The clip under the cursor at `time`.
    func clipWindow(at time: Double) -> EditorTracks.ClipWindow? {
        let windows = EditorTracks.clipWindows(self)
        return windows.first { time >= $0.start && time < $0.end } ?? (time >= (windows.last?.end ?? 0) - 0.01 ? windows.last : nil)
    }

    /// Every drawn video keyframe on the edited timeline, in order: ONE track for the whole video
    /// (the server's keyframes.timeline_track) -- the framing glides across joins, never jumps.
    var videoTrack: [(time: Double, value: TransformValue, curve: KeyframeCurve)] {
        var points: [(time: Double, value: TransformValue, curve: KeyframeCurve)] = []
        let windows = EditorTracks.clipWindows(self)
        let active = activeKeyframes.filter { $0.target == .video }
        guard !active.isEmpty else { return [] }
        for key in active {
            guard let window = windows.first(where: { w in
                let sourceEnd = w.sourceStart + (w.end - w.start) * w.speed
                return (key.sourceAssetID.isEmpty || key.sourceAssetID == (w.sourceID ?? ""))
                    && key.sourceTime >= w.sourceStart - 1e-6 && key.sourceTime <= sourceEnd + 1e-6
            }) else { continue }
            points.append((window.time(ofSource: key.sourceTime), key.value, key.curve))
        }
        return points.sorted { $0.time < $1.time }
    }

    /// The video's framing at timeline `time` (the export's perspective warp).
    func videoTransform(at time: Double) -> TransformValue {
        let track = videoTrack
        let base = track.isEmpty ? TransformValue.identity : KeyframeMath.value(track, at: time).clampedForVideo
        // Match motor: transitions at cuts are knob bursts layered on her framing (transitions.py).
        let effects = transitionTrack
        guard !effects.isEmpty else { return base }
        return MatchMotor.compose(base, KeyframeMath.value(effects, at: time))
    }

    /// The draft's transitions as one effect track on the edited timeline (transitions.effect_track).
    var transitionTrack: [(time: Double, value: TransformValue, curve: KeyframeCurve)] {
        guard let items = displayDraft?["transitions"]?.arrayValue, !items.isEmpty else { return [] }
        let windows = EditorTracks.clipWindows(self)
        return MatchMotor.effectTrack(items.compactMap(\.objectValue), cuts: windows.map { ($0.clipID, $0.start, $0.end) })
    }

    /// The ◇ before / after the white line (‹ ›), for the target's own keyframes.
    func neighbourKeyframe(of target: KeyframeTarget, from time: Double, forward: Bool) -> KeyframeMark? {
        let marks: [KeyframeMark]
        switch target {
        case .video: marks = videoKeyframeMarks.filter { !$0.isAI || autoZoomEnabled }
        case .overlay(let id): marks = overlayKeyframeMarks(overlayID: id)
        }
        return forward ? marks.first { $0.time > time + 0.05 } : marks.last { $0.time < time - 0.05 }
    }

    /// The target has at least one ◇: a framing made with the fingers then becomes a keyframe at
    /// the white line by itself (CapCut).
    func hasKeyframes(_ target: KeyframeTarget) -> Bool {
        switch target {
        case .video: return activeKeyframes.contains { $0.target == .video }
        case .overlay(let id): return !overlayKeyframes(overlayID: id).isEmpty
        }
    }

    func keyframeCurve(id: String) -> KeyframeCurve {
        transformKeyframes.first { $0.id == id }?.curve ?? .easeInOut
    }

    func setKeyframeCurve(id: String, _ curve: KeyframeCurve) {
        CutSellDiagnostics.log("keyframe_curve", ["curve": curve.rawValue])
        applyDraftChange { object in
            Self.setKeyframes(&object) { keys in keys.map { key in
                guard key.id == id else { return key }
                var changed = key
                changed.curve = curve
                return changed
            } }
        }
    }

    /// An overlay's framing at timeline `time` (on top of its own place, size and turn).
    func overlayTransform(id: String, at time: Double) -> TransformValue {
        guard let overlay = overlaysOnScreen.first(where: { $0.id == id }) else { return .identity }
        let keys = overlayKeyframes(overlayID: id)
        guard !keys.isEmpty else { return .identity }
        return KeyframeMath.value(keys.map { ($0.time, $0.value, $0.curve) }, at: time - overlay.start).clampedForOverlay
    }

    /// Every video ◇ on the edited timeline (AI ones dimmed while Auto Zoom AI is off).
    var videoKeyframeMarks: [KeyframeMark] {
        var marks: [KeyframeMark] = []
        for window in EditorTracks.clipWindows(self) {
            for key in videoKeyframes(clipID: window.clipID, active: false) {
                marks.append(KeyframeMark(id: key.id, time: window.time(ofSource: key.sourceTime),
                                          target: .video(window.clipID), isAI: key.isAI))
            }
        }
        return marks.sorted { $0.time < $1.time }
    }

    func overlayKeyframeMarks(overlayID: String) -> [KeyframeMark] {
        guard let overlay = overlaysOnScreen.first(where: { $0.id == overlayID }) else { return [] }
        return overlayKeyframes(overlayID: overlayID).map {
            KeyframeMark(id: $0.id, time: overlay.start + $0.time, target: .overlay(overlayID), isAI: false)
        }
    }

    /// The ◇ under the cursor for this target (filled button: tapping it deletes it).
    func keyframe(at time: Double, target: KeyframeTarget, tolerance: Double = 0.05) -> KeyframeMark? {
        let marks: [KeyframeMark]
        switch target {
        case .video(let clipID): marks = videoKeyframeMarks.filter { $0.target == .video(clipID) }
        case .overlay(let id): marks = overlayKeyframeMarks(overlayID: id)
        }
        return marks.filter { abs($0.time - time) <= tolerance }.min { abs($0.time - time) < abs($1.time - time) }
    }

    /// The current framing of a target at `time` (where a new keyframe starts from).
    func transform(of target: KeyframeTarget, at time: Double) -> TransformValue {
        switch target {
        case .video: return videoTransform(at: time)
        case .overlay(let id): return overlayTransform(id: id, at: time)
        }
    }

    /// ◇: a keyframe with this framing at `time`. Nil when the cursor is not on the target.
    @discardableResult
    func addKeyframe(target: KeyframeTarget, at time: Double, value: TransformValue) -> String? {
        let id = "kf_" + UUID().uuidString.prefix(8).lowercased()
        var key: TransformKeyframe
        switch target {
        case .video(let clipID):
            guard let window = EditorTracks.clipWindows(self).first(where: { $0.clipID == clipID }),
                  time >= window.start - 0.01, time <= window.end + 0.01 else { return nil }
            key = TransformKeyframe(id: id, target: .video, value: value.clampedForVideo)
            key.sourceAssetID = window.sourceID ?? ""
            let into = min(max(0, time - window.start), max(0, window.end - window.start - 0.01))
            key.sourceTime = (window.source(at: window.start + into) * 1000).rounded() / 1000
        case .overlay(let overlayID):
            guard let overlay = overlaysOnScreen.first(where: { $0.id == overlayID }),
                  time >= overlay.start - 0.01, time <= overlay.end + 0.01 else { return nil }
            key = TransformKeyframe(id: id, target: .overlay, value: value.clampedForOverlay)
            key.overlayID = overlayID
            key.time = min(max(0, time - overlay.start), overlay.end - overlay.start)
        }
        let made = key
        applyDraftChange { object in Self.setKeyframes(&object) { $0 + [made] } }
        CutSellDiagnostics.log("keyframe_added", ["target": target.logName, "at": String(format: "%.2f", time),
                                                  "scale": String(format: "%.3f", made.value.scale),
                                                  "rotation": String(format: "%.1f", made.value.rotation)])
        #if DEBUG
        NSLog("CUTSELLB17 keyframe_add target=%@ at=%.2f scale=%.3f x=%.3f y=%.3f rotation=%.1f",
              made.target.rawValue, time, made.value.scale, made.value.x, made.value.y, made.value.rotation)
        #endif
        return id
    }

    func updateKeyframe(id: String, value: TransformValue) {
        CutSellDiagnostics.log("keyframe_changed", ["scale": String(format: "%.3f", value.scale),
                                                    "rotation": String(format: "%.1f", value.rotation)])
        applyDraftChange { object in
            Self.setKeyframes(&object) { keys in keys.map { key in
                guard key.id == id else { return key }
                var changed = key
                changed.value = value
                return changed
            } }
        }
    }

    /// Drag a ◇ to another moment (inside its own clip / overlay).
    func moveKeyframe(id: String, to time: Double) {
        guard let key = transformKeyframes.first(where: { $0.id == id }) else { return }
        var moved = key
        switch key.target {
        case .video:
            guard let mark = videoKeyframeMarks.first(where: { $0.id == id }), case .video(let clipID) = mark.target,
                  let window = EditorTracks.clipWindows(self).first(where: { $0.clipID == clipID }) else { return }
            let at = min(max(time, window.start), window.end - 0.01)
            moved.sourceTime = (window.source(at: at) * 1000).rounded() / 1000
        case .overlay:
            guard let overlay = overlaysOnScreen.first(where: { $0.id == key.overlayID }) else { return }
            moved.time = min(max(0, time - overlay.start), overlay.end - overlay.start)
        }
        let result = moved
        CutSellDiagnostics.log("keyframe_moved", ["to": String(format: "%.2f", time)])
        applyDraftChange { object in Self.setKeyframes(&object) { $0.map { $0.id == id ? result : $0 } } }
    }

    func deleteKeyframe(id: String) {
        let key = transformKeyframes.first { $0.id == id }
        CutSellDiagnostics.log("keyframe_deleted", ["ai": String(key?.isAI ?? false)])
        // The last ◇ of an AI push-in: that push-in is deleted for good (a new cut never adds it back).
        let zoom: [String: JSONValue]? = {
            guard let key, key.isAI, !key.group.isEmpty,
                  !transformKeyframes.contains(where: { $0.id != id && $0.group == key.group }) else { return nil }
            return displayDraft?["zoom_keyframes"]?.arrayValue?.compactMap(\.objectValue)
                .first { $0["keyframe_id"]?.stringValue == key.group }
        }()
        applyDraftChange { object in
            Self.setKeyframes(&object) { $0.filter { $0.id != id } }
            if let zoom {
                var removed = object["zoom_removed"]?.arrayValue ?? []
                removed.append(.object(["source_asset_id": zoom["source_asset_id"] ?? .string(""),
                                        "source_time": zoom["source_time"] ?? .number(0)]))
                object["zoom_removed"] = .array(removed)
            }
        }
    }

    // MARK: Volume and Mute per clip, or for the whole video

    var masterVolume: Double { displayDraft?["master_volume"]?.doubleValue ?? 1 }
    var masterMuted: Bool { displayDraft?["master_muted"]?.boolValue ?? false }

    /// The video's level before it was silenced (per cut, for this session).
    private static var videoLevelBeforeMute: [String: Double] = [:]

    /// Build 18: "Whole video" and the video row's speaker are ONE thing: the video's own sound
    /// (every clip). Sounds, voices and music are never silenced by it. A draft from build 17 that
    /// silenced or turned down the whole mix (`master_*`) becomes the same setting on the video's
    /// own sound, once, when the editor opens.
    func adoptLegacyMasterVolume() {
        guard let draft = displayDraft, draft["master_muted"] != nil || draft["master_volume"] != nil else { return }
        let muted = masterMuted
        let level = masterVolume
        let video = videoVolume
        applyDraftChange { object in
            object["master_muted"] = nil
            object["master_volume"] = nil
            let value = muted ? 0 : (min(2, max(0, video * level)) * 100).rounded() / 100
            object["video_volume"] = abs(value - 1) < 0.005 ? nil : .number(value)
        }
        if muted { Self.videoLevelBeforeMute[project.projectID] = video }
        CutSellDiagnostics.log("legacy_master_volume_adopted", ["muted": String(muted), "level": String(format: "%.2f", level)])
    }

    /// The video row's speaker: silences every clip's own sound, or brings all of it back.
    func toggleVideoSound() -> Bool {
        let mute = !isMuted(.whole)
        setMuted(.whole, mute)
        return mute
    }

    func volumeTarget(for selection: EditorSelection?) -> VolumeTarget {
        switch selection {
        case .video(let id): return .video(id)
        case .voiceOver(let id), .sound(let id): return .audio(id)
        case .overlay(let id, isText: false):
            return overlaysOnScreen.first { $0.id == id }?.kind == .video ? .overlay(id) : .whole
        default: return .whole
        }
    }

    func volume(of target: VolumeTarget) -> Double {
        switch target {
        case .whole: return videoVolume
        case .video(let id): return clip(id)?["audio_volume"]?.doubleValue ?? 1
        case .audio(let id): return audioClips.first { $0.id == id }?.volume ?? 1
        case .overlay(let id): return overlayStyle(id).volume
        }
    }

    func isMuted(_ target: VolumeTarget) -> Bool {
        switch target {
        case .whole: return videoVolume <= 0.001
        case .video(let id):
            guard let clip = clip(id) else { return false }
            return clip["audio_muted"]?.boolValue == true || (clip["audio_volume"]?.doubleValue ?? 1) <= 0.001
        case .audio(let id): return audioClips.first { $0.id == id }.map { $0.muted || $0.volume <= 0.001 } ?? false
        case .overlay(let id): return overlayStyle(id).muted
        }
    }

    /// The level (0...2) for the target; a muted target keeps its level for when it is unmuted.
    func setVolume(_ target: VolumeTarget, _ volume: Double) {
        let value = (min(2, max(0, volume)) * 100).rounded() / 100
        switch target {
        case .whole:
            setVideoVolume(value)
        case .video(let id):
            applyDraftChange { object in
                Self.mapClips(&object) { clips in clips.map { clip in
                    guard clip["clip_id"]?.stringValue == id else { return clip }
                    var clip = clip
                    clip["audio_volume"] = .number(value)
                    if value > 0.001 { clip["audio_muted"] = .bool(false) }
                    return clip
                } }
            }
        case .audio(let id):
            updateAudioClip(id: id) { $0.volume = value; if value > 0.001 { $0.muted = false } }
        case .overlay(let id):
            setOverlayStyle(id: id) { $0.volume = value; if value > 0.001 { $0.muted = false } }
        }
    }

    func setMuted(_ target: VolumeTarget, _ muted: Bool) {
        CutSellDiagnostics.log(muted ? "mute_on" : "mute_off", ["target": target.logName])
        switch target {
        case .whole:
            if muted {
                if videoVolume > 0.001 { Self.videoLevelBeforeMute[project.projectID] = videoVolume }
                setVideoVolume(0)
            } else {
                // Everything the video says comes back: its level, and every clip silenced on its own.
                let level = max(0.05, Self.videoLevelBeforeMute[project.projectID] ?? 1)
                applyDraftChange { object in
                    object["video_volume"] = abs(level - 1) < 0.005 ? nil : .number((level * 100).rounded() / 100)
                    object["master_muted"] = nil
                    Self.mapClips(&object) { clips in clips.map { clip in
                        var clip = clip
                        if clip["audio_muted"]?.boolValue == true { clip["audio_muted"] = .bool(false) }
                        if (clip["audio_volume"]?.doubleValue ?? 1) <= 0.001 { clip["audio_volume"] = .number(1) }
                        return clip
                    } }
                }
            }
        case .video(let id):
            applyDraftChange { object in
                Self.mapClips(&object) { clips in clips.map { clip in
                    guard clip["clip_id"]?.stringValue == id else { return clip }
                    var clip = clip
                    clip["audio_muted"] = .bool(muted)
                    // Unmuting a clip that was silenced at 0 % brings it back at 100 %.
                    if !muted, (clip["audio_volume"]?.doubleValue ?? 1) <= 0.001 { clip["audio_volume"] = .number(1) }
                    return clip
                } }
            }
        case .audio(let id):
            updateAudioClip(id: id) { $0.muted = muted; if !muted, $0.volume <= 0.001 { $0.volume = 1 } }
        case .overlay(let id):
            setOverlayStyle(id: id) { $0.muted = muted; if !muted, $0.volume <= 0.001 { $0.volume = 1 } }
        }
    }

    /// A clip whose sound is silent (shows a mute icon on the timeline).
    func clipIsSilent(_ clipID: String) -> Bool { isMuted(.video(clipID)) }

    // MARK: Clean up voice

    /// Which cleaned copies a target plays, and whether its Clean up is on.
    func cleanKeys(for target: VolumeTarget) -> [CleanAudioKey] {
        switch target {
        case .whole:
            return Array(Set(selectedClips.compactMap { $0["source_asset_id"]?.stringValue })).sorted().map { .source($0) }
        case .video(let id):
            return clip(id)?["source_asset_id"]?.stringValue.map { [.source($0)] } ?? []
        case .audio(let id):
            guard let item = audioClips.first(where: { $0.id == id }), item.kind != .sfx, let asset = item.assetID else { return [] }
            return [.asset(asset)]
        case .overlay: return []
        }
    }

    func cleanUpOn(_ target: VolumeTarget) -> Bool {
        switch target {
        case .whole: return videoCleanVoice
        case .video(let id): return videoCleanVoice || clip(id)?["clean_voice"]?.boolValue == true
        case .audio(let id): return audioClips.first { $0.id == id }?.clean ?? false
        case .overlay: return false
        }
    }

    /// Clean up On / Off. On asks the server for the cleaned copy (the preview plays it once ready).
    func setCleanUp(_ target: VolumeTarget, _ on: Bool) {
        switch target {
        case .whole: setVideoCleanVoice(on)
        case .video(let id):
            applyDraftChange { object in
                Self.mapClips(&object) { clips in clips.map { clip in
                    guard clip["clip_id"]?.stringValue == id else { return clip }
                    var clip = clip
                    clip["clean_voice"] = on ? .bool(true) : nil
                    return clip
                } }
            }
        case .audio(let id): updateAudioClip(id: id) { $0.clean = on }
        case .overlay: return
        }
        guard on else { return }
        // Made on the server: this video goes up now, and the cleaned copy is asked for when it is there (load()).
        if onPhone { LocalFirst.shared.goOnline(project.projectID); return }
        for key in cleanKeys(for: target) { CleanAudioCenter.shared.request(key, project: project) }
    }

    /// The editor opened: fetch (or ask for) every cleaned copy the draft already uses.
    func resumeCleanAudio() {
        var keys: [CleanAudioKey] = []
        if videoCleanVoice { keys += cleanKeys(for: .whole) }
        for clip in selectedClips where clip["clean_voice"]?.boolValue == true {
            if let source = clip["source_asset_id"]?.stringValue { keys.append(.source(source)) }
        }
        for item in audioClips where item.clean && item.kind != .sfx {
            if let asset = item.assetID { keys.append(.asset(asset)) }
        }
        for key in Set(keys) { CleanAudioCenter.shared.request(key, project: project) }
    }

    /// Whether a video clip plays the cleaned sound of its source.
    func clipPlaysCleaned(_ clip: [String: JSONValue]) -> Bool {
        videoCleanVoice || clip["clean_voice"]?.boolValue == true
    }
}

// MARK: - Cleaned copies (made on the server, played here)

enum CleanAudioKey: Hashable {
    case source(String)
    case asset(String)

    var target: String { if case .source = self { return "source" } else { return "asset" } }
    var id: String { switch self { case .source(let id), .asset(let id): return id } }
    var fileName: String {
        let safe = String(id.unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) || $0 == "_" || $0 == "-" })
        return "\(target)-\(safe).m4a"
    }
}

/// Asks the server for cleaned copies, follows their progress ("Cleaning… 40%") and keeps the
/// finished files on this iPhone for the preview. The export uses the same stored copy.
@MainActor
final class CleanAudioCenter: ObservableObject {
    static let shared = CleanAudioCenter()

    enum State: Equatable {
        case cleaning(Int)
        case ready(URL)
        case failed
    }

    @Published private(set) var states: [String: State] = [:]
    private var running: Set<String> = []

    private struct Answer: Decodable {
        let status: String
        let progress: Int?
        let url: String?
    }

    private struct Body: Encodable {
        let user_id: String
        let target: String
        let id: String
    }

    private func slot(_ key: CleanAudioKey, _ project: Project) -> String { "\(project.projectID)|\(key.target)|\(key.id)" }

    private static func folder(_ projectID: String) -> URL {
        let root = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("CutSell/Clean/\(projectID)", isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    func state(_ key: CleanAudioKey, project: Project) -> State? {
        if let state = states[slot(key, project)] { return state }
        let file = Self.folder(project.projectID).appendingPathComponent(key.fileName)
        return FileManager.default.fileExists(atPath: file.path) ? .ready(file) : nil
    }

    /// The cleaned file on this iPhone, when it is ready.
    func localURL(_ key: CleanAudioKey, project: Project) -> URL? {
        if case .ready(let url) = state(key, project: project) { return url }
        return nil
    }

    func request(_ key: CleanAudioKey, project: Project) {
        let name = slot(key, project)
        if localURL(key, project: project) != nil || running.contains(name) { return }
        running.insert(name)
        states[name] = .cleaning(0)
        Task { [weak self] in
            if let userID = await APIClient.shared.session?.userID {
                await self?.follow(key, project: project, userID: userID)
            } else {
                self?.states[name] = .failed
            }
            self?.running.remove(name)
        }
    }

    private func follow(_ key: CleanAudioKey, project: Project, userID: String) async {
        let name = slot(key, project)
        let path = "/v1/projects/\(project.projectID)/clean-audio"
        do {
            var answer: Answer = try await APIClient.shared.request(
                path, method: "POST", body: Body(user_id: userID, target: key.target, id: key.id))
            var waited = 0.0
            while answer.status == "cleaning" && waited < 900 {
                states[name] = .cleaning(max(1, min(99, answer.progress ?? 0)))
                try await Task.sleep(nanoseconds: 1_500_000_000)
                waited += 1.5
                answer = try await APIClient.shared.request(path, query: [
                    URLQueryItem(name: "user_id", value: userID), URLQueryItem(name: "target", value: key.target),
                    URLQueryItem(name: "id", value: key.id),
                ])
            }
            guard answer.status == "ready", let raw = answer.url, let url = URL(string: raw) else {
                states[name] = .failed
                CutSellDiagnostics.log("clean_audio_failed", ["status": answer.status])
                return
            }
            let (file, response) = try await URLSession.shared.download(from: url)
            guard (response as? HTTPURLResponse)?.statusCode == 200 else { states[name] = .failed; return }
            let target = Self.folder(project.projectID).appendingPathComponent(key.fileName)
            try? FileManager.default.removeItem(at: target)
            try FileManager.default.moveItem(at: file, to: target)
            states[name] = .ready(target)
            #if DEBUG
            NSLog("CUTSELLB17 clean_ready target=%@ id=%@", key.target, key.id)
            #endif
        } catch {
            states[name] = .failed
            CutSellDiagnostics.log("clean_audio_failed", ["reason": String(describing: type(of: error))])
        }
    }

    /// "Cleaning… 40%" for a target (the slowest of its copies), nil when nothing is cleaning.
    func progress(_ keys: [CleanAudioKey], project: Project) -> Int? {
        let values = keys.compactMap { key -> Int? in
            if case .cleaning(let p) = state(key, project: project) { return p }
            return nil
        }
        return values.min()
    }

    func failed(_ keys: [CleanAudioKey], project: Project) -> Bool {
        keys.contains { state($0, project: project) == .failed }
    }

    func retry(_ keys: [CleanAudioKey], project: Project) {
        for key in keys where state(key, project: project) == .failed {
            states[slot(key, project)] = nil
            request(key, project: project)
        }
    }
}

// MARK: - Preview gain above 100 % (AVAudioMix stops at 1.0)

/// Multiplies a preview track's sound by a fixed gain (the export's volume filter can go to 2.0).
enum AudioGainTap {
    final class Box {
        let gain: Float
        var isFloat = true
        /// Build 18: what really goes through the player while it plays: the loudest stretch (RMS of
        /// one processed slice) and how many samples went through.
        var loudest: Double = 0
        var count: Int = 0
        init(gain: Float) { self.gain = gain }
    }

    static func make(gain: Double) -> MTAudioProcessingTap? { makeTap(box: Box(gain: Float(gain))) }

    static func makeTap(box: Box) -> MTAudioProcessingTap? {
        var callbacks = MTAudioProcessingTapCallbacks(
            version: kMTAudioProcessingTapCallbacksVersion_0,
            clientInfo: UnsafeMutableRawPointer(Unmanaged.passRetained(box).toOpaque()),
            init: { _, clientInfo, storageOut in storageOut.pointee = clientInfo },
            finalize: { tap in
                Unmanaged<Box>.fromOpaque(MTAudioProcessingTapGetStorage(tap)).release()
            },
            prepare: { tap, _, format in
                let box = Unmanaged<Box>.fromOpaque(MTAudioProcessingTapGetStorage(tap)).takeUnretainedValue()
                box.isFloat = format.pointee.mFormatFlags & kAudioFormatFlagIsFloat != 0
                    && format.pointee.mBitsPerChannel == 32
            },
            unprepare: nil,
            process: { tap, frames, _, buffers, framesOut, flagsOut in
                guard MTAudioProcessingTapGetSourceAudio(tap, frames, buffers, flagsOut, nil, framesOut) == noErr else { return }
                let box = Unmanaged<Box>.fromOpaque(MTAudioProcessingTapGetStorage(tap)).takeUnretainedValue()
                guard box.isFloat else { return }
                var sum: Double = 0
                var count = 0
                for buffer in UnsafeMutableAudioBufferListPointer(buffers) {
                    guard let data = buffer.mData else { continue }
                    let samples = Int(buffer.mDataByteSize) / MemoryLayout<Float>.size
                    let floats = data.assumingMemoryBound(to: Float.self)
                    if box.gain != 1 {
                        for index in 0..<samples { floats[index] = max(-1, min(1, floats[index] * box.gain)) }
                    }
                    for index in 0..<samples { sum += Double(floats[index] * floats[index]) }
                    count += samples
                }
                if count > 0 { box.loudest = max(box.loudest, (sum / Double(count)).squareRoot()) }
                box.count += count
            }
        )
        var tap: MTAudioProcessingTap?
        let status = MTAudioProcessingTapCreate(kCFAllocatorDefault, &callbacks, kMTAudioProcessingTapCreationFlag_PostEffects, &tap)
        return status == noErr ? tap : nil
    }

    /// Volume `level` (0...2) on a mix input: up to 1 by the mix, the rest by a tap. With `meter`
    /// the tap is always there and measures what is heard (Diagnostics: "heard while playing").
    static func apply(_ level: Double, to parameters: AVMutableAudioMixInputParameters, meter: String? = nil) {
        let gain = level > 1.001 ? level : 1
        if meter != nil || gain > 1 {
            let box = Box(gain: Float(gain))
            if let tap = makeTap(box: box) {
                parameters.audioTapProcessor = tap
                parameters.setVolume(Float(max(0, min(1, level))), at: .zero)
                if let meter { PlaybackMeter.shared.register(meter, box) }
                return
            }
        }
        parameters.setVolume(Float(max(0, min(1, level))), at: .zero)
    }
}

/// Build 18: the level each sound / voice really has while the preview plays (from its tap).
final class PlaybackMeter: @unchecked Sendable {
    static let shared = PlaybackMeter()
    private let lock = NSLock()
    private var boxes: [String: AudioGainTap.Box] = [:]

    func reset() { lock.lock(); boxes = [:]; lock.unlock() }

    func register(_ id: String, _ box: AudioGainTap.Box) { lock.lock(); boxes[id] = box; lock.unlock() }

    /// dBFS of the loudest slice heard so far, per id; nil when it has not played yet.
    func heard() -> [String: Double] {
        lock.lock(); defer { lock.unlock() }
        var result: [String: Double] = [:]
        for (id, box) in boxes where box.count > 0 {
            result[id] = box.loudest > 0 ? max(-120, 20 * log10(box.loudest)) : -120
        }
        return result
    }
}
