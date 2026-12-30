import CoreImage
import Foundation
import CoreText
import Vision
import SwiftUI

// MARK: - Match motor (PO 5 Dec 2026): the 8 knobs and transitions, exactly as the server draws them
//
// Server: cutsell_worker/keyframes.py (knobs, curves), transitions.py (STYLES, effect_track, compose) and
// render.py _knob_filters (the order: scale -> 3D tilt with perspective -> turn -> pan; shake sines; blur;
// opacity / brightness). Same numbers here so the preview and the iPhone export match the server export.

enum MatchMotor {
    static let perspectiveFocal = 1.5        // x the frame's long side
    static let blurSigmaFraction = 0.025     // of the frame width at blur 1
    static let shakeOffset = 0.02
    static let shakeDegrees = 1.5
    static let shakeCover = 0.06

    typealias Point = (time: Double, value: TransformValue, curve: KeyframeCurve)

    /// One transition style: (at -0.5...0.5 of its duration, knobs, curve). transitions.STYLES.
    private static func k(_ at: Double, _ curve: KeyframeCurve, _ set: (inout TransformValue) -> Void = { _ in }) -> (Double, TransformValue, KeyframeCurve) {
        var v = TransformValue()
        set(&v)
        return (at, v, curve)
    }

    static let styles: [String: [(Double, TransformValue, KeyframeCurve)]] = [
        "whip_left": [k(-0.5, .easeIn), k(0, .hold) { $0.x = -0.28; $0.scale = 1.6; $0.blur = 1 },
                      k(0.0001, .easeOut) { $0.x = 0.28; $0.scale = 1.6; $0.blur = 1 }, k(0.5, .easeOut)],
        "whip_right": [k(-0.5, .easeIn), k(0, .hold) { $0.x = 0.28; $0.scale = 1.6; $0.blur = 1 },
                       k(0.0001, .easeOut) { $0.x = -0.28; $0.scale = 1.6; $0.blur = 1 }, k(0.5, .easeOut)],
        "whip_up": [k(-0.5, .easeIn), k(0, .hold) { $0.y = -0.28; $0.scale = 1.6; $0.blur = 1 },
                    k(0.0001, .easeOut) { $0.y = 0.28; $0.scale = 1.6; $0.blur = 1 }, k(0.5, .easeOut)],
        "zoom_in": [k(-0.5, .easeIn), k(0, .hold) { $0.scale = 2.2; $0.blur = 0.9 },
                    k(0.0001, .easeOut) { $0.scale = 0.75; $0.blur = 0.6 }, k(0.5, .easeOut)],
        "zoom_out": [k(-0.5, .easeIn), k(0, .hold) { $0.scale = 0.7; $0.blur = 0.6 },
                     k(0.0001, .easeOut) { $0.scale = 2.0; $0.blur = 0.9 }, k(0.5, .easeOut)],
        "spin": [k(-0.5, .easeIn), k(0, .hold) { $0.rotation = 180; $0.scale = 1.6; $0.blur = 0.8 },
                 k(0.0001, .easeOut) { $0.rotation = -180; $0.scale = 1.6; $0.blur = 0.8 }, k(0.5, .easeOut)],
        "flash": [k(-0.5, .easeIn), k(0, .easeOut) { $0.brightness = 1 }, k(0.5, .easeOut)],
        "dip_black": [k(-0.5, .easeIn), k(0, .easeOut) { $0.opacity = 0 }, k(0.5, .easeOut)],
        "dip_white": [k(-0.5, .easeIn), k(0, .hold) { $0.brightness = 1 }, k(0.0001, .easeOut) { $0.brightness = 1 },
                      k(0.5, .easeOut)],
        "blur": [k(-0.5, .easeInOut), k(0, .easeInOut) { $0.blur = 1 }, k(0.5, .easeInOut)],
        "glitch": [k(-0.5, .linear), k(-0.15, .hold) { $0.shake = 1; $0.shakeSpeed = 24; $0.brightness = 0.25 },
                   k(0, .hold) { $0.shake = 1; $0.shakeSpeed = 24; $0.brightness = -0.2; $0.x = 0.03 },
                   k(0.15, .linear) { $0.shake = 0.6; $0.shakeSpeed = 24 }, k(0.5, .linear)],
        "flip": [k(-0.5, .easeIn), k(0, .hold) { $0.tiltY = 60; $0.scale = 1.1; $0.opacity = 0.4 },
                 k(0.0001, .easeOut) { $0.tiltY = -60; $0.scale = 1.1; $0.opacity = 0.4 }, k(0.5, .easeOut)],
        "punch": [k(-0.5, .hold), k(0, .overshoot) { $0.scale = 1.25 }, k(0.25, .easeOut) { $0.scale = 1.12 }, k(0.5, .easeOut)],
        "shake": [k(-0.5, .easeOut), k(0, .easeIn) { $0.shake = 1; $0.shakeSpeed = 14 }, k(0.5, .easeIn)],
    ]

    /// A custom transition's keys ({at, knob values, curve}).
    static func customKeys(_ raw: [JSONValue]) -> [(Double, TransformValue, KeyframeCurve)] {
        raw.compactMap(\.objectValue).compactMap { o in
            guard let at = o["at"]?.doubleValue else { return nil }
            var v = TransformValue()
            v.scale = o["scale"]?.doubleValue ?? 1; v.x = o["x"]?.doubleValue ?? 0; v.y = o["y"]?.doubleValue ?? 0
            v.rotation = o["rotation"]?.doubleValue ?? 0; v.tiltX = o["tilt_x"]?.doubleValue ?? 0
            v.tiltY = o["tilt_y"]?.doubleValue ?? 0; v.blur = o["blur"]?.doubleValue ?? 0
            v.opacity = o["opacity"]?.doubleValue ?? 1; v.brightness = o["brightness"]?.doubleValue ?? 0
            v.shake = o["shake"]?.doubleValue ?? 0; v.shakeSpeed = o["shake_speed"]?.doubleValue ?? 8
            return (at, v, KeyframeCurve(rawValue: o["curve"]?.stringValue ?? "") ?? .easeInOut)
        }.sorted { $0.0 < $1.0 }
    }

    /// transitions.effect_track: every transition on its cut, never wider than either part, the earlier one whole
    /// when two would overlap, none after the last part.
    static func effectTrack(_ items: [[String: JSONValue]], cuts windows: [(id: String, start: Double, end: Double)]) -> [Point] {
        let order = windows.map(\.id)
        var points: [Point] = []
        var lastEnd = -1e9
        let sorted = items.sorted { (order.firstIndex(of: $0["after_clip_id"]?.stringValue ?? "") ?? .max)
            < (order.firstIndex(of: $1["after_clip_id"]?.stringValue ?? "") ?? .max) }
        for item in sorted {
            guard let after = item["after_clip_id"]?.stringValue, let index = order.firstIndex(of: after),
                  index + 1 < windows.count else { continue }
            let a = windows[index], b = windows[index + 1]
            let cut = b.start
            let duration = min(item["duration"]?.doubleValue ?? 0.4, a.end - a.start, b.end - b.start)
            guard duration >= 0.05, cut - duration / 2 >= lastEnd - 1e-9 else { continue }
            let style = item["style"]?.stringValue ?? ""
            let keys = style == "custom" ? customKeys(item["keys"]?.arrayValue ?? []) : (styles[style] ?? [])
            guard !keys.isEmpty else { continue }
            for (at, value, curve) in keys { points.append((cut + at * duration, value, curve)) }
            lastEnd = cut + duration / 2
        }
        return points.sorted { $0.time < $1.time }
    }

    // MARK: two-shot transitions (6 Dec) -- transitions.CROSS_STYLES / cross_cuts, render._add_cross_transitions

    static let crossStyles: Set<String> = ["crossfade", "wipe_left", "wipe_right", "wipe_up", "wipe_down",
                                           "slide_left", "slide_right", "slide_up", "slide_down"]

    struct CrossCut: Equatable {
        let afterIndex: Int      // the window that ENDS at the cut
        let cut: Double
        let half: Double
        let style: String
    }

    /// transitions.cross_cuts: never longer than either part, never over an earlier one; centred on the cut.
    static func crossCuts(_ items: [[String: JSONValue]], cuts windows: [(id: String, start: Double, end: Double)],
                          fps: Double = 30) -> [CrossCut] {
        let order = windows.map(\.id)
        var out: [CrossCut] = []
        var lastEnd = -1e9
        let sorted = items.sorted { (order.firstIndex(of: $0["after_clip_id"]?.stringValue ?? "") ?? .max)
            < (order.firstIndex(of: $1["after_clip_id"]?.stringValue ?? "") ?? .max) }
        for item in sorted {
            let style = item["style"]?.stringValue ?? ""
            guard crossStyles.contains(style), let after = item["after_clip_id"]?.stringValue,
                  let index = order.firstIndex(of: after), index + 1 < windows.count else { continue }
            let a = windows[index], b = windows[index + 1]
            let duration = min(item["duration"]?.doubleValue ?? 0.4, a.end - a.start, b.end - b.start)
            guard duration >= 0.1, b.start - duration / 2 >= lastEnd - 1e-9 else { continue }
            let half = max(1 / fps, (duration / 2 * fps).rounded() / fps)
            out.append(CrossCut(afterIndex: index, cut: b.start, half: half, style: style))
            lastEnd = b.start + duration / 2
        }
        return out
    }

    /// One frame of a two-shot transition: `out` (the part that ends) and `next` (the part that starts) at
    /// `p` 0...1, inside `box` (Core Image, y up) -- the same pictures ffmpeg's xfade draws.
    static func crossFrame(out: CIImage, next: CIImage, style: String, progress p: Double, box: CGRect) -> CIImage {
        let p = CGFloat(min(1, max(0, p)))
        let w = box.width, h = box.height
        switch style {
        case "wipe_left":   // the next part comes in from the right edge
            return next.cropped(to: CGRect(x: box.maxX - w * p, y: box.minY, width: w * p, height: h)).composited(over: out)
        case "wipe_right":
            return next.cropped(to: CGRect(x: box.minX, y: box.minY, width: w * p, height: h)).composited(over: out)
        case "wipe_up":     // from the bottom
            return next.cropped(to: CGRect(x: box.minX, y: box.minY, width: w, height: h * p)).composited(over: out)
        case "wipe_down":   // from the top
            return next.cropped(to: CGRect(x: box.minX, y: box.maxY - h * p, width: w, height: h * p)).composited(over: out)
        case "slide_left", "slide_right", "slide_up", "slide_down":
            let (dx, dy): (CGFloat, CGFloat) = style == "slide_left" ? (-w, 0) : style == "slide_right" ? (w, 0)
                : style == "slide_up" ? (0, h) : (0, -h)
            let leaving = out.transformed(by: CGAffineTransform(translationX: dx * p, y: dy * p))
            let coming = next.transformed(by: CGAffineTransform(translationX: -dx * (1 - p), y: -dy * (1 - p)))
            return coming.composited(over: leaving).cropped(to: box)
        default:            // crossfade
            return out.applyingFilter("CIDissolveTransition", parameters: [kCIInputTargetImageKey: next,
                                                                            kCIInputTimeKey: Double(p)]).cropped(to: box)
        }
    }

    /// transitions.compose: her framing with the transition on top.
    static func compose(_ base: TransformValue, _ fx: TransformValue) -> TransformValue {
        var v = base
        v.scale = base.scale * fx.scale
        v.x = base.x + fx.x; v.y = base.y + fx.y; v.rotation = base.rotation + fx.rotation
        v.tiltX = base.tiltX + fx.tiltX; v.tiltY = base.tiltY + fx.tiltY
        v.blur = min(1, base.blur + fx.blur); v.opacity = base.opacity * fx.opacity
        v.brightness = base.brightness + fx.brightness; v.shake = min(1, base.shake + fx.shake)
        v.shakeSpeed = max(base.shakeSpeed, fx.shakeSpeed)
        return v
    }

    /// render._knob_filters' shake: (dx, dy as fractions of the frame, degrees, extra zoom) at `time` seconds.
    static func shake(_ v: TransformValue, at time: Double) -> (dx: Double, dy: Double, degrees: Double, cover: Double) {
        guard v.shake > 0 else { return (0, 0, 0, 1) }
        let w = 2 * Double.pi * v.shakeSpeed
        return (v.shake * shakeOffset * sin(w * time), v.shake * shakeOffset * sin(w * 1.3 * time + 1.7),
                v.shake * shakeDegrees * sin(w * 0.8 * time + 0.6), 1 + shakeCover * v.shake)
    }

    /// The 3D tilt as a projection for SwiftUI's projectionEffect, about the view's centre (render.py's divide).
    static func tiltProjection(_ v: TransformValue, size: CGSize) -> ProjectionTransform {
        guard abs(v.tiltX) > 0.01 || abs(v.tiltY) > 0.01 else { return ProjectionTransform(CGAffineTransform.identity) }
        var t = CATransform3DIdentity
        t.m34 = -1 / (perspectiveFocal * max(size.width, size.height))
        t = CATransform3DRotate(t, CGFloat(v.tiltY * .pi / 180), 0, 1, 0)
        t = CATransform3DRotate(t, CGFloat(v.tiltX * .pi / 180), 1, 0, 0)
        let toCentre = CATransform3DMakeTranslation(-size.width / 2, -size.height / 2, 0)
        let back = CATransform3DMakeTranslation(size.width / 2, size.height / 2, 0)
        return ProjectionTransform(CATransform3DConcat(CATransform3DConcat(toCentre, t), back))
    }

    /// Where a point of the picture (from its centre, after scale) lands after the tilt -- render.py's corner math,
    /// used by the iPhone export to warp the picture (CIPerspectiveTransform).
    static func tilt(_ p: CGPoint, _ v: TransformValue, long: Double) -> CGPoint {
        let tx = v.tiltX * .pi / 180, ty = v.tiltY * .pi / 180
        let x1 = Double(p.x) * cos(ty), z1 = -Double(p.x) * sin(ty)
        let y2 = Double(p.y) * cos(tx) - z1 * sin(tx)
        let z2 = Double(p.y) * sin(tx) + z1 * cos(tx)
        let focal = perspectiveFocal * long
        let k = focal / (focal - z2)
        return CGPoint(x: x1 * k, y: y2 * k)
    }

    /// Blur radius in points for a view `width` wide (SwiftUI's blur radius ~ the Gaussian's sigma).
    static func blurRadius(_ v: TransformValue, width: CGFloat) -> CGFloat {
        CGFloat(v.blur * blurSigmaFraction) * width
    }

    // MARK: colour filters (.cube) -- Mi kit

    /// A parsed .cube table for CIColorCube (kit_store.parse_cube on the server: same strict rules).
    static func cubeData(_ text: String) -> (size: Int, data: Data)? {
        var size = 0
        var rows: [Float] = []
        for raw in text.split(whereSeparator: \.isNewline) {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }
            let upper = line.uppercased()
            if upper.hasPrefix("LUT_3D_SIZE") { size = Int(line.split(separator: " ").last ?? "") ?? 0; continue }
            if upper.hasPrefix("TITLE") || upper.hasPrefix("DOMAIN_") || upper.hasPrefix("LUT_3D_INPUT_RANGE") { continue }
            if upper.hasPrefix("LUT_1D_SIZE") { return nil }
            let parts = line.split(separator: " ", omittingEmptySubsequences: true).compactMap { Float($0) }
            guard parts.count == 3 else { return nil }
            rows.append(contentsOf: [parts[0], parts[1], parts[2], 1])
        }
        guard (2...65).contains(size), rows.count == size * size * size * 4 else { return nil }
        return (size, rows.withUnsafeBufferPointer { Data(buffer: $0) })
    }

    static func colorFilter(cube: (size: Int, data: Data)) -> CIFilter? {
        let filter = CIFilter(name: "CIColorCubeWithColorSpace")
        filter?.setValue(cube.size, forKey: "inputCubeDimension")
        filter?.setValue(cube.data, forKey: "inputCubeData")
        filter?.setValue(CGColorSpace(name: CGColorSpace.itur_709), forKey: "inputColorSpace")
        return filter
    }
}

/// Mi kit colour filters (.cube) on this iPhone: downloaded once from the draft's signed link, kept in memory.
@MainActor
final class ColorFilterStore {
    static let shared = ColorFilterStore()
    private var cubes: [String: (size: Int, data: Data)] = [:]

    func cube(for uri: String) -> (size: Int, data: Data)? { cubes[uri] }

    func load(uri: String, from link: URL) async {
        guard cubes[uri] == nil else { return }
        do {
            let (data, response) = try await URLSession.shared.data(from: link)
            guard (response as? HTTPURLResponse)?.statusCode == 200, data.count < 3_000_000,
                  let text = String(data: data, encoding: .utf8), let cube = MatchMotor.cubeData(text) else {
                CutSellDiagnostics.log("color_filter_unreadable", [:])
                return
            }
            cubes[uri] = cube
        } catch {
            CutSellDiagnostics.log("color_filter_download_failed", Retry.fields(error, [:]))
        }
    }
}

/// 6 Dec: HER Mi kit font for the captions (draft `caption_font_file`): downloaded once from the draft's signed
/// link, registered for this app only, and described like CutSell's own faces so the preview and the phone export
/// draw it where the server does (server: caption_render.font_spec, size 96, the widest face's width).
final class KitCaptionFonts: @unchecked Sendable {
    static let shared = KitCaptionFonts()
    static let renderSize = 96.0
    private let lock = NSLock()
    private var specs: [String: CaptionFontSpec] = [:]
    private var loading: Set<String> = []

    func spec(for key: String) -> CaptionFontSpec? {
        lock.lock(); defer { lock.unlock() }
        return specs[key]
    }

    /// key = "kit:<file_id>".
    func load(key: String, from link: URL) async {
        lock.lock()
        let busy = specs[key] != nil || loading.contains(key)
        if !busy { loading.insert(key) }
        lock.unlock()
        guard !busy else { return }
        defer { lock.lock(); loading.remove(key); lock.unlock() }
        do {
            let (data, response) = try await URLSession.shared.data(from: link)
            guard (response as? HTTPURLResponse)?.statusCode == 200, data.count < 5_000_000,
                  let spec = Self.register(data: data, key: key) else {
                CutSellDiagnostics.log("kit_font_unreadable", [:])
                return
            }
            lock.lock(); specs[key] = spec; lock.unlock()
        } catch {
            CutSellDiagnostics.log("kit_font_download_failed", Retry.fields(error, [:]))
        }
    }

    static func register(data: Data, key: String) -> CaptionFontSpec? {
        guard let provider = CGDataProvider(data: data as CFData), let cg = CGFont(provider),
              let postScript = cg.postScriptName as String? else { return nil }
        var error: Unmanaged<CFError>?
        if !CTFontManagerRegisterGraphicsFont(cg, &error) {
            let code = error.map { CFErrorGetCode($0.takeRetainedValue()) } ?? 0
            // The same face is already here (hers from before, or one of CutSell's own): that one is used.
            guard code == CTFontManagerError.alreadyRegistered.rawValue || code == CTFontManagerError.duplicatedName.rawValue else { return nil }
        }
        let ct = CTFontCreateWithGraphicsFont(cg, 1000, nil, nil)
        let em = Double(CTFontGetUnitsPerEm(ct))
        let ascent = Double(CTFontGetAscent(ct)) / 1000 * em
        let descent = Double(CTFontGetDescent(ct)) / 1000 * em
        let gap = Double(CTFontGetLeading(ct)) / 1000 * em
        var winAscent = ascent, winDescent = descent
        if let os2 = CTFontCopyTable(ct, CTFontTableTag(kCTFontTableOS2), []) as Data?, os2.count >= 78 {
            winAscent = Double(UInt16(os2[74]) << 8 | UInt16(os2[75]))
            winDescent = Double(UInt16(os2[76]) << 8 | UInt16(os2[77]))
        }
        guard em > 0, winAscent + winDescent > 0 else { return nil }
        let widest = CaptionFontCatalog.all.map(\.charWidth).max() ?? 0.68
        return CaptionFontSpec(key: key, displayName: (cg.fullName as String?) ?? postScript, fileName: "",
                               fileExtension: "", postScriptName: postScript, renderSize: renderSize, charWidth: widest,
                               unitsPerEm: em, ascent: ascent, descent: descent, lineGap: gap,
                               winAscent: winAscent, winDescent: winDescent)
    }
}

/// 6 Dec: green screen (draft `background`): she is cut out with Apple's person segmentation (free, on the iPhone)
/// and drawn over her photo or a colour. Only the iPhone draws this (preview and phone export).
enum GreenScreen {
    /// The longest side of the frame Vision looks at (its masks are smaller than this at every quality).
    static let analysisSide: CGFloat = 640

    /// The background filling `box`: her photo (aspect fill) or a colour.
    static func backdrop(photo: CIImage?, colorHex: String?, box: CGRect) -> CIImage? {
        if let photo, photo.extent.width > 0, photo.extent.height > 0 {
            let fill = max(box.width / photo.extent.width, box.height / photo.extent.height)
            let scaled = photo.transformed(by: CGAffineTransform(translationX: -photo.extent.minX, y: -photo.extent.minY))
                .transformed(by: CGAffineTransform(scaleX: fill, y: fill))
            return scaled.transformed(by: CGAffineTransform(translationX: box.minX + (box.width - scaled.extent.width) / 2,
                                                            y: box.minY + (box.height - scaled.extent.height) / 2))
                .cropped(to: box)
        }
        guard let hex = colorHex, let value = UInt32(hex, radix: 16) else { return nil }
        let colour = CIColor(red: CGFloat((value >> 16) & 0xFF) / 255, green: CGFloat((value >> 8) & 0xFF) / 255,
                             blue: CGFloat(value & 0xFF) / 255)
        return CIImage(color: colour).cropped(to: box)
    }

    /// Her (the person in `picture`) over `backdrop`. The picture is returned unchanged when no person is found.
    /// Green screen v3 (8 Dec): `person` = where she moved herself (only she moves, never her room); `sharpEdge` =
    /// the camera's Edge switch (a crisper outline).
    static func apply(_ picture: CIImage, backdrop: CIImage, box: CGRect,
                      quality: VNGeneratePersonSegmentationRequest.QualityLevel = .balanced,
                      person: PersonPlacement = PersonPlacement(), sharpEdge: Bool = false,
                      live: LiveSegmentation? = nil) -> CIImage {
        guard let mask = mask(of: picture, box: box, quality: quality, sharpEdge: sharpEdge, live: live) else {
            return person.isIdentity ? picture : backdrop.cropped(to: box)
        }
        if person.isIdentity {
            return picture.applyingFilter("CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: backdrop,
                                                                         kCIInputMaskImageKey: mask]).cropped(to: box)
        }
        let clear = CIImage(color: .clear).cropped(to: box)
        let her = picture.applyingFilter("CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: clear,
                                                                        kCIInputMaskImageKey: mask]).cropped(to: box)
        return her.transformed(by: person.transform(in: box)).composited(over: backdrop).cropped(to: box)
    }

    /// Her outline in `box` (white = her), enlarged smoothly from Vision's small mask; nil when no person is found.
    static func mask(of picture: CIImage, box: CGRect, quality: VNGeneratePersonSegmentationRequest.QualityLevel,
                     sharpEdge: Bool = false, live: LiveSegmentation? = nil) -> CIImage? {
        // PO 21 Dec (camera slow, jumpy edge): the live camera keeps ONE request and a sequence handler for every
        // frame, as Apple asks for video -- much faster, and the outline stays steady from frame to frame.
        let request = live?.request ?? VNGeneratePersonSegmentationRequest()
        if live == nil { request.qualityLevel = quality }
        request.outputPixelFormat = kCVPixelFormatType_OneComponent8
        // PO 10 Dec (play was slow and the sound repeated words): Vision gets a small copy of the frame. Its mask
        // is small anyway (it is enlarged to the frame below), so the result is the same and each frame is much faster.
        var input = picture.cropped(to: box)
        input = input.transformed(by: CGAffineTransform(translationX: -box.minX, y: -box.minY))
        let long = max(box.width, box.height)
        if quality != .accurate, long > analysisSide {   // the export (.accurate) keeps the full frame
            let k = analysisSide / long
            input = input.transformed(by: CGAffineTransform(scaleX: k, y: k))
        }
        if let live {
            guard (try? live.sequence.perform([request], on: input)) != nil else { return nil }
        } else {
            let handler = VNImageRequestHandler(ciImage: input, options: [:])
            guard (try? handler.perform([request])) != nil else { return nil }
        }
        guard let buffer = request.results?.first?.pixelBuffer else { return nil }
        let small = CIImage(cvPixelBuffer: buffer)
        // 7 Dec (PO's screenshot: the edge came out in little squares): the low-resolution mask is enlarged with a
        // smooth filter and its edge softened a little, instead of being stretched pixel by pixel.
        let sx = box.width / small.extent.width, sy = box.height / small.extent.height
        let soften = sharpEdge ? max(0.6, min(sx, sy) * 0.25) : max(1.0, min(sx, sy) * 0.6)
        return small.clampedToExtent()
            .applyingFilter("CILanczosScaleTransform", parameters: [kCIInputScaleKey: sy, kCIInputAspectRatioKey: sx / sy])
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: soften])
            .cropped(to: CGRect(x: 0, y: 0, width: box.width, height: box.height))
            .transformed(by: CGAffineTransform(translationX: box.minX, y: box.minY))
    }
}

/// One person-segmentation request reused for every frame of the live camera (Vision keeps it steady over time).
final class LiveSegmentation: @unchecked Sendable {
    let request: VNGeneratePersonSegmentationRequest
    let sequence = VNSequenceRequestHandler()
    init(quality: VNGeneratePersonSegmentationRequest.QualityLevel = .balanced) {
        request = VNGeneratePersonSegmentationRequest()
        request.qualityLevel = quality
        request.outputPixelFormat = kCVPixelFormatType_OneComponent8
    }
}

/// Her background photos on this iPhone, downloaded once from the draft's signed link.
final class BackgroundStore: @unchecked Sendable {
    static let shared = BackgroundStore()
    private let lock = NSLock()
    private var images: [String: CIImage] = [:]

    func image(for uri: String) -> CIImage? {
        lock.lock(); defer { lock.unlock() }
        if images[uri] == nil, let file = LocalEdits.url(forURI: uri) {      // Selly Editor: the photo is on this iPhone
            images[uri] = CIImage(contentsOf: file, options: [.applyOrientationProperty: true])
        }
        return images[uri]
    }

    /// Her photo already on this iPhone (just picked in Green screen): no download needed.
    func put(uri: String, image: CIImage) { lock.lock(); images[uri] = image; lock.unlock() }

    func load(uri: String, from link: URL) async {
        guard image(for: uri) == nil else { return }
        do {
            let (data, response) = try await URLSession.shared.data(from: link)
            guard (response as? HTTPURLResponse)?.statusCode == 200, data.count < 30_000_000,
                  let image = CIImage(data: data, options: [.applyOrientationProperty: true]) else {
                CutSellDiagnostics.log("background_unreadable", [:])
                return
            }
            lock.lock(); images[uri] = image; lock.unlock()
        } catch {
            CutSellDiagnostics.log("background_download_failed", Retry.fields(error, [:]))
        }
    }
}

/// 6 Dec: colour adjustments of the whole video (draft `color_adjust`; server color_adjust.py, same numbers).
struct ColorAdjustValues: Equatable {
    var exposure = 0.0, contrast = 0.0, saturation = 0.0, temperature = 0.0, vignette = 0.0
    var isNeutral: Bool { [exposure, contrast, saturation, temperature, vignette].allSatisfy { abs($0) < 1e-4 } }
    var signature: String { "\(exposure)|\(contrast)|\(saturation)|\(temperature)|\(vignette)" }

    /// Per channel v: ((v x 2^exposure x warmth) - 0.5) x (1 + contrast) + 0.5, then saturation, then vignette.
    func apply(_ image: CIImage) -> CIImage {
        guard !isNeutral else { return image }
        let extent = image.extent
        let k = pow(2, exposure), c = 1 + contrast
        let r = k * (1 + 0.12 * temperature) * c, g = k * c, b = k * (1 - 0.12 * temperature) * c
        let bias = 0.5 - 0.5 * c
        var out = image.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: r, y: 0, z: 0, w: 0), "inputGVector": CIVector(x: 0, y: g, z: 0, w: 0),
            "inputBVector": CIVector(x: 0, y: 0, z: b, w: 0), "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 1),
            "inputBiasVector": CIVector(x: bias, y: bias, z: bias, w: 0)]).applyingFilter("CIColorClamp")
        if abs(saturation) >= 1e-4 {
            out = out.applyingFilter("CIColorControls", parameters: [kCIInputSaturationKey: max(0, 1 + saturation)])
        }
        if vignette >= 1e-4 {
            out = out.applyingFilter("CIVignette", parameters: [kCIInputIntensityKey: vignette * 1.6,
                                                                kCIInputRadiusKey: 1.6])
        }
        return out.cropped(to: extent)
    }
}

extension DraftEditorViewModel {
    var colorAdjust: ColorAdjustValues {
        let o = displayDraft?["color_adjust"]?.objectValue ?? [:]
        return ColorAdjustValues(exposure: o["exposure"]?.doubleValue ?? 0, contrast: o["contrast"]?.doubleValue ?? 0,
                                 saturation: o["saturation"]?.doubleValue ?? 0, temperature: o["temperature"]?.doubleValue ?? 0,
                                 vignette: o["vignette"]?.doubleValue ?? 0)
    }

    var hasGreenScreen: Bool { displayDraft?["background"]?.objectValue != nil }

    /// Auto-anuncio (7 Dec): the thin blue bar at the top that fills while the video plays (draft `progress_bar`).
    var hasProgressBar: Bool { displayDraft?["progress_bar"]?.boolValue == true }

    func loadGreenScreen() async {
        guard let bg = displayDraft?["background"]?.objectValue, let uri = bg["uri"]?.stringValue,
              let link = bg["preview_url"]?.stringValue.flatMap(URL.init(string:)) else { return }
        await BackgroundStore.shared.load(uri: uri, from: link)
    }

    /// How captions come on screen (draft `caption_animation`; server caption_render.CAPTION_ANIMATIONS).
    var captionAnimation: String {
        let value = displayDraft?["caption_animation"]?.stringValue ?? "none"
        return ["pop", "karaoke", "typewriter"].contains(value) ? value : "none"
    }

    /// Her Mi kit caption font ("kit:<file_id>") and its signed link, when the draft has one.
    var kitCaptionFontKey: String? {
        guard let id = displayDraft?["caption_font_file"]?["file_id"]?.stringValue, !id.isEmpty else { return nil }
        return "kit:" + id
    }
    var kitCaptionFontLink: URL? {
        displayDraft?["caption_font_file"]?["preview_url"]?.stringValue.flatMap(URL.init(string:))
    }

    /// The face the captions are DRAWN in: her kit font once it is on this iPhone, else CutSell's (`captionFont`,
    /// which stays the value sent back to the server).
    var captionDrawFont: String {
        if let key = kitCaptionFontKey, KitCaptionFonts.shared.spec(for: key) != nil { return key }
        return captionFont
    }

    func loadKitCaptionFont() async {
        if let key = kitCaptionFontKey, let link = kitCaptionFontLink { await KitCaptionFonts.shared.load(key: key, from: link) }
    }

    /// Mi kit colour filter of this video (draft `color_filter.uri`), and its signed link from the server.
    var colorFilterURI: String? { displayDraft?["color_filter"]?["uri"]?.stringValue }
    var colorFilterLink: URL? { displayDraft?["color_filter"]?["preview_url"]?.stringValue.flatMap(URL.init(string:)) }
}
