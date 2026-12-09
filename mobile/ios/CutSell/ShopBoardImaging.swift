import CoreImage
import CoreImage.CIFilterBuiltins
import CoreText
import ImageIO
import SwiftUI
import UIKit
import UniformTypeIdentifiers
import Vision

// Shop board pictures, all on the iPhone: background removal (Vision), item kind (Vision labels), the products'
// colours, the bundled letters and the procedural textures. Rules: ShopBoardLogic.swift.

// MARK: - Letters

/// Registers the Shop board faces (Fonts/ShopBoard, SIL OFL) the same way the app registers Plus Jakarta Sans
/// (CTFontManagerRegisterFontsForURL, process scope), and makes the UIFonts (weight of the variable files by
/// font variation).
enum ShopFonts {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var didRegister = false

    static var allFaces: [ShopFontFace] {
        ShopFontPair.allCases.flatMap { [$0.titleFace, $0.scriptFace] } + [ShopFontPair.footerFace]
            + ShopLetter.allCases.map(\.face) + [ShopLetter.dmSerifItalic]
    }

    static func registerIfNeeded() {
        lock.lock()
        defer { lock.unlock() }
        guard !didRegister else { return }
        didRegister = true
        var files = Set<String>()
        for face in allFaces where files.insert(face.fileName).inserted {
            guard let url = Bundle.main.url(forResource: face.fileName, withExtension: "ttf") else {
                CutSellDiagnostics.log("shop_font_missing", ["font": face.fileName])
                continue
            }
            var error: Unmanaged<CFError>?
            if !CTFontManagerRegisterFontsForURL(url as CFURL, .process, &error) {
                // Bebas Neue is also one of the caption faces: "already registered" is fine.
                let code = error.map { CFErrorGetCode($0.takeRetainedValue()) } ?? 0
                if code != CTFontManagerError.alreadyRegistered.rawValue {
                    CutSellDiagnostics.log("shop_font_not_registered", ["font": face.fileName, "code": String(code)])
                }
            }
        }
    }

    /// The face at `size` points. `opticalSize` (Bodoni Moda's opsz axis) follows the size in the Figma board.
    static func uiFont(_ face: ShopFontFace, size: CGFloat, opticalSize: CGFloat? = nil) -> UIFont {
        registerIfNeeded()
        guard let base = UIFont(name: face.postScriptName, size: size) else { return .systemFont(ofSize: size) }
        guard face.variable else { return base }
        var variation: [NSNumber: NSNumber] = [:]
        if let weight = face.weight { variation[NSNumber(value: tag("wght"))] = NSNumber(value: Double(weight)) }
        if face.fileName.contains("BodoniModa") {
            variation[NSNumber(value: tag("opsz"))] = NSNumber(value: Double(min(96, max(6, opticalSize ?? size))))
        }
        guard !variation.isEmpty else { return base }
        let attributes: [UIFontDescriptor.AttributeName: Any] = [
            UIFontDescriptor.AttributeName(rawValue: kCTFontVariationAttribute as String): variation,
        ]
        let descriptor = base.fontDescriptor.addingAttributes(attributes)
        return UIFont(descriptor: descriptor, size: size)
    }

    static func font(_ face: ShopFontFace, size: CGFloat, opticalSize: CGFloat? = nil) -> Font {
        Font(uiFont(face, size: size, opticalSize: opticalSize) as CTFont)
    }

    private static func tag(_ s: String) -> UInt32 {
        s.unicodeScalars.reduce(0) { $0 << 8 | UInt32($1.value) }
    }
}

// MARK: - Background removal

enum ShopCutoutError: Error { case noSubject, unavailable }

enum ShopCutout {
    static let context = CIContext(options: [.useSoftwareRenderer: false])

    /// "From photos": Vision's foreground mask (iOS 17), applied to the photo, cropped to the subject.
    static func removeBackground(_ image: CGImage) throws -> CGImage {
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        try handler.perform([request])
        guard let observation = request.results?.first, !observation.allInstances.isEmpty else { throw ShopCutoutError.noSubject }
        let mask = try observation.generateScaledMaskForImage(forInstances: observation.allInstances, from: handler)
        guard let out = apply(mask: CIImage(cvPixelBuffer: mask), to: image), let trimmed = trimmed(out) else {
            throw ShopCutoutError.noSubject
        }
        return trimmed
    }

    /// PO 8 Dec 2026: a photo with several products gives ONE cut-out PER product. Vision's instances one by one,
    /// and an instance that is really separate pieces (two products it saw as one) split by where they touch.
    /// In reading order (top row first, left to right); crumbs dropped.
    static func removeBackgroundEach(_ image: CGImage, limit: Int = ShopBoardRules.maxItems) throws -> [CGImage] {
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        try handler.perform([request])
        guard let observation = request.results?.first, !observation.allInstances.isEmpty else { throw ShopCutoutError.noSubject }
        var pieces: [(box: CGRect, image: CGImage)] = []
        for instance in observation.allInstances {
            guard let mask = try? observation.generateScaledMaskForImage(forInstances: IndexSet(integer: instance), from: handler),
                  let cut = apply(mask: CIImage(cvPixelBuffer: mask), to: image) else { continue }
            pieces += separated(cut)
        }
        let out = ordered(pieces, height: CGFloat(image.height)).prefix(max(1, limit))
        guard !out.isEmpty else { throw ShopCutoutError.noSubject }
        return Array(out)
    }

    /// The opaque pieces of a cut-out that do not touch each other, each trimmed, with where it was (full-size
    /// pixels). One piece = the whole cut-out. Pieces smaller than 8 % of the biggest (or 0.4 % of the photo) are
    /// crumbs and dropped.
    static func separated(_ cut: CGImage, side: Int = 256) -> [(box: CGRect, image: CGImage)] {
        guard let (bytes, w, h) = rgba(cut, maxSide: side) else { return [] }
        var label = [Int32](repeating: 0, count: w * h)
        var sizes: [Int] = [0], boxes: [(Int, Int, Int, Int)] = [(0, 0, 0, 0)]
        var next: Int32 = 0
        var stack: [Int] = []
        for start in 0..<(w * h) where label[start] == 0 && bytes[start * 4 + 3] > 40 {
            next += 1
            var count = 0, minX = w, minY = h, maxX = 0, maxY = 0
            label[start] = next; stack.append(start)
            while let i = stack.popLast() {
                count += 1
                let x = i % w, y = i / w
                minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
                for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] where nx >= 0 && ny >= 0 && nx < w && ny < h {
                    let j = ny * w + nx
                    if label[j] == 0 && bytes[j * 4 + 3] > 40 { label[j] = next; stack.append(j) }
                }
            }
            sizes.append(count); boxes.append((minX, minY, maxX, maxY))
        }
        let biggest = sizes.max() ?? 0
        let keep = (1..<sizes.count).filter { sizes[$0] >= max(Int(Double(biggest) * 0.08), Int(Double(w * h) * 0.004), 1) }
        let sx = CGFloat(cut.width) / CGFloat(w), sy = CGFloat(cut.height) / CGFloat(h)
        func box(_ k: Int) -> CGRect {
            let b = boxes[k]
            return CGRect(x: CGFloat(b.0) * sx, y: CGFloat(b.1) * sy, width: CGFloat(b.2 - b.0 + 1) * sx, height: CGFloat(b.3 - b.1 + 1) * sy)
        }
        if keep.count <= 1 {
            guard let k = keep.first, let trimmed = trimmed(cut) else { return [] }
            return [(box(k), trimmed)]
        }
        return keep.compactMap { k in
            // this piece's own mask (white where it is), enlarged to the cut-out, then trimmed
            var gray = [UInt8](repeating: 0, count: w * h)
            for i in 0..<(w * h) where label[i] == Int32(k) { gray[i] = 255 }
            // a pixel of margin so the edge is not eaten when the small mask is enlarged
            var grown = gray
            for y in 0..<h { for x in 0..<w where gray[y * w + x] == 255 {
                for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] where nx >= 0 && ny >= 0 && nx < w && ny < h
                    && label[ny * w + nx] == 0 { grown[ny * w + nx] = 255 }
            } }
            guard let provider = CGDataProvider(data: Data(grown) as CFData),
                  let maskImage = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w,
                                          space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0),
                                          provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent),
                  let piece = apply(mask: CIImage(cgImage: maskImage), to: cut), let trimmed = trimmed(piece) else { return nil }
            return (box(k), trimmed)
        }
    }

    /// Top row first, then left to right (a row = pieces whose middles are within a third of the photo's height).
    static func ordered(_ pieces: [(box: CGRect, image: CGImage)], height: CGFloat) -> [CGImage] {
        let row = max(1, height / 3)
        return pieces.sorted { a, b in
            let ra = Int(a.box.midY / row), rb = Int(b.box.midY / row)
            return ra != rb ? ra < rb : a.box.minX < b.box.minX
        }.map(\.image)
    }

    /// The photo with the mask as its alpha (white = keep, black = remove). Pure Core Image, unit-tested.
    static func apply(mask: CIImage, to image: CGImage) -> CGImage? {
        let source = CIImage(cgImage: image)
        let extent = source.extent
        var maskImage = mask
        if mask.extent.size != extent.size {
            maskImage = mask.transformed(by: CGAffineTransform(scaleX: extent.width / mask.extent.width,
                                                                 y: extent.height / mask.extent.height))
        }
        let blend = CIFilter.blendWithMask()
        blend.inputImage = source
        blend.backgroundImage = CIImage(color: .clear).cropped(to: extent)
        blend.maskImage = maskImage
        guard let output = blend.outputImage?.cropped(to: extent) else { return nil }
        return context.createCGImage(output, from: extent, format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
    }

    /// RGBA8 bytes of an image (premultiplied, sRGB), row by row.
    static func rgba(_ image: CGImage, maxSide: Int? = nil) -> (bytes: [UInt8], width: Int, height: Int)? {
        var w = image.width, h = image.height
        if let maxSide, max(w, h) > maxSide {
            let s = Double(maxSide) / Double(max(w, h))
            w = max(1, Int(Double(w) * s)); h = max(1, Int(Double(h) * s))
        }
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        ctx.clear(CGRect(x: 0, y: 0, width: w, height: h))
        ctx.interpolationQuality = .medium
        // Row 0 of a bitmap context's memory is the top of the picture (as CGImage.cropping expects).
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let data = ctx.data else { return nil }
        let stride = ctx.bytesPerRow
        let raw = data.bindMemory(to: UInt8.self, capacity: stride * h)
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<(w * 4) { bytes[y * w * 4 + x] = raw[y * stride + x] }
        }
        return (bytes, w, h)
    }

    /// Cropped to its opaque pixels (alpha > 8), with a small margin.
    static func trimmed(_ image: CGImage) -> CGImage? {
        guard let (bytes, w, h) = rgba(image) else { return nil }
        var minX = w, minY = h, maxX = -1, maxY = -1
        for y in 0..<h {
            for x in 0..<w where bytes[(y * w + x) * 4 + 3] > 8 {
                minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
            }
        }
        guard maxX >= minX, maxY >= minY else { return nil }
        let pad = 4
        let rect = CGRect(x: max(0, minX - pad), y: max(0, minY - pad),
                          width: min(w, maxX + pad + 1) - max(0, minX - pad), height: min(h, maxY + pad + 1) - max(0, minY - pad))
        return image.cropping(to: rect)
    }

    /// Opaque pixels (alpha ≥ 50 %), un-premultiplied, from at most 64 × 64 — the input of Match my products.
    static func opaquePixels(_ image: CGImage, maxSide: Int = 64) -> [ShopRGB] {
        guard let (bytes, w, h) = rgba(image, maxSide: maxSide) else { return [] }
        var out: [ShopRGB] = []
        out.reserveCapacity(w * h)
        for i in stride(from: 0, to: w * h * 4, by: 4) {
            let a = Double(bytes[i + 3])
            guard a >= 128 else { continue }
            out.append(ShopRGB(Double(bytes[i]) / a, Double(bytes[i + 1]) / a, Double(bytes[i + 2]) / a))
        }
        return out
    }

    /// The PNG sent to Shape it: alpha kept, long side at most 1536 px.
    static func shapePNG(_ image: CGImage, maxSide: CGFloat = 1536) -> Data? {
        let long = CGFloat(max(image.width, image.height))
        let scale = min(1, maxSide / max(1, long))
        let size = CGSize(width: (CGFloat(image.width) * scale).rounded(), height: (CGFloat(image.height) * scale).rounded())
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        format.opaque = false
        let resized = UIGraphicsImageRenderer(size: size, format: format).image { _ in
            UIImage(cgImage: image).draw(in: CGRect(origin: .zero, size: size))
        }
        return resized.pngData()
    }

    /// A photo from Photos, upright and at most 2048 px long side.
    /// True when at least 5 % of the photo is see-through (a product PNG whose background is already gone).
    static func hasTransparentBackground(_ image: CGImage) -> Bool {
        switch image.alphaInfo {
        case .none, .noneSkipFirst, .noneSkipLast: return false
        default: break
        }
        guard let (bytes, w, h) = rgba(image, maxSide: 96) else { return false }
        var clear = 0
        for i in stride(from: 3, to: w * h * 4, by: 4) where bytes[i] < 16 { clear += 1 }
        return Double(clear) / Double(max(1, w * h)) >= 0.05
    }

    static func normalized(_ image: UIImage, maxSide: CGFloat = 2048) -> CGImage? {
        let long = max(image.size.width, image.size.height)
        let scale = min(1, maxSide / max(1, long))
        let size = CGSize(width: (image.size.width * scale).rounded(), height: (image.size.height * scale).rounded())
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        format.opaque = false
        format.preferredRange = .standard        // 8-bit sRGB even for wide-colour / 16-bit PNGs
        return UIGraphicsImageRenderer(size: size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }.cgImage
    }
}

/// Heavy photo work (decoding, background removal, Vision) runs here, one photo at a time, off the Swift-concurrency
/// threads — so many photos at once can never block the app (build 90 bug), and every time limit still fires.
enum ShopWork {
    static let queue = DispatchQueue(label: "ai.cutsell.shopboard.photos", qos: .userInitiated)

    /// `body` on the photo queue; after `timeout` seconds `onTimeout` answers instead (the work is left to finish).
    static func run<T>(timeout: TimeInterval, onTimeout: @escaping @Sendable () -> T,
                       _ body: @escaping @Sendable () -> T) async -> T {
        await withCheckedContinuation { (continuation: CheckedContinuation<T, Never>) in
            let once = ShopOnce()
            let timer = DispatchWorkItem {
                if once.claim() { continuation.resume(returning: onTimeout()) }
            }
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + timeout, execute: timer)
            queue.async {
                let value = body()
                timer.cancel()
                if once.claim() { continuation.resume(returning: value) }
            }
        }
    }
}

/// Lets exactly one of two racers (the work, the timer) answer.
final class ShopOnce: @unchecked Sendable {
    private let lock = NSLock()
    private var done = false
    func claim() -> Bool {
        lock.lock(); defer { lock.unlock() }
        if done { return false }
        done = true
        return true
    }
}

/// Loads a picked photo (PNG, JPEG, HEIC…, also from iCloud) with a time limit, so a slow or broken file never
/// leaves a tile spinning for ever. Big photos are read at most ~2400 px on the long side.
enum ShopPhotoLoader {
    static func load(_ provider: NSItemProvider, timeout: TimeInterval = 45) async -> UIImage? {
        guard provider.hasItemConformingToTypeIdentifier(UTType.image.identifier) else { return nil }
        return await withCheckedContinuation { (continuation: CheckedContinuation<UIImage?, Never>) in
            let once = ShopOnce()
            let timer = DispatchWorkItem { if once.claim() { continuation.resume(returning: nil) } }
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + timeout, execute: timer)
            provider.loadDataRepresentation(forTypeIdentifier: UTType.image.identifier) { data, _ in
                // Decoding (down-sampled) happens on the photo queue too, one file at a time.
                ShopWork.queue.async {
                    let image = data.flatMap { ShopPhotoLoader.image(from: $0) }
                    timer.cancel()
                    if once.claim() { continuation.resume(returning: image) }
                }
            }
        }
    }

    /// Decodes the file, down-sampled so a 50-megapixel PNG does not run out of memory.
    static func image(from data: Data, maxSide: Int = 2400) -> UIImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxSide,
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
        return UIImage(cgImage: cg)
    }
}

// MARK: - Item kind (Vision labels)

enum ShopVision {
    /// Vision's labels for the cut-out (drawn on white), mapped by `ShopItemClassifier`; `.unknown` if Vision fails.
    static func kind(of cutout: CGImage) -> ShopItemKind {
        let size = CGSize(width: cutout.width, height: cutout.height)
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        guard let flat = UIGraphicsImageRenderer(size: size, format: format).image(actions: { ctx in
            UIColor.white.setFill()
            ctx.fill(CGRect(origin: .zero, size: size))
            UIImage(cgImage: cutout).draw(in: CGRect(origin: .zero, size: size))
        }).cgImage else { return .unknown }
        let request = VNClassifyImageRequest()
        do {
            try VNImageRequestHandler(cgImage: flat, options: [:]).perform([request])
        } catch {
            return .unknown
        }
        let labels = (request.results ?? []).filter { $0.confidence > 0.05 }.prefix(40)
            .map { (identifier: $0.identifier, confidence: $0.confidence) }
        return ShopItemClassifier.kind(fromLabels: Array(labels))
    }
}

// MARK: - Textures (drawn in code: no image files)

/// Linen, Paper, Marble, Wood, Knit, Satin, Concrete and Velvet, drawn with Core Graphics and seeded noise, on the Figma swatch gradients (or on the matched colour with ✨ Match my products).
enum ShopTextureRenderer {
    private static let cache = NSCache<NSString, UIImage>()

    /// Textures are drawn at most this long (then stretched with the board): soft surfaces, fast to make.
    static let maxSide: CGFloat = 960

    static func image(_ texture: ShopTexture, size requested: CGSize, base: (top: ShopRGB, bottom: ShopRGB)? = nil) -> UIImage {
        let shrink = min(1, maxSide / max(1, max(requested.width, requested.height)))
        let size = CGSize(width: (requested.width * shrink).rounded(), height: (requested.height * shrink).rounded())
        let colors = base ?? (texture.top, texture.bottom)
        let key = "\(texture.rawValue)-\(Int(size.width))x\(Int(size.height))-\(colors.top.hex)-\(colors.bottom.hex)" as NSString
        if let hit = cache.object(forKey: key) { return hit }
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        let image = UIGraphicsImageRenderer(size: size, format: format).image { ctx in
            draw(texture, in: ctx.cgContext, size: size, top: colors.top, bottom: colors.bottom)
        }
        cache.setObject(image, forKey: key)
        return image
    }

    private static func cg(_ c: ShopRGB, _ a: CGFloat = 1) -> CGColor {
        CGColor(srgbRed: c.r, green: c.g, blue: c.b, alpha: a)
    }

    private static func white(_ a: CGFloat) -> CGColor { CGColor(gray: 1, alpha: a) }
    private static func black(_ a: CGFloat) -> CGColor { CGColor(gray: 0, alpha: a) }

    /// Grey noise: one random grey per (sx × sy) cell, stretched over `size` by Core Graphics (smooth when the cells
    /// are big, so large cells give soft blotches and long thin cells give threads / grain). Seeded: same look each time.
    private static func noise(size: CGSize, sx: CGFloat, sy: CGFloat, blur: CGFloat = 0, offset: CGFloat = 0) -> CGImage? {
        let w = max(1, min(1024, Int((size.width / max(sx, 0.01)).rounded(.up))))
        let h = max(1, min(1024, Int((size.height / max(sy, 0.01)).rounded(.up))))
        var rng = ShopRandom(seed: UInt64(w * 73_856_093 ^ h * 19_349_663) &+ UInt64(offset * 1000))
        var bytes = [UInt8](repeating: 0, count: w * h)
        var i = 0
        while i < bytes.count {
            var r = rng.next()
            for _ in 0..<8 where i < bytes.count { bytes[i] = UInt8(truncatingIfNeeded: r); r >>= 8; i += 1 }
        }
        guard let provider = CGDataProvider(data: Data(bytes) as CFData) else { return nil }
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w,
                       space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    private static func overlay(_ image: CGImage?, in ctx: CGContext, size: CGSize, alpha: CGFloat, mode: CGBlendMode) {
        guard let image else { return }
        ctx.saveGState()
        ctx.interpolationQuality = .high
        ctx.setAlpha(alpha)
        ctx.setBlendMode(mode)
        ctx.draw(image, in: CGRect(origin: .zero, size: size))
        ctx.restoreGState()
    }

    static func draw(_ texture: ShopTexture, in ctx: CGContext, size: CGSize, top: ShopRGB, bottom: ShopRGB) {
        let w = size.width, h = size.height, u = max(w, h) / 844     // u: one Figma point on this size
        // Base: the swatch gradient, top → bottom (UIKit coordinates: y down).
        if let gradient = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB), colors: [cg(top), cg(bottom)] as CFArray,
                                     locations: [0, 1]) {
            ctx.drawLinearGradient(gradient, start: .zero, end: CGPoint(x: 0, y: h), options: [])
        }
        var rng = ShopRandom(seed: UInt64(ShopTexture.allCases.firstIndex(of: texture)! + 1) * 7919)
        switch texture {
        case .linen:
            // Woven threads: fine noise stretched along x and along y, crossed.
            overlay(noise(size: size, sx: 1, sy: 60 * u, blur: 0), in: ctx, size: size, alpha: 0.10, mode: .softLight)
            overlay(noise(size: size, sx: 60 * u, sy: 1, blur: 0, offset: 13), in: ctx, size: size, alpha: 0.10, mode: .softLight)
            overlay(noise(size: size, sx: 1.5 * u, sy: 1.5 * u, blur: 0), in: ctx, size: size, alpha: 0.06, mode: .multiply)
        case .paper:
            overlay(noise(size: size, sx: 1, sy: 1, blur: 0.6 * u), in: ctx, size: size, alpha: 0.08, mode: .multiply)
            overlay(noise(size: size, sx: 40 * u, sy: 40 * u, blur: 30 * u, offset: 5), in: ctx, size: size, alpha: 0.10, mode: .softLight)
        case .marble:
            overlay(noise(size: size, sx: 50 * u, sy: 50 * u, blur: 40 * u), in: ctx, size: size, alpha: 0.12, mode: .softLight)
            // Veins: soft grey curves across the board.
            ctx.setLineCap(.round)
            for i in 0..<7 {
                let path = CGMutablePath()
                var p = CGPoint(x: -0.1 * w, y: CGFloat(rng.unit()) * h)
                path.move(to: p)
                for _ in 0..<6 {
                    let next = CGPoint(x: p.x + w * (0.2 + 0.15 * CGFloat(rng.unit())), y: p.y + h * (CGFloat(rng.unit()) - 0.4) * 0.18)
                    let c = CGPoint(x: (p.x + next.x) / 2, y: p.y + h * (CGFloat(rng.unit()) - 0.5) * 0.12)
                    path.addQuadCurve(to: next, control: c)
                    p = next
                }
                ctx.addPath(path)
                ctx.setStrokeColor(black(i % 3 == 0 ? 0.10 : 0.05))
                ctx.setLineWidth((i % 3 == 0 ? 2.2 : 1.0) * u)
                ctx.setShadow(offset: .zero, blur: 3 * u, color: black(0.08))
                ctx.strokePath()
            }
            ctx.setShadow(offset: .zero, blur: 0, color: nil)
        case .wood:
            // Long grain along the board plus a few darker rings.
            overlay(noise(size: size, sx: 1.2 * u, sy: 220 * u, blur: 0.8 * u), in: ctx, size: size, alpha: 0.28, mode: .multiply)
            overlay(noise(size: size, sx: 3 * u, sy: 400 * u, blur: 2 * u, offset: 21), in: ctx, size: size, alpha: 0.22, mode: .softLight)
            for _ in 0..<10 {
                let x = CGFloat(rng.unit()) * w
                ctx.setStrokeColor(cg(bottom.mixed(ShopRGB(0.2, 0.12, 0.05), 0.35), 0.25))
                ctx.setLineWidth((0.6 + CGFloat(rng.unit())) * 1.4 * u)
                ctx.move(to: CGPoint(x: x, y: 0))
                ctx.addCurve(to: CGPoint(x: x + 6 * u, y: h), control1: CGPoint(x: x - 10 * u, y: h * 0.3),
                             control2: CGPoint(x: x + 12 * u, y: h * 0.7))
                ctx.strokePath()
            }
        case .knit:
            // Rows of small "V" stitches.
            let stitchW = 10 * u, stitchH = 12 * u
            ctx.setLineWidth(1.4 * u)
            ctx.setLineCap(.round)
            var y: CGFloat = 0, row = 0
            while y < h + stitchH {
                var x: CGFloat = row % 2 == 0 ? 0 : stitchW / 2
                while x < w + stitchW {
                    ctx.move(to: CGPoint(x: x, y: y))
                    ctx.addQuadCurve(to: CGPoint(x: x + stitchW / 2, y: y + stitchH), control: CGPoint(x: x + stitchW * 0.1, y: y + stitchH * 0.75))
                    ctx.addQuadCurve(to: CGPoint(x: x + stitchW, y: y), control: CGPoint(x: x + stitchW * 0.9, y: y + stitchH * 0.75))
                    x += stitchW
                }
                ctx.setStrokeColor(white(0.22))
                ctx.strokePath()
                y += stitchH * 0.62
                row += 1
            }
            overlay(noise(size: size, sx: 2 * u, sy: 2 * u, blur: 0), in: ctx, size: size, alpha: 0.06, mode: .multiply)
        case .satin:
            // Soft diagonal sheen bands.
            for i in 0..<4 {
                let t = CGFloat(i) / 3
                let band = CGGradient(colorsSpace: nil, colors: [white(0), white(i % 2 == 0 ? 0.35 : 0.18), white(0)] as CFArray,
                                      locations: [0, 0.5, 1])!
                ctx.saveGState()
                ctx.translateBy(x: w * (t - 0.2), y: 0)
                ctx.rotate(by: .pi / 9)
                ctx.drawLinearGradient(band, start: CGPoint(x: 0, y: 0), end: CGPoint(x: w * 0.22, y: 0), options: [])
                ctx.restoreGState()
            }
            overlay(noise(size: size, sx: 1, sy: 1, blur: 0.4 * u), in: ctx, size: size, alpha: 0.03, mode: .multiply)
        case .concrete:
            overlay(noise(size: size, sx: 1, sy: 1, blur: 0.5 * u), in: ctx, size: size, alpha: 0.16, mode: .multiply)
            overlay(noise(size: size, sx: 30 * u, sy: 30 * u, blur: 18 * u, offset: 9), in: ctx, size: size, alpha: 0.22, mode: .softLight)
            for _ in 0..<Int(140 * (w * h) / (390 * 844)) {
                let r = (0.5 + CGFloat(rng.unit()) * 1.2) * u
                ctx.setFillColor(black(0.12 + CGFloat(rng.unit()) * 0.1))
                ctx.fillEllipse(in: CGRect(x: CGFloat(rng.unit()) * w, y: CGFloat(rng.unit()) * h, width: r * 2, height: r * 2))
            }
        case .velvet:
            // Deep pile: a wide soft sheen and fine fibres.
            let sheen = CGGradient(colorsSpace: nil, colors: [white(0.16), white(0)] as CFArray, locations: [0, 1])!
            ctx.drawRadialGradient(sheen, startCenter: CGPoint(x: w * 0.3, y: h * 0.25), startRadius: 0,
                                   endCenter: CGPoint(x: w * 0.3, y: h * 0.25), endRadius: max(w, h) * 0.6, options: [])
            overlay(noise(size: size, sx: 1, sy: 3 * u, blur: 0.4 * u), in: ctx, size: size, alpha: 0.10, mode: .screen)
            overlay(noise(size: size, sx: 25 * u, sy: 25 * u, blur: 20 * u, offset: 3), in: ctx, size: size, alpha: 0.18, mode: .multiply)
        }
    }
}

extension ShopRGB {
    var color: Color { Color(fixed: hex) }
    var uiColor: UIColor { UIColor(red: r, green: g, blue: b, alpha: 1) }
    init(_ color: UIColor) {
        var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
        let srgb = color.cgColor.converted(to: CGColorSpace(name: CGColorSpace.sRGB)!, intent: .defaultIntent, options: nil)
        if let c = srgb?.components, c.count >= 3 { r = c[0]; g = c[1]; b = c[2] } else { color.getRed(&r, green: &g, blue: &b, alpha: &a) }
        self.init(Double(min(max(r, 0), 1)), Double(min(max(g, 0), 1)), Double(min(max(b, 0), 1)))
    }
}
