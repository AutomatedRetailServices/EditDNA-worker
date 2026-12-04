import AVFoundation
import CoreImage
import CoreImage.CIFilterBuiltins
import SwiftUI
import UIKit

/// Clon in layers (PO 4 Dec 2026): a clone overlay in the editor. Its file holds the picture in the left half and
/// the matte in the right half (CloneLayers); this draws only the person, kept in step with the editor's time like
/// `OverlaySyncedVideo` (same `OverlayVideoSync` rules). Muted: the editor's mix plays the clone's voice.
struct MatteSyncedVideo: UIViewRepresentable {
    let url: URL
    let seconds: Double
    let playing: Bool
    var edge: OverlayEdge = .soft

    static let context = CIContext(options: [.cacheIntermediates: false])

    /// One frame of a clone file -> only the person (transparent around), `size` the shown size in pixels.
    static func keyed(_ packed: CIImage, edge: OverlayEdge, size: CGSize) -> CIImage {
        let full = packed.extent
        let half = full.width / 2
        let picture = packed.cropped(to: CGRect(x: full.minX, y: full.minY, width: half, height: full.height))
        var matte = packed.cropped(to: CGRect(x: full.minX + half, y: full.minY, width: half, height: full.height))
            .transformed(by: CGAffineTransform(translationX: -half, y: 0))
        let sigma: Double = edge == .sharp ? 0 : (edge == .soft ? 2 : 5)
        if sigma > 0 {
            let shrink = CIFilter.morphologyMinimum()
            shrink.inputImage = matte.clampedToExtent(); shrink.radius = Float(sigma * 1.25)
            let blur = CIFilter.gaussianBlur()
            blur.inputImage = shrink.outputImage; blur.radius = Float(sigma)
            matte = (blur.outputImage ?? matte).cropped(to: picture.extent)
        }
        let blend = CIFilter.blendWithMask()
        blend.inputImage = picture
        blend.backgroundImage = CIImage.empty()
        blend.maskImage = matte
        let keyed = blend.outputImage ?? picture
        let scale = min(size.width / max(1, half), size.height / max(1, full.height))
        return keyed.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
    }

    final class MatteView: UIView {
        let player = AVPlayer()
        private var output: AVPlayerItemVideoOutput?
        private var link: CADisplayLink?
        private var current: URL?
        private var seeking = false
        var edge: OverlayEdge = .soft

        override init(frame: CGRect) {
            super.init(frame: frame)
            isUserInteractionEnabled = false
            backgroundColor = .clear
            layer.contentsGravity = .resizeAspectFill
            player.isMuted = true
            player.actionAtItemEnd = .pause
        }
        required init?(coder: NSCoder) { fatalError() }

        func sync(url: URL, seconds: Double, playing: Bool) {
            if current != url {
                current = url
                let item = AVPlayerItem(url: url)
                let out = AVPlayerItemVideoOutput(pixelBufferAttributes: [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
                item.add(out)
                output = out
                player.replaceCurrentItem(with: item)
                if link == nil {
                    let l = CADisplayLink(target: self, selector: #selector(tick))
                    l.preferredFramesPerSecond = 30
                    l.add(to: .main, forMode: .common)
                    link = l
                }
            }
            guard !seeking else { return }
            switch OverlayVideoSync.step(playerTime: player.currentTime().seconds, wanted: seconds,
                                         editorPlaying: playing, playerRunning: player.rate != 0) {
            case .none: break
            case .pause: player.pause()
            case .seek(let t): seek(t, exact: !playing, then: nil)
            case .seekAndPlay(let t): seek(t, exact: false) { [weak self] in self?.player.play() }
            case .pauseAndSeek(let t): player.pause(); seek(t, exact: true, then: nil)
            }
        }

        private func seek(_ t: Double, exact: Bool, then: (() -> Void)?) {
            seeking = true
            let tolerance = exact ? CMTime.zero : CMTime(seconds: 0.1, preferredTimescale: 600)
            player.seek(to: CMTime(seconds: max(0, t), preferredTimescale: 600),
                        toleranceBefore: tolerance, toleranceAfter: tolerance) { [weak self] _ in
                DispatchQueue.main.async { self?.seeking = false; then?() }
            }
        }

        @objc private func tick() {
            guard let output, window != nil else { return }
            let time = output.itemTime(forHostTime: CACurrentMediaTime())
            guard output.hasNewPixelBuffer(forItemTime: time),
                  let buffer = output.copyPixelBuffer(forItemTime: time, itemTimeForDisplay: nil) else { return }
            let scale = window?.screen.scale ?? 2
            let size = CGSize(width: bounds.width * scale, height: bounds.height * scale)
            let image = MatteSyncedVideo.keyed(CIImage(cvPixelBuffer: buffer), edge: edge, size: size)
            if let cg = MatteSyncedVideo.context.createCGImage(image, from: image.extent) {
                layer.contents = cg
            }
        }

        func stop() {
            link?.invalidate(); link = nil
            player.pause()
            player.replaceCurrentItem(with: nil)
        }
    }

    func makeUIView(context: Context) -> MatteView { MatteView(frame: .zero) }

    func updateUIView(_ view: MatteView, context: Context) {
        view.edge = edge
        view.sync(url: url, seconds: seconds, playing: playing)
    }

    static func dismantleUIView(_ view: MatteView, coordinator: ()) { view.stop() }
}
