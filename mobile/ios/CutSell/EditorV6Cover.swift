import AVFoundation
import CoreImage
import PhotosUI
import SwiftUI

// MARK: - Cover (Editor v6.1, PO 19 Dec 2026, Figma 3308:600, like CutAI)
//
// The picture people see before the video plays: a frame of the video or a photo. It is kept on this iPhone for the
// cut and becomes the exported video's first frame (TikTok, Reels and Shorts show the first frame until one is picked).

enum CoverStore {
    enum Kind: String { case frame, photo }

    private static var folder: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let dir = base.appendingPathComponent("covers", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func safe(_ projectID: String) -> String {
        String(projectID.map { $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" ? $0 : "_" })
    }

    static func file(_ projectID: String) -> URL { folder.appendingPathComponent("\(safe(projectID)).jpg") }
    private static func key(_ projectID: String) -> String { "cutsell.cover.\(safe(projectID))" }

    static func image(_ projectID: String) -> UIImage? {
        guard FileManager.default.fileExists(atPath: file(projectID).path) else { return nil }
        return UIImage(contentsOfFile: file(projectID).path)
    }

    /// The video time of a frame cover (nil for a photo or no cover).
    static func time(_ projectID: String) -> Double? {
        let info = UserDefaults.standard.dictionary(forKey: key(projectID))
        guard info?["kind"] as? String == Kind.frame.rawValue else { return nil }
        return info?["time"] as? Double
    }

    static func kind(_ projectID: String) -> Kind? {
        (UserDefaults.standard.dictionary(forKey: key(projectID))?["kind"] as? String).flatMap(Kind.init(rawValue:))
    }

    @discardableResult
    static func save(_ image: UIImage, kind: Kind, time: Double?, projectID: String) -> Bool {
        guard let data = image.jpegData(compressionQuality: 0.92), (try? data.write(to: file(projectID), options: .atomic)) != nil else {
            return false
        }
        var info: [String: Any] = ["kind": kind.rawValue]
        if let time { info["time"] = time }
        UserDefaults.standard.set(info, forKey: key(projectID))
        return true
    }

    static func remove(_ projectID: String) {
        try? FileManager.default.removeItem(at: file(projectID))
        UserDefaults.standard.removeObject(forKey: key(projectID))
    }

    /// The cover drawn over the whole frame (aspect fill), for the export's first frame.
    static func frame(_ image: UIImage, size: CGSize) -> CIImage? {
        guard let cg = image.cgImage else { return nil }
        var picture = CIImage(cgImage: cg).oriented(CGImagePropertyOrientation(image.imageOrientation))
        picture = picture.transformed(by: CGAffineTransform(translationX: -picture.extent.minX, y: -picture.extent.minY))
        let w = picture.extent.width, h = picture.extent.height
        guard w > 0, h > 0 else { return nil }
        let scale = max(size.width / w, size.height / h)
        let t = CGAffineTransform(scaleX: scale, y: scale)
            .concatenating(CGAffineTransform(translationX: (size.width - w * scale) / 2, y: (size.height - h * scale) / 2))
        return picture.transformed(by: t).cropped(to: CGRect(origin: .zero, size: size))
    }
}

extension CGImagePropertyOrientation {
    init(_ orientation: UIImage.Orientation) {
        switch orientation {
        case .up: self = .up
        case .down: self = .down
        case .left: self = .left
        case .right: self = .right
        case .upMirrored: self = .upMirrored
        case .downMirrored: self = .downMirrored
        case .leftMirrored: self = .leftMirrored
        case .rightMirrored: self = .rightMirrored
        @unknown default: self = .up
        }
    }
}

/// Frames of the edit as the preview plays it (its cuts, colour and look), for the Cover picker.
@MainActor
final class CoverFrames: ObservableObject {
    @Published private(set) var strip: [UIImage] = []
    @Published private(set) var picture: UIImage?
    private var generator: AVAssetImageGenerator?
    private var pending: Double?
    private var busy = false
    let duration: Double

    init(item: AVPlayerItem?, duration: Double) {
        self.duration = max(0.1, duration)
        guard let item else { return }
        let generator = AVAssetImageGenerator(asset: item.asset)
        generator.videoComposition = item.videoComposition
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = CMTime(value: 1, timescale: 30)
        generator.requestedTimeToleranceAfter = CMTime(value: 1, timescale: 30)
        self.generator = generator
    }

    static let stripCount = 10

    func load(at time: Double) {
        guard let generator else { return }
        Task {
            var images: [UIImage] = []
            generator.maximumSize = CGSize(width: 160, height: 160)
            for i in 0..<Self.stripCount {
                let t = duration * (Double(i) + 0.5) / Double(Self.stripCount)
                if let cg = try? await generator.image(at: CMTime(seconds: t, preferredTimescale: 600)).image {
                    images.append(UIImage(cgImage: cg))
                }
            }
            strip = images
            show(time)
        }
    }

    /// The big picture for `time` (the newest request wins while the finger moves).
    func show(_ time: Double) {
        pending = time
        guard !busy, let generator else { return }
        busy = true
        Task {
            while let t = pending {
                pending = nil
                generator.maximumSize = CGSize(width: 1080, height: 1920)
                if let cg = try? await generator.image(at: CMTime(seconds: min(max(0, t), duration - 0.04), preferredTimescale: 600)).image {
                    picture = UIImage(cgImage: cg)
                }
            }
            busy = false
        }
    }
}

struct CoverEditorView: View {
    let projectID: String
    @StateObject private var frames: CoverFrames
    let onClose: () -> Void
    @State private var mode: CoverStore.Kind
    @State private var time: Double
    @State private var dragStart: Double?
    @State private var photoItem: PhotosPickerItem?
    @State private var photo: UIImage?

    init(projectID: String, item: AVPlayerItem?, duration: Double, onClose: @escaping () -> Void) {
        self.projectID = projectID
        self.onClose = onClose
        _frames = StateObject(wrappedValue: CoverFrames(item: item, duration: duration))
        let kind = CoverStore.kind(projectID) ?? .frame
        _mode = State(initialValue: kind)
        _time = State(initialValue: CoverStore.time(projectID) ?? 0)
        _photo = State(initialValue: kind == .photo ? CoverStore.image(projectID) : nil)
    }

    private var shown: UIImage? { mode == .photo ? photo : frames.picture }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Button(action: onClose) {
                    Text(L10n.tr("Cancel")).font(CS.inter(15, .semibold)).foregroundStyle(CS.wiInk)
                        .padding(.horizontal, 16).frame(height: 34)
                        .background(Color(fixed: 0xFFFFFF), in: Capsule())
                        .shadow(color: .black.opacity(0.1), radius: 4, y: 2)
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("coverCancel")
                Spacer()
                Button(action: save) {
                    Text(L10n.tr("Save")).font(CS.inter(15, .bold)).foregroundStyle(Color(fixed: 0xFFFFFF))
                        .padding(.horizontal, 16).frame(height: 34)
                        .background(Color(fixed: 0x1B46FA), in: Capsule())
                        .shadow(color: .black.opacity(0.1), radius: 4, y: 2)
                }
                .buttonStyle(.plain)
                .disabled(shown == nil)
                .opacity(shown == nil ? 0.5 : 1)
                .accessibilityIdentifier("coverSave")
            }
            .overlay { Text(L10n.tr("Cover")).font(CS.inter(22, .bold)).foregroundStyle(CS.wiInk) }
            .padding(.horizontal, 16)
            .padding(.top, 8)

            GeometryReader { geo in
                let h = geo.size.height, w = min(geo.size.width - 40, h * 9 / 16)
                ZStack {
                    RoundedRectangle(cornerRadius: 26, style: .continuous).fill(Color(fixed: 0x000000, opacity: 0.08))
                    if let shown {
                        Image(uiImage: shown).resizable().scaledToFill()
                    } else if mode == .photo {
                        Text(L10n.tr("Pick a photo")).font(CS.inter(15, .medium)).foregroundStyle(CS.wiSecondary)
                    } else {
                        ProgressView()
                    }
                }
                .frame(width: w, height: w * 16 / 9 > h ? h : w * 16 / 9)
                .clipShape(RoundedRectangle(cornerRadius: 26, style: .continuous))
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            .padding(.top, 18)

            segment.padding(.top, 14)

            Group {
                if mode == .frame {
                    strip.padding(.top, 16)
                    Text(L10n.tr("Drag to pick a frame")).font(CS.inter(15, .medium)).foregroundStyle(CS.wiSecondary)
                        .padding(.top, 12)
                } else {
                    PhotosPicker(selection: $photoItem, matching: .images) {
                        Text(L10n.tr(photo == nil ? "Choose a photo" : "Choose another photo"))
                            .font(CS.inter(15, .semibold)).foregroundStyle(Color(fixed: 0x1B46FA))
                            .padding(.horizontal, 18).frame(height: 40)
                            .background(Color(fixed: 0xFFFFFF), in: Capsule())
                            .overlay(Capsule().stroke(Color(fixed: 0xE0E5EC), lineWidth: 1))
                    }
                    .padding(.top, 22)
                    .accessibilityIdentifier("coverChoosePhoto")
                    Spacer().frame(height: 30)
                }
            }
            .frame(height: 110, alignment: .top)
        }
        .background(Color(fixed: 0xF5F7FA).ignoresSafeArea())
        .onAppear { frames.load(at: time) }
        .onChange(of: photoItem) { _, item in
            guard let item else { return }
            Task {
                if let data = try? await item.loadTransferable(type: Data.self), let image = UIImage(data: data) {
                    photo = image
                }
            }
        }
        .accessibilityIdentifier("coverEditor")
    }

    private var segment: some View {
        HStack(spacing: 0) {
            ForEach([CoverStore.Kind.frame, .photo], id: \.self) { kind in
                Button {
                    withAnimation(.easeOut(duration: 0.18)) { mode = kind }
                } label: {
                    Text(L10n.tr(kind == .frame ? "Video frame" : "Photo"))
                        .font(CS.inter(15, mode == kind ? .semibold : .medium))
                        .foregroundStyle(mode == kind ? CS.wiInk : CS.wiSecondary)
                        .frame(width: 110, height: 42)
                        .background {
                            if mode == kind {
                                Capsule().fill(Color(fixed: 0xFFFFFF)).shadow(color: .black.opacity(0.08), radius: 4, y: 2)
                            }
                        }
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier(kind == .frame ? "coverModeFrame" : "coverModePhoto")
            }
        }
        .padding(4)
        .background(Color(fixed: 0xEBEEF4), in: Capsule())
    }

    /// The frames slide under a fixed box in the middle (like CutAI); the box's frame is the cover.
    private var strip: some View {
        GeometryReader { geo in
            let cell: CGFloat = 33, stripWidth = cell * CGFloat(CoverFrames.stripCount)
            let center = geo.size.width / 2
            let offset = center - CGFloat(time / frames.duration) * stripWidth
            ZStack(alignment: .leading) {
                HStack(spacing: 0) {
                    ForEach(Array(frames.strip.enumerated()), id: \.offset) { _, image in
                        Image(uiImage: image).resizable().scaledToFill().frame(width: cell, height: 58).clipped()
                    }
                }
                .offset(x: offset)
                RoundedRectangle(cornerRadius: 9).stroke(CS.wiInk, lineWidth: 3)
                    .frame(width: 40, height: 68)
                    .offset(x: center - 20)
            }
            .frame(width: geo.size.width, height: 68)
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0)
                .onChanged { drag in
                    if dragStart == nil { dragStart = time }
                    let t = (dragStart ?? 0) - Double(drag.translation.width / stripWidth) * frames.duration
                    time = min(max(0, t), frames.duration)
                    frames.show(time)
                }
                .onEnded { _ in dragStart = nil })
        }
        .frame(height: 68)
        .accessibilityElement()
        .accessibilityLabel(L10n.tr("Cover frame"))
        .accessibilityValue(String(format: "%.1f s", time))
        .accessibilityIdentifier("coverStrip")
        .accessibilityAdjustableAction { direction in
            let step = frames.duration / 20
            time = direction == .increment ? min(frames.duration, time + step) : max(0, time - step)
            frames.show(time)
        }
    }

    private func save() {
        guard let image = shown else { return }
        CoverStore.save(image, kind: mode, time: mode == .frame ? time : nil, projectID: projectID)
        onClose()
    }
}
