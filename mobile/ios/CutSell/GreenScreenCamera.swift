@preconcurrency import AVFoundation
import CoreImage
import PhotosUI
import SwiftUI
import UIKit
import UniformTypeIdentifiers

// MARK: - Green screen v3 camera (PO 8 Dec 2026, Figma 3221:2)
//
// Opens straight from Create with. She picks a photo or a video in the tray and sees herself on it live (cut out
// with Apple's person segmentation, on the iPhone). Record keeps HER camera picture as filmed (the background is
// drawn again in Edit, so it can still be changed there); Upload takes a video she already has.

/// The camera: frames for the live picture, and the recording (camera picture + microphone) to a .mov.
@MainActor
final class GreenScreenCamera: NSObject, ObservableObject {
    nonisolated let session = AVCaptureSession()
    nonisolated private let queue = DispatchQueue(label: "ai.cutsell.greenscreen.camera")
    nonisolated private let videoOutput = AVCaptureVideoDataOutput()
    nonisolated private let audioOutput = AVCaptureAudioDataOutput()
    nonisolated private let context = CIContext(options: [.cacheIntermediates: false])
    nonisolated private let lock = NSLock()

    @Published private(set) var frame: CGImage?
    @Published private(set) var isRecording = false
    @Published private(set) var position: AVCaptureDevice.Position = .front
    @Published var failed: String?

    // only touched on the camera queue (or under `lock`)
    nonisolated(unsafe) private var videoInput: AVCaptureDeviceInput?
    nonisolated(unsafe) private var lookValue: GreenScreenLook?
    nonisolated(unsafe) private var mirrorValue = false
    nonisolated(unsafe) private var started = Date()
    nonisolated(unsafe) private var writer: AVAssetWriter?
    nonisolated(unsafe) private var writerVideo: AVAssetWriterInput?
    nonisolated(unsafe) private var writerAudio: AVAssetWriterInput?
    nonisolated(unsafe) private var sessionStarted = false
    nonisolated(unsafe) private var recordURL: URL?
    nonisolated(unsafe) private var busy = false

    /// What is behind her in the live picture (nil = her own room).
    nonisolated var look: GreenScreenLook? {
        get { lock.lock(); defer { lock.unlock() }; return lookValue }
        set { lock.lock(); lookValue = newValue; started = Date(); lock.unlock() }
    }

    /// The selfie picture shown as a mirror (Mirror off, like the iPhone camera); the video is always the real image.
    nonisolated var mirrorPreview: Bool {
        get { lock.lock(); defer { lock.unlock() }; return mirrorValue }
        set { lock.lock(); mirrorValue = newValue; lock.unlock() }
    }

    func configure(position: AVCaptureDevice.Position) async {
        let ok: Bool = await withCheckedContinuation { done in
            queue.async { [self] in
                session.beginConfiguration()
                session.sessionPreset = .hd1920x1080
                if let old = videoInput { session.removeInput(old) }
                guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position),
                      let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
                    session.commitConfiguration(); done.resume(returning: false); return
                }
                session.addInput(input)
                videoInput = input
                if !session.inputs.contains(where: { ($0 as? AVCaptureDeviceInput)?.device.hasMediaType(.audio) == true }),
                   let mic = AVCaptureDevice.default(for: .audio), let micInput = try? AVCaptureDeviceInput(device: mic),
                   session.canAddInput(micInput) {
                    session.addInput(micInput)
                }
                if !session.outputs.contains(videoOutput), session.canAddOutput(videoOutput) {
                    videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
                    videoOutput.alwaysDiscardsLateVideoFrames = true
                    videoOutput.setSampleBufferDelegate(self, queue: queue)
                    session.addOutput(videoOutput)
                }
                if !session.outputs.contains(audioOutput), session.canAddOutput(audioOutput) {
                    audioOutput.setSampleBufferDelegate(self, queue: queue)
                    session.addOutput(audioOutput)
                }
                if let connection = videoOutput.connection(with: .video) {
                    if connection.isVideoRotationAngleSupported(90) { connection.videoRotationAngle = 90 }   // portrait
                    if connection.isVideoMirroringSupported {
                        connection.automaticallyAdjustsVideoMirroring = false
                        connection.isVideoMirrored = false
                    }
                }
                session.commitConfiguration()
                if !session.isRunning { session.startRunning() }
                done.resume(returning: true)
            }
        }
        if ok { self.position = position } else { failed = "CutSell could not configure the camera." }
    }

    nonisolated func stop() { queue.async { [session] in if session.isRunning { session.stopRunning() } } }

    func flip() async {
        guard !isRecording else { return }
        await configure(position: position == .front ? .back : .front)
    }

    var hasTorch: Bool { videoInput?.device.hasTorch == true }

    nonisolated func setTorch(_ on: Bool) {
        guard let device = videoInput?.device, device.hasTorch else { return }
        queue.async {
            guard (try? device.lockForConfiguration()) != nil else { return }
            device.torchMode = on ? .on : .off
            device.unlockForConfiguration()
        }
    }

    // MARK: Recording

    func startRecording() {
        guard !isRecording, let url = try? persistentMediaURL(extension: "mov") else { return }
        try? FileManager.default.removeItem(at: url)
        queue.async { [self] in
            recordURL = url
            writer = try? AVAssetWriter(outputURL: url, fileType: .mov)
            writerVideo = nil; writerAudio = nil; sessionStarted = false
        }
        isRecording = true
    }

    /// Ends the recording; the file (also kept in Photos, like the other cameras) or nil.
    func stopRecording() async -> URL? {
        guard isRecording else { return nil }
        isRecording = false
        let url: URL? = await withCheckedContinuation { done in
            queue.async { [self] in
                guard let writer, sessionStarted, writer.status == .writing else {
                    self.writer = nil; done.resume(returning: nil); return
                }
                writerVideo?.markAsFinished(); writerAudio?.markAsFinished()
                let file = recordURL
                writer.finishWriting {
                    done.resume(returning: writer.status == .completed ? file : nil)
                }
                self.writer = nil
            }
        }
        if let url { _ = await CameraOriginals.keep(url) }
        return url
    }

    /// Called on the camera queue with the first frame: the writer's inputs at the frame's size.
    nonisolated private func startWriter(with buffer: CVPixelBuffer, at time: CMTime) {
        guard let writer else { return }
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        let video = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: width * height * 8],
        ])
        video.expectsMediaDataInRealTime = true
        let audio = AVAssetWriterInput(mediaType: .audio, outputSettings: [
            AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 44_100, AVNumberOfChannelsKey: 1, AVEncoderBitRateKey: 96_000,
        ])
        audio.expectsMediaDataInRealTime = true
        if writer.canAdd(video) { writer.add(video); writerVideo = video }
        if writer.canAdd(audio) { writer.add(audio); writerAudio = audio }
        guard writer.startWriting() else { return }
        writer.startSession(atSourceTime: time)
        sessionStarted = true
    }
}

extension GreenScreenCamera: AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureAudioDataOutputSampleBufferDelegate {
    nonisolated func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        let time = CMSampleBufferGetPresentationTimeStamp(sample)
        if output === audioOutput {
            if sessionStarted, let input = writerAudio, input.isReadyForMoreMediaData { input.append(sample) }
            return
        }
        guard let buffer = CMSampleBufferGetImageBuffer(sample) else { return }
        if writer != nil {
            if !sessionStarted { startWriter(with: buffer, at: time) }
            if sessionStarted, let input = writerVideo, input.isReadyForMoreMediaData { input.append(sample) }
        }
        // The live picture: her over the background (skipped while the last one is still being drawn).
        guard !busy else { return }
        busy = true
        let picture = CIImage(cvPixelBuffer: buffer)
        let scale = min(1, 720 / max(1, picture.extent.width))
        var image = picture.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let box = CGRect(origin: .zero, size: image.extent.size)
        lock.lock(); let look = lookValue, mirror = mirrorValue, clock = Date().timeIntervalSince(started); lock.unlock()
        if let look { image = look.apply(image, at: clock, box: box, quality: .fast) }
        if mirror { image = image.transformed(by: CGAffineTransform(scaleX: -1, y: 1).translatedBy(x: -box.width, y: 0)) }
        let cg = context.createCGImage(image, from: box)
        let queue = self.queue
        Task { @MainActor [weak self] in
            self?.frame = cg
            queue.async { [weak self] in self?.busy = false }
        }
    }
}

// MARK: - The screen (Figma 3221:2)

struct GreenScreenCameraView: View {
    let onClose: () -> Void
    /// Her video (recorded or uploaded) and the background she chose (nil = Off).
    let onDone: (LocalVideo, GreenScreenChoice.Pick?) -> Void
    var openUploadFirst = false
    /// Design screenshots only: no real camera.
    var previewMode = false

    @StateObject private var camera = GreenScreenCamera()
    @ObservedObject private var prompter = TeleprompterStore.shared
    @State private var tab: GreenScreenTabs.Tab = .videos
    @State private var photos = GreenScreenChoice.photos
    @State private var videos = GreenScreenChoice.videos
    @State private var chosen: GreenScreenChoice.Pick?
    @State private var adding: PhotosPickerItem?
    @State private var uploading: PhotosPickerItem?
    @State private var showUpload = false
    @State private var torchOn = false
    @State private var showGrid = false
    @State private var mirrorOn = (UserDefaults.standard.object(forKey: CameraController.mirrorKey) as? Bool) ?? true
    @State private var sharpEdge = false
    @State private var bgSound = false
    @State private var seconds = 0
    @State private var timer: Timer?
    @State private var editingScript = false
    @State private var countingDown = false
    @State private var working = false
    @State private var denied = false
    @State private var trayOpen = true
    @State private var trayDrag: CGFloat = 0

    static let maxSeconds = 180
    private static let red = Color(fixed: 0xF23468), blue = Color(fixed: 0x1B46FA)

    /// The iPhone's own insets (the Dynamic Island, the home bar): the screen is drawn edge to edge.
    private static var insets: UIEdgeInsets {
        (UIApplication.shared.connectedScenes.first as? UIWindowScene)?.windows.first?.safeAreaInsets ?? .zero
    }

    var body: some View {
        GeometryReader { geo in
            let top = max(Self.insets.top, 20), bottom = Self.insets.bottom
            ZStack(alignment: .top) {
                livePicture(geo.size)
                if showGrid { grid.allowsHitTesting(false) }
                if prompter.isOn && prompter.hasScript {
                    TeleprompterOverlay(running: camera.isRecording, onEdit: { if !camera.isRecording { editingScript = true } })
                }
                if !camera.isRecording {
                    // The rail floats on the right under the close button (Figma 3221:2); it never pushes the tray.
                    rail.frame(maxWidth: .infinity, alignment: .trailing).padding(.top, top + 48)
                }
                VStack(spacing: 0) {
                    topBar.padding(.top, top)
                    Spacer(minLength: 0)
                    if !camera.isRecording {
                        Text(L10n.tr("Pick a background, then record"))
                            .font(CS.jakarta(12, .bold)).foregroundStyle(.white)
                            .padding(.horizontal, 16).frame(height: 30)
                            .background(Color(fixed: 0x0A1020, opacity: 0.6), in: Capsule())
                            .padding(.bottom, 10)
                    }
                    // PO 8 Dec: the Upload button opens her gallery to put a photo or a video BEHIND her
                    // (the tray has no "+"); the red button records her.
                    ZStack {
                        recordButton
                        if !camera.isRecording {
                            HStack { uploadButton; Spacer() }.padding(.leading, 62)
                        }
                    }
                    .padding(.bottom, camera.isRecording ? bottom + 40 : 16)
                    if !camera.isRecording { tray(bottom: bottom) }
                }
                .frame(width: geo.size.width, height: geo.size.height)
                if countingDown { ScriptCountdown { countingDown = false; begin() } }
                if working {
                    Color.black.opacity(0.5)
                    ProgressView().tint(.white).frame(maxHeight: .infinity)
                }
            }
            .frame(width: geo.size.width, height: geo.size.height)
            .clipped()
        }
        .ignoresSafeArea()
        .background(Color.black.ignoresSafeArea())
        .preferredColorScheme(.dark)
        .statusBarHidden()
        .task {
            if previewMode { chosen = videos.first ?? photos.first; return }
            guard await allowed() else { denied = true; return }
            chosen = (tab == .videos ? videos.first : photos.first) ?? photos.first
            if chosen?.isVideo == false { tab = .photos }
            await camera.configure(position: .front)
            camera.mirrorPreview = !mirrorOn
            await updateLook()
            if openUploadFirst { showUpload = true }
        }
        .onDisappear {
            timer?.invalidate()
            if torchOn { camera.setTorch(false) }
            camera.stop()
        }
        .onChange(of: chosen) { _, _ in Task { await updateLook() } }
        .onChange(of: sharpEdge) { _, _ in Task { await updateLook() } }
        .onChange(of: mirrorOn) { _, on in
            UserDefaults.standard.set(on, forKey: CameraController.mirrorKey)
            camera.mirrorPreview = camera.position == .front && !on
        }
        .onChange(of: adding) { _, item in
            guard let item else { return }
            Task {
                // From the Upload button: a photo or a video, whichever she chose.
                if item.supportedContentTypes.contains(where: { $0.conforms(to: .movie) }) {
                    if let imported = try? await item.loadTransferable(type: ImportedVideoFile.self),
                       let pick = await GreenScreenChoice.addVideo(imported.url, name: "Video \(videos.count + 1)") {
                        videos = GreenScreenChoice.videos; tab = .videos; chosen = pick; closeTray()
                    }
                } else if let data = try? await item.loadTransferable(type: Data.self),
                          let pick = GreenScreenChoice.addPhoto(data, name: "Photo \(photos.count + 1)") {
                    photos = GreenScreenChoice.photos; tab = .photos; chosen = pick; closeTray()
                }
                adding = nil
            }
        }
        .photosPicker(isPresented: $showUpload, selection: $uploading, matching: .videos)
        .onChange(of: uploading) { _, item in
            guard let item else { return }
            working = true
            Task {
                defer { uploading = nil; working = false }
                guard let imported = try? await item.loadTransferable(type: ImportedVideoFile.self) else { return }
                let length = (try? await AVURLAsset(url: imported.url).load(.duration).seconds) ?? 0
                finish(LocalVideo(url: imported.url, name: "Green screen video", duration: length, contentType: "video/quicktime"))
            }
        }
        .sheet(isPresented: $editingScript) { TeleprompterSheet(onRecord: { startWithScript() }) }
        .alert(L10n.tr("Allow the camera and microphone"), isPresented: $denied) {
            Button(L10n.tr("OK"), role: .cancel) { onClose() }
        } message: {
            Text(L10n.tr("CutSell needs the camera and the microphone to record. You can allow them in iOS Settings."))
        }
        .accessibilityIdentifier("greenScreenCamera")
    }

    // MARK: Live picture

    @ViewBuilder private func livePicture(_ size: CGSize) -> some View {
        if let frame = camera.frame {
            Image(decorative: frame, scale: 1).resizable().scaledToFill()
                .frame(width: size.width, height: size.height).clipped()
        } else if previewMode, let url = chosen.flatMap({ $0.isVideo ? $0.thumbURL : $0.localURL }),
                  let image = UIImage(contentsOfFile: url.path) {
            Image(uiImage: image).resizable().scaledToFill().frame(width: size.width, height: size.height).clipped()
        } else {
            Color.black
        }
    }

    private var grid: some View {
        GeometryReader { g in
            Path { p in
                for i in 1...2 {
                    let x = g.size.width * CGFloat(i) / 3, y = g.size.height * CGFloat(i) / 3
                    p.move(to: CGPoint(x: x, y: 0)); p.addLine(to: CGPoint(x: x, y: g.size.height))
                    p.move(to: CGPoint(x: 0, y: y)); p.addLine(to: CGPoint(x: g.size.width, y: y))
                }
            }
            .stroke(Color.white.opacity(0.35), lineWidth: 1)
        }
    }

    private var topBar: some View {
        HStack {
            Button { if !camera.isRecording { onClose() } } label: {
                Text(verbatim: "✕").font(CS.jakarta(16, .bold)).foregroundStyle(.white)
                    .frame(width: 40, height: 40).background(Color(fixed: 0x0A1020, opacity: 0.45), in: Circle())
            }
            .buttonStyle(.plain).opacity(camera.isRecording ? 0 : 1).accessibilityIdentifier("greenScreenCameraClose")
            Spacer()
            if camera.isRecording {
                HStack(spacing: 8) {
                    Circle().fill(Self.red).frame(width: 9, height: 9)
                    Text(verbatim: String(format: "REC %d:%02d", seconds / 60, seconds % 60))
                        .font(.system(size: 15, weight: .bold, design: .monospaced)).foregroundStyle(.white)
                }
                .padding(.horizontal, 14).frame(height: 34).background(Color.black.opacity(0.45), in: Capsule())
                Spacer()
                Color.clear.frame(width: 40, height: 40)
            }
        }
        .padding(.horizontal, 20).padding(.top, 12)
    }

    // MARK: The rail: the app's camera buttons + Edge and BG sound (Figma 3221:2)

    private var rail: some View {
        VStack(spacing: 6) {
            railButton("Flip", image: "IconFlip", size: CGSize(width: 42, height: 34)) {
                Task {
                    if torchOn { camera.setTorch(false); torchOn = false }
                    await camera.flip()
                    camera.mirrorPreview = camera.position == .front && !mirrorOn
                }
            }
            railButton("Flash", image: torchOn ? "IconFlashOn" : "IconFlash", size: CGSize(width: 34, height: 38)) {
                torchOn.toggle(); camera.setTorch(torchOn)
            }
            .opacity(camera.hasTorch || previewMode ? 1 : 0.5)
            railButton("Grid", image: "IconGrid", size: CGSize(width: 38, height: 38)) { showGrid.toggle() }
            railToggle("Mirror", on: mirrorOn, id: "greenScreenMirror") {
                Image("IconMirror").renderingMode(.template).resizable().frame(width: 36, height: 36)
            } action: { mirrorOn.toggle() }
            railToggle("Script", on: prompter.isOn && prompter.hasScript, id: "greenScreenScript") {
                Text(verbatim: "≡").font(CS.inter(18, .bold)).frame(width: 36, height: 36)
            } action: {
                if prompter.hasScript { prompter.isOn.toggle() } else { editingScript = true }
            }
            railToggle("Speed", on: false, id: "greenScreenSpeed") {
                Text(verbatim: prompter.speedText).font(CS.inter(12, .bold)).frame(width: 46, height: 28)
                    .background(Color.black.opacity(0.5), in: Capsule())
            } action: { prompter.nextSpeed() }
            railToggle("Edge", on: sharpEdge, id: "greenScreenEdge") {
                Image(systemName: "circle.lefthalf.filled").font(.system(size: 24, weight: .semibold)).frame(width: 36, height: 36)
            } action: { sharpEdge.toggle() }
            railToggle("BG sound", on: bgSound, id: "greenScreenBGSound") {
                Image(systemName: bgSound ? "speaker.wave.2.fill" : "speaker.slash.fill")
                    .font(.system(size: 22, weight: .semibold)).frame(width: 36, height: 36)
            } action: { bgSound.toggle() }
            .disabled(chosen?.isVideo != true).opacity(chosen?.isVideo == true ? 1 : 0.45)
        }
        .frame(width: 62).padding(.trailing, 8)
    }

    private func railButton(_ title: String, image: String, size: CGSize, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 4) {
                Image(image).resizable().frame(width: size.width, height: size.height)
                Text(L10n.tr(title)).font(CS.inter(13, .semibold)).foregroundStyle(.white).lineLimit(1).minimumScaleFactor(0.75)
            }
            .frame(width: 62)
        }
        .buttonStyle(.plain)
    }

    private func railToggle<Icon: View>(_ title: String, on: Bool, id: String, @ViewBuilder icon: () -> Icon,
                                        action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 4) {
                icon().foregroundStyle(on ? CS.cyan : .white)
                Text(L10n.tr(title)).font(CS.inter(13, .semibold)).lineLimit(1).minimumScaleFactor(0.7)
                    .foregroundStyle(on ? CS.cyan : .white)
            }
            .frame(width: 62)
        }
        .buttonStyle(.plain).accessibilityValue(on ? "On" : "Off").accessibilityIdentifier(id)
    }

    // MARK: Record / Upload

    private var recordButton: some View {
        Button { toggle() } label: {
            ZStack {
                Circle().stroke(Color.white, lineWidth: 6).frame(width: 82, height: 82)
                if camera.isRecording {
                    RoundedRectangle(cornerRadius: 8).fill(Self.red).frame(width: 32, height: 32)
                } else {
                    Circle().fill(Self.red).frame(width: 66, height: 66)
                }
            }
            .frame(width: 88, height: 88)
        }
        .buttonStyle(.plain).disabled(working).accessibilityIdentifier("greenScreenRecord")
    }

    private var uploadButton: some View {
        PhotosPicker(selection: $adding, matching: .any(of: [.images, .videos])) {
            VStack(spacing: 6) {
                Image(systemName: "arrow.up").font(.system(size: 22, weight: .bold)).foregroundStyle(Self.blue)
                    .frame(width: 56, height: 56)
                    .background(Color.white.opacity(0.92), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(Self.blue, lineWidth: 2))
                Text(L10n.tr("Upload")).font(CS.jakarta(12, .bold)).foregroundStyle(.white)
            }
        }
        .buttonStyle(.plain).disabled(working).accessibilityIdentifier("greenScreenUpload")
    }

    // MARK: The tray: Photos | Videos | Off, then her backgrounds

    /// PO 8 Dec: once she picks a background the tray goes down by itself (a small "Backgrounds" bar stays).
    private func closeTray() {
        withAnimation(.spring(response: 0.3, dampingFraction: 0.85)) { trayOpen = false }
    }

    /// The tray slides down to a small bar (more of her picture) and back up (PO 8 Dec: "slide up / down").
    private func tray(bottom: CGFloat) -> some View {
        VStack(spacing: 12) {
            Capsule().fill(Color(fixed: 0xCCD3E5)).frame(width: 40, height: 5)
            if trayOpen {
                GreenScreenTabs(tab: Binding(get: { tab }, set: { next in
                    tab = next
                    if next == .off { chosen = nil; closeTray() }
                    else if chosen?.isVideo != (next == .videos) { chosen = (next == .videos ? videos : photos).first }
                }), order: [.photos, .videos, .off])
                if tab != .off {
                    GreenScreenTiles(videos: tab == .videos, items: tab == .videos ? videos : photos, chosen: chosen, size: 66,
                                     addLabel: nil, showAdd: false, adding: $adding) { pick in chosen = pick; closeTray() }
                        .overlay {
                            if (tab == .videos ? videos : photos).isEmpty {
                                Text(L10n.tr("Tap Upload to add a photo or video")).font(CS.jakarta(13, .semibold))
                                    .foregroundStyle(Color(fixed: 0x6B7385))
                            }
                        }
                        .frame(height: 70)
                } else {
                    Text(L10n.tr("Your own background")).font(CS.jakarta(13, .semibold)).foregroundStyle(Color(fixed: 0x6B7385))
                        .frame(height: 70)
                }
            } else {
                Text(L10n.tr("Backgrounds")).font(CS.jakarta(13, .bold)).foregroundStyle(Color(fixed: 0x3A4152))
            }
        }
        .padding(.horizontal, 16).padding(.top, 8).padding(.bottom, max(bottom, 12) + 4)
        .frame(maxWidth: .infinity)
        .background(Color.white, in: UnevenRoundedRectangle(topLeadingRadius: 24, topTrailingRadius: 24, style: .continuous))
        .contentShape(Rectangle())
        .offset(y: max(-30, min(120, trayDrag)))
        .gesture(DragGesture(minimumDistance: 10).onChanged { trayDrag = $0.translation.height }.onEnded { value in
            let moved = value.predictedEndTranslation.height
            withAnimation(.spring(response: 0.3, dampingFraction: 0.85)) {
                if moved > 50 { trayOpen = false } else if moved < -50 { trayOpen = true }
                trayDrag = 0
            }
        })
        .onTapGesture { if !trayOpen { withAnimation(.spring(response: 0.3, dampingFraction: 0.85)) { trayOpen = true } } }
        .accessibilityIdentifier("greenScreenTray")
    }

    // MARK: Actions

    private func allowed() async -> Bool {
        let video = await AVCaptureDevice.requestAccess(for: .video)
        let audio = await AVCaptureDevice.requestAccess(for: .audio)
        return video && audio
    }

    private func updateLook() async {
        guard let chosen, let url = chosen.localURL else { camera.look = nil; return }
        var pick = chosen
        pick.sharpEdge = sharpEdge
        if chosen.isVideo {
            guard let video = await VideoBackdrop.load(url: url, maxSide: 1280) else { camera.look = nil; return }
            camera.look = GreenScreenLook(source: .video(video), sharpEdge: sharpEdge)
        } else if let image = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) {
            camera.look = GreenScreenLook(source: .still(image), sharpEdge: sharpEdge)
        }
    }

    private func toggle() {
        if camera.isRecording {
            timer?.invalidate()
            Task { @MainActor in
                working = true
                let url = await camera.stopRecording()
                working = false
                guard let url else { return }
                let length = (try? await AVURLAsset(url: url).load(.duration).seconds) ?? Double(seconds)
                finish(LocalVideo(url: url, name: "Green screen video", duration: length, contentType: "video/quicktime"))
            }
            return
        }
        if countingDown { return }
        if prompter.isOn && prompter.hasScript && prompter.countdown { countingDown = true; return }
        begin()
    }

    private func startWithScript() {
        guard !camera.isRecording, !countingDown else { return }
        if prompter.countdown { countingDown = true } else { begin() }
    }

    private func begin() {
        guard !previewMode else { return }
        seconds = 0
        camera.startRecording()
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in
            Task { @MainActor in
                seconds += 1
                if seconds >= Self.maxSeconds, camera.isRecording { toggle() }
            }
        }
    }

    private func finish(_ video: LocalVideo) {
        var pick = chosen
        pick?.sharpEdge = sharpEdge ? true : nil
        if pick?.isVideo == true { pick?.sound = bgSound }
        CutSellDiagnostics.log("greenscreen_video", ["background": pick?.kind ?? "off", "seconds": "\(Int(video.duration))"])
        onDone(video, pick)
    }
}
