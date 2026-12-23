import AVFoundation
import SwiftUI

/// Create tab: the camera the app opens on (Figma 03 Create, "Create/Camera/01 Start", 625:86).
/// Records with the same `CameraController` the app already used.
struct CreateCameraView: View {
    enum RecordingPreset: Int, CaseIterable, Identifiable {
        case tenMinutes = 600
        case sixtySeconds = 60
        case threeMinutes = 180

        var id: Int { rawValue }
        var title: String {
            switch self {
            case .sixtySeconds: return "60s"
            case .threeMinutes: return "3m"
            case .tenMinutes: return "10m"
            }
        }
    }

    private enum Gate: Equatable {
        case checking
        case camera(denied: Bool)
        case microphone(denied: Bool)
        case ready
    }

    let onBack: () -> Void
    let onUpload: () -> Void
    /// A finished recording, ready for "Choose your style".
    let onRecorded: (LocalVideo) -> Void
    /// false while another screen covers the camera (gallery, upload): camera and light off.
    var isActive = true
    /// Design screenshots only: show the camera screen without a real camera.
    var previewMode = false
    /// Teleprompter: the product (and Mix section) this recording is for.
    var scriptContext: TeleprompterContext? = nil
    /// Clon AR (beta, PO 8 Nov 2026): the "Clon" control, only on the Create tab's Record camera, and only on an
    /// iPhone whose AR can cut a person out of the picture.
    var allowsClone = false
    /// Home v3 · New video · B-roll: "+ B-roll" already on.
    var startsWithBroll = false
    /// B-roll after STOP (PO 10 Nov 2026, Figma E1-E4): the Record camera of the Create tab offers "+ B-roll". When
    /// it is on, STOP opens the B-roll camera, then "Ready to edit"; Continue hands over the talking part and the
    /// shots. nil = no switch (other cameras).
    /// B-roll v2 (PO 11 Nov 2026): the talking videos (one recording, or gallery videos in order), the shots in
    /// their order, and "Keep this order".
    var onRecordedWithBroll: (([LocalVideo], [LocalVideo], Bool) -> Void)? = nil

    @StateObject private var camera = CameraController()
    @State private var gate: Gate = .checking
    @State private var preset: RecordingPreset = .sixtySeconds
    @State private var elapsed: TimeInterval = 0
    @State private var timer: Timer?
    @State private var torchOn = false
    @State private var showGrid = false
    @State private var recordingFailed = false
    @ObservedObject private var prompter = TeleprompterStore.shared
    @State private var editingScript = false
    @State private var countingDown = false
    @State private var railTop: CGFloat = 0
    @State private var showingClone = false
    @State private var cloneVideo: LocalVideo?
    /// "Recording stopped — no voice for 1 min" / "We didn't hear any voice": shown before the video goes on.
    @State private var notice: String?
    @State private var noticeVideo: LocalVideo?
    /// "+ B-roll" / "✓ B-roll after" (off by default).
    @State private var brollAfter = false
    /// The B-roll camera (E3) is showing; the talking part is kept in `talkVideo`.
    @State private var inBrollCamera = false
    @State private var talkVideos: [LocalVideo] = []
    /// The talking part came from the gallery (F2), not from the camera.
    @State private var talkFromGallery = false
    @State private var talkUsedAutoPause = false
    @State private var keepShotOrder = true
    @State private var showingBrollGallery = false
    @State private var summaryInGallery = false        // "Ready to edit" shown inside the gallery's full screen
    @State private var galleryPick = BrollGalleryPick()
    @State private var shots: [LocalVideo] = []
    @State private var showingBrollSummary = false
    @State private var pickingBrollClips = false

    var body: some View {
        ZStack {
            switch gate {
            case .checking:
                CS.background.ignoresSafeArea()
            case .camera(let denied):
                PermissionScreen(kind: .camera, deniedBefore: denied, onClose: onBack) {
                    Task {
                        _ = await AVCaptureDevice.requestAccess(for: .video)
                        await evaluateGate()
                    }
                }
            case .microphone(let denied):
                PermissionScreen(kind: .microphone, deniedBefore: denied, onClose: onBack) {
                    Task {
                        _ = await AVCaptureDevice.requestAccess(for: .audio)
                        await evaluateGate()
                    }
                }
            case .ready:
                cameraScreen
            }
        }
        .preferredColorScheme(.dark)
        .task {
            if previewMode { gate = .ready; return }
            await evaluateGate()
        }
        .onChange(of: isActive) { _, active in
            guard !previewMode, gate == .ready else { return }
            if active {
                camera.startSession()
            } else {
                if camera.isRecording { stopTimer(); camera.stopRecording() }
                if torchOn { camera.setTorch(false); torchOn = false }
                camera.stopSession()
            }
        }
        .onDisappear {
            stopTimer()
            if camera.isRecording { camera.stopRecording() }
            if torchOn { camera.setTorch(false) }
            camera.stopSession()
        }
        .sheet(isPresented: $editingScript) {
            TeleprompterSheet(onRecord: { startRecordingWithScript() })
        }
        .animation(.easeOut(duration: 0.2), value: prompter.isOn)
        .onAppear {
            prompter.context = scriptContext ?? TeleprompterContext()
            if startsWithBroll { brollAfter = true }
            // Home in Split screen mode (was Clon, 7 Dec) → Record: straight into Split screen.
            if allowsClone, CreateMenuState.shared.cloneNext {
                CreateMenuState.shared.cloneNext = false
                if !previewMode { camera.stopSession() }
                showingClone = true
            }
            if prompter.openSheetNext { prompter.openSheetNext = false; editingScript = true }
        }
        .fullScreenCover(isPresented: $showingClone, onDismiss: {
            if !previewMode { camera.startSession() }
            // The Clon video goes on exactly like a recording made here (product, upload, engine).
            if let video = cloneVideo { cloneVideo = nil; onRecorded(video) }
        }) {
            // 7 Dec (PO: "eliminemos clon... ponemos Split/Duet screen"): Split screen instead of Clon.
            SplitFlowView(onClose: { showingClone = false }, onUse: { video in
                cloneVideo = video
                showingClone = false
            })
        }
        // B-roll camera (E3 "Done"): "Ready to edit" over the camera; when it closes the camera comes back on.
        .fullScreenCover(isPresented: $showingBrollSummary, onDismiss: {
            if !previewMode { camera.startSession() }
        }) {
            if !talkVideos.isEmpty {
                brollSummary(inGallery: false)
                    .sheet(isPresented: $pickingBrollClips) { clipsPicker }
            }
        }
        // PO 21 Dec ("se pone la pantalla negra" / "no sube automático la pantalla Ready to edit"): from the gallery,
        // "Ready to edit" is shown INSIDE the gallery's own full screen (no closing one screen and opening another,
        // which could leave a black screen). Continue closes it and the camera comes back on under "Choose your style".
        .fullScreenCover(isPresented: $showingBrollGallery, onDismiss: {
            summaryInGallery = false
            if !previewMode, !inBrollCamera { camera.startSession() }
        }) {
            if summaryInGallery, !talkVideos.isEmpty {
                brollSummary(inGallery: true)
                    .sheet(isPresented: $pickingBrollClips) { clipsPicker }
            } else {
                BrollGalleryFlow(
                    pick: $galleryPick,
                    onClose: { showingBrollGallery = false; galleryPick = BrollGalleryPick() },
                    onAdd: { talks, picked in
                        talkVideos = talks
                        talkFromGallery = true
                        shots = picked
                        keepShotOrder = true
                        summaryInGallery = true
                    },
                    onRecordInstead: { talks in
                        showingBrollGallery = false
                        galleryPick = BrollGalleryPick()
                        talkVideos = talks
                        talkFromGallery = true
                        talkUsedAutoPause = false
                        shots = []
                        enterBrollCamera()
                    }
                )
            }
        }
        .sheet(isPresented: Binding(get: { pickingBrollClips && !showingBrollSummary && !showingBrollGallery },
                                    set: { if !$0 { pickingBrollClips = false } })) { clipsPicker }
        .fullScreenCover(isPresented: $recordingFailed) {
            CreateProblemView(
                problem: .couldNotAdd,
                onBack: { recordingFailed = false },
                onRetry: { recordingFailed = false }
            )
        }
    }

    private var cameraScreen: some View {
        ZStack {
            CS.screenBackground.ignoresSafeArea()
            if !previewMode {
                CameraPreview(session: camera.session, mirrored: camera.previewMirrored(position: camera.cameraPosition), position: camera.cameraPosition)
                    .ignoresSafeArea()
            }
            if showGrid {
                GridOverlay().ignoresSafeArea().allowsHitTesting(false)
            }

            VStack(spacing: 0) {
                ZStack {
                    // 23 Oct (PO): no logo on the camera screen.
                    HStack {
                        Button {
                            if inBrollCamera { leaveBrollCamera() } else { onBack() }
                        } label: {
                            Image("IconBack")
                                .resizable()
                                .frame(width: 18, height: 28)
                                .frame(width: 44, height: 44)
                        }
                        .accessibilityLabel(L10n.tr("Back"))
                        .disabled(camera.isRecording)
                        Spacer()
                    }
                    .padding(.leading, 11)
                    // E3: green "B-roll" label, top centre.
                    if inBrollCamera { BrollCameraLabel() }
                }
                .padding(.top, 4)

                if inBrollCamera {
                    // E3: "● Shot 3 · 0:03" while a shot records (top left).
                    HStack {
                        if camera.isRecording {
                            BrollShotPill(text: BrollAfterStop.shotPill(taken: shots.count, seconds: elapsed))
                        }
                        Spacer()
                    }
                    .frame(height: 30)
                    .padding(.leading, 20)
                    .padding(.top, 10)
                } else if camera.isRecording || elapsed > 0 {
                    if autoPauseActive {
                        autoPauseBadge.padding(.top, 8)
                    } else {
                        Text(L10n.tr("\(timeString(elapsed)) / \(preset.title)"))
                            .font(.system(size: 15, weight: .bold, design: .monospaced))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 7)
                            .background(Color.black.opacity(0.45), in: Capsule())
                            .padding(.top, 8)
                    }
                }
                HStack {
                    Spacer()
                    // Hidden while recording (Figma 645:23 / 626:361); back between clips.
                    // With the script on, the column starts under the script frame and its hint (Figma 1151:2835).
                    if inBrollCamera {
                        // E3: Flip, Flash, Grid, Mirror only (no Auto-pause, Clon, Script); shown while recording.
                        brollColumn
                    } else if !camera.isRecording {
                        controlsColumn
                            .padding(.top, prompter.isOn && prompter.hasScript ? railOffset : 0)
                    } else if prompter.isOn && prompter.hasScript {
                        recordingColumn.padding(.top, railOffset)
                    }
                }
                .background(GeometryReader { g in
                    // 3 Dec (PO, Script on: black camera, buttons pushed off the screen): the rail's offset under the
                    // script was measured from the rail's own position, which moves when the offset makes the
                    // screen taller -- it grew without end. Measured only while no offset is applied, so it is stable.
                    Color.clear
                        .onAppear { if railOffsetApplies == false { railTop = g.frame(in: .global).minY } }
                        .onChange(of: g.frame(in: .global).minY) { _, y in if railOffsetApplies == false { railTop = y } }
                })
                .padding(.top, inBrollCamera ? -14 : (camera.isRecording || elapsed > 0 ? 6 : 20))
                Spacer(minLength: 0)

                if let error = camera.errorMessage {
                    Text(L10n.tr(error))
                        .font(CS.inter(13, .medium))
                        .foregroundStyle(.white)
                        .multilineTextAlignment(.center)
                        .padding(12)
                        .background(Color.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 14))
                        .padding(.horizontal, 24)
                        .padding(.bottom, 12)
                }

                if inBrollCamera {
                    // E3: no durations; what this camera does, then the shots taken.
                    Text(L10n.tr("Auto-pause off · records everything"))
                        .font(CS.inter(12, .medium))
                        .foregroundStyle(.white.opacity(0.85))
                        .frame(maxWidth: .infinity)
                    BrollShotsStrip(shots: shots, onRemove: { index in
                        guard shots.indices.contains(index), !camera.isRecording else { return }
                        shots.remove(at: index)
                    }, onAdd: {
                        if !camera.isRecording { toggleRecording() }
                    })
                    .padding(.bottom, 14)
                } else {
                    if onRecordedWithBroll != nil {
                        // E1 / E1b: "+ B-roll" / "✓ B-roll after" (hidden while recording).
                        BrollAfterSwitch(isOn: $brollAfter)
                            .disabled(camera.isRecording)
                            .opacity(camera.isRecording ? 0 : 1)
                            .padding(.bottom, 12)
                    }
                    if !camera.isRecording { mixClipPill }
                    durationChips
                        .padding(.bottom, 12)
                }

                ZStack {
                    recordButton
                    HStack {
                        uploadButton
                        Spacer()
                    }
                    .padding(.leading, 22)
                    .offset(y: 14)
                    if inBrollCamera {
                        // E3: blue 3D "Done" → "Ready to edit".
                        HStack {
                            Spacer()
                            BrollDoneButton { if !camera.isRecording { showingBrollSummary = true } }
                                .disabled(camera.isRecording)
                                .opacity(camera.isRecording ? 0.5 : 1)
                        }
                        .padding(.trailing, 20)
                    }
                }
                .padding(.bottom, 26)
            }
            mixGuide
            // Teleprompter (Figma 1151:2824): free text near the lens over a fading shadow; moves while recording.
            if prompter.isOn && prompter.hasScript {
                TeleprompterOverlay(running: camera.isRecording, onEdit: {
                    if !camera.isRecording { editingScript = true }
                })
                .transition(.opacity)
            }
            if countingDown {
                ScriptCountdown {
                    countingDown = false
                    beginRecording()
                }
            }
            if let notice {
                noticeCard(notice)
            }
        }
    }

    /// Auto-pause is recording right now (on, and not B-roll).
    private var autoPauseActive: Bool { camera.isRecording && camera.usesAutoPause }

    /// "● REC 0:12" in red while the voice is kept, "Waiting for voice…" in grey in between (PO 8 Nov 2026).
    /// The counter shows only the time kept.
    private var autoPauseBadge: some View {
        HStack(spacing: 8) {
            if camera.live.saving {
                Circle().fill(Color(fixed: 0xF23468)).frame(width: 9, height: 9)
                Text(verbatim: "REC").font(CS.inter(14, .heavy)).foregroundStyle(Color(fixed: 0xF23468))
            } else {
                Text(L10n.tr("Waiting for voice…")).font(CS.inter(14, .semibold)).foregroundStyle(Color(fixed: 0xB8BECB))
            }
            Text(verbatim: "\(timeString(camera.live.savedSeconds)) / \(preset.title)")
                .font(.system(size: 15, weight: .bold, design: .monospaced))
                .foregroundStyle(.white)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
        .background(Color.black.opacity(0.45), in: Capsule())
        .accessibilityIdentifier("autoPauseBadge")
    }

    private func noticeCard(_ text: String) -> some View {
        ZStack {
            Color.black.opacity(0.45).ignoresSafeArea()
            VStack(spacing: 16) {
                Text(L10n.tr(text))
                    .font(CS.inter(16, .bold))
                    .foregroundStyle(Color(fixed: 0x0B1020))
                    .multilineTextAlignment(.center)
                Button {
                    let video = noticeVideo
                    notice = nil; noticeVideo = nil
                    if let video { finishTalk(video) }
                } label: {
                    Text(L10n.tr("OK")).font(CS.inter(15, .bold)).foregroundStyle(.white)
                        .frame(maxWidth: .infinity).frame(height: 48)
                        .background(Color(fixed: 0x1B46FA), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("autoPauseNoticeOK")
            }
            .padding(22)
            .background(Color(fixed: 0xFFFFFF), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
            .padding(.horizontal, 32)
        }
    }

    /// Screen y of the rail's row → how far down the column goes to clear the script frame (+ its hint, 34 pt).
    private var railOffsetApplies: Bool { prompter.isOn && prompter.hasScript && !inBrollCamera }
    /// How far the rail starts under the script frame. railTop is the rail's natural top (measured without the
    /// offset; before it is known, under the top bar), and the offset never goes past 200 pt.
    private var railOffset: CGFloat {
        let top = railTop > 0 ? railTop : 120
        return min(200, max(0, prompter.frame.maxY + 34 - top))
    }

    /// The rail shrinks its spacing when all its buttons (Flip … Clon, Script, Speed) do not fit the screen, so the
    /// camera never grows taller than the screen (that pushed the "Choose your style" sheet off the bottom).
    private var controlsColumn: some View {
        let roomy: CGFloat = prompter.isOn && prompter.hasScript ? 10 : 24
        return ViewThatFits(in: .vertical) {
            controlsColumn(spacing: roomy)
            controlsColumn(spacing: min(roomy, 12))
            controlsColumn(spacing: 4)
            // Never taller than the room left: scroll instead of pushing the record button off the screen.
            ScrollView(.vertical, showsIndicators: false) { controlsColumn(spacing: 4) }
        }
    }

    private func controlsColumn(spacing: CGFloat) -> some View {
        VStack(spacing: spacing) {
            controlButton(title: "Flip", image: "IconFlip", size: CGSize(width: 42, height: 34)) {
                Task {
                    if torchOn { camera.setTorch(false); torchOn = false }
                    await camera.flipCamera()
                }
            }
            .disabled(camera.isRecording)
            controlButton(title: "Flash", image: torchOn ? "IconFlashOn" : "IconFlash", size: CGSize(width: 34, height: 38)) {
                torchOn.toggle()
                camera.setTorch(torchOn)
            }
            .disabled(!camera.hasTorch && !previewMode)
            .opacity(camera.hasTorch || previewMode ? 1 : 0.5)
            controlButton(title: "Grid", image: "IconGrid", size: CGSize(width: 38, height: 38)) {
                showGrid.toggle()
            }
            Button {
                camera.mirrorOn.toggle()
            } label: {
                VStack(spacing: 4) {
                    Image("IconMirror").renderingMode(.template).resizable()
                        .foregroundStyle(camera.mirrorOn ? CS.cyan : .white)
                        .frame(width: 36, height: 36)
                    Text(L10n.tr("Mirror"))
                        .font(CS.inter(13, .semibold))
                        .lineLimit(1).minimumScaleFactor(0.75)
                        .foregroundStyle(camera.mirrorOn ? CS.cyan : .white)
                }
                .frame(width: 62)
            }
            .buttonStyle(.plain)
            .accessibilityValue(camera.mirrorOn ? "On" : "Off")
            .accessibilityIdentifier("cameraMirror")
            // Auto-pause belongs to Talk; in B-roll it is off and greyed out (B-roll records everything).
            toggleButton(title: "Auto-pause", system: "waveform", on: camera.usesAutoPause, id: "cameraAutoPause") {
                camera.autoPauseOn.toggle()
                Task { await camera.applyAutoPauseChoice() }
            }
            .disabled(camera.brollOn || camera.isRecording)
            .opacity(camera.brollOn ? 0.45 : 1)
            if allowsClone {
                Button {
                    if torchOn { camera.setTorch(false); torchOn = false }
                    if !previewMode { camera.stopSession() }
                    showingClone = true
                } label: {
                    VStack(spacing: 4) {
                        // Split screen (was Clon, 7 Dec): the screen in two.
                        Image(systemName: "rectangle.split.2x1")
                            .font(.system(size: 24, weight: .regular))
                            .foregroundStyle(.white)
                            .frame(width: 36, height: 36)
                        Text(L10n.tr("Split"))
                            .font(CS.inter(13, .semibold))
                            .lineLimit(1).minimumScaleFactor(0.75)
                            .foregroundStyle(.white)
                    }
                    .frame(width: 62)
                }
                .buttonStyle(.plain)
                .disabled(camera.isRecording)
                .accessibilityIdentifier("cameraClone")
            }
            scriptRailButtons
        }
        .frame(width: 62)
        .padding(.trailing, 8)
    }

    /// Figma 1151:2853-2859: Script (≡ on the gradient when on, cyan label) and Speed (1.0× chip).
    @ViewBuilder
    private var scriptRailButtons: some View {
        let on = prompter.isOn && prompter.hasScript
        Button {
            // No script yet: write it first. With a script: show / hide it.
            if prompter.hasScript { prompter.isOn.toggle() } else { editingScript = true }
        } label: {
            VStack(spacing: 6) {
                Text(verbatim: "≡").font(CS.inter(16, .bold)).foregroundStyle(.white)
                    .frame(width: 36, height: 36)
                    .background {
                        if on { RoundedRectangle(cornerRadius: 10, style: .continuous).fill(CS.accentGradient) }
                        else { RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.black.opacity(0.5))
                                .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).stroke(Color.white.opacity(0.25), lineWidth: 1)) }
                    }
                Text(L10n.tr("Script")).font(CS.inter(12, .semibold))
                    .foregroundStyle(on ? Color(fixed: 0x4A8BFF) : .white)
                    .lineLimit(1).minimumScaleFactor(0.8)
            }
            .frame(width: 62)
        }
        .buttonStyle(.plain)
        .simultaneousGesture(LongPressGesture(minimumDuration: 0.5).onEnded { _ in editingScript = true })
        .accessibilityValue(on ? "On" : "Off")
        .accessibilityIdentifier("cameraScript")
        if on {
            Button { prompter.nextSpeed() } label: {
                VStack(spacing: 4) {
                    Text(verbatim: prompter.speedText).font(CS.inter(12, .bold)).foregroundStyle(.white)
                        .frame(width: 54, height: 28)
                        .background(Color.black.opacity(0.5), in: Capsule())
                        .overlay(Capsule().stroke(Color.white.opacity(0.25), lineWidth: 1))
                    Text(L10n.tr("Speed")).font(CS.inter(11, .semibold)).foregroundStyle(.white)
                        .lineLimit(1).minimumScaleFactor(0.8)
                }
                .frame(width: 62)
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("cameraScriptSpeed")
        }
    }

    /// While recording with the script on (1151:2835): Flip dimmed, Flash, Grid, Script, Speed.
    private var recordingColumn: some View {
        VStack(spacing: 16) {
            controlButton(title: "Flip", image: "IconFlip", size: CGSize(width: 42, height: 34)) {}
                .disabled(true).opacity(0.35)
            controlButton(title: "Flash", image: torchOn ? "IconFlashOn" : "IconFlash", size: CGSize(width: 34, height: 38)) {
                torchOn.toggle()
                camera.setTorch(torchOn)
            }
            .disabled(!camera.hasTorch && !previewMode)
            controlButton(title: "Grid", image: "IconGrid", size: CGSize(width: 38, height: 38)) { showGrid.toggle() }
            scriptRailButtons
        }
        .frame(width: 62)
        .padding(.trailing, 8)
    }

    /// Auto-pause / B-roll: an SF icon + label, cyan when on (like Mirror).
    private func toggleButton(title: String, system: String, on: Bool, id: String,
                              action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 4) {
                Image(systemName: system)
                    .font(.system(size: 22, weight: .semibold))
                    .foregroundStyle(on ? Color(fixed: 0x1B46FA) : .white)
                    .frame(width: 36, height: 36)
                Text(L10n.tr(title))
                    .font(CS.inter(13, .semibold))
                    .lineLimit(1).minimumScaleFactor(0.7)
                    .foregroundStyle(on ? Color(fixed: 0x1B46FA) : .white)
            }
            .frame(width: 62)
        }
        .buttonStyle(.plain)
        .disabled(camera.isRecording)
        .accessibilityValue(on ? "On" : "Off")
        .accessibilityIdentifier(id)
    }

    private func controlButton(title: String, image: String, size: CGSize, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 4) {
                Image(image).resizable().frame(width: size.width, height: size.height)
                Text(L10n.tr(title))
                    .font(CS.inter(13, .semibold))
                    .foregroundStyle(.white)
                    .lineLimit(1)
                    .minimumScaleFactor(0.75)
            }
            .frame(width: 62)
        }
        .buttonStyle(.plain)
    }

    /// Sales Mix part being recorded (Figma "grabar clip de una parte"): its color tints the chips, the length and the ring.
    private var mixPart: (name: String, index: Int, color: Color)? {
        guard let context = scriptContext, let name = context.mixSection, !inBrollCamera else { return nil }
        return (name, context.mixPartIndex, MixSetupView.partColor(context.mixPartIndex).main)
    }

    static func mixIdea(_ part: String) -> String {
        switch part.lowercased() {
        case "hook": return "Stop the scroll. Show the problem in the first 3 seconds."
        case "body": return "Show the product in use. One clear reason it works."
        case "benefit": return "Say what changes for them. Keep it to one result."
        case "cta": return "Tell them what to do now: tap the link or shop."
        default: return "Keep it short and say one thing."
        }
    }

    /// Part steps (Hook · Body · Benefit · CTA) and the idea card, top left.
    @ViewBuilder private var mixGuide: some View {
        if let part = mixPart, let context = scriptContext {
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 6) {
                    ForEach(Array(context.mixParts.enumerated()), id: \.offset) { index, name in
                        let on = index == part.index
                        Text(name).font(CS.inter(12, on ? .bold : .semibold)).foregroundStyle(.white).lineLimit(1)
                            .padding(.horizontal, 12).frame(height: 26)
                            .background(on ? AnyShapeStyle(part.color) : AnyShapeStyle(Color.black.opacity(0.35)), in: Capsule())
                            .overlay(Capsule().stroke(Color.white.opacity(on ? 0 : 0.55), lineWidth: 1))
                    }
                }
                .padding(.leading, 56)
                .padding(.top, 13)
                if !camera.isRecording && !(prompter.isOn && prompter.hasScript) {
                    HStack(spacing: 0) {
                        Rectangle().fill(part.color).frame(width: 3)
                        VStack(alignment: .leading, spacing: 4) {
                            Text(L10n.tr("\(part.name.uppercased()) IDEA")).font(CS.inter(10, .heavy)).foregroundStyle(part.color)
                            Text(L10n.tr(Self.mixIdea(part.name))).font(CS.inter(14, .semibold)).foregroundStyle(.white)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .padding(.horizontal, 11).padding(.vertical, 9)
                    }
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(width: 270, alignment: .leading)
                    .background(Color.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .padding(.leading, 20)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .allowsHitTesting(false)
            .accessibilityIdentifier("mixCameraGuide")
        }
    }

    /// "1 Hook · clip 3" above the lengths.
    @ViewBuilder private var mixClipPill: some View {
        if let part = mixPart, let context = scriptContext {
            HStack(spacing: 8) {
                Text("\(part.index + 1)").font(CS.inter(11, .heavy)).foregroundStyle(part.color)
                    .frame(width: 18, height: 18).background(Color.white, in: Circle())
                Text(L10n.tr("\(part.name) · clip \(context.mixClipNumber)")).font(CS.inter(13, .bold)).foregroundStyle(.white)
            }
            .padding(.leading, 6).padding(.trailing, 14).frame(height: 30)
            .background(Color.black.opacity(0.45), in: Capsule())
            .overlay(Capsule().stroke(part.color, lineWidth: 2))
            .padding(.bottom, 10)
        }
    }

    private var durationChips: some View {
        HStack(spacing: 0) {
            ForEach(RecordingPreset.allCases) { item in
                let isSelected = item == preset
                Button {
                    preset = item
                } label: {
                    Text(L10n.tr(item.title))
                        .font(CS.inter(isSelected ? 16 : 15, isSelected ? .bold : .semibold))
                        .foregroundStyle(.white)
                        .frame(width: isSelected ? 84 : 54, height: 42)
                        .background {
                            if isSelected, let part = mixPart {
                                Capsule().fill(part.color).shadow(color: part.color.opacity(0.35), radius: 6)
                            } else if isSelected {
                                Capsule().fill(CS.accentGradient)
                                    .shadow(color: Color(hex: 0x1B46FA, opacity: 0.28), radius: 6)
                            }
                        }
                }
                .buttonStyle(.plain)
                .padding(.horizontal, 6)
                .accessibilityAddTraits(isSelected ? .isSelected : [])
            }
        }
        .disabled(camera.isRecording)
    }

    private var recordButton: some View {
        Button {
            toggleRecording()
        } label: {
            ZStack {
                Circle().fill(Color(hex: 0x45474F)).frame(width: 104, height: 104)
                if let part = mixPart {
                    Circle().fill(part.color).frame(width: 90, height: 90).shadow(color: part.color.opacity(0.45), radius: 9)
                } else {
                    Circle().fill(CS.accentGradient).frame(width: 90, height: 90)
                        .shadow(color: Color(hex: 0x1B46FA, opacity: 0.45), radius: 9)
                }
                Circle().fill(CS.background).frame(width: 78, height: 78)
                if camera.isRecording && inBrollCamera {
                    // E3: a shot is recording (red #E5484D).
                    Circle().fill(Color(fixed: 0xF23468)).frame(width: 64, height: 64)
                } else if camera.isRecording {
                    RoundedRectangle(cornerRadius: 8).fill(Color(hex: 0xFF2E5E)).frame(width: 32, height: 32)
                } else {
                    Circle().fill(.white).frame(width: 64, height: 64)
                }
            }
            .frame(width: 116, height: 116)
            .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .disabled(!camera.isConfigured && !previewMode)
        .accessibilityLabel(camera.isRecording ? "Stop recording" : "Record")
        .accessibilityIdentifier("recordButton")
    }

    private var uploadButton: some View {
        Button(action: {
            if inBrollCamera {
                pickingBrollClips = true
            } else if brollAfter, onRecordedWithBroll != nil {
                // F1: "+ B-roll" on → the 2-step gallery (talking videos, then shots).
                galleryPick = BrollGalleryPick()
                showingBrollGallery = true
            } else {
                onUpload()
            }
        }) {
            VStack(spacing: 8) {
                Image("IconUpload")
                    .resizable()
                    .frame(width: 34, height: 34)
                    .frame(width: 54, height: 58)
                    .overlay(RoundedRectangle(cornerRadius: 9).stroke(CS.cyan, lineWidth: 2))
                    .shadow(color: CS.cyan.opacity(0.24), radius: 5)
                Text(L10n.tr("Upload"))
                    .font(CS.inter(14, .bold))
                    .foregroundStyle(.white)
            }
        }
        .buttonStyle(.plain)
        .disabled(camera.isRecording)
        .accessibilityIdentifier("uploadButton")
    }

    // MARK: Permissions

    @MainActor
    private func evaluateGate() async {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .notDetermined: gate = .camera(denied: false); return
        case .denied, .restricted: gate = .camera(denied: true); return
        default: break
        }
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .notDetermined: gate = .microphone(denied: false); return
        case .denied, .restricted: gate = .microphone(denied: true); return
        default: break
        }
        gate = .ready
        await camera.prepare()
    }

    // MARK: Recording

    private func toggleRecording() {
        if camera.isRecording {
            stopTimer()
            camera.stopRecording()
            return
        }
        if countingDown { return }
        // Teleprompter on with "Start after 3·2·1": count first, then record (the text moves from there).
        if prompter.isOn && prompter.hasScript && prompter.countdown {
            countingDown = true
            return
        }
        beginRecording()
    }

    /// "Record with script" in the sheet.
    private func startRecordingWithScript() {
        guard !camera.isRecording, !countingDown else { return }
        if prompter.countdown { countingDown = true } else { beginRecording() }
    }

    private func beginRecording() {
        guard !camera.isRecording else { return }
        elapsed = 0
        camera.record { result in
            stopTimer()
            switch result {
            case .success(let url):
                // D-133: bounded, diagnostics-only capture-metadata log.
                let side = camera.cameraPosition == .front ? "front" : "back"
                Task {
                    let snapshot = await MediaDiagnostics.capture(fileURL: url, mirroredHint: false)
                    var fields: [String: String] = [
                        "device_model": CutSellDiagnostics.deviceModel,
                        "ios_version": CutSellDiagnostics.iosVersion,
                        "camera_side": side,
                    ]
                    fields.merge(snapshot?.logFields ?? [:]) { current, _ in current }
                    CutSellDiagnostics.log("capture_completed", fields)
                }
                Task {
                    let seconds = (try? await AVURLAsset(url: url).load(.duration).seconds) ?? elapsed
                    elapsed = 0
                    var video = LocalVideo(url: url, name: "Recorded clip", duration: max(0, seconds),
                                           contentType: "video/quicktime")
                    video.isBroll = camera.brollOn          // B-roll camera: the shot goes to the cut marked B-roll
                    if inBrollCamera {
                        // E3: each tap = one short shot, kept as it is.
                        shots.append(BrollAfterStop.shot(video))
                        return
                    }
                    // Auto-pause notices (PO 8 Nov 2026): what was kept is kept; the notice comes first.
                    if camera.autoStoppedNotice {
                        camera.autoStoppedNotice = false
                        notice = "Recording stopped — no voice for 1 min"; noticeVideo = video
                    } else if camera.usesAutoPause, let outcome = camera.lastOutcome, !outcome.heardVoice {
                        notice = "We didn't hear any voice"; noticeVideo = video
                    } else {
                        finishTalk(video)
                    }
                }
            case .failure:
                elapsed = 0
                recordingFailed = true
            }
        }
        // `record` sets isRecording only when the recording really started.
        if camera.isRecording { startTimer(limit: inBrollCamera ? 600 : TimeInterval(preset.rawValue)) }
    }

    /// After STOP on the Record camera: "Choose your style" (switch off), or the B-roll camera (switch on).
    private func finishTalk(_ video: LocalVideo) {
        guard onRecordedWithBroll != nil,
              BrollAfterStop.afterStop(brollAfter: brollAfter) == .brollCamera else {
            onRecorded(video)
            return
        }
        talkUsedAutoPause = camera.usesAutoPause
        talkVideos = [BrollAfterStop.talk(video)]
        talkFromGallery = false
        keepShotOrder = true
        shots = []
        enterBrollCamera()
    }

    private func enterBrollCamera() {
        if prompter.isOn { prompter.isOn = false }
        elapsed = 0
        inBrollCamera = true
        camera.mode = .broll                       // Auto-pause off, everything recorded, file marked B-roll
        Task { await camera.applyAutoPauseChoice() }
    }

    /// Back on the Record camera (Continue, or "‹" on the B-roll camera, which leaves the talking part unused).
    private func leaveBrollCamera() {
        inBrollCamera = false
        talkVideos = []
        talkFromGallery = false
        galleryPick = BrollGalleryPick()
        shots = []
        elapsed = 0
        camera.mode = .talk
        Task { await camera.applyAutoPauseChoice() }
    }

    /// "Ready to edit" (E4 / F4). In the gallery it replaces the gallery in the same full screen.
    private func brollSummary(inGallery: Bool) -> some View {
        BrollSummaryView(
            talks: talkVideos, fromGallery: talkFromGallery, silencesRemoved: talkUsedAutoPause,
            shots: $shots, keepOrder: $keepShotOrder,
            onBack: {
                if inGallery { reopenGallery() } else { showingBrollSummary = false }
            },
            onAddMore: {
                if inGallery || !inBrollCamera { pickingBrollClips = true } else { showingBrollSummary = false }
            },
            onContinue: {
                let talks = talkVideos, taken = shots, keep = keepShotOrder
                if inGallery { showingBrollGallery = false } else { showingBrollSummary = false }
                leaveBrollCamera()
                onRecordedWithBroll?(talks, taken, keep)
            }
        )
    }

    /// Clips and photos you already have, added as B-roll shots (Upload on E3, "+" on F4).
    private var clipsPicker: some View {
        BrollClipsPicker(onPicked: { urls in
            pickingBrollClips = false
            Task {
                for url in urls { shots.append(await LocalVideo.brollClip(url: url)) }
            }
        }, onCancel: { pickingBrollClips = false })
        .ignoresSafeArea()
    }

    private func reopenGallery() {
        galleryPick.step = .shots
        summaryInGallery = false            // back to "B-roll shots" in the same full screen
    }

    /// E3: Flip, Flash, Grid, Mirror (Flip waits while a shot records).
    private var brollColumn: some View {
        VStack(spacing: 24) {
            controlButton(title: "Flip", image: "IconFlip", size: CGSize(width: 42, height: 34)) {
                Task {
                    if torchOn { camera.setTorch(false); torchOn = false }
                    await camera.flipCamera()
                }
            }
            .disabled(camera.isRecording)
            controlButton(title: "Flash", image: torchOn ? "IconFlashOn" : "IconFlash", size: CGSize(width: 34, height: 38)) {
                torchOn.toggle()
                camera.setTorch(torchOn)
            }
            .disabled(!camera.hasTorch && !previewMode)
            .opacity(camera.hasTorch || previewMode ? 1 : 0.5)
            controlButton(title: "Grid", image: "IconGrid", size: CGSize(width: 38, height: 38)) { showGrid.toggle() }
            Button {
                camera.mirrorOn.toggle()
            } label: {
                VStack(spacing: 4) {
                    Image("IconMirror").renderingMode(.template).resizable()
                        .foregroundStyle(camera.mirrorOn ? CS.cyan : .white)
                        .frame(width: 36, height: 36)
                    Text(L10n.tr("Mirror"))
                        .font(CS.inter(13, .semibold))
                        .lineLimit(1).minimumScaleFactor(0.75)
                        .foregroundStyle(camera.mirrorOn ? CS.cyan : .white)
                }
                .frame(width: 62)
            }
            .buttonStyle(.plain)
        }
        .frame(width: 62)
        .padding(.trailing, 8)
    }

    private func startTimer(limit: TimeInterval) {
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { _ in
            Task { @MainActor in
                elapsed += 0.1
                let used = autoPauseActive ? camera.live.savedSeconds : elapsed
                if used >= limit {
                    elapsed = limit
                    stopTimer()
                    if camera.isRecording { camera.stopRecording() }
                }
            }
        }
    }

    private func stopTimer() {
        timer?.invalidate()
        timer = nil
    }

    private func timeString(_ seconds: TimeInterval) -> String {
        let whole = max(0, Int(seconds.rounded(.down)))
        return String(format: "%02d:%02d", whole / 60, whole % 60)
    }
}

/// Rule-of-thirds lines (the camera "Grid" button).
private struct GridOverlay: View {
    var body: some View {
        GeometryReader { proxy in
            Path { path in
                let w = proxy.size.width, h = proxy.size.height
                for i in 1...2 {
                    let x = w * CGFloat(i) / 3, y = h * CGFloat(i) / 3
                    path.move(to: CGPoint(x: x, y: 0)); path.addLine(to: CGPoint(x: x, y: h))
                    path.move(to: CGPoint(x: 0, y: y)); path.addLine(to: CGPoint(x: w, y: y))
                }
            }
            .stroke(Color.white.opacity(0.35), lineWidth: 1)
        }
    }
}
