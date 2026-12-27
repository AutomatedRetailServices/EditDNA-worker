import SwiftUI

/// "Selly is cutting your video" (flow v6, PO 23 Dec). Step 1 is the upload (its real %); the rest follows the cut's
/// REAL state on the server (CutTracker) until it is ready. Then the editor opens by itself (no "Your cut is ready").
struct CutProgressView: View {
    /// Set while the video is still uploading from this iPhone (Create flow).
    var submitter: CutSubmitter?
    /// The project, once the server created it (always set when opened from Edits).
    var projectID: String?
    var fileName: String
    var thumbnail: UIImage?
    /// false = the video goes to the editor as it is ("Edit it myself", green screen): nothing is being cut.
    var cutting = true
    /// Batch and Plan · Single video: once ready this closes and the notice opens Week Plan with it.
    var opensEditor = true
    /// Back arrow / "Continue in background".
    let onClose: () -> Void
    /// "Edits" in the top right.
    let onOpenEdits: () -> Void

    @EnvironmentObject private var appState: AppState
    @ObservedObject private var tracker = CutTracker.shared
    @ObservedObject private var videos = BackgroundVideoUploads.shared
    @State private var openEditor = false
    /// Ready: the editor is being prepared; it opens once.
    @State private var opening = false
    @State private var confirmingDelete = false
    @State private var deleteFailed = false

    private var cut: CutTracker.Cut? { projectID.flatMap { tracker.cut($0) } }

    var body: some View {
        ZStack {
            if failed { HomeBackdrop() }
            ProcessingContent(
                stage: stage,
                // The cut's name ("Cut 14 Oct"), never the phone's file name ("copy_9E49…"); nothing yet
                // while it has no name.
                fileName: CutName.display(cut?.title),
                thumbnail: uploading ? thumbnail : (cut?.thumbnail ?? thumbnail),
                failed: failed,
                noSpeech: ProcessingContent.isNoSpeech(cut?.error),
                brollProject: projectID,
                onDelete: projectID == nil ? nil : { confirmingDelete = true },
                queued: !uploading && cut?.isFailed != true && cut?.jobState == "queued",
                uploading: uploading,
                stalled: uploading ? submitter?.stalled : nil,
                background: projectID.flatMap { videos.status($0)?.text },
                cutting: cutting && !(projectID.map(GreenScreenChoice.isProject) ?? false),
                onTryAgain: { submitter?.restartStuckParts() },
                onRetryProcessing: {
                    guard let projectID else { return false }
                    return await tracker.retry(projectID: projectID)
                },
                onClose: onClose,
                onOpenEdits: onOpenEdits
            )
        }
        .navigationDestination(isPresented: $openEditor) {
            if let cut, let project = readyProject(cut) {
                DraftEditorView(project: project)
            }
        }
        .toolbar(.hidden, for: .navigationBar)
        .confirmationDialog(L10n.tr("Delete this video?"), isPresented: $confirmingDelete, titleVisibility: .visible) {
            Button(L10n.tr("Delete video"), role: .destructive) { Task { await deleteVideo() } }
            Button(L10n.tr("Cancel"), role: .cancel) {}
        } message: { Text(L10n.tr("It is removed from CutSell. Nothing is deleted from your Photos.")) }
        .alert(L10n.tr("Couldn’t delete this video. Please try again."), isPresented: $deleteFailed) { Button(L10n.tr("OK"), role: .cancel) {} }
        // The editor opens by itself once the cut is ready; coming back from it closes this screen too.
        .onChange(of: isReady, initial: true) { _, ready in if ready { openWhenReady() } }
        .onChange(of: openEditor) { _, open in if !open { onClose() } }
        .onAppear { tracker.visibleProjectID = projectID }
        .onChange(of: projectID) { _, id in tracker.visibleProjectID = id }
        .onDisappear { if tracker.visibleProjectID == projectID { tracker.visibleProjectID = nil } }
    }

    private func deleteVideo() async {
        guard let projectID else { return }
        let project = appState.projects.first { $0.projectID == projectID }
            ?? Project(projectID: projectID, userID: appState.session?.userID ?? "", title: cut?.title ?? "", state: "failed")
        do {
            try await appState.deleteProject(project)
            ProcessingQueue.shared.deleted(projectID: projectID)
            onClose()
        } catch { deleteFailed = true }
    }

    private var failed: Bool { !uploading && cut?.isFailed == true }
    private var isReady: Bool { cut.map { $0.isReady && readyProject($0) != nil } ?? false }

    /// The draft is fetched while Selly celebrates, so the editor does not wait for it ("Opening your cut…").
    private func openWhenReady() {
        guard !opening, let cut else { return }
        opening = true
        let session = appState.session, celebrate = UInt64(1_300_000_000)
        Task { @MainActor in
            let draft = Task { await EditorPrewarm.prewarm(projectID: cut.id, session: session) }
            try? await Task.sleep(nanoseconds: celebrate)
            // At most 3 s more for the draft; the editor loads it by itself after that.
            await withTaskGroup(of: Void.self) { group in
                group.addTask { await draft.value }
                group.addTask { try? await Task.sleep(nanoseconds: 3_000_000_000) }
                _ = await group.next()
                group.cancelAll()
            }
            if let session, let footage = cut.footageSeconds {
                TimeSavedLedger.record(userID: session.userID, projectID: cut.id, footageSeconds: footage)
            }
            if opensEditor { openEditor = true } else { onClose() }
        }
    }

    /// Videos are still going up from this iPhone (also cuts 2..N of a Bulk).
    private var uploading: Bool { submitter?.isSubmitting == true || (projectID == nil && submitter != nil) }

    private var stage: CutTracker.Stage {
        if uploading, let submitter {
            // Build 19: the real step and ITS real % ("Downloading from iCloud 40%", "Preparing your
            // video 12%", "Uploading your video 37%"); "…" for a step without a %.
            let label = submitter.statusText.components(separatedBy: " · ").first ?? ""
            let bulkLabel = label.hasPrefix("Cut ") ? label + " · " : ""
            let step = submitter.stageTitle == "Starting your cut" ? 2 : 1
            return CutTracker.Stage(step: step, title: bulkLabel + submitter.stageTitle, percent: submitter.stagePercent ?? -1)
        }
        if let cut { return CutTracker.serverStage(cut) }
        return CutTracker.Stage(step: 1, title: "Uploading your video", percent: 0)
    }

    private func readyProject(_ cut: CutTracker.Cut) -> Project? {
        if let known = appState.projects.first(where: { $0.projectID == cut.id }) {
            var project = known
            project.state = "draft_ready"
            return project
        }
        guard let userID = appState.session?.userID else { return nil }
        return Project(projectID: cut.id, userID: userID, title: cut.title, state: "draft_ready",
                       latestJobID: cut.jobID, sourceCount: nil, updatedAt: nil)
    }
}

// MARK: - Processing (670:409)

/// The name shown for a cut: its title, unless that is a technical file name.
enum CutName {
    static func display(_ title: String?) -> String {
        let name = (title ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return isTechnical(name) ? "" : name
    }

    /// File names from the phone or the server ("copy_9E4975E5-…", "IMG_1234.MOV", "trim.ABC.mp4").
    static func isTechnical(_ name: String) -> Bool {
        if name.isEmpty { return true }
        let lower = name.lowercased()
        if lower.hasPrefix("copy_") || lower.hasPrefix("img_") || lower.hasPrefix("trim.") || lower.hasPrefix("rpreplay") { return true }
        if [".mov", ".mp4", ".m4v", ".heic", ".jpg", ".png"].contains(where: { lower.hasSuffix($0) }) { return true }
        // A long hexadecimal run (UUIDs and hashes).
        return name.range(of: "[0-9A-Fa-f]{8}-?[0-9A-Fa-f]{4}", options: .regularExpression) != nil
    }
}

struct ProcessingContent: View {
    let stage: CutTracker.Stage
    let fileName: String
    let thumbnail: UIImage?
    var failed = false
    /// 30 Oct (production): the server heard no voice in the video ("no speech found"): say so plainly.
    var noSpeech = false
    /// The project whose video can be kept as B-roll when nobody talks in it.
    var brollProject: String? = nil
    /// Nobody talks in it: Retry would fail again, so the video can be deleted instead (PO 24 Dec).
    var onDelete: (() -> Void)? = nil
    /// The server has the cut but has not started it yet (Figma 1233:3155 "Processing/Queued").
    var queued = false
    /// While the video uploads from this iPhone CutSell must stay open, so there is no way out.
    var uploading = false
    /// Build 21: "No data sent for 90 seconds…" (the upload keeps trying; nothing was cancelled).
    var stalled: String? = nil
    /// Build 23: "Uploading video in background · 40 % · about 1 min left" (audio first).
    var background: String? = nil
    var cutting = true
    /// "Try again": restarts only the parts in flight.
    var onTryAgain: () -> Void = {}
    /// "Retry processing" (Figma 1233:3123): the server makes the cut again. false = it could not.
    var onRetryProcessing: () async -> Bool = { false }
    let onClose: () -> Void
    let onOpenEdits: () -> Void
    @State private var retrying = false
    @State private var retryFailed = false

    private static let errorRed = Color(fixed: 0xF23468)

    var body: some View {
        if failed { failedBody } else {
            SellyCuttingView(stage: stage, queued: queued, uploading: uploading, cutting: cutting, stalled: stalled, background: background,
                             onTryAgain: onTryAgain, onClose: onClose)
        }
    }

    /// The cut failed (White Indigo, Figma 1233:3123).
    private var failedBody: some View {
        VStack(spacing: 0) {
            WIBackBar(title: "Processing issue", onBack: onClose, trailingTitle: "Edits", onTrailing: onOpenEdits)

            VStack(spacing: 16) {
                VideoFirstFrame(image: thumbnail, width: 100, height: 156, cornerRadius: 20)
                Text(fileName)
                    .accessibilityIdentifier("processingCutName")
                    .font(CS.inter(13, .medium))
                    .foregroundStyle(CS.wiSecondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .frame(maxWidth: 260)
            }
            .padding(.top, 14)

            // White Indigo · ERROR · Processing/Error (Figma 1233:3123).
            Text(L10n.tr("We couldn’t finish this cut"))
                .font(CS.inter(22, .heavy))
                .foregroundStyle(Color(fixed: 0x4A5263))
                .multilineTextAlignment(.center)
                .padding(.top, 14)
            BrandRing(animating: false)
                .frame(width: 150, height: 150)
                .overlay(alignment: .bottomTrailing) {
                    Text(verbatim: "!").font(CS.inter(13, .heavy)).foregroundStyle(Color(fixed: 0xFFFFFF))
                        .frame(width: 22, height: 22)
                        .background(Self.errorRed, in: Circle())
                        .overlay(Circle().stroke(Color(fixed: 0xFFFFFF), lineWidth: 2))
                        .padding(.trailing, 34).padding(.bottom, 34)
                }
                .padding(.top, 8)
            VStack(spacing: 4) {
                if noSpeech {
                    Text(L10n.tr("We couldn’t hear anyone talking")).font(CS.inter(19, .heavy)).foregroundStyle(Self.errorRed)
                        .multilineTextAlignment(.center)
                        .accessibilityIdentifier("processingStage")
                    Text(L10n.tr("CutSell edits videos where someone speaks. Try a video with your voice."))
                        .font(CS.inter(13, .medium)).foregroundStyle(CS.wiSecondary)
                        .multilineTextAlignment(.center).padding(.horizontal, 24)
                        .accessibilityIdentifier("noSpeechNote")
                    if let brollProject { BrollSaveButton(projectID: brollProject).padding(.top, 10) }
                } else {
                    Text(L10n.tr("Processing stopped")).font(CS.inter(15, .semibold)).foregroundStyle(Self.errorRed)
                    Text(L10n.tr("Error")).font(CS.inter(22, .heavy)).foregroundStyle(Self.errorRed)
                        .accessibilityIdentifier("processingStage")
                    Text(L10n.tr("Your original recording is safe")).font(CS.inter(12, .medium)).foregroundStyle(CS.wiSecondary)
                }
            }
            .padding(.top, 6)
            // The note and the button follow the text (same spacing as the rest of the app), not the bottom edge.
            failedFooter.padding(.top, 28)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 20)
    }

    /// The server's reason says it found no voice (the engine's NoSpeechError: "no speech found in source …").
    static func isNoSpeech(_ error: String?) -> Bool {
        guard let error = error?.lowercased() else { return false }
        return error.contains("no speech") || error.contains("no_speech") || error.contains("nospeech")
    }

    /// Figma 1233:3123: the "nothing was lost" note, the blue "Retry processing" (PO 24 Oct) and its line.
    private var failedFooter: some View {
        VStack(spacing: 12) {
            Text(L10n.tr(retryFailed ? "Couldn’t retry this cut. Please upload it again." : "Your original video is safe. Nothing was lost."))
                .font(CS.inter(13, .medium))
                .foregroundStyle(retryFailed ? Self.errorRed : CS.wiSecondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 16)
                .frame(maxWidth: .infinity, minHeight: 48)
                .softPuff(.white, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .accessibilityIdentifier("originalSafe")
            if noSpeech, let onDelete {
                Button(action: onDelete) {
                    Text(L10n.tr("Delete video")).font(CS.inter(16, .bold)).foregroundStyle(Self.errorRed)
                        .frame(maxWidth: .infinity).frame(height: 52)
                        .softPuff(.white, in: Capsule())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("deleteNoVoice")
            } else { retryButton }
        }
        .padding(.bottom, 8)
    }

    @ViewBuilder private var retryButton: some View {
            Button {
                guard !retrying else { return }
                retrying = true
                retryFailed = false
                Task { @MainActor in
                    let ok = await onRetryProcessing()
                    retrying = false
                    retryFailed = !ok
                }
            } label: {
                Group {
                    if retrying { ProgressView().tint(.white) } else {
                        Text(L10n.tr("Retry processing")).font(CS.inter(16, .bold))
                    }
                }
                .foregroundStyle(Color(fixed: 0xFFFFFF))
                .frame(maxWidth: .infinity)
                .frame(height: 52)
                .softPuff(.blue, in: Capsule())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("retryProcessing")
            Text(L10n.tr("Try again—the engine will resume from this stage."))
                .font(CS.inter(12, .medium))
                .foregroundStyle(CS.wiSecondary)
    }
}

/// 9:16 first frame (White Indigo, Figma 1179:8): 3 pt white border, soft blue shadow (0 12 32, #1769FF at 28 %).
struct VideoFirstFrame: View {
    let image: UIImage?
    let width: CGFloat
    let height: CGFloat
    let cornerRadius: CGFloat

    var body: some View {
        ZStack {
            if let image {
                Image(uiImage: image).resizable().scaledToFill()
            } else {
                CS.accentSoft
                BrandIcon(size: width * 0.5)
            }
        }
        .frame(width: width, height: height)
        .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous).stroke(Color(fixed: 0xFFFFFF), lineWidth: 3))
        .shadow(color: Color(fixed: 0x1B46FA, opacity: 0.28), radius: 16, y: 12)
    }
}

/// White Indigo waiting ring (Figma 1186:2): ONE continuous circle with the logo icon's glow gradient
/// (#FF1F3D → #E040FB → #8B5CF6 → #2F7BFF → #00E5FF → back to #FF1F3D) and its neon glow, turning without stopping
/// (one turn every 2.5 s); TRANSPARENT centre with the logo icon (Logo/Horizontal 2:23 without letters).
/// The only waiting ring of the app: Processing, Queued, Opening your cut, Export, Combine, Plan export and other loads.
/// Reduce Motion: the ring stays still and the glow breathes softly.
struct BrandRing: View {
    var animating = true
    /// Ring diameter; everything scales with it (Figma: 120).
    var size: CGFloat = 120
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    static let stops: [Gradient.Stop] = [
        .init(color: Color(fixed: 0xFF1F3D), location: 0), .init(color: Color(fixed: 0xE040FB), location: 0.2),
        .init(color: Color(fixed: 0x8B5CF6), location: 0.4), .init(color: Color(fixed: 0x2F7BFF), location: 0.6),
        .init(color: Color(fixed: 0x00E5FF), location: 0.8), .init(color: Color(fixed: 0xFF1F3D), location: 1)]
    static let colors: [Color] = stops.map(\.color)
    static let secondsPerTurn = 2.5

    /// Ring angle (degrees) at `time`: one full linear turn every 2.5 s.
    static func angle(at time: TimeInterval) -> Double {
        (time.truncatingRemainder(dividingBy: secondsPerTurn) / secondsPerTurn) * 360
    }

    var body: some View {
        let scale = size / 120
        TimelineView(.animation(minimumInterval: nil, paused: !animating)) { context in
            let time = context.date.timeIntervalSinceReferenceDate
            let turning = animating && !reduceMotion
            let angle = turning ? Self.angle(at: time) : 0
            let glowOpacity = (animating && reduceMotion) ? 0.35 + 0.25 * (1 + sin(time * 2 * .pi / 2.4)) / 2 : 0.55
            ZStack {
                // Neon glow: the same ring, blurred behind.
                ring(scale).blur(radius: 12 * scale).opacity(glowOpacity)
                    .rotationEffect(.degrees(angle))
                ring(scale)
                    .shadow(color: Color(fixed: 0x00E5FF, opacity: 0.6), radius: 4 * scale)
                    .shadow(color: Color(fixed: 0xE040FB, opacity: 0.5), radius: 6 * scale)
                    .rotationEffect(.degrees(angle))
                BrandIcon(size: 66 * scale)
            }
        }
        .frame(width: size + 30 * scale, height: size + 30 * scale)
        .accessibilityHidden(true)
    }

    /// One full circle, 8 pt wide, the gradient all the way round (no segments, no gaps).
    private func ring(_ scale: CGFloat) -> some View {
        Circle()
            .stroke(AngularGradient(stops: Self.stops, center: .center), lineWidth: 8 * scale)
            .frame(width: size, height: size)
    }
}

struct StageDots: View {
    let current: Int
    let total: Int

    var body: some View {
        HStack(spacing: 11) {
            ForEach(1...total, id: \.self) { index in
                Circle()
                    .fill(index < current ? CS.cyan : index == current ? Color(hex: 0x1B46FA) : Color(hex: 0x2A3D63))
                    .frame(width: index == current ? 9 : 7, height: index == current ? 9 : 7)
                    .shadow(color: index == current ? Color(hex: 0x1B46FA).opacity(0.8) : .clear, radius: 4)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(L10n.tr("Step \(current) of \(total)"))
    }
}

// MARK: - Selly is cutting your video (flow v6)

/// Selly in video over the blue that fades to white, the step, the real %, and "Continue in background".
struct SellyCuttingView: View {
    let stage: CutTracker.Stage
    var queued = false
    var uploading = false
    var cutting = true
    var stalled: String?
    var background: String?
    var onTryAgain: () -> Void = {}
    let onClose: () -> Void
    /// A whole Batch on this screen (PO 27 Dec): its words, its pictures and "Go to Edits".
    var batch: SellyBatch? = nil

    @ObservedObject private var assets = DesignAssetStore.shared
    private var percent: Int { queued ? 0 : stage.percent }

    /// Where Selly's clip goes: the screen's width (its own background fills the screen), lifted on short phones so
    /// the %, the bar and the button always fit under it. Pure numbers (unit-tested).
    static func clip(in size: CGSize) -> CGRect {
        let scale = size.width / 1080, floor = HomeV3Layout.clipFloor * scale
        return CGRect(x: 0, y: min(0, size.height - 330 - floor), width: size.width, height: 2340 * scale)
    }

    static func title(cutting: Bool, queued: Bool) -> String {
        queued ? "Your cut is next in line" : cutting ? "Selly is cutting your video" : "Getting your video ready"
    }
    /// While it uploads, the real step ("Downloading from iCloud"); on the server, what Selly does.
    static func subtitle(stage: CutTracker.Stage, cutting: Bool, queued: Bool, uploading: Bool) -> String {
        if queued { return "Waiting for a processing slot" }
        if stage.percent >= 100, !uploading { return "Opening the editor…" }
        return uploading || !cutting ? stage.title : "Removing mistakes and silences"
    }

    var body: some View {
        GeometryReader { geo in
            let safe = geo.safeAreaInsets
            let size = CGSize(width: geo.size.width + safe.leading + safe.trailing, height: geo.size.height + safe.top + safe.bottom)
            let clip = Self.clip(in: size)
            ZStack(alignment: .topLeading) {
                Color(fixed: 0xFDFDFD)
                LinearGradient(stops: HomeV3View.sky, startPoint: .top, endPoint: .bottom)
                    .frame(width: clip.width, height: clip.height).offset(y: clip.minY)
                if let mascot = MascotClip.urls(assets) {
                    MascotStage(assets: mascot, opening: .idle, answersTaps: false, rotates: false, celebrates: !uploading && percent >= 100, loop: .editing)
                        .frame(width: clip.width, height: clip.height).offset(y: clip.minY)
                        .allowsHitTesting(false).accessibilityHidden(true)
                }
                VStack(spacing: 0) {
                    HStack {
                        Button(action: batch?.onBack ?? onClose) {
                            Image(systemName: "chevron.left").font(.system(size: 20, weight: .semibold)).foregroundStyle(.white)
                                .frame(width: 44, height: 44).contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(L10n.tr("Back"))
                        Spacer()
                    }
                    .padding(.leading, 8)
                    Text(L10n.tr(batch?.title ?? Self.title(cutting: cutting, queued: queued)))
                        .font(CS.jakarta(27, .heavy)).tracking(-0.4).foregroundStyle(.white)
                        .lineLimit(2).minimumScaleFactor(0.7).multilineTextAlignment(.center)
                        .accessibilityIdentifier("processingTitle")
                    Text(L10n.tr(batch?.line ?? Self.subtitle(stage: stage, cutting: cutting, queued: queued, uploading: uploading)))
                        .font(CS.jakarta(15, .regular)).foregroundStyle(Color(fixed: 0xDFE7FF))
                        .lineLimit(2).minimumScaleFactor(0.8).multilineTextAlignment(.center).padding(.top, 4)
                        .accessibilityIdentifier("processingStage")
                }
                .padding(.horizontal, 4).padding(.top, safe.top + 4)
                .frame(width: size.width)

                numbers.frame(width: size.width).offset(y: clip.minY + HomeV3Layout.clipFloor * size.width / 1080 + 18)

                Button(action: onClose) {
                    Text(L10n.tr(batch == nil ? "Continue in background" : "Go to Edits")).font(CS.jakarta(18, .bold)).foregroundStyle(Color(fixed: 0x0B1020))
                        .frame(maxWidth: .infinity).frame(height: 60)
                        .background(Capsule().fill(.white).shadow(color: Color(fixed: 0x1B46FA, opacity: 0.16), radius: 9, y: 6))
                        .contentShape(Capsule())
                }
                .buttonStyle(BubblePress())
                .padding(.horizontal, 18).padding(.bottom, max(safe.bottom, 12) + 4)
                .frame(width: size.width, height: size.height, alignment: .bottom)
                .accessibilityIdentifier("continueInBackground")
            }
            .frame(width: size.width, height: size.height, alignment: .topLeading)
            .clipped()
            .ignoresSafeArea()
        }
        .task { await assets.ensure() }
        .environment(\.colorScheme, .light)
    }

    private var numbers: some View {
        VStack(spacing: 0) {
            Text(verbatim: percent >= 0 ? "\(percent)%" : "…")
                .font(CS.jakarta(58, .heavy)).tracking(-2).foregroundStyle(Color(fixed: 0x1B46FA))
                .contentTransition(.numericText()).animation(.easeOut, value: percent)
                .frame(height: 64)
                .accessibilityIdentifier("processingPercent")
            GeometryReader { bar in
                Capsule().fill(Color(fixed: 0xE6ECFD))
                    .overlay(alignment: .leading) {
                        Capsule().fill(LinearGradient(colors: [Color(fixed: 0x19C8F0), Color(fixed: 0x1B46FA)], startPoint: .leading, endPoint: .trailing))
                            .frame(width: bar.size.width * CGFloat(min(100, max(0, percent))) / 100)
                            .animation(.easeOut, value: percent)
                    }
            }
            .frame(height: 12).padding(.horizontal, 40).padding(.top, 14)
            if let batch { SellyBatchPictures(pictures: batch.pictures).padding(.top, 18) }
            Group {
                if let stalled {
                    VStack(spacing: 4) {
                        Text(L10n.tr(stalled)).font(CS.jakarta(13, .medium)).foregroundStyle(Color(fixed: 0xB26A00))
                            .lineLimit(3).minimumScaleFactor(0.8).accessibilityIdentifier("uploadStalled")
                        Button(L10n.tr("Try again"), action: onTryAgain).font(CS.jakarta(16, .bold)).foregroundStyle(Color(fixed: 0x1B46FA))
                            .frame(height: 40).accessibilityIdentifier("uploadTryAgain")
                    }
                } else {
                    Text(L10n.tr(batch?.note ?? (queued ? "We’ll start automatically when a slot opens." : "You can leave. We will tell you when it is ready.")))
                        .font(CS.jakarta(14.5, .regular)).foregroundStyle(Color(fixed: 0x4A5473))
                    if let background {
                        Text(L10n.tr(background)).font(CS.jakarta(13, .medium)).foregroundStyle(Color(fixed: 0x4A5473))
                            .lineLimit(2).minimumScaleFactor(0.8).padding(.top, 6)
                            .accessibilityIdentifier("backgroundVideoUpload")
                    }
                }
            }
            .multilineTextAlignment(.center).padding(.horizontal, 24).padding(.top, 16)
        }
    }
}
