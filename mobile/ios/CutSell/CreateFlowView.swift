import Photos
import SwiftUI

/// The Create tab. Flow v6 (PO 23 Dec): New video → What are you promoting? → camera or gallery → Your video →
/// Selly is cutting your video (upload %, then the cut's real progress on the server) → the editor, by itself.
/// Uploading and starting the cut use `CutSubmitter`, the same pipeline as before.
struct CreateFlowView: View {
    let selectTab: (MainTab) -> Void

    @EnvironmentObject private var appState: AppState
    @StateObject private var submitter = CutSubmitter()
    @ObservedObject private var queue = ProcessingQueue.shared
    @State private var showingCamera = false
    @State private var showingMix = false
    /// Shop board (PO 11 Nov 2026).
    @State private var showingShopBoard = false
    /// Green screen v3 (PO 8 Dec, Figma 3221:2): its own camera, straight from Create with.
    @State private var greenScreenCamera: GreenScreenLaunch?
    @State private var jobAfterGreenScreen: CreateJob?
    @ObservedObject private var router = AppRouter.shared
    @State private var afterCamera: AfterCamera?
    @State private var showingGallery = false
    @State private var galleryMode: CreateMode = .single
    /// Home v3 (PO 22 Dec): what she picked in "New video" (nil = opened from somewhere else), so the gallery offers
    /// knows where it came from (B-roll: photos too, and its camera starts with B-roll on).
    @State private var newVideo: NewVideoKind?
    /// Home v3 · "Edit it myself": the gallery picks one video that goes to the editor as it is (free).
    @State private var editMyself = false
    /// Voiceover (28 Dec): several clips straight to the editor, where she records her voice.
    @State private var voiceover = false
    /// Selly Editor: the video tapped in the gallery, already open in the editor (over the same screen).
    @State private var quickProject: Project?
    /// Upload on the camera with "+ B-roll" on: the gallery offers photos too.
    @State private var galleryPhotos = false
    @State private var promotingSkip: (() -> Void)?
    @State private var recorded: LocalVideo?
    @State private var job: CreateJob?
    /// Chosen in the gallery; started once the gallery has finished closing.
    @State private var jobAfterGallery: CreateJob?
    @State private var reopenGalleryAfterJob = false
    @State private var problem: CreateProblem?
    @State private var failure: SubmitFailure?
    /// Bulk: cuts already started before a failure (not repeated on "Try again").
    @State private var startedInJob = 0
    /// The cut shown on the Processing screen once the server created it.
    @State private var processingProjectID: String?
    @State private var processingFileName = ""
    @State private var processingThumbnail: UIImage?
    @State private var path: [Project] = []
    /// Build 24: jobs chosen while another one is still uploading (they start one after another,
    /// shown as "Queued" in Edits · Processing).
    @State private var waiting: [(job: CreateJob, items: [UUID])] = []
    /// The Processing-queue items of the job running now (one per cut).
    @State private var jobItems: [UUID] = []
    /// Bulk: "Your N videos are being edited" (Figma 1134:4635).
    @State private var bulkSheetCount: Int?
    /// A Batch of Plan: Selly's screen follows this group.
    @State private var batchGroup: String?
    /// "What are you promoting?" (Figma 1215:50): open for this purpose; `promotingThen` runs after Continue.
    @State private var promoting: PromotingPurpose?
    @State private var promotingThen: (() -> Void)?

    enum AfterCamera { case gallery, job(CreateJob) }

    enum SubmitFailure: Identifiable {
        /// The upload record is saved on the phone: "Try again" resumes it (Edits too).
        case savedForResume(projectID: String?, detail: String)
        /// Nothing was saved yet (e.g. no connection): the same videos can be sent again.
        case notSaved(detail: String)
        var id: Int { if case .savedForResume = self { return 1 } else { return 2 } }
    }

    var body: some View {
        NavigationStack(path: $path) {
            // 2 Dec (PO): the new home (Figma "📱 Diseño nuevo · 2 dic" §2); HomeHubView stays for the screenshots.
            HomeV2View(
                onUpload: { mode in newVideo = nil; editMyself = false; galleryPhotos = false; galleryMode = mode; showingGallery = true },
                onMix: { showingMix = true },
                onRecord: { newVideo = nil; galleryMode = .single; editMyself = false; showingCamera = true },
                onOpenProject: { path.append($0) },
                selectTab: selectTab,
                askPromoting: ask,
                onShopBoard: { showingShopBoard = true },
                onGreenScreen: { upload in greenScreenCamera = GreenScreenLaunch(upload: upload) },
                onNewVideo: openNewVideo,
                onEditMyself: { newVideo = nil; editMyself = true; galleryMode = .single; showingGallery = true },
                onVoiceover: { newVideo = nil; editMyself = false; galleryPhotos = false; voiceover = true; galleryMode = .combine; showingGallery = true },
                onSplit: { ask(.record) { CreateMenuState.shared.cloneNext = true; newVideo = nil; editMyself = false; galleryMode = .single; showingCamera = true } }
            )
            .onChange(of: router.pending) { _, destination in openFromGuide(destination) }
            .toolbar(.hidden, for: .navigationBar)
            .overlay(alignment: .bottom) {
                if let count = bulkSheetCount {
                    ZStack(alignment: .bottom) {
                        Color.black.opacity(0.6).ignoresSafeArea()
                            .onTapGesture { bulkSheetCount = nil }
                        BulkStartedSheet(count: count, onGoToEdits: {
                            bulkSheetCount = nil
                            openEditsProcessing()
                        }, onStay: { bulkSheetCount = nil })
                    }
                    .ignoresSafeArea(edges: .bottom)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }
            }
            .animation(.easeOut(duration: 0.25), value: bulkSheetCount)
            .overlay {
                if let purpose = promoting {
                    PromotingSheet(purpose: purpose, onContinue: { pick in
                        PromotingChoice.current = pick
                        let then = promotingThen
                        promoting = nil
                        promotingThen = nil
                        promotingSkip = nil
                        then?()
                    }, onClose: {
                        // New video: closing it goes on without a product (it can be chosen later on "Your video").
                        let skip = promotingSkip
                        promoting = nil
                        promotingThen = nil
                        promotingSkip = nil
                        if let skip { skip() } else { leaveTool() }
                    })
                    .transition(.opacity)
                    .zIndex(5)
                }
            }
            .animation(.easeOut(duration: 0.2), value: promoting)
            .navigationDestination(for: Project.self) { project in
                ProjectDetailView(project: project, onOpenEdits: { selectTab(.edits) })
            }
        }
        .tint(CS.cyan)
        // Plan · Single video / Batch (27 Dec): made there, uploaded and followed here.
        .onReceive(CreateMenuState.shared.$planJob) { next in
            guard let next else { return }
            Task { @MainActor in
                CreateMenuState.shared.planJob = nil
                launch(next)
            }
        }
        // Plan · "Bulk": the gallery opens in Bulk here, so the videos go through the same upload pipeline.
        .onChange(of: queue.requestedCreateMode) { _, mode in
            guard let mode else { return }
            queue.requestedCreateMode = nil
            newVideo = nil
            editMyself = false
            galleryMode = mode
            showingGallery = true
        }
        .fullScreenCover(item: $greenScreenCamera, onDismiss: {
            if let next = jobAfterGreenScreen { jobAfterGreenScreen = nil; launch(next) } else { leaveTool() }
        }) { opened in
            GreenScreenCameraView(onClose: { greenScreenCamera = nil }, onDone: { video, pick in
                // The whole video, no automatic cut and no captions (free): the clone path with one layer.
                CloneLayersStore.shared.put(CloneLayers.Output(background: video.url, clones: []), for: video.url)
                var next = CreateJob(mode: .single, source: .recorded(video), style: StyleChoice())
                next.promoting = nil
                next.greenScreen = pick
                next.straightToEdit = true
                jobAfterGreenScreen = next
                greenScreenCamera = nil
            }, openUploadFirst: opened.upload)
        }
        .fullScreenCover(isPresented: $showingShopBoard) {
            // PO 17 Nov: her saved boards first (and "+ New Shop board" there); none yet = straight to a new one.
            if ShopBoardStore.shared.boards.isEmpty {
                ShopBoardFlowView(onClose: { showingShopBoard = false })
                    .environmentObject(appState)
            } else {
                ShopBoardsHubView(onClose: { showingShopBoard = false })
                    .environmentObject(appState)
            }
        }
        // Create · Mix row: the same Mix · Setup as New Mix in Plan.
        .fullScreenCover(isPresented: $showingMix) {
            MixSetupView(onClose: { showingMix = false }, onStarted: { summary in
                showingMix = false
                queue.requestedMix = summary
                queue.focus = summary.mixID
                openEditsProcessing()
            })
            .environmentObject(appState)
        }
        .fullScreenCover(isPresented: $showingCamera, onDismiss: {
            switch afterCamera {
            case .gallery: showingGallery = true
            case .job(let next): launch(next)
            case nil: leaveTool()
            }
            afterCamera = nil
            recorded = nil
        }) {
            GeometryReader { screen in
            ZStack {
                CreateCameraView(
                    onBack: { showingCamera = false },
                    onUpload: { galleryPhotos = false; afterCamera = .gallery; showingCamera = false },
                    onRecorded: { recorded = $0 },
                    allowsClone: true,
                    startsWithBroll: newVideo == .broll,
                    onRecordedWithBroll: { talks, shots, keep, style in
                        guard let first = talks.first else { return }
                        afterCamera = .job(CreateJob(mode: .single, source: .recorded(first), style: style, brollShots: shots,
                                                     brollMoreTalks: Array(talks.dropFirst()), brollKeepOrder: keep))
                        showingCamera = false
                    },
                    onUploadWithBroll: { galleryPhotos = true; afterCamera = .gallery; showingCamera = false }
                )
                .frame(width: screen.size.width, height: screen.size.height)
            }
            .frame(width: screen.size.width, height: screen.size.height)
            }
            // One clip: "Your video" right after STOP ("Retake" and "‹" go back to the camera).
            .fullScreenCover(isPresented: Binding(get: { recorded != nil }, set: { if !$0 { recorded = nil } })) {
                if let video = recorded {
                    YourVideoView(clips: .constant([.local(video)]), keepOrder: .constant(true), corner: .retake,
                                  onBack: { retake(video) }, onCorner: { retake(video) },
                                  onCreate: { style in
                                      afterCamera = .job(CreateJob(mode: .single, source: .recorded(video), style: style))
                                      showingCamera = false
                                  })
                    .environmentObject(appState)
                }
            }
        }
        // Build 24: the gallery is presented from an item that carries the mode, so the Bulk / Combine chip
        // that opened it always wins (with isPresented the cover could read a stale galleryMode → Single).
        .fullScreenCover(item: Binding(
            get: { showingGallery ? GalleryRoute(mode: galleryMode, kind: newVideo, editMyself: editMyself, photos: galleryPhotos, voiceover: voiceover) : nil },
            set: { if $0 == nil { showingGallery = false } }
        ), onDismiss: {
            quickProject = nil
            voiceover = false
            if let next = jobAfterGallery { jobAfterGallery = nil; launch(next) } else { leaveTool() }
        }) { route in
            galleryCover(route)
        }
        .fullScreenCover(item: $job, onDismiss: {
            if reopenGalleryAfterJob {
                reopenGalleryAfterJob = false
                showingGallery = true
            }
        }) { current in
            NavigationStack { cuttingScreen(current) }
            .environmentObject(appState)
            .fullScreenCover(item: $problem) { shown in
                CreateProblemView(
                    problem: shown,
                    onBack: {
                        reopenGalleryAfterJob = true
                        problem = nil
                        job = nil
                    },
                    onShowFormats: { problem = .supportedFormats }
                )
            }
            .fullScreenCover(item: $failure) { shown in
                switch shown {
                case .savedForResume(let projectID, let detail):
                    ProblemScreen(
                        screenTitle: "Upload paused",
                        heading: "The upload stopped",
                        message: "\(detail)\n\nYour video is saved on this iPhone. Try again to continue where it stopped.",
                        primaryTitle: "Try again",
                        primaryAction: {
                            failure = nil
                            Task { await resume(projectID: projectID, current: current) }
                        },
                        secondaryTitle: "Go to Edits",
                        secondaryAction: { failure = nil; job = nil; selectTab(.edits) }
                    )
                case .notSaved(let detail):
                    ProblemScreen(
                        screenTitle: "Couldn’t start the cut",
                        heading: "The upload didn’t start",
                        message: "\(detail)\n\nCheck your connection and try again. Your video is still here.",
                        primaryTitle: "Try again",
                        primaryAction: {
                            failure = nil
                            Task { await run(current) }
                        },
                        secondaryTitle: "Cancel",
                        secondaryAction: {
                            failure = nil
                            job = nil
                            if case .recorded(let video) = current.source {
                                discardRecording(video)
                                current.brollShots.forEach(discardRecording)
                                current.brollMoreTalks.forEach(discardRecording)
                            }
                        }
                    )
                }
            }
        }
    }

    /// Selly's screen: one video, or a Batch of Plan as a whole.
    @ViewBuilder private func cuttingScreen(_ current: CreateJob) -> some View {
        if let batchGroup, current.batch.count > 1 {
            BatchCuttingView(group: batchGroup, total: current.batch.count, onClose: { closeProcessing() },
                             onGoToEdits: { ready in closeProcessing(); openEdits(ready ? "ready" : "processing") })
                .toolbar(.hidden, for: .navigationBar)
        } else {
        CutProgressView(
            submitter: submitter,
            projectID: processingProjectID,
            fileName: processingFileName,
            thumbnail: processingThumbnail,
            cutting: !current.straightToEdit,
            opensEditor: !current.planAfter,
            // Build 24: "Continue in background" works at every step; the work goes on here.
            onClose: {
                // Plan · Single video: once ready it is in Edits › Ready, with "Plan week".
                let ready = current.planAfter && processingProjectID.flatMap { CutTracker.shared.cut($0)?.isReady } == true
                closeProcessing()
                if ready { openEdits("ready") }
            },
            onOpenEdits: { closeProcessing(); openEditsProcessing() }
        )
        }
    }

    /// A guide's "Try … now" (Upload / Mix / Record / Teleprompter).
    /// Shows "What are you promoting?" and then runs `then` (the gallery, the camera, Sales Mix…).
    private func ask(_ purpose: PromotingPurpose, then: @escaping () -> Void) {
        promotingThen = then
        promoting = purpose
    }

    /// Flow v6: right after "New video" comes "What are you promoting?" (closing it goes on without a product), then
    /// One clip and B-roll open the camera (which also uploads) and Many clips the gallery.
    private func openNewVideo(_ kind: NewVideoKind) {
        newVideo = kind
        editMyself = false
        galleryMode = kind.galleryMode
        galleryPhotos = kind == .broll
        PromotingChoice.current = nil
        CutSellDiagnostics.log("home_new_video", ["kind": kind.rawValue])
        let open: () -> Void = { if kind == .manyClips { showingGallery = true } else { showingCamera = true } }
        ask(kind == .manyClips ? .upload(.combine) : .record, then: open)
        promotingSkip = open
    }

    @ViewBuilder private func galleryCover(_ route: GalleryRoute) -> some View {
        if let quickProject {
            NavigationStack { DraftEditorView(project: quickProject) }
                .environmentObject(appState)
                .transition(.opacity)
        } else if route.voiceover {
            GalleryPickerView(
                onCancel: { showingGallery = false }, onCreate: { _, _, _, _ in }, initialMode: .combine,
                pickTitle: VoiceoverMath.nextTitle, pickLimit: CreateLimits.maxClips, allowedModes: [.combine],
                onOpenMany: { assets, say in await openForVoice(assets, say: say) }, heading: "Voiceover"
            )
        } else if route.editMyself {
            GalleryPickerView(
                onCancel: { showingGallery = false }, onCreate: { _, _, _, _ in },
                pickTitle: { _ in "Selly Editor" }, pickLimit: 1, allowedModes: [.single],
                onQuick: { asset, say in await openInEditor(asset, say: say) }
            )
        } else if route.isFlow {
            // Flow v6: one gallery for one clip, several or B-roll; one tap = one clip, more = joined.
            GalleryPickerView(
                onCancel: { showingGallery = false }, onCreate: { _, _, _, _ in },
                initialMode: route.mode, allowedModes: [route.mode],
                onCreateVideo: { pick in createVideo(pick) },
                withPhotos: route.photos
            )
        } else {
            // Several videos at once, each one its own.
            GalleryPickerView(
                onCancel: { showingGallery = false },
                onCreate: { mode, assets, style, broll in
                    jobAfterGallery = CreateJob(mode: mode, source: .library(assets), style: style, brollAssetIDs: broll)
                    showingGallery = false
                },
                initialMode: route.mode, allowedModes: [route.mode]
            )
        }
    }

    private func createVideo(_ pick: GalleryPick) {
        var next = CreateJob(mode: pick.assets.count > 1 ? .combine : .single, source: .library(pick.assets),
                             style: pick.style, brollAssetIDs: pick.brollIDs)
        next.brollKeepOrder = pick.keepOrder
        next.brollSoundIDs = pick.soundIDs
        jobAfterGallery = next
        showingGallery = false
    }

    /// Selly Editor: one tap on a video opens it in the editor; it uploads behind (LocalFirst).
    private func openInEditor(_ asset: PHAsset, say: @escaping @MainActor (String) -> Void) async -> GalleryQuickResult {
        await openEditor { try await LocalFirst.shared.open(asset, appState: appState, say: say) }
    }

    private func openForVoice(_ assets: [PHAsset], say: @escaping @MainActor (String) -> Void) async -> GalleryQuickResult {
        await openEditor { try await LocalFirst.shared.open(assets, voiceover: true, appState: appState, say: say) }
    }

    private func openEditor(_ make: () async throws -> Project) async -> GalleryQuickResult {
        do {
            let project = try await make()
            if showingGallery { withAnimation(.easeOut(duration: 0.2)) { quickProject = project } }
            return .opened
        } catch GalleryExport.Failure.unsupported {
            return .problem(.unsupportedMedia)
        } catch is GalleryExport.Failure {
            return .problem(.couldNotAdd)
        } catch is AIConsentError {
            return .opened
        } catch {
            return .message(DraftEditorViewModel.friendly(error))
        }
    }

    private func retake(_ video: LocalVideo) {
        recorded = nil
        discardRecording(video)
    }

    private func openFromGuide(_ destination: AppRouter.Destination?) {
        // Week Plan, asked from an editor open over this screen: that editor closes, or Week Plan stays hidden behind it.
        if destination == .thisWeek || destination == .planWeek {
            CreateMenuState.shared.cameFromTools = false
            if job != nil { closeProcessing() }
            showingGallery = false
            path = []
            return
        }
        guard let destination, [.upload, .mix, .record, .script].contains(destination) else { return }
        router.pending = nil
        newVideo = nil
        editMyself = false
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 700_000_000)      // Perfil closes first
            switch destination {
            case .upload: ask(.upload(.single)) { galleryPhotos = false; galleryMode = .single; showingGallery = true }
            case .mix: ask(.salesMix) { showingMix = true }
            case .record: ask(.record) { showingCamera = true }
            case .script: TeleprompterStore.shared.openSheetNext = true; showingCamera = true
            default: break
            }
        }
    }

    /// ✕ in a tool opened from Tools: back to Tools (once).
    private func leaveTool() {
        guard CreateMenuState.shared.cameFromTools else { return }
        CreateMenuState.shared.cameFromTools = false
        selectTab(.tools)
    }

    private func launch(_ newJob: CreateJob) {
        CreateMenuState.shared.cameFromTools = false
        // Build 24: a job chosen while another one is still uploading waits its turn ("Queued").
        if submitter.isSubmitting || job != nil {
            Task { @MainActor in
                guard await AIConsentCenter.shared.ensure() else { return }
                let items = enqueue(newJob)
                loadThumbnails(for: newJob, items: items)
                waiting.append((newJob, items))
                CutSellDiagnostics.log("job_queued", ["videos": String(items.count), "waiting": String(waiting.count)])
                if newJob.planAfter || (newJob.mode == .bulk && items.count > 1) { openEditsProcessing() }
            }
            return
        }
        // Build 19: the AI notice is answered BEFORE the upload screen covers everything (it used to
        // be asked under it, invisible, and the cut waited at 0 % forever).
        Task { @MainActor in
            guard await AIConsentCenter.shared.ensure() else { return }
            start(newJob)
        }
    }

    /// Its rows in Edits › Processing, each with the product she chose for it.
    private func enqueue(_ newJob: CreateJob) -> [UUID] {
        let items = ProcessingQueue.shared.add(Self.entries(for: newJob), group: Self.bulkGroup(for: newJob))
        for (entry, item) in zip(newJob.batch, items) {
            if let pick = entry.product { ProcessingQueue.shared.setProduct(pick, for: [item]) }
        }
        return items
    }

    /// The product that travels with the upload: the one chosen last (she can still change it in Edits while it waits). One
    /// without an id is only placed, once, by the queue.
    private func sentProduct(_ entry: BatchEntry, item: UUID?) -> PromotingChoice.Pick? {
        let pick = item.flatMap { ProcessingQueue.shared.products[$0] } ?? entry.product
        return pick?.productID == nil ? nil : pick
    }

    private func start(_ newJob: CreateJob, items: [UUID]? = nil, present: Bool = true) {
        guard !submitter.isSubmitting else { return }
        submitter.reset()
        jobItems = items ?? enqueue(newJob)
        submitter.queueItem = jobItems.first
        loadThumbnails(for: newJob, items: jobItems)
        problem = nil
        failure = nil
        CutSellDiagnostics.log("create_style_chosen", ["overlap_audio": String(newJob.style.overlapAudio), "auto_zoom": String(newJob.style.autoZoom), "mode": newJob.mode.rawValue])
        startedInJob = 0
        processingProjectID = nil
        processingThumbnail = nil
        switch newJob.source {
        case .recorded(let video): processingFileName = video.url.lastPathComponent
        case .library: processingFileName = ""
        }
        if present {
            // Bulk: no single-video Processing screen ("Step 1 of 8"); only the "being edited" sheet
            // (Figma 1134:4635), and the videos are followed in Edits · Processing.
            if newJob.batch.count > 1 {
                batchGroup = ProcessingQueue.shared.items.first { $0.id == jobItems.first }?.group
                job = newJob
            } else if newJob.mode == .bulk, case .library(let assets) = newJob.source, assets.count > 1 {
                bulkSheetCount = assets.count
            } else {
                job = newJob
            }
        }
        Task {
            await run(newJob)
            startNextWaiting()
        }
    }

    /// Closes the Processing screen; the upload and the cut go on (this view stays alive).
    private func closeProcessing() {
        bulkSheetCount = nil
        job = nil
        CutSellDiagnostics.log("continue_in_background", ["step": submitter.isSubmitting ? submitter.stageTitle : "server"])
    }

    private func openEditsProcessing() { openEdits("processing") }

    private func openEdits(_ filter: String) {
        ProcessingQueue.shared.requestedEditsFilter = filter
        selectTab(.edits)
    }

    /// The next job chosen while this one ran (no screen: it shows in Edits · Processing).
    private func startNextWaiting() {
        guard !submitter.isSubmitting, !waiting.isEmpty else { return }
        let next = waiting.removeFirst()
        start(next.job, items: next.items, present: false)
    }

    /// Plan · In progress: a Bulk send of several videos is followed as one group.
    static func bulkGroup(for job: CreateJob) -> String? {
        // Batch and Plan: even one video is followed as a group, so its notice can open Plan my week with it.
        if job.planAfter { return ProcessingQueue.planGroupPrefix + UUID().uuidString }
        if job.mode == .bulk, case .library(let assets) = job.source, assets.count > 1 { return "bulk-" + UUID().uuidString }
        return nil
    }

    /// One Processing row per cut: Bulk = one per video; Combine = one; a recording = one.
    static func entries(for job: CreateJob) -> [(name: String, duration: Double)] {
        if job.batch.count > 1 {
            return job.batch.map { entry -> (name: String, duration: Double) in
                if entry.joined { return ("\(entry.clips.count) clips", entry.duration) }
                let file = entry.assets.first.flatMap { asset in PHAssetResource.assetResources(for: asset).first { $0.type == .video } }
                return (file?.originalFilename ?? "Video", entry.duration)
            }
        }
        switch job.source {
        case .recorded(let video):
            return [(video.name, video.duration)]
        case .library(let assets):
            let names = assets.map { asset -> String in
                PHAssetResource.assetResources(for: asset).first { $0.type == .video }?.originalFilename ?? "Video"
            }
            if job.mode == .combine {
                return [("\(assets.count) clips", assets.reduce(0) { $0 + $1.duration })]
            }
            return zip(names, assets).map { ($0, $1.duration) }
        }
    }

    /// Small first-frame thumbnails for the Processing rows (from Photos, no download).
    private func loadThumbnails(for job: CreateJob, items: [UUID]) {
        guard case .library(let assets) = job.source else { return }
        let targets = job.mode == .combine ? Array(assets.prefix(1)) : assets
        for (asset, id) in zip(targets, items) {
            let options = PHImageRequestOptions()
            options.isNetworkAccessAllowed = true
            options.deliveryMode = .opportunistic
            PHImageManager.default().requestImage(for: asset, targetSize: CGSize(width: 138, height: 180),
                                                  contentMode: .aspectFill, options: options) { image, _ in
                guard let image else { return }
                Task { @MainActor in ProcessingQueue.shared.update(id, thumbnail: image) }
            }
        }
    }

    /// A recording the person closed without making a cut: remove it from the phone.
    private func discardRecording(_ video: LocalVideo) {
        try? FileManager.default.removeItem(at: video.url)
    }

    /// Shows the video on the Processing screen and, once the cut started, follows it on the server.
    @MainActor
    private func startTracking(projectID: String, videos: [LocalVideo], thumbnail: UIImage?) {
        let footage = videos.reduce(0) { $0 + $1.duration }
        ProcessingQueue.shared.update(submitter.queueItem, thumbnail: thumbnail, projectID: projectID, state: .processing(0))
        CutTracker.shared.track(
            projectID: projectID, jobID: submitter.lastJobID,
            title: appState.projects.first { $0.projectID == projectID }?.title ?? "Untitled Cut",
            fileName: videos.count == 1 ? videos[0].name : "\(videos.count) clips",
            thumbnail: thumbnail, footageSeconds: footage
        )
        if processingProjectID == nil { processingProjectID = projectID }
        if let thumbnail { ThumbnailStore.shared.save(thumbnail, for: projectID) }
    }

    @MainActor
    private func prepareScreen(for videos: [LocalVideo]) async -> UIImage? {
        guard let first = videos.first else { return nil }
        if processingFileName.isEmpty || videos.count > 1 {
            processingFileName = videos.count == 1 ? first.name : "\(videos.count) clips"
        }
        let image = await CutTracker.firstFrame(of: first.previewURL ?? first.url)
        if processingProjectID == nil { processingThumbnail = image }
        return image
    }

    /// "Try again" after a paused upload: the same project, from the parts already sent.
    @MainActor
    private func resume(projectID: String?, current: CreateJob) async {
        guard let projectID, let record = await PendingCutStore.shared.record(projectID: projectID) else {
            await run(current)
            return
        }
        submitter.reset()
        do {
            try await StallWatch.run(submitter) {
                let videos = record.videos.map(\.localVideo)
                let id = try await submitter.submit(
                    videos: videos, title: record.title, mode: record.mode, audioOverlap: record.audioOverlap,
                    autoZoom: record.autoZoom ?? true, resumeProjectID: projectID, appState: appState
                )
                startTracking(projectID: id, videos: videos, thumbnail: processingThumbnail)
            }
        } catch {
            show(error)
        }
    }

    /// The real error, in plain words, on the "Upload paused" / "Couldn't start" screen.
    @MainActor
    private func show(_ error: Error) {
        if let submitError = error as? CutSubmitError {
            let detail = Self.plain(submitError.underlying)
            failure = submitError.savedForResume ? .savedForResume(projectID: submitError.projectID, detail: detail) : .notSaved(detail: detail)
        } else if let stalled = error as? StallWatch.Stalled {
            failure = processingProjectID != nil || submitter.stageTitle.hasPrefix("Uploading")
                ? .savedForResume(projectID: lastProjectID, detail: stalled.localizedDescription)
                : .notSaved(detail: stalled.localizedDescription)
        } else {
            failure = .notSaved(detail: Self.plain(error))
        }
    }

    static func plain(_ error: Error) -> String {
        if let stalled = error as? StallWatch.Stalled { return stalled.localizedDescription }
        if error is AIConsentError { return AIConsentError.declined.localizedDescription }
        return "Error: \(Retry.short(error))."
    }

    /// The project the last submit created (a stall leaves it saved for resuming).
    @MainActor
    private var lastProjectID: String? { submitter.currentProjectID }

    @MainActor
    private func run(_ current: CreateJob) async {
        do {
            try await StallWatch.run(submitter) { try await work(current) }
        } catch let exportFailure as GalleryExport.Failure {
            // No Processing screen (Bulk, or left with Continue in background): the row shows FAILED.
            if job == nil { markFailed(submitter.queueItem, error: exportFailure, retryJob: current) }
            switch exportFailure {
            case .unsupported: problem = .unsupportedMedia
            case .tooLarge(let bytes):
                problem = .tooLarge(
                    detail: "\(CreateLimits.sizeText(bytes)) / 1 GB limit",
                    sizeText: CreateLimits.sizeText(bytes)
                )
            case .unavailable: problem = .couldNotAdd
            }
        } catch {
            if current.batch.count > 1 {
                // A Batch: every video that did not go keeps its own Retry in Edits › Processing.
                for index in startedInJob..<min(jobItems.count, current.batch.count) {
                    markFailed(jobItems[index], error: error, retryJob: current.alone(index), projectID: index == startedInJob ? submitter.currentProjectID : nil)
                }
                return
            }
            markFailed(submitter.queueItem, error: error, retryJob: current)
            show(error)
        }
    }

    /// Build 24: a failed cut stays in Edits · Processing as FAILED with Retry: the upload continues
    /// where it stopped (a saved project), or the video is sent again (nothing was saved yet).
    @MainActor
    private func markFailed(_ item: UUID?, error: Error, retryJob: CreateJob) {
        markFailed(item, error: error, retryJob: retryJob, projectID: (error as? CutSubmitError)?.projectID ?? submitter.currentProjectID)
    }

    @MainActor
    private func markFailed(_ item: UUID?, error: Error, retryJob: CreateJob, projectID: String?) {
        guard let item else { return }
        let detail = Self.plain((error as? CutSubmitError)?.underlying ?? error)
        ProcessingQueue.shared.fail(item, detail: detail) {
            Task { @MainActor in await retryInBackground(item: item, projectID: projectID, job: retryJob) }
        }
    }

    @MainActor
    private func retryInBackground(item: UUID, projectID: String?, job retryJob: CreateJob) async {
        CutSellDiagnostics.log("queue_retry", ["saved": projectID == nil ? "no" : "yes"])
        if let projectID, let record = await PendingCutStore.shared.record(projectID: projectID) {
            // Its own submitter: a retry never waits behind (or disturbs) the upload running now.
            let retrying = CutSubmitter()
            retrying.queueItem = item
            let videos = record.videos.map(\.localVideo)
            do {
                let id = try await retrying.submit(
                    videos: videos, title: record.title, mode: record.mode, audioOverlap: record.audioOverlap,
                    autoZoom: record.autoZoom ?? true, resumeProjectID: projectID, appState: appState
                )
                CutTracker.shared.track(projectID: id, jobID: retrying.lastJobID, title: record.title,
                                        fileName: videos.count == 1 ? videos[0].name : "\(videos.count) clips",
                                        thumbnail: nil, footageSeconds: videos.reduce(0) { $0 + $1.duration })
                ProcessingQueue.shared.update(item, projectID: id, state: .processing(0))
            } catch {
                ProcessingQueue.shared.fail(item, detail: Self.plain((error as? CutSubmitError)?.underlying ?? error)) {
                    Task { @MainActor in await retryInBackground(item: item, projectID: projectID, job: retryJob) }
                }
            }
        } else if submitter.isSubmitting {
            ProcessingQueue.shared.update(item, state: .queued)
            waiting.append((retryJob, [item]))
        } else {
            start(retryJob, items: [item], present: false)
        }
    }

    @MainActor
    private func work(_ current: CreateJob) async throws {
        submitter.promoting = current.promoting ?? (current.batch.count == 1 ? sentProduct(current.batch[0], item: submitter.queueItem) : nil)
        submitter.greenScreen = current.greenScreen
        defer { submitter.promoting = nil; submitter.greenScreen = nil }
        do {
            switch current.source {
            case .recorded(let video):
                let thumbnail = await prepareScreen(for: [video])
                // Clon in layers (4 Dec): the background and one line per clone, no automatic cut.
                if current.brollShots.isEmpty, current.brollMoreTalks.isEmpty,
                   let layers = CloneLayersStore.shared.take(for: video.url) {
                    let projectID = try await submitter.submitClone(layers, duration: video.duration,
                                                                    title: Self.cutTitle([video]), appState: appState,
                                                                    captions: !current.straightToEdit)
                    startTracking(projectID: projectID, videos: [video], thumbnail: thumbnail)
                    return
                }
                // B-roll after STOP: one project = the voice (clip_type "primary") + the shots (clip_type "broll").
                let videos = current.brollShots.isEmpty && current.brollMoreTalks.isEmpty
                    ? [video]
                    : BrollAfterStop.uploadVideos(talks: [video] + current.brollMoreTalks, shots: current.brollShots,
                                                  keepOrder: current.brollKeepOrder)
                let projectID = try await submitter.submit(
                    videos: videos, title: Self.cutTitle([video]),
                    mode: videos.count > 1 ? CutSubmitter.multipleMode : CutSubmitter.singleMode,
                    audioOverlap: current.style.overlapAudio, autoZoom: current.style.autoZoom, resumeProjectID: nil, appState: appState
                )
                startTracking(projectID: projectID, videos: [video], thumbnail: thumbnail)
            case .library(let assets) where current.straightToEdit:
                // Home v3 · "Edit it myself": the whole video to the editor, nothing cut and nothing heard (free).
                guard let asset = assets.first else { return }
                submitter.announce("Getting your video from Photos…")
                let video = try await GalleryExport.export(asset, name: nil, progress: { fraction in
                    Task { @MainActor in submitter.stage("Downloading from iCloud", fraction) }
                })
                let thumbnail = await prepareScreen(for: [video])
                let projectID = try await submitter.submitClone(CloneLayers.Output(background: video.url, clones: []),
                                                                duration: video.duration, title: Self.cutTitle([video]),
                                                                appState: appState, captions: false, greenScreenProject: false)
                startTracking(projectID: projectID, videos: [video], thumbnail: thumbnail)
            case .library(let assets):
                if current.mode == .combine {
                    var videos: [LocalVideo] = []
                    for (index, asset) in assets.enumerated() {
                        videos.append(try await export(asset, index: index, count: assets.count, broll: current.brollAssetIDs, sound: current.brollSoundIDs))
                    }
                    // B-roll marked on some of them: the voice first, then the shots in their order (as from the camera).
                    videos = Self.withBroll(videos, keepOrder: current.brollKeepOrder)
                    let thumbnail = await prepareScreen(for: videos)
                    let projectID = try await submitter.submit(
                        videos: videos, title: Self.cutTitle(videos), mode: CutSubmitter.multipleMode,
                        audioOverlap: current.style.overlapAudio, autoZoom: current.style.autoZoom, resumeProjectID: nil, appState: appState
                    )
                    startTracking(projectID: projectID, videos: videos, thumbnail: thumbnail)
                } else {
                    // Single: one asset. Bulk: one separate cut per video, one after another.
                    // Build 22: a clip that fails does NOT stop the others; it stays saved to resume
                    // ("Try again" sends only its missing parts) and the failure is shown at the end.
                    // Plan's Batch (27 Dec): a video can also be several clips joined; each one brings its own product.
                    let units = current.batch.count > 1 ? current.batch.map(\.assets) : assets.map { [$0] }
                    let count = units.count
                    var firstFailure: Error?
                    var failedClips: [Int] = []
                    // Build 26: the videos of one Bulk send carry the same tag (server-side prompt caching).
                    submitter.bulkTag = current.mode == .bulk && count > 1
                        ? ["bulk_size": String(count), "bulk_id": UUID().uuidString] : nil
                    defer { submitter.bulkTag = nil }
                    for (index, unit) in units.enumerated() where index >= startedInJob {
                        // Build 24: this video's row in Edits · Processing.
                        let item = index < jobItems.count ? jobItems[index] : nil
                        submitter.queueItem = item
                        ProcessingQueue.shared.update(item, state: .uploading(0))
                        do {
                            var videos: [LocalVideo] = []
                            for asset in unit { videos.append(try await export(asset, index: index, count: count, broll: current.brollAssetIDs)) }
                            if current.batch.count > 1 { submitter.promoting = sentProduct(current.batch[index], item: item) }
                            let thumbnail = await prepareScreen(for: videos)
                            let lower = Double(index) / Double(count)
                            let projectID = try await submitter.submit(
                                videos: videos, title: Self.cutTitle(videos), mode: videos.count > 1 ? CutSubmitter.multipleMode : CutSubmitter.singleMode,
                                audioOverlap: current.style.overlapAudio, autoZoom: current.style.autoZoom, resumeProjectID: nil, appState: appState,
                                progressRange: lower...(lower + 1 / Double(count)),
                                label: count > 1 ? "Cut \(index + 1) of \(count)" : ""
                            )
                            startTracking(projectID: projectID, videos: videos, thumbnail: thumbnail)
                        } catch {
                            if count == 1 || error is AIConsentError { throw error }
                            failedClips.append(index + 1)
                            firstFailure = firstFailure ?? error
                            CutSellDiagnostics.log("clip_cut_failed", Retry.fields(error, ["source_order": String(index), "of": String(count)]))
                            markFailed(item, error: error,
                                       retryJob: current.batch.count > 1 ? current.alone(index)
                                           : CreateJob(mode: .single, source: .library(unit), style: current.style,
                                                       brollAssetIDs: current.brollAssetIDs, promoting: current.promoting,
                                                       greenScreen: current.greenScreen))
                        }
                        startedInJob = index + 1
                    }
                    if let firstFailure {
                        CutSellDiagnostics.log("multiple_finished", ["failed_clips": failedClips.map(String.init).joined(separator: ","),
                                                                     "of": String(count)])
                        if current.batch.count > 1 { return }       // each failed one already has its Retry
                        throw firstFailure
                    }
                }
            }
            // The Processing screen stays open and now follows the cut on the server.
        }
    }

    /// The project is named after the video (not "Untitled Cut").
    static func cutTitle(_ videos: [LocalVideo]) -> String? {
        guard let first = videos.first else { return nil }
        let base = (first.name as NSString).deletingPathExtension
        // Internal file names ("media-B3E6…", "Recorded clip") become "Cut 13 Oct".
        guard !CutNaming.isInternal(base) else { return CutNaming.dated() }
        return videos.count > 1 ? "\(base) +\(videos.count - 1)" : base
    }

    /// Clips from the gallery with some marked B-roll = one voice + numbered shots. All talking (or all B-roll): as picked.
    static func withBroll(_ videos: [LocalVideo], keepOrder: Bool) -> [LocalVideo] {
        let talks = videos.filter { !$0.isBroll }, shots = videos.filter(\.isBroll)
        guard !talks.isEmpty, !shots.isEmpty else { return videos }
        return BrollAfterStop.uploadVideos(talks: talks, shots: shots, keepOrder: keepOrder)
    }

    private func export(_ asset: PHAsset, index: Int, count: Int, broll: Set<String> = [], sound: Set<String> = []) async throws -> LocalVideo {
        if asset.mediaType == .image { return try await BrollMediaLibrary.exportPhoto(asset) }
        var video = try await exportFromPhotos(asset, index: index, count: count)
        video.albumHint = GalleryExport.albumName(of: asset)
        var marked = ClipMark.marked(video, assetID: asset.localIdentifier, brollIDs: broll)
        if marked.isBroll { marked.keepsSound = sound.contains(asset.localIdentifier) }
        return marked
    }

    private func exportFromPhotos(_ asset: PHAsset, index: Int, count: Int) async throws -> LocalVideo {
        submitter.announce(count > 1 ? "Getting video \(index + 1) of \(count) from Photos…" : "Getting your video from Photos…")
        let title = count > 1 ? "Downloading video \(index + 1) of \(count) from iCloud" : "Downloading from iCloud"
        let copying = count > 1 ? "Getting video \(index + 1) of \(count) from Photos" : "Getting your video from Photos"
        let started = Date()
        CutSellDiagnostics.log("asset_export_started", ["index": String(index + 1), "of": String(count),
                                                        "seconds_long": String(format: "%.0f", asset.duration)])
        // Build 23 ("iCloud light"): a video only in iCloud starts from a small fast copy; its original
        // downloads and uploads in the background (needs the server's audio-first flow).
        if await ServerCapabilities.audioFirst() {
            let fast = count > 1 ? "Getting video \(index + 1) of \(count) from iCloud" : "Getting your video from iCloud"
            if let light = try await GalleryExport.light(asset, progress: { fraction in
                Task { @MainActor in submitter.stage(fast, fraction) }
            }) {
                CutSellDiagnostics.log("asset_export_done", ["seconds": String(format: "%.1f", Date().timeIntervalSince(started)),
                                                             "mode": "icloud_light"])
                return light
            }
        }
        let video = try await GalleryExport.export(asset, name: nil, progress: { fraction in
            // Only called while the video comes down from iCloud (not when it is on the iPhone).
            Task { @MainActor in
                submitter.stage(title, fraction)
                submitter.logStep("asset_export_progress", fraction)
            }
        }, copied: { bytes in
            Task { @MainActor in
                if !submitter.stageTitle.hasPrefix("Downloading") {
                    submitter.stage("\(copying) · \(bytes / 1_048_576) MB")
                } else {
                    submitter.touch()
                }
            }
        })
        let mb = ((try? FileManager.default.attributesOfItem(atPath: video.url.path))?[.size] as? NSNumber)?.int64Value ?? 0
        CutSellDiagnostics.log("asset_export_done", ["seconds": String(format: "%.1f", Date().timeIntervalSince(started)),
                                                     "mb": String(mb / 1_048_576)])
        return video
    }
}

struct CreateJob: Identifiable {
    enum Source {
        case recorded(LocalVideo)
        case library([PHAsset])
    }

    let id = UUID()
    let mode: CreateMode
    let source: Source
    let style: StyleChoice
    /// Gallery videos the user marked B-roll (Photos ids; PO 9 Nov 2026).
    var brollAssetIDs: Set<String> = []
    /// B-roll after STOP (PO 10 Nov 2026): shots recorded / picked after the talking part (tagged "broll").
    var brollShots: [LocalVideo] = []
    /// B-roll v2: more talking videos (gallery, joined after the first in this order) and "Keep this order".
    var brollMoreTalks: [LocalVideo] = []
    var brollKeepOrder = true
    /// Gallery B-roll that keeps its own sound (its speaker is on in "Your video").
    var brollSoundIDs: Set<String> = []
    /// What she is promoting, chosen before this job (captured when the job is made).
    var promoting: PromotingChoice.Pick? = PromotingChoice.current
    /// Made in Plan: once every video is cut, the notice opens Week Plan with them first.
    var planAfter = false
    /// Plan · Single video / Batch (27 Dec): its videos, each with its clips and its product.
    var batch: [BatchEntry] = []
    /// Green screen mode (6 Dec): the background she picked before choosing the video.
    var greenScreen: GreenScreenChoice.Pick? = GreenScreenChoice.current
    /// Green screen v3 (PO 8 Dec): the video goes straight to Edit -- no automatic cut, no captions (free).
    var straightToEdit = false

    /// One video of the Batch by itself (its Retry).
    func alone(_ index: Int) -> CreateJob {
        let entry = batch[index]
        var one = CreateJob(mode: entry.mode, source: .library(entry.assets), style: style)
        one.promoting = nil
        one.greenScreen = nil
        one.batch = [entry]
        one.planAfter = planAfter
        return one
    }
}


/// Green screen v3: the camera, opened for Record or with the gallery first (Upload).
struct GreenScreenLaunch: Identifiable {
    let id = UUID()
    let upload: Bool
}

/// The gallery sheet and the mode it opens in (Single / Bulk / Combine).
struct GalleryRoute: Identifiable {
    let mode: CreateMode
    /// Home v3: opened from a card of "New video" (only that kind is offered) or from "Edit it myself".
    var kind: NewVideoKind? = nil
    var editMyself = false
    /// B-roll: photos too.
    var photos = false
    var voiceover = false
    /// The create-video flow (v6). Not Bulk (separate videos) or "Edit it myself".
    var isFlow: Bool { !editMyself && !voiceover && mode != .bulk }
    var id: String { mode.rawValue + (kind?.rawValue ?? "") + (editMyself ? "-edit" : "") + (photos ? "-photos" : "") + (voiceover ? "-voice" : "") }
}
