import SwiftUI

/// Debug builds only: `-CutSellScreen <name>` opens one redesigned screen with sample content,
/// without network, camera or photo library, so CI can take the screenshots placed next to Figma.
/// Release (TestFlight / App Store) builds never read this argument.
enum DesignScreenshots {
    static var requestedScreen: String? {
        #if DEBUG
        let args = ProcessInfo.processInfo.arguments
        if let index = args.firstIndex(of: "-CutSellScreen"), index + 1 < args.count {
            return args[index + 1]
        }
        #endif
        return nil
    }

    static let all = [
        "editor_v4_base", "editor_v4_caption_edit", "editor_v4_vo_record", "editor_v4_vo_review",
        "editor_v4_cap_highlight", "editor_v4_cap_box", "editor_v4_cap_fonts", "editor_v4_overlay_gallery",
        "editor_v4_overlay_selected", "editor_v4_mic", "editor_v4_style", "editor_v4_sel_video",
        "hub", "processing", "ready", "camera", "gallery_single", "gallery_bulk", "gallery_combine", "style", "gallery_access",
        "perm_camera", "perm_mic", "edits", "edits_empty", "you", "plan",
        "err_unsupported", "err_too_large", "err_too_long", "err_clip_limit", "err_could_not_add", "err_formats",
    ]

    /// White Indigo review set (Figma 12_Prototype): the screens the Product Owner asked to see.
    static let whiteIndigo = [
        "editor_v4_base", "editor_v4_caption_edit", "editor_v4_cap_highlight", "editor_v4_cap_box", "editor_v4_cap_fonts",
        "editor_v4_overlay_gallery", "editor_v4_overlay_selected", "editor_v4_vo_record", "editor_v4_vo_review",
        "you", "you_stats", "plan_built",
    ]
    /// The full White Indigo review set (main screens).
    static let whiteIndigoMain = [
        "camera_style", "mix_setup", "you_account", "you_prefs", "you_plan", "you_help", "ai_consent",
        "hub", "promoting_sheet", "promoting_bulk", "edits_ready", "product_detail", "assign", "plan_week", "plan_today", "edits", "edits_products", "edits_processing", "plan", "you", "processing", "processing_failed", "ready",
        "err_too_long", "err_unsupported", "err_could_not_add", "perm_camera", "gallery_single", "gallery_access", "style",
        "camera", "editor_v4_base", "editor_v4_vo_record", "welcome",
    ]
}

#if DEBUG
struct DesignScreenshotRoot: View {
    let screen: String
    @StateObject private var appState = AppState()
    @StateObject private var notificationCenter = NotificationCenterModel()

    /// A Batch of four: one with its product, one Selly doubts about, one waiting to upload, one without a voice.
    private static func sampleBatch() {
        let queue = ProcessingQueue.shared
        guard queue.items.isEmpty else { return }
        let ids = queue.add([("1DF48956-76BB-4ABB-9511.mov", 16), ("v14044g50000dcfa49fog65lkt2.mp4", 21),
                             ("v14044g50000dc8a64vog.mp4", 36), ("IMG_2201.MOV", 24)], group: "design")
        let projects = sampleProjects
        queue.update(ids[0], projectID: projects.first?.projectID, state: .ready)
        queue.update(ids[1], projectID: projects.last?.projectID, state: .ready)
        queue.update(ids[2], state: .processing(40))
        queue.update(ids[3], projectID: "sample-no-voice", state: .failed(ProcessingQueue.noSpeech))
    }

    private static let durations: [Double] = [5, 12, 10, 8, 15, 7, 14, 11, 9, 20, 6, 13]

    var body: some View {
        content
            .environmentObject(appState)
            .environmentObject(notificationCenter)
            .environmentObject(L10n.shared)
            .environment(\.locale, L10n.locale)
            .appColorScheme()
            .onAppear {
                appState.isBootstrapping = false
                if (screen.hasPrefix("plan") && screen != "plan_no_videos") || screen == "edits_planned" || ["edits", "hub", "edits_products", "plan", "you", "edits_ready", "edits_scrolled", "batch_products", "batch_products_mark", "assign", "promoting_sheet", "promoting_bulk", "you_stats",
                    "product_detail"].contains(screen) { appState.projects = Self.sampleProjects }
            }
    }

    @ViewBuilder private var content: some View {
        switch screen {
        case "hub":
            HomeHubView(onUpload: { _ in }, onRecord: {}, onOpenProject: { _ in }, selectTab: { _ in })
        case "processing":
            ProcessingContent(
                stage: CutTracker.Stage(step: 3, title: "Cutting your video…", percent: 42),
                fileName: CutName.display("Cut 14 Oct"), thumbnail: nil, onClose: {}, onOpenEdits: {}
            )
            .background(CS.wiPage.ignoresSafeArea())
        case "queued":
            ProcessingContent(
                stage: CutTracker.Stage(step: 3, title: "Cutting your video…", percent: 0),
                fileName: CutName.display("Cut 14 Oct"), thumbnail: nil, queued: true, onClose: {}, onOpenEdits: {}
            )
            .background(CS.wiPage.ignoresSafeArea())
        case "opening":
            NavigationStack {
                DraftEditorView(project: Project(projectID: "sample", userID: "sample", title: "Cut 14 Oct", state: "draft_ready",
                                                 latestJobID: nil, sourceCount: 1, updatedAt: nil))
            }
        case "export_failed":
            ExportFailedPreview()
        case "export_where", "export_saved", "export_schedule":
            ExportPreview(screen: screen)
        // Plan, Week Plan and their pop-ups (27 Dec); the planned ones use the sample week.
        case "plan_week_empty":
            PlanView(selectTab: { _ in }, startOnWeek: true)
        case "plan_week":
            PlanView(selectTab: { _ in }, startOnWeek: true).task { await Self.samplePlan() }
        case "plan_slot":
            PlanView(selectTab: { _ in }, startWeek: .slot("sample-0")).task { await Self.samplePlan() }
        case "plan_pick":
            PlanView(selectTab: { _ in }, startWeek: .pick(PlanDay.iso.string(from: Date())))
                .onAppear { PlanWeekStore.shared.preselect = ["sample-0", "sample-2"] }
        case "plan_fill":
            PlanView(selectTab: { _ in }, startWeek: .fill)
        case "plan_share":
            PlanView(selectTab: { _ in }, startShare: true).task { await Self.samplePlan() }
        case "plan_missed":
            PlanView(selectTab: { _ in }).task { await Self.samplePlan(missed: true) }
        case "plan_posted":
            PlanView(selectTab: { _ in }).task {
                await Self.samplePlan()
                for slot in PlanWeekStore.shared.slots(on: PlanWeekStore.shared.today) { try? await PlanWeekStore.shared.markPosted(slot, session: nil) }
            }
        case "edits_planned":
            ProjectsView(initialTab: .ready).task { await Self.samplePlan() }
        case "plan_which_day":
            ProjectsView(initialTab: .ready).planWhichDay(.constant(PlanWhichDay(projectIDs: ["sample-0", "sample-2", "sample-3"])))
        case "plan_no_videos":
            PlanLook.page.ignoresSafeArea().planPop(isPresented: true, onClose: {}) { _ in PlanNoVideos(onMake: { _ in }) }
        case "batch_empty":
            PlanComposerView(kind: .manyClips, onClose: {}, onCreate: { _ in }, tabBar: { _ in })
        case "batch_add":
            PlanComposerView(kind: .manyClips, onClose: {}, onCreate: { _ in }, sample: [], startPop: .add)
        case "batch_gallery_pop":
            PlanComposerView(kind: .manyClips, onClose: {}, onCreate: { _ in }, sample: [], startPop: .videos)
        case "batch_join":
            PlanComposerView(kind: .manyClips, onClose: {}, onCreate: { _ in }, sample: Self.composerBatch, startPop: .join(nil))
        case "batch_videos":
            PlanComposerView(kind: .manyClips, onClose: {}, onCreate: { _ in }, tabBar: { _ in }, sample: Self.composerBatch)
        case "single_empty":
            PlanComposerView(kind: .oneClip, onClose: {}, onCreate: { _ in })
        case "single_video":
            PlanComposerView(kind: .oneClip, onClose: {}, onCreate: { _ in }, sample: Array(Self.composerBatch.prefix(1)))
        case "batch_cutting":
            SellyCuttingView(stage: CutTracker.Stage(step: 1, title: "", percent: 62), onClose: {},
                             batch: SellyBatch(title: "Selly is cutting 4 videos", line: "Removing mistakes and silences",
                                               note: "2 of 4 ready. We will tell you when all are.",
                                               pictures: [.init(id: "1", image: nil, mark: .ready), .init(id: "2", image: nil, mark: .ready),
                                                          .init(id: "3", image: nil, mark: .working), .init(id: "4", image: nil, mark: .waiting)], onBack: {}))
        case "plan_attention_bulk", "plan_attention_plan":
            PlanAttentionPreview(detailed: screen == "plan_attention_plan")
        case "processing_failed":
            ProcessingContent(
                stage: CutTracker.Stage(step: 6, title: "Structuring your cut", percent: 68),
                fileName: CutName.display("Cut 14 Oct"), thumbnail: nil, failed: true, onClose: {}, onOpenEdits: {}
            )
            .background(CS.wiPage.ignoresSafeArea())
        case "edits_processing":
            EditsProcessingPreview()
        case "promoting_sheet", "promoting_bulk":
            PromotingSheetSample(bulk: screen == "promoting_bulk")
        case "bulk_started":
            ZStack(alignment: .bottom) {
                ProjectsView(initialTab: .ready)
                BulkStartedSheet(count: 4, onGoToEdits: {}, onStay: {})
            }
            .ignoresSafeArea(edges: .bottom)
        case "batch_products", "batch_products_mark":
            ProjectsView(initialTab: .processing, previewMarking: screen == "batch_products_mark").onAppear { Self.sampleBatch() }
        case "edits_scrolled":
            ProjectsView(initialTab: .ready).defaultScrollAnchor(.bottom)
        case "edits_ready":
            ProjectsView(initialTab: .ready)
        case "product_detail":
            ProductDetailPreview()
        case "assign":
            ZStack(alignment: .bottom) {
                ProjectsView(initialTab: .products)
                AssignProductSheet(request: AssignRequest(projectIDs: ["a", "b", "c", "d"],
                                                          suggestion: CatalogSuggestion(brand: "CeraVe", product: "Foaming Cleanser",
                                                                                        category: nil, confidence: 0.8)), onClose: {})
            }
        case "assign_plain":
            ZStack {
                ProjectsView(initialTab: .products)
                AssignProductSheet(request: AssignRequest(projectIDs: ["a"], suggestion: nil, saves: true), onClose: {})
            }
        case "plan_today":
            PlanView(selectTab: { _ in }).task { await Self.samplePlan() }
        case "camera_style":
            // Same layout as the real Record flow (CreateFlowView): all rail buttons incl. Clon, screen-bound.
            GeometryReader { screen in
                ZStack {
                    CreateCameraView(onBack: {}, onUpload: {}, onRecorded: { _ in }, previewMode: true, allowsClone: true)
                        .frame(width: screen.size.width, height: screen.size.height)
                    BottomSheetOverlay(isPresented: .constant(true)) {
                        StyleSheetView(ctaTitle: CreateMode.single.ctaTitle(1)) { _ in }
                    }
                }
                .frame(width: screen.size.width, height: screen.size.height)
            }
            .preferredColorScheme(.dark)
        case "mix_setup":
            MixSetupView(onClose: {}, onStarted: { _ in })
        case "you_stats":
            YouPagesView(start: .stats)
                .task { try? await Task.sleep(nanoseconds: 600_000_000); EditStats.shared.previewSeed(appState.projects) }
        case "you_kit":
            YouPagesView(start: .kit)
        case "you_account", "you_prefs", "you_plan", "you_help":
            YouPagesView(start: ["you_account": YouPage.account, "you_prefs": .preferences, "you_plan": .plan,
                                 "you_help": .help][screen] ?? .account)
        case "ai_consent":
            AIConsentSheet()
        case "ai_details":
            AIConsentSheet().sheet(isPresented: .constant(true)) { AIDetailsView() }
        case "welcome":
            WelcomeView()
        case "edits_products":
            ProjectsView(initialTab: .products)
        // Flow v6 (PO 23 Dec).
        case "cutting", "cutting_upload", "cutting_stalled", "ready":
            SellyCuttingView(
                stage: screen == "cutting" ? .init(step: 3, title: "Cutting your video…", percent: 21)
                    : screen == "ready" ? .init(step: 8, title: "Your cut is ready", percent: 100)
                    : .init(step: 1, title: "Uploading your video", percent: 37),
                uploading: screen == "cutting_upload" || screen == "cutting_stalled",
                stalled: screen == "cutting_stalled" ? "No data sent for 90 seconds. Check your connection." : nil,
                onClose: {})
        case "your_video", "your_video_one", "your_video_many", "your_video_shots":
            YourVideoSample(screen: screen)
        case "flow_gallery":
            gallery(GalleryPreview(durations: Self.durations, mode: .combine, selected: [9, 1, 4, 6], flow: true, broll: [1, 4, 6]))
        case "flow_gallery_one":
            gallery(GalleryPreview(durations: Self.durations, mode: .combine, selected: [9], flow: true))
        case "err_upload_paused":
            ProblemScreen(screenTitle: "Upload paused", heading: "The upload stopped",
                          message: "The connection was lost.\n\nYour video is saved on this iPhone. Try again to continue where it stopped.",
                          primaryTitle: "Try again", primaryAction: {}, secondaryTitle: "Go to Edits", secondaryAction: {})
        case "err_not_started":
            ProblemScreen(screenTitle: "Couldn’t start the cut", heading: "The upload didn’t start",
                          message: "The connection was lost.\n\nCheck your connection and try again. Your video is still here.",
                          primaryTitle: "Try again", primaryAction: {}, secondaryTitle: "Cancel", secondaryAction: {})
        case "err_no_voice":
            ProcessingContent(stage: .init(step: 6, title: "Structuring your cut", percent: 68), fileName: "Cut 14 Oct", thumbnail: nil,
                              failed: true, noSpeech: true, brollProject: "demo", onDelete: {}, onClose: {}, onOpenEdits: {})
                .background(CS.wiPage.ignoresSafeArea())
        case "perm_photos":
            PermissionScreen(kind: .photos, deniedBefore: true, onClose: {}) {}
        case "camera_clone":
            CreateCameraView(onBack: {}, onUpload: {}, onRecorded: { _ in }, previewMode: true, allowsClone: true)
        case "clone_start":
            CloneStartView(onClose: {}, onStart: {})
        case "create_probe":
            CreateProbe()
        case "app_probe":
            AppProbe()
        case "editor_probe":
            EditorProbe()
        case "perf_probe":
            PerfProbeScreen()
        case "editor_v4_base":
            SampleEditor(state: EditorPreviewState())
        case "voiceover_gallery":
            GalleryPickerView(onCancel: {}, onCreate: { _, _, _, _ in }, preview: GalleryPreview(durations: Self.durations, mode: .combine, selected: [0, 2, 4, 7]),
                              pickTitle: VoiceoverMath.nextTitle, allowedModes: [.combine], onOpenMany: { _, _ in .opened }, heading: "Voiceover")
        case "voiceover_editor", "voiceover_short", "voiceover_match", "voiceover_matching":
            let _ = (VoiceoverProjects.sample = true)
            let _ = VoiceoverMatcher.shared.sample(available: screen != "voiceover_editor", working: screen == "voiceover_matching")
            SampleEditor(state: EditorPreviewState(), voiceSeconds: ["voiceover_short": 45.6, "voiceover_match": 30, "voiceover_matching": 30][screen])
        case "voiceover_source":
            let _ = (VoiceoverProjects.sample = true)
            SampleEditor(state: EditorPreviewState(sheet: .voiceSource))
        case "editor_v4_caption_edit":
            SampleEditor(state: EditorPreviewState(panel: .captions("c1")), preset: "highlight_green")
        case "editor_v4_vo_record":
            SampleEditor(state: EditorPreviewState(panel: .voiceRecord))
        case "editor_v4_vo_review":
            SampleEditor(state: EditorPreviewState(panel: .voiceReview))
        case "editor_v4_cap_highlight":
            SampleEditor(state: EditorPreviewState(panel: .captions(nil)), preset: "highlight_green")
        case "editor_v4_cap_box":
            SampleEditor(state: EditorPreviewState(panel: .captions(nil)), preset: "box")
        case "editor_v4_cap_fonts":
            SampleEditor(state: EditorPreviewState(panel: .captions(nil)), preset: "classic", font: "bebas_neue")
        case "editor_v4_overlay_gallery":
            SampleEditor(state: EditorPreviewState(sheet: .overlay))
        case "editor_v4_video_overlay":
            SampleEditor(state: EditorPreviewState(), videoOverlay: true)
        case "editor_v4_heavy", "editor_v4_heavy_pushed":
            // 22 Dec: an edit like the one where the tools stopped answering -- sound off, four extracted sounds on top of
            // each other, a fifth still uploading, a silent video over it, many parts and keyframes; "_pushed" opens it
            // the way Edits does (pushed, and shown while the push is still moving).
            SampleEditor(state: EditorPreviewState(), heavy: true, pushed: screen.hasSuffix("_pushed"))
        case "editor_v4_overlay_selected":
            SampleEditor(state: EditorPreviewState(selection: .overlay("m1", isText: false)), overlays: true)
        case "editor_v4_text_selected":
            SampleEditor(state: EditorPreviewState(selection: .overlay("t1", isText: true)), overlays: true)
        case "editor_v4_toast":
            SampleEditor(state: EditorPreviewState(toast: .message("Tap ◇ to keep this framing")))
        case "editor_v4_toast_undo":
            SampleEditor(state: EditorPreviewState(toast: .message("Clip duplicated · tap ↶ to undo", undo: true)), overlays: true)
        case "editor_v4_mic":
            SampleEditor(state: EditorPreviewState(panel: .micPermission), overlays: true)
        case "editor_v4_style":
            SampleEditor(state: EditorPreviewState(panel: .style))
        case "editor_v4_vo_track":
            SampleEditor(state: EditorPreviewState(), voice: true)
        case "editor_v4_vo_selected":
            SampleEditor(state: EditorPreviewState(selection: .voiceOver("vo1")), voice: true)
        case "editor_v4_sel_video":
            SampleEditor(state: EditorPreviewState(selection: .video("c2")))
        case "camera":
            CreateCameraView(onBack: {}, onUpload: {}, onRecorded: { _ in }, previewMode: true)
        case "camera_script":
            // 3 Dec (PO): Script on -- the rail stays under the script frame and the record button stays on screen.
            CreateCameraView(onBack: {}, onUpload: {}, onRecorded: { _ in }, previewMode: true)
                .onAppear {
                    let store = TeleprompterStore.shared
                    store.setScript("This serum changed my skin in one week.\nTwo drops every morning.\nTap the orange cart below.", for: store.key)
                    store.isOn = true
                }
        case "camera_mix":
            CreateCameraView(onBack: {}, onUpload: {}, onRecorded: { _ in }, previewMode: true,
                             scriptContext: TeleprompterContext(productLabel: "Electrolytes · Raspberry", mixSection: "Hook",
                                                                mixParts: ["Hook", "Body", "Benefit", "CTA"], mixPartIndex: 0, mixClipNumber: 3))
        case "gallery_single":
            gallery(GalleryPreview(durations: Self.durations, mode: .single, selected: [2]))
        case "gallery_bulk":
            gallery(GalleryPreview(durations: Self.durations, mode: .bulk, selected: [0, 2, 4, 7]))
        case "gallery_combine":
            gallery(GalleryPreview(durations: Self.durations, mode: .combine, selected: [0, 2, 4, 7]))
        case "style":
            gallery(GalleryPreview(durations: Self.durations, mode: .single, selected: [2], showStyle: true))
        case "gallery_access":
            gallery(GalleryPreview(durations: Self.durations, mode: .single, selected: [], showLimitedCard: true))
        case "perm_camera":
            PermissionScreen(kind: .camera) {}
        case "perm_mic":
            PermissionScreen(kind: .microphone) {}
        case "edits", "edits_empty":
            ProjectsView()
        case "you":
            YouView(selectTab: { _ in })
        case "home_night":
            let _ = (HomeV3View.fixedSky = .night)
            HomeV2View(onUpload: { _ in }, onRecord: {}, onOpenProject: { _ in }, selectTab: { _ in })
        case "home_v2":
            HomeV2View(onUpload: { _ in }, onRecord: {}, onOpenProject: { _ in }, selectTab: { _ in })
        case "tools":
            AllToolsView(selectTab: { _ in })
        case "batch_gallery":
            GalleryPickerView(onCancel: {}, onCreate: { _, _, _, _ in },
                              preview: GalleryPreview(durations: Self.durations, mode: .bulk, selected: [0, 2, 4, 7]), allowedModes: [.bulk], minPick: 2, allowsBroll: false)
        case "selly_editor_gallery":
            GalleryPickerView(onCancel: {}, onCreate: { _, _, _, _ in }, preview: GalleryPreview(durations: Self.durations, mode: .single, selected: []),
                              pickTitle: { _ in "Selly Editor" }, onQuick: { _, _ in .opened })
        case "home_v3_sheet":
            HomeV2View(onUpload: { _ in }, onRecord: {}, onOpenProject: { _ in }, selectTab: { _ in }, newVideoOpen: true)
        case "create_menu":
            CreateWithMenu(selected: .create) { _ in }
        case "match":
            MatchChatView(selectTab: { _ in })
        case "split_start":
            SplitStartView(layout: .constant(.twoSide), onClose: {}, onStart: {})
        case "green_screen":
            GreenScreenCameraView(onClose: {}, onDone: { _, _ in }, previewMode: true)
        case "product_questions":
            ProductQuestionsSheet(onDone: { _ in }, product: KitProduct(name: "Glow Serum", price: "$29", benefit: "Hidrata e ilumina"))
        case "match_old":
            MatchComingSoonView(selectTab: { _ in })
        case "mix_progress", "mix_results":
            MixProgressView(mixID: "preview_mix", onLeave: {})
                .onAppear { MixCenter.shared.previewSeed(ready: screen == "mix_results" ? 8 : 3) }
        case "splash":
            SplashCartView()
        case "plan":
            PlanView(selectTab: { _ in })
        case "shop_boards":
            ShopBoardsTabView(selectTab: { _ in })
        case "shop_your_board":
            ShopBoardScreen(model: Self.sampleShopBoard, onBack: {}, onTitle: {}, onBackground: {}, onNext: {})
        // Title & design + Background › Cut (Figma T1 – T5, 18 Nov).
        case "shop_title_layout", "shop_title_letters", "shop_title_add":
            let tab = ["shop_title_layout": 1, "shop_title_letters": 2, "shop_title_add": 3][screen] ?? 1
            ZStack {
                ShopBoardScreen(model: Self.sampleShopBoard, onBack: {}, onTitle: {}, onBackground: {}, onNext: {})
                BottomSheetOverlay(isPresented: .constant(true)) {
                    ShopTitleDesignSheet(model: Self.sampleShopBoard, onDone: {}, startTab: tab)
                }
            }
        case "shop_bg_cut":
            ZStack {
                ShopBoardScreen(model: Self.sampleShopBoard, onBack: {}, onTitle: {}, onBackground: {}, onNext: {})
                BottomSheetOverlay(isPresented: .constant(true)) {
                    ShopBackgroundSheet(model: Self.sampleShopBoard, onDone: {}, startTab: .cut)
                }
            }
        // The real flow on Your board (sample products), for the Title & design probe (19 Nov).
        case "shop_flow":
            ShopBoardFlowView(saved: Self.sampleShopBoard, onClose: {})
        // Add products, option A (Figma S2-A / S2-A0, 19 Nov).
        case "shop_add_products":
            ShopAddProductsView(model: Self.sampleShopBoard, onBack: {}, onShape: { _ in }, onNext: {})
        case "shop_add_products_empty":
            ShopAddProductsView(model: ShopBoardModel(), onBack: {}, onShape: { _ in }, onNext: {})
        case "shop_board_designed":
            ShopBoardScreen(model: Self.designedShopBoard, onBack: {}, onTitle: {}, onBackground: {}, onNext: {})
        case "plan_built":
            PlanView(selectTab: { _ in }).task { await Self.samplePlan() }
        case "err_unsupported":
            CreateProblemView(problem: .unsupportedMedia, onBack: {}, onShowFormats: {})
        case "err_too_large":
            CreateProblemView(problem: .tooLarge(detail: "2:31 • 1.4 GB / 1 GB limit", sizeText: "1.4 GB"), onBack: {})
        case "err_too_long":
            CreateProblemView(problem: .tooLong(detail: "12:18"), onBack: {})
        case "err_clip_limit":
            CreateProblemView(problem: .clipLimit, onBack: {})
        case "err_could_not_add":
            CreateProblemView(problem: .couldNotAdd, onBack: {})
        case "err_formats":
            CreateProblemView(problem: .supportedFormats, onBack: {})
        default:
            Text("Unknown screen \(screen)").foregroundStyle(.white)
        }
    }

    /// A board with five coloured sample products (no photos needed) for "Your board" screenshots.
    @MainActor static let sampleShopBoard: ShopBoardModel = {
        let model = ShopBoardModel()
        let colors: [(UIColor, CGSize, ShopItemKind)] = [
            (UIColor(red: 0.55, green: 0.70, blue: 0.89, alpha: 1), CGSize(width: 300, height: 340), .top),
            (UIColor(red: 0.55, green: 0.56, blue: 0.58, alpha: 1), CGSize(width: 340, height: 290), .clothing),
            (UIColor(red: 0.12, green: 0.16, blue: 0.29, alpha: 1), CGSize(width: 160, height: 360), .bottom),
            (UIColor(red: 0.15, green: 0.15, blue: 0.20, alpha: 1), CGSize(width: 300, height: 260), .bag),
            (UIColor(red: 0.92, green: 0.92, blue: 0.90, alpha: 1), CGSize(width: 320, height: 150), .shoes),
        ]
        model.items = colors.map { color, size, kind in
            let image = UIGraphicsImageRenderer(size: size).image { ctx in
                color.setFill()
                UIBezierPath(roundedRect: CGRect(origin: .zero, size: size).insetBy(dx: 10, dy: 10), cornerRadius: 40).fill()
            }
            return ShopItem(source: .photos, cutout: image.cgImage, kind: kind)
        }
        model.bigTitle = "HOLIDAY"
        model.scriptLine = "look for less"
        return model
    }()

    /// Figma T5 (3084:376): the sample board made only with the new free tools (Script inside, Double frame, a label
    /// with its arrow, sparkles, a product past the edge).
    @MainActor static let designedShopBoard: ShopBoardModel = {
        let model = ShopBoardModel()
        model.items = sampleShopBoard.items.map { ShopItem(source: .photos, cutout: $0.cutout, kind: $0.kind) }
        model.bigTitle = "THE EDIT"
        model.scriptLine = "Fall"
        model.titleLayout = .scriptInside
        model.style.pick(.color(ShopRGB(hex: 0x8B7D6E)))
        model.style.pickTitleColor(ShopRGB(hex: 0xF4EFE8))
        model.cut = .doubleFrame
        model.cutColor = ShopRGB(hex: 0xF4EFE8)
        let label = model.addDecor(.label)
        model.setText("Wide leg fit", for: label)
        model.adjusts[label] = ShopAdjust(offset: CGSize(width: 110, height: 40))
        model.addColor = ShopRGB(hex: 0xE7D3A4)
        let sparkle = model.addDecor(.sparkle)
        model.adjusts[sparkle] = ShopAdjust(offset: CGSize(width: -140, height: -250), scale: 0.6)
        model.selectedDecor = nil
        return model
    }()

    /// The first product of the in-memory catalog (-CutSellCatalogMock).
    private static var mockProductID: String { CatalogStore.shared.allProducts.first?.product.productID ?? "prod_cerave_hydrating" }

    private func gallery(_ preview: GalleryPreview) -> some View {
        GalleryPickerView(onCancel: {}, onCreate: { _, _, _, _ in }, preview: preview)
    }

    /// Today two videos, tomorrow one, two days later one (and one that was not posted yesterday).
    @MainActor private static func samplePlan(missed: Bool = false) async {
        let store = PlanWeekStore.shared, today = PlanDay.iso.string(from: Date())
        _ = store.plannable(projects: sampleProjects, catalog: CatalogStore.shared)
        var items: [(projectID: String, date: String, time: String)] = [
            ("sample-0", today, "09:00"), ("sample-2", today, "19:00"), ("sample-3", PlanDates.adding(1, to: today), "12:30"),
            ("sample-5", PlanDates.adding(3, to: today), "09:00")]
        if missed { items.append(("sample-6", PlanDates.adding(-1, to: today), "19:00")) }
        try? await store.schedule(items, times: PlanRules.usual, days: Array(0..<7), start: today, session: nil)
    }

    private static let composerBatch: [BatchEntry] = {
        func clip(_ n: Int, _ seconds: Double) -> YourClip { YourClip(id: "b\(n)", source: .sample(n), isBroll: false, duration: seconds) }
        return [BatchEntry(clips: [clip(0, 16)], product: .init(productID: "p1", brand: "Bloom", product: "Sparkling Energy")),
                BatchEntry(clips: [clip(1, 8)], product: .init(productID: "p2", brand: "Home", product: "Christmas Tree")),
                BatchEntry(clips: [clip(2, 20)]), BatchEntry(clips: [clip(3, 17), clip(4, 15), clip(5, 10)])]
    }()

    private static let sampleProjects: [Project] = (0..<15).map { index in
        Project(
            projectID: "sample-\(index)",
            userID: "sample",
            title: "Sample edit \(index + 1)",
            state: index % 3 == 1 ? "draft" : "draft_ready",
            latestJobID: nil,
            sourceCount: 1,
            updatedAt: nil,
            // Spread over the last weeks (Your results: this week, this month, lifetime).
            createdAt: PlanDay.iso.string(from: Calendar.current.date(byAdding: .day, value: -index * 3, to: Date()) ?? Date()) + "T12:00:00+00:00"
        )
    }
}

/// Product detail (Figma 1213:191) on the in-memory catalog (-CutSellCatalogMock).
private struct ProductDetailPreview: View {
    @EnvironmentObject private var appState: AppState
    @State private var id: String?
    var body: some View {
        NavigationStack {
            if let id { ProductDetailView(route: ProductRoute(productID: id)) } else { CS.wiPage }
        }
        .task {
            await CatalogStore.shared.refresh(session: nil, projects: appState.projects)
            id = CatalogStore.shared.allProducts.first?.product.productID
        }
    }
}

/// Figma 1259:3101 / 1259:3199: the Export sheet (WHERE TO?), "Saved to Photos", and the scheduling sheet, which goes on
/// to This week when "Schedule" is tapped (the probe walks it).
private struct ExportPreview: View {
    let screen: String
    @StateObject private var holder = SampleEditorHolder()
    @StateObject private var exporter = DeviceExport()
    @State private var settings = ExportSettings()
    @State private var scheduled = false
    @ObservedObject private var router = AppRouter.shared

    var body: some View {
        ZStack {
            CS.wiPage.ignoresSafeArea()
            if scheduled {
                PlanView(selectTab: { _ in })
            } else if let model = holder.model {
                ExportSettingsView(model: model, exporter: exporter, settings: $settings, projectID: "sample", session: nil,
                                   onServerExport: {},
                                   previewDestination: screen == "export_schedule" ? .plan : .photos)
                    .onAppear { if screen != "export_where" { exporter.previewDone() } }
                    .onChange(of: router.pending) { _, value in if value == .thisWeek { router.pending = nil; scheduled = true } }
            }
        }
        .onAppear { holder.build(preset: "classic", font: "montserrat", overlays: false) }
    }
}

/// Figma 1233:3199 "Export failed" (stopped while encoding at 72 %).
private struct ExportFailedPreview: View {
    @StateObject private var exporter = DeviceExport()
    var body: some View {
        ExportFailedView(exporter: exporter, onBack: {}, onTryAgain: {}, onChangeSettings: {}, onServerExport: {})
            .onAppear { exporter.previewFailed(step: 1, progress: 0.72) }
    }
}

/// Figma 1233:3243 (Bulk) and 1233:3354 (Plan, with the counts line): a Bulk send where one video failed.
private struct PlanAttentionPreview: View {
    let detailed: Bool
    private var rows: [ProcessingQueue.Row] {
        [("1", 42.0, ProcessingQueue.State.ready), ("2", 33, .ready), ("3", 51, detailed ? .processing(40) : .ready),
         ("4", 26, .failed("The cut needs another try"))].map { id, duration, state in
            .init(id: id, itemID: nil, projectID: nil, name: "cutsell0100190284\(Int(id)! + 7).mp4", duration: duration,
                  thumbnail: nil, state: state, group: "g")
        }
    }
    var body: some View {
        ZStack {
            CS.wiPage.ignoresSafeArea()
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    WIHeader { EmptyView() }
                    WIScreenTitle(title: "Plan", subtitle: "Plan needs attention").padding(.top, 2)
                    NeedsAttentionSection(summary: detailed ? NeedsAttentionSummary(ready: 8, active: 1, queued: 0, failed: 1)
                                                            : NeedsAttentionSummary(ready: 9, active: 0, queued: 0, failed: 1),
                                          rows: rows, onRetry: { _ in })
                        .padding(.top, 16)
                }
                .padding(.horizontal, 20)
            }
        }
        .wiStatusBarCover()
        .safeAreaInset(edge: .bottom) { CSTabBar(current: .plan, select: { _ in }) }
    }
}

/// White Indigo · Edits › Processing (Figma 1177:2) with sample rows: processing, queued, failed (no network).
private struct EditsProcessingPreview: View {
    @State private var tab: EditsTab = .processing
    private let rows: [ProcessingQueue.Row] = [
        .init(id: "1", itemID: nil, projectID: nil, name: "Cut 14 Oct", duration: 33, thumbnail: nil, state: .processing(68)),
        .init(id: "2", itemID: nil, projectID: nil, name: "Cut 14 Oct (2)", duration: 51, thumbnail: nil, state: .queued),
        .init(id: "3", itemID: nil, projectID: nil, name: "Product clip 14 Oct", duration: 12, thumbnail: nil,
              state: .failed(ProcessingQueue.noSpeech)),
        .init(id: "4", itemID: nil, projectID: nil, name: "A very long name for this cut of the day", duration: 26,
              thumbnail: nil, state: .failed("Failed")),
    ]

    var body: some View {
        ZStack {
            CS.wiPage.ignoresSafeArea()
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    WIHeader { WIHeaderIcon(image: "WISearch"); WIHeaderIcon(image: "WIMore") }
                    WIScreenTitle(title: "Edits", subtitle: "Cuts being edited now. You can leave the app.").padding(.top, 2)
                    WISegmented(items: [.init(id: EditsTab.processing, title: "Processing", count: 3),
                                        .init(id: .ready, title: "Ready", count: 28), .init(id: .products, title: "Products"),
                                        .init(id: .drafts, title: "Drafts", count: 12)], selection: $tab)
                        .padding(.top, 13)
                    WISectionTitle(title: "In order", note: "Each one moves to Ready when it’s done").padding(.top, 20)
                    VStack(spacing: 8) {
                        ForEach(Array(rows.enumerated()), id: \.element.id) { index, row in QueueRowView(order: index + 1, row: row) }
                    }
                    .padding(.top, 12)
                    WINote(title: "You can close the app", text: "Editing keeps going on our servers. We’ll notify you as each cut is ready.")
                        .padding(.top, 16)
                }
                .padding(.horizontal, 20)
            }
        }
        .safeAreaInset(edge: .bottom) { CSTabBar(current: .edits, select: { _ in }) }
    }
}

/// Build 19 probe (Debug): the real Create flow (gallery → style → AI notice → upload → processing
/// → editor) signed in with the probe's throwaway session, against the live server.
private struct CreateProbe: View {
    @EnvironmentObject private var appState: AppState
    @State private var ready = false

    var body: some View {
        Group {
            if ready {
                CreateFlowView(selectTab: { _ in })
            } else {
                ProgressView("Probe…")
            }
        }
        .task {
            let env = ProcessInfo.processInfo.environment
            guard let token = env["CUTSELL_PROBE_TOKEN"], let user = env["CUTSELL_PROBE_USER"],
                  let api = env["CUTSELL_PROBE_API"] else { return }
            UserDefaults.standard.set(api, forKey: "cutsell.api.baseURL")
            let session = CutSellSession(userID: user, accessToken: token)
            await APIClient.shared.setSession(session)
            appState.session = session
            ready = true
        }
    }
}

/// CI only (Debug): the whole app (all four tabs) with the probe's session, and the same start-up
/// steps as a real launch (uploads to finish or resume). Build 24 probe.
private struct AppProbe: View {
    @EnvironmentObject private var appState: AppState
    @State private var ready = false

    @ObservedObject private var language = L10n.shared

    var body: some View {
        Group {
            if ready { MainTabView(initialTab: L10n.takeReopenTab() ?? .create).id(language.code) } else { ProgressView("Probe…") }
        }
        .task {
            let env = ProcessInfo.processInfo.environment
            guard let token = env["CUTSELL_PROBE_TOKEN"], let user = env["CUTSELL_PROBE_USER"],
                  let api = env["CUTSELL_PROBE_API"] else { return }
            UserDefaults.standard.set(api, forKey: "cutsell.api.baseURL")
            let session = CutSellSession(userID: user, accessToken: token)
            await APIClient.shared.setSession(session)
            appState.session = session
            try? await appState.refreshProjects()
            ready = true
            if await PendingUploadFinisher.run(session: session, reason: "launch", resumeUpload: { record in
                await ResumeRunner.resume(record, appState: appState)
            }) > 0 {
                try? await appState.refreshProjects()
            }
        }
    }
}

/// CI only (Debug): opens the real editor on a real cut, to prove the draft loads.
/// The session comes from environment variables set by the workflow (never in arguments or logs).
private struct EditorProbe: View {
    @EnvironmentObject private var appState: AppState
    @State private var project: Project?

    var body: some View {
        NavigationStack {
            if let project {
                DraftEditorView(project: project)
            } else {
                ProgressView("Probe…")
            }
        }
        .task {
            let env = ProcessInfo.processInfo.environment
            guard let token = env["CUTSELL_PROBE_TOKEN"], let user = env["CUTSELL_PROBE_USER"],
                  let projectID = env["CUTSELL_PROBE_PROJECT"], let api = env["CUTSELL_PROBE_API"] else { return }
            UserDefaults.standard.set(api, forKey: "cutsell.api.baseURL")
            let session = CutSellSession(userID: user, accessToken: token)
            await APIClient.shared.setSession(session)
            appState.session = session
            project = Project(projectID: projectID, userID: user, title: "Editor probe", state: "draft_ready",
                              latestJobID: nil, sourceCount: 1, updatedAt: nil)
        }
    }
}

/// Editor v4 with a sample cut (no server): 5 clips with captions, a voice-over, optional overlays.
private struct SampleEditor: View {
    let state: EditorPreviewState
    var preset = "classic"
    var font = "montserrat"
    var overlays = false
    var voice = false
    /// PO 20 Nov (Figma 14c): a drawn picture as an overlay, to see it on the timeline (photo/video use the same block).
    var videoOverlay = false
    var heavy = false
    var pushed = false
    /// Voiceover: a voice this long from 0:00 (nil = none).
    var voiceSeconds: Double? = nil
    @StateObject private var holder = SampleEditorHolder()
    @State private var path: [String] = []

    var body: some View {
        NavigationStack(path: $path) {
            if pushed {
                Button("Open") { path = ["cut"] }.accessibilityIdentifier("openHeavy")
                    .navigationDestination(for: String.self) { _ in
                        Group {
                            if let model = holder.model {
                                EditorV4View(model: model, project: holder.project, previewState: nil, parts: holder.parts).id(holder.redraws)
                            } else {
                                ProgressView()
                            }
                        }
                        .toolbar(.hidden, for: .navigationBar)
                        .task {
                            try? await Task.sleep(nanoseconds: 150_000_000)
                            build()
                        }
                    }
            } else if let model = holder.model {
                EditorV4View(model: model, project: holder.project, previewState: state, parts: holder.parts).id(holder.redraws)
            }
        }
        .onAppear { if !pushed { build() } }
    }

    private func build() {
        holder.build(preset: preset, font: font, overlays: overlays, voice: voice,
                     pictureURL: videoOverlay || heavy ? Self.samplePicture() : nil, heavy: heavy, voiceSeconds: voiceSeconds)
    }

    /// A drawn picture (no user media) written to a file, used as the overlay's picture on the timeline.
    private static func samplePicture() -> URL? {
        let size = CGSize(width: 360, height: 640)
        let image = UIGraphicsImageRenderer(size: size).image { ctx in
            let colors = [UIColor(red: 0.95, green: 0.55, blue: 0.25, alpha: 1).cgColor,
                          UIColor(red: 0.35, green: 0.2, blue: 0.75, alpha: 1).cgColor] as CFArray
            if let gradient = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: [0, 1]) {
                ctx.cgContext.drawLinearGradient(gradient, start: .zero, end: CGPoint(x: size.width, y: size.height), options: [])
            }
            UIColor.white.setFill()
            UIBezierPath(ovalIn: CGRect(x: 110, y: 250, width: 140, height: 140)).fill()
        }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("sample-overlay.png")
        guard let data = image.pngData(), (try? data.write(to: url)) != nil else { return nil }
        return url
    }
}

@MainActor
private final class SampleEditorHolder: ObservableObject {
    lazy var parts: EditorParts = {
        let parts = EditorParts()
        parts.onStuck = { [weak self] in self?.redraws += 1 }
        return parts
    }()
    @Published private(set) var redraws = 0
    @Published var model: DraftEditorViewModel?
    let project = Project(projectID: "sample", userID: "sample", title: "Untitled Cut", state: "draft_ready",
                          latestJobID: nil, sourceCount: 1, updatedAt: nil, createdAt: "2026-10-13T08:00:00+00:00")

    func build(preset: String, font: String, overlays: Bool, voice: Bool = false, pictureURL: URL? = nil, heavy: Bool = false, voiceSeconds: Double? = nil) {
        guard model == nil else { return }
        let model = DraftEditorViewModel(project: project, session: CutSellSession(userID: "sample", accessToken: "sample"))
        let clips: [JSONValue] = [
            (0.0, 6.2, "This deal saves you money every week"), (6.2, 13.9, "Every time I walk into the store"),
            (13.9, 22.9, "It smells amazing and lasts all day"), (22.9, 31.2, "I didn't want to spend, but I bought it"),
            (31.2, 38.0, "Grab yours today"),
        ].enumerated().map { index, item in
            .object(["clip_id": .string("c\(index + 1)"), "source_asset_id": .string("s1"),
                     "start": .number(item.0), "end": .number(item.1), "caption_text": .string(item.2)])
        }
        var object: [String: JSONValue] = [
            "selected": .array(clips),
            "captions_enabled": .bool(true),
            "caption_preset": .string(preset),
            "caption_font": .string(font),
            "text_overlays": .array([]),
            "media_overlays": .array([]),
        ]
        if overlays {
            object["text_overlays"] = .array([.object(["overlay_id": .string("t1"), "text": .string("50% OFF 🔥"),
                                                       "start": .number(0), "end": .number(12)])])
            object["media_overlays"] = .array([.object(["overlay_id": .string("m1"), "kind": .string("photo"),
                                                        "x": .number(0.5), "y": .number(0.3), "width": .number(0.55),
                                                        "start": .number(0), "end": .number(30)])])
        }
        if let pictureURL {
            object["media_overlays"] = .array([.object(["overlay_id": .string("p1"), "kind": .string("photo"),
                                                        "uri": .string("s3://sample/overlay.png"),
                                                        "preview_url": .string(pictureURL.absoluteString),
                                                        "x": .number(0.5), "y": .number(0.4), "width": .number(0.5),
                                                        "start": .number(0.5), "end": .number(6)])])
        }
        if voice {
            object["audio_clips"] = .array([.object(["audio_id": .string("vo1"), "kind": .string("voice"), "asset_id": .string("a1"),
                                                     "start": .number(0.4), "source_in": .number(0), "source_out": .number(8)])])
        }
        if let voiceSeconds {
            object["audio_clips"] = .array([.object(["audio_id": .string("vo1"), "kind": .string("voice"), "asset_id": .string("a1"),
                                                     "start": .number(0), "source_in": .number(0), "source_out": .number(voiceSeconds)])])
        }
        if heavy {
            func key(_ i: Int, _ t: Double, _ scale: Double, ai: Bool) -> JSONValue {
                .object(["keyframe_id": .string("k\(i)"), "target": .string("video"), "source_asset_id": .string("s1"),
                         "source_time": .number(t), "scale": .number(scale), "origin": .string(ai ? "ai" : "user")])
            }
            var many = clips
            for copy in 1...2 {
                many += clips.map { clip in
                    var o = clip.objectValue ?? [:]
                    o["clip_id"] = .string("\(o["clip_id"]?.stringValue ?? "c")-copy\(copy)")
                    return .object(o)
                }
            }
            object["selected"] = .array(many)
            object["video_volume"] = .number(0)
            object["audio_clips"] = .array((1...4).map { i in
                .object(["audio_id": .string("ac_\(i)"), "kind": .string("music"), "asset_id": .string("a\(i)"),
                         "start": .number(i == 2 ? 2.7 : 0), "source_in": .number(0), "source_out": .number(12)])
            })
            object["keyframes"] = .array((0..<14).map { key($0, Double($0) * 2.4 + 0.3, $0.isMultiple(of: 2) ? 1 : 1.18, ai: $0 > 3) })
            Task { @MainActor [weak model] in
                // Fails (there is no server here) and tries again, like an upload with a bad signal.
                if let tone = EditorV4View.sampleTone() { _ = await model?.addRecordedVoiceOver(fileURL: tone, at: 0, music: true) }
            }
        }
        if MixSelfTest.enabled {
            // A generated 38 s tone movie as the cut's source (no user media), so the preview has real sound.
            let draft = JSONValue.object(object)
            Task { @MainActor in
                let url: URL
                do { url = try await MixSelfTest.makeMovie(seconds: 38) } catch {
                    MixSelfTest.problem = "movie: \(error)"
                    model.snapshot = DraftSnapshot(projectID: "sample", userID: "sample", revision: 1, draft: draft, sources: [])
                    self.model = model
                    return
                }
                model.snapshot = DraftSnapshot(projectID: "sample", userID: "sample", revision: 1, draft: draft,
                                               sources: [.object(["source_asset_id": .string("s1"),
                                                                  "playback_url": .string(url.absoluteString)])])
                model.playheadTime = 0
                self.model = model
            }
            return
        }
        model.snapshot = DraftSnapshot(projectID: "sample", userID: "sample", revision: 1, draft: .object(object), sources: [])
        model.setPreviewComposition(TimelineComposition(
            contractVersion: 1, baseEditIdentity: "sample", timelineDurationSec: 38, timelineRevisionIdentity: "r1",
            brollPlacements: [],
            voiceOverPlacements: [VoiceOverPlacement(placementID: "v1", assetID: "a1", timelineStartSec: 3, timelineEndSec: 11,
                                                     sourceInSec: 0, sourceOutSec: 8, transcriptReference: nil)]
        ))
        model.playheadTime = 0
        self.model = model
    }
}
#endif


/// "Your video" with sample clips: 1 talking + 3 B-roll, one clip, or 14 shots.
private struct YourVideoSample: View {
    let screen: String
    @State private var clips: [YourClip] = []
    @State private var keep = true

    var body: some View {
        Group {
            if screen == "your_video_shots" {
                YourShotsSheet(shots: $clips, keepOrder: $keep, onDone: {})
            } else {
                YourVideoView(clips: $clips, keepOrder: $keep, corner: screen == "your_video_one" ? .retake : .add,
                              onBack: {}, onCorner: {}, onCreate: { _ in })
            }
        }
        .onAppear {
            let count = ["your_video": 4, "your_video_one": 1, "your_video_many": 15, "your_video_shots": 14][screen] ?? 4
            clips = (0..<count).map {
                YourClip(id: "s\($0)", source: .sample($0), isBroll: screen == "your_video_shots" || $0 > 0, keepsSound: $0 == 2, duration: [10, 7, 2, 6][$0 % 4])
            }
        }
    }
}

/// The promoting sheet over Home; closing it (tap outside or pull down, PO 21 Nov) really hides it.
private struct PromotingSheetSample: View {
    let bulk: Bool
    @State private var open = true
    var body: some View {
        ZStack {
            HomeHubView(onUpload: { _ in }, onRecord: {}, onOpenProject: { _ in }, selectTab: { _ in })
            if open {
                PromotingSheet(purpose: bulk ? .upload(.bulk) : .upload(.single), onContinue: { _ in },
                               onClose: { open = false })
            }
        }
    }
}
