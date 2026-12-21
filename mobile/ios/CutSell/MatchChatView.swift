import Photos
import PhotosUI
import Speech
import SwiftUI
import AVFoundation

/// Match v2 (PO 5 Dec 2026, Figma "📱 Diseño nuevo · 2 dic" §11, frames 3181:75, 3181:94, 3182:141, 3182:177):
/// a chat with Selly, like Claude on the phone. "Hi, I'm Selly · What's on your mind?"; attach your video (and a
/// reference), type or hold to talk, send. Selly cuts the video (the normal Clean Cut), then applies what was
/// written through the Advanced edit catalogue (POST /v1/match/requests). The answer says what was done, what
/// was not and why; follow-up requests go to the same video. Copying a reference is block 2: Selly says so.
@MainActor
final class MatchChat: ObservableObject {
    enum Step: Int { case cut = 0, reference, graphics, style }

    struct Answer: Equatable {
        var done: [String] = []
        var notDone: [String] = []
        var cannot: [String] = []
        var question: String?
        /// Block 2 (copy a reference): what was copied from its style, and what could not be.
        var copied: [String] = []
        var notCopied: [String] = []
    }

    enum Message: Identifiable, Equatable {
        case user(id: UUID, text: String, video: String?, reference: String?)
        case selly(id: UUID, text: String)
        case result(id: UUID, answer: Answer)
        var id: UUID {
            switch self {
            case .user(let id, _, _, _), .selly(let id, _), .result(let id, _): return id
            }
        }
    }

    @Published var video: LocalVideo?
    @Published var videoThumb: UIImage?
    /// Figma 3236:121 (PO 12 Dec): before the first cut she adds her talking videos and her B-roll; each tile has
    /// its tag (tap to change). One project goes to the cut: the talking videos joined + the B-roll on top, placed
    /// by the B-roll engine over the phrase it matches (broll_overlay.py).
    @Published var items: [MatchItem] = []
    @Published var reference: LocalVideo?
    @Published var referenceThumb: UIImage?
    @Published var text = ""
    @Published var messages: [Message] = []
    @Published var working: (step: Step, percent: Int, label: String)?
    @Published var projectID: String?
    /// Figma 3186:75: "I use this video only as a style reference" (required to send a reference).
    @Published var referenceConsent = false
    @Published var savedStyle = false
    /// Build 132 (PO on 131: "no adjunta otro video en referencia ni manda nada"): copying a video out of Photos
    /// (iCloud, 4K) can take a while and failed silently; the chip now shows at once with its progress, and a
    /// failure says so. Send is never a dead button: with nothing to send it says what is missing.
    @Published var loadingVideo: Int?
    @Published var loadingReference: Int?
    @Published var notice: String?
    /// 7 Dec (PO, Figma 3202:303): a 2nd video attached after the first was cut was silently ignored. Now she is
    /// asked: edit the new one (a new chat) or add it to the video she is editing (as B-roll).
    @Published var askSecondVideo = false
    /// "Add it to my video": goes with the next request (uploaded to this project, offered as her media).
    @Published var addedVideo: LocalVideo?
    /// Auto-anuncio (6 Dec): Selly's 3 questions about the product (key in Mi kit, name to start with).
    @Published var askProduct: AskedProduct?
    private var adProduct: KitProduct?
    private var sentBroll = false
    private var productAsked = false

    struct AskedProduct: Identifiable {
        let key: String
        let start: KitProduct
        var id: String { key }
    }

    let submitter = CutSubmitter()

    var started: Bool { !messages.isEmpty }
    var canSend: Bool {
        working == nil && loadingVideo == nil && loadingReference == nil && (reference == nil || referenceConsent)
            && (projectID != nil || MatchSources.hasTalking(items))
            && (!text.trimmingCharacters(in: .whitespaces).isEmpty || projectID == nil || addedVideo != nil)
    }

    /// Why Send cannot go yet (shown above the box when it is tapped anyway).
    var sendHint: String {
        if working != nil { return "I'm still on it, one moment." }
        if loadingVideo != nil || loadingReference != nil { return "Still getting your video from Photos…" }
        if projectID == nil && items.isEmpty { return "Add your video with + first." }
        if projectID == nil && !MatchSources.hasTalking(items) { return "Add a talking video with + Talking." }
        if reference != nil && !referenceConsent { return "Tick the box: you use that video only as a style reference." }
        return "Tell me what to change."
    }

    /// Copies the picked video out of Photos (with progress), then attaches it as the video or the reference.
    func attach(_ asset: PHAsset, asReference: Bool) async {
        notice = nil
        if asReference { loadingReference = 0 } else { loadingVideo = 0 }
        CutSellDiagnostics.log("match_attach_started", ["kind": asReference ? "reference" : "video",
                                                        "seconds_long": String(format: "%.0f", asset.duration)])
        defer { if asReference { loadingReference = nil } else { loadingVideo = nil } }
        do {
            let picked = try await GalleryExport.export(asset, name: nil, progress: { value in
                Task { @MainActor [weak self] in
                    let percent = Int((value * 100).rounded())
                    if asReference { if self?.loadingReference != nil { self?.loadingReference = percent } }
                    else if self?.loadingVideo != nil { self?.loadingVideo = percent }
                }
            })
            if asReference { await setReference(picked) }
            else if projectID == nil { await add(picked, broll: false) }
            else { await setVideo(picked); askSecondVideo = true }
            CutSellDiagnostics.log("match_attach_done", ["kind": asReference ? "reference" : "video"])
        } catch {
            CutSellDiagnostics.log("match_attach_failed", Retry.fields(error, ["kind": asReference ? "reference" : "video"]))
            switch error as? GalleryExport.Failure {
            case .unsupported?: notice = "That file type isn't supported. Try another video."
            case .tooLarge?: notice = "That video is too big. Try a shorter one."
            default: notice = "I couldn't get that video from Photos. Check your connection and try again."
            }
        }
    }

    func setVideo(_ picked: LocalVideo) async {
        video = picked
        videoThumb = await CutTracker.firstFrame(of: picked.previewURL ?? picked.url)
    }

    func add(_ picked: LocalVideo, broll: Bool) async {
        let thumb = picked.isPhoto ? UIImage(contentsOfFile: picked.url.path) : await CutTracker.firstFrame(of: picked.previewURL ?? picked.url)
        items.append(MatchItem(video: picked, thumb: thumb, broll: broll || picked.isPhoto))
    }

    /// "+ Talking" (several videos from the gallery, in her order).
    func attachTalking(_ assets: [PHAsset]) async {
        for asset in assets { await attach(asset, asReference: false) }
    }

    /// "+ B-roll" (photos or videos): copied out of Photos one by one, tagged B-roll.
    func attachBroll(_ identifiers: [String]) async {
        notice = nil
        let found = PHAsset.fetchAssets(withLocalIdentifiers: identifiers, options: nil)
        var assets: [PHAsset] = []
        found.enumerateObjects { asset, _, _ in assets.append(asset) }
        let ordered = identifiers.compactMap { id in assets.first { $0.localIdentifier == id } }
        guard !ordered.isEmpty else { notice = "Allow CutSell to see those photos and videos, then try again."; return }
        for asset in ordered {
            loadingVideo = 0
            defer { loadingVideo = nil }
            do {
                let picked: LocalVideo
                if asset.mediaType == .image {
                    picked = try await BrollMediaLibrary.exportPhoto(asset)
                } else {
                    picked = try await GalleryExport.export(asset, name: nil, progress: { value in
                        Task { @MainActor [weak self] in if self?.loadingVideo != nil { self?.loadingVideo = Int((value * 100).rounded()) } }
                    })
                }
                await add(picked, broll: true)
                CutSellDiagnostics.log("match_attach_done", ["kind": asset.mediaType == .image ? "broll_photo" : "broll_video"])
            } catch {
                CutSellDiagnostics.log("match_attach_failed", Retry.fields(error, ["kind": "broll"]))
                notice = "I couldn't get that from Photos. Check your connection and try again."
            }
        }
    }

    /// Tap on a tile's tag: Talking <-> B-roll (a photo is always B-roll).
    func toggleTag(_ id: UUID) {
        guard let index = items.firstIndex(where: { $0.id == id }), !items[index].video.isPhoto else { return }
        items[index].broll.toggle()
        CutSellDiagnostics.log("match_tag_changed", ["tag": items[index].broll ? "broll" : "talking"])
    }

    func remove(_ id: UUID) { items.removeAll { $0.id == id } }

    func setReference(_ picked: LocalVideo) async {
        reference = picked
        referenceConsent = false
        referenceThumb = await CutTracker.firstFrame(of: picked.previewURL ?? picked.url)
    }

    /// "+ New" (Figma 3202:263): a new chat. The video made here stays in History (⟲).
    func startNew() {
        guard working == nil else { return }
        messages = []; projectID = nil; video = nil; videoThumb = nil; reference = nil; referenceThumb = nil; items = []
        referenceConsent = false; savedStyle = false; text = ""; notice = nil; addedVideo = nil; askSecondVideo = false; sentBroll = false
        CutSellDiagnostics.log("match_new_chat", [:])
    }

    /// "Edit this new video": a new chat with only this video, cut right away.
    func editNewVideo(appState: AppState) async {
        let keep = video, thumb = videoThumb
        startNew()
        if let keep { items = [MatchItem(video: keep, thumb: thumb, broll: false)] }
        CutSellDiagnostics.log("match_second_video", ["choice": "edit_new"])
        await send(appState: appState)
    }

    /// "Add it to my video": the new video goes with the next request as her media (B-roll).
    func addToMyVideo(appState: AppState) async {
        addedVideo = video
        video = nil; videoThumb = nil; askSecondVideo = false
        CutSellDiagnostics.log("match_second_video", ["choice": "add"])
        if text.trimmingCharacters(in: .whitespaces).isEmpty { text = "Add my new video as B-roll where it fits best" }
        await send(appState: appState)
    }

    /// The product sheet closed: with her answers (saved in Mi kit) or skipped; then the ad request goes.
    func answeredProduct(_ product: KitProduct?, key: String, appState: AppState) async {
        askProduct = nil
        productAsked = true
        if let product, let session = appState.session {
            adProduct = product
            await AutoAd.save(product, key: key, session: session)
        }
        CutSellDiagnostics.log("auto_ad_product", ["answered": product == nil ? "no" : "yes"])
        await send(appState: appState)
    }

    func cancelSecondVideo() {
        video = nil; videoThumb = nil; askSecondVideo = false
        CutSellDiagnostics.log("match_second_video", ["choice": "cancel"])
    }

    static func clock(_ seconds: Double) -> String {
        let s = Int(seconds.rounded())
        return String(format: "%d:%02d", s / 60, s % 60)
    }

    func send(appState: AppState) async {
        CutSellDiagnostics.log("match_send_tapped", ["can_send": canSend ? "yes" : "no", "video": items.isEmpty && video == nil ? "no" : "yes",
                                                     "broll": String(items.filter(\.broll).count),
                                                     "reference": reference == nil ? "no" : "yes",
                                                     "project": projectID == nil ? "no" : "yes",
                                                     "signed_in": appState.session == nil ? "no" : "yes"])
        guard canSend else { notice = sendHint; return }
        guard let session = appState.session else { notice = "Sign in again to use Match."; return }
        notice = nil
        let request = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let wantsAd = AutoAd.isAdRequest(request)
        if wantsAd && !productAsked {
            // Auto-anuncio: the 3 facts of this product, asked once (kept in Mi kit).
            let product = AutoAd.product(projectID: projectID)
            if let saved = await AutoAd.saved(key: product.key, session: session) {
                adProduct = saved
                productAsked = true
            } else {
                askProduct = AskedProduct(key: product.key, start: KitProduct(name: product.name, price: "", benefit: ""))
                return
            }
        }
        let product = wantsAd ? adProduct : nil
        productAsked = false
        adProduct = nil
        let hasReference = reference != nil
        messages.append(.user(id: UUID(), text: request,
                              video: projectID == nil ? MatchSources.summary(items)
                                  : addedVideo.map { "New video " + Self.clock($0.duration) },
                              reference: reference.map { "Reference " + Self.clock($0.duration) }))
        text = ""
        do {
            if projectID == nil {
                guard MatchSources.hasTalking(items) else {
                    messages.append(.selly(id: UUID(), text: "Add your video with + and I'll get to work."))
                    return
                }
                let upload = MatchSources.upload(items)
                sentBroll = items.contains(where: \.broll)
                working = (.cut, 0, "Cutting your video…")
                let id = try await submitter.submit(videos: upload.videos, title: nil, mode: upload.multiple ? CutSubmitter.multipleMode : CutSubmitter.singleMode,
                                                    audioOverlap: false, resumeProjectID: nil, appState: appState,
                                                    progressRange: 0...0.4, label: "Match")
                projectID = id
                MatchHistory.add(id)
                try await waitForCut(jobID: submitter.lastJobID)
                items = []
            }
            guard let projectID else { return }
            if request.isEmpty && !hasReference {
                working = nil
                messages.append(.result(id: UUID(), answer: Answer(done: ["Clean cut: mess-ups, pauses and retakes out"]
                    + (sentBroll ? ["B-roll placed over the words it matches, where it fits"] : []))))
                return
            }
            var body: [String: JSONValue] = ["project_id": .string(projectID), "user_id": .string(session.userID),
                                             "request": .string(request.isEmpty ? "copy the style" : String(request.prefix(300))),
                                             "has_reference": .bool(hasReference)]
            if let reference, referenceConsent {
                // Block 2: the reference goes to THIS project's folder (the small copy is enough to read a style).
                working = (.reference, 62, "Sending the reference…")
                let file = reference.previewURL ?? reference.url
                let uploaded = try await MultipartUploadManager.shared.upload(
                    fileURL: file, projectID: projectID, session: session,
                    contentType: reference.contentType.isEmpty ? "video/quicktime" : reference.contentType,
                    onRetry: { _ in }, onPartsUploaded: {}, clipOrder: nil, progress: { _ in })
                body["reference_uri"] = .string(uploaded.sourceURI)
                body["reference_consent"] = .bool(true)
                body["language_hint"] = .string(L10nState.code)
                self.reference = nil
                referenceThumb = nil
                referenceConsent = false
            }
            if let added = addedVideo {
                // 7 Dec: the 2nd video goes to THIS project's folder and is offered to the edit as her media.
                working = (.graphics, 64, "Sending your new video…")
                let file = added.url
                let uploaded = try await MultipartUploadManager.shared.upload(
                    fileURL: file, projectID: projectID, session: session,
                    contentType: added.contentType.isEmpty ? "video/quicktime" : added.contentType,
                    onRetry: { _ in }, onPartsUploaded: {}, clipOrder: nil, progress: { _ in })
                body["added_video_uri"] = .string(uploaded.sourceURI)
                body["added_video_seconds"] = .number(added.duration)
                addedVideo = nil
            }
            if wantsAd {
                body["auto_ad"] = .bool(true)
                if let product {
                    body["product"] = .object(["name": .string(product.name), "price": .string(product.price),
                                               "benefit": .string(product.benefit)])
                }
            }
            working = (hasReference ? .reference : .graphics, 70, hasReference ? "Reading the reference…" : "Making your changes…")
            struct Submitted: Decodable { let job_id: String }
            let submitted: Submitted = try await APIClient.shared.request(
                "/v1/match/requests", method: "POST", body: JSONValue.object(body), timeout: 30)
            working = (.graphics, 80, "Making your changes…")
            let answer = try await waitForAnswer(jobID: submitted.job_id)
            working = (.style, 100, "Applying your style…")
            try? await appState.refreshProjects()
            working = nil
            messages.append(.result(id: UUID(), answer: answer))
            CutSellDiagnostics.log("match_answer", ["done": "\(answer.done.count)", "not_done": "\(answer.notDone.count)",
                                                    "question": answer.question == nil ? "no" : "yes"])
        } catch {
            working = nil
            CutSellDiagnostics.log("match_failed", Retry.fields(error))
            messages.append(.selly(id: UUID(), text: Self.friendly(error)))
        }
    }

    static func friendly(_ error: Error) -> String {
        if case APIError.http(let code, _) = error, code == 429 {
            return "That's a lot of changes this hour. Give me a few minutes and try again."
        }
        return "Something went wrong on my side. Your video is safe, try again."
    }

    /// The Clean Cut job, until its draft is ready (the percent moves 0 -> 60).
    private func waitForCut(jobID: String?) async throws {
        guard let jobID else { return }
        for tick in 0..<900 {
            let status: JobStatus = try await APIClient.shared.request("/v1/jobs/\(jobID)")
            if status.state == "finished" { return }
            if ["failed", "canceled", "stopped"].contains(status.state) { throw MatchError.cutFailed }
            working = (.cut, min(60, status.progress.map { $0 * 6 / 10 } ?? tick / 3), "Cutting your video…")
            try await Task.sleep(nanoseconds: 2_000_000_000)
        }
        throw MatchError.cutFailed
    }

    private func waitForAnswer(jobID: String) async throws -> Answer {
        for _ in 0..<400 {        // a reference takes longer (measuring + Claude looking at it): up to 10 minutes
            let status: JobStatus = try await APIClient.shared.request("/v1/jobs/\(jobID)")
            if status.state == "finished", let result = status.result {
                func list(_ key: String) -> [String] { result[key]?.arrayValue?.compactMap(\.stringValue) ?? [] }
                return Answer(done: list("done"), notDone: list("not_done"), cannot: list("cannot"),
                              question: result["question"]?.stringValue, copied: list("copied"),
                              notCopied: list("not_copied"))
            }
            if ["failed", "canceled", "stopped"].contains(status.state) { throw MatchError.requestFailed }
            try await Task.sleep(nanoseconds: 1_500_000_000)
        }
        throw MatchError.requestFailed
    }

    /// Figma 3186:174 "Save as my style": the recipe of this video's Match goes to Mi kit.
    func saveStyle(appState: AppState) async {
        guard let projectID, let session = appState.session, !savedStyle else { return }
        do {
            struct Saved: Decodable {}
            let _: Saved = try await APIClient.shared.request(
                "/v1/kit/styles", method: "POST",
                body: JSONValue.object(["user_id": .string(session.userID), "project_id": .string(projectID),
                                        "name": .string("My style \(Date().formatted(.dateTime.month(.abbreviated).day()))")]),
                timeout: 30)
            savedStyle = true
            CutSellDiagnostics.log("match_style_saved", [:])
        } catch {
            notice = "I couldn't save the style. Try again in a moment."
            CutSellDiagnostics.log("match_style_save_failed", Retry.fields(error))
        }
    }

    enum MatchError: Error { case cutFailed, requestFailed }
}

/// The videos made in Match (the ⟲ history list), newest first, kept on this iPhone only.
enum MatchHistory {
    private static let key = "cutsell.match.history"
    static var ids: [String] { UserDefaults.standard.stringArray(forKey: key) ?? [] }
    static func add(_ id: String) {
        UserDefaults.standard.set(Array(([id] + ids.filter { $0 != id }).prefix(30)), forKey: key)
    }
}

/// Hold to talk: on-device speech to text while the mic button is pressed (the words go into the text box).
@MainActor
final class HoldToTalk: ObservableObject {
    @Published var listening = false
    private let engine = AVAudioEngine()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?

    func start(onText: @escaping (String) -> Void) {
        guard !listening else { return }
        SFSpeechRecognizer.requestAuthorization { status in
            Task { @MainActor in
                guard status == .authorized, let recognizer = SFSpeechRecognizer(), recognizer.isAvailable else { return }
                do {
                    let session = AVAudioSession.sharedInstance()
                    try session.setCategory(.record, mode: .measurement, options: .duckOthers)
                    try session.setActive(true, options: .notifyOthersOnDeactivation)
                    let request = SFSpeechAudioBufferRecognitionRequest()
                    request.shouldReportPartialResults = true
                    if recognizer.supportsOnDeviceRecognition { request.requiresOnDeviceRecognition = true }
                    let input = self.engine.inputNode
                    input.installTap(onBus: 0, bufferSize: 1024, format: input.outputFormat(forBus: 0)) { buffer, _ in
                        request.append(buffer)
                    }
                    self.engine.prepare()
                    try self.engine.start()
                    self.request = request
                    self.listening = true
                    self.task = recognizer.recognitionTask(with: request) { result, _ in
                        if let words = result?.bestTranscription.formattedString {
                            Task { @MainActor in onText(words) }
                        }
                    }
                } catch {
                    CutSellDiagnostics.log("match_talk_failed", ["reason": String(describing: type(of: error))])
                    self.stop()
                }
            }
        }
    }

    func stop() {
        guard listening || engine.isRunning else { return }
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        task?.finish()
        request = nil; task = nil
        listening = false
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
}

struct MatchChatView: View {
    let selectTab: (MainTab) -> Void
    @EnvironmentObject private var appState: AppState
    @StateObject private var chat = MatchChat()
    @StateObject private var talk = HoldToTalk()
    @ObservedObject private var assets = DesignAssetStore.shared
    @FocusState private var typing: Bool
    @State private var cartBubble: String?
    @ObservedObject private var sun = SunClock.shared
    /// Night on the start screen (PO 15 Dec, Figma 3271:380): a dark box with light ink.
    private var darkBox: Bool { sun.isNight && !chat.started }
    @State private var picking: PickKind?
    @State private var showAddMenu = false
    @State private var openEditor: Project?
    @State private var showHistory = false
    @State private var showWhatIDid = false
    @State private var saving: String?

    enum PickKind: String, Identifiable { case video, reference; var id: String { rawValue } }
    @State private var brollPicks: [PhotosPickerItem] = []
    @State private var pickingBroll = false
    /// Figma 3236:121 / 3241:121 soft fill of the pills, tiles and mic.
    static let soft = Color(fixed: 0xEEF2FF)

    @ObservedObject private var account = AccountProfile.shared
    private var firstName: String { account.name.split(separator: " ").first.map(String.init) ?? "" }

    /// The Home Dot loop (full screen, background included), when it is in R2.
    private var dotLoop: URL? { mascotIdle ?? assets.url(HomeShow.v3Files[2]) }
    /// 19 Dec (PO): the new mascot's standing loop (with its cart), when all its clips are on the iPhone.
    private var mascotIdle: URL? { MascotClip.urls(assets)?[.idleAlt] }

    static let top = Color(fixed: 0x1B46FA)
    static let bottom = Color(fixed: 0xBACEFF)

    var body: some View {
        ZStack {
            // 7 Dec (PO on build 135: "Match es plain, sin el diseño del resto"): the Home backdrop (blue gradient,
            // glows and the faint product icons) behind the chat too.
            // Nav v3 (13 Dec): the fading backdrop on the start screen; the chat keeps the deep blue (its white
            // bubbles and text need it).
            HomeV2Backdrop(style: chat.started ? .deep : .fade)
            // Nav v7 (PO 15 Dec, Figma 3271:280): the cart and the greeting at the same place as on Home, so the
            // two tabs line up; while she types (suggestions coming up) the small stage of before.
            if !chat.started, let dot = dotLoop {
                // 17 Dec (PO: "los bordes MORDIDOS" of the cut-out cart): the same full-screen Dot video as Home,
                // background included -- no cut-out edges at all.
                // PO 20 Dec: the mascot keeps doing things here too (the same rotation as Home).
                if let mascot = MascotClip.urls(assets) {
                    MascotStage(assets: mascot, opening: .idle, answersTaps: false)
                        .ignoresSafeArea().allowsHitTesting(false).id("selly-mascot")
                } else {
                    HomeShowVideo(source: .separate(day: [dot], night: [dot]), night: sun.isNight)
                        .ignoresSafeArea().allowsHitTesting(false).id("selly-dot")
                }
                if !typing && !showAddMenu {
                    SellyPlacement(stage: { EmptyView() }, bubble: cartBubble, tip: mascotIdle != nil ? MascotLayout.bubbleTip : nil, greeting: {
                        SellyGreetingView(name: firstName).accessibilityIdentifier("matchTitle")
                    })
                    .task { await CartShow.bubbles(name: firstName, assets: assets) { cartBubble = $0 } }
                }
            } else if !chat.started && !typing, let urls = CartShow.urls(assets) {
                SellyPlacement(stage: {
                    SellyVideo(url: urls[0], poster: assets.sellyURL(CartShow.still), then: Array(urls.dropFirst())).id("cart-chain")
                }, bubble: cartBubble, greeting: {
                    SellyGreetingView(name: firstName).accessibilityIdentifier("matchTitle")
                })
                .task { await CartShow.bubbles(name: firstName, assets: assets) { cartBubble = $0 } }
            }
            if showAddMenu || typing {
                // 17 Dec (PO: "no baja cuando se termina de escribir"): a tap outside closes the menu and the keyboard.
                Color.black.opacity(showAddMenu ? 0.12 : 0.001).ignoresSafeArea()
                    .onTapGesture { withAnimation { showAddMenu = false; typing = false } }
            }
            VStack(spacing: 0) {
                topBar
                if !chat.started {
                    let placed = dotLoop != nil || (!typing && CartShow.urls(assets) != nil)
                    Spacer(minLength: 0)
                    if !placed {
                        // 17 Dec (PO): the cart only, never the old robot (also before the cart videos load).
                        sellyStage(file: "selly_cart2.mp4", still: CartShow.still)
                            .frame(height: typing ? 110 : 240)          // PO 13 dic: the same video and size as Home
                    }
                    let suggesting = MatchSuggestions.show(typing: typing, text: chat.text, started: chat.started)
                    if !suggesting && !placed {
                        // Nav v2 (PO 13 Dec, Figma 3256:282): the two-line greeting, like ChatGPT.
                        SellyGreetingView(name: firstName, compact: typing)
                            .padding(.top, 16)
                            .accessibilityIdentifier("matchTitle")
                    }
                    if !chat.items.isEmpty && !DuplicateHint.asks(chat.text) {
                        // Figma 3236:238: the tip while she adds her videos.
                        Text(L10n.tr("Add your talking videos and your B-roll"))
                            .font(CS.jakarta(12, .heavy)).foregroundStyle(.white).multilineTextAlignment(.center)
                            .padding(.horizontal, 12).padding(.vertical, 6)
                            .background(Color.white.opacity(0.18), in: RoundedRectangle(cornerRadius: 12))
                            .padding(.horizontal, 30).padding(.top, 8)
                            .accessibilityIdentifier("matchBrollTip")
                    }
                    if DuplicateHint.asks(chat.text) {
                        // Duplícate con Selly (Figma 3234:121): how to record it.
                        Text(L10n.tr("To duplicate you: keep the phone still · start with 2 s of the empty room"))
                            .font(CS.jakarta(12, .bold)).foregroundStyle(.white).multilineTextAlignment(.center)
                            .padding(.horizontal, 12).padding(.vertical, 6)
                            .background(Color.white.opacity(0.18), in: RoundedRectangle(cornerRadius: 12))
                            .padding(.horizontal, 30).padding(.top, 8)
                            .accessibilityIdentifier("matchDuplicateTip")
                    }
                    Spacer(minLength: 0)
                    if suggesting { suggestions.padding(.bottom, 32) }     // Figma 3241:121: 32 pt above the box
                } else {
                    thread
                }
                composer.padding(.horizontal, 16).padding(.bottom, 8)
            }
        }
        // Nav v2 (PO 13 Dec, Figma 3256:282): the bar under the box (hidden while the keyboard is up).
        .safeAreaInset(edge: .bottom) { if !typing { CSTabBar(current: .match, select: selectTab) } }
        .animation(.easeOut(duration: 0.2), value: typing)
        .task { await assets.ensure() }
        .onAppear { if let prefill = MatchPrefill.take() { chat.text = prefill } }
        .fullScreenCover(item: $picking) { kind in
            GalleryPickerView(
                onCancel: { picking = nil },
                onCreate: { _, assets, _, _ in
                    picking = nil
                    if kind == .video && chat.projectID == nil {
                        Task { await chat.attachTalking(assets) }        // "+ Talking": several, in her order
                        return
                    }
                    guard let asset = assets.first else { return }
                    Task { await chat.attach(asset, asReference: kind == .reference) }
                },
                initialMode: .single,
                pickTitle: { count in kind == .reference ? "Use as reference"
                    : chat.projectID == nil && count > 1 ? String(format: L10n.tr("Add %d talking videos"), count) : "Use this video" },
                pickLimit: kind == .video && chat.projectID == nil ? 10 : 1
            )
        }
        .fullScreenCover(item: $openEditor) { project in
            NavigationStack { DraftEditorView(project: project) }
        }
        .sheet(isPresented: $showHistory) { history.presentationDetents([.medium, .large]) }
        .sheet(item: $chat.askProduct) { asked in
            ProductQuestionsSheet(onDone: { product in
                Task { await chat.answeredProduct(product, key: asked.key, appState: appState) }
            }, product: asked.start)
            .presentationDetents([.height(693)]).presentationCornerRadius(28)
        }
        .sheet(isPresented: $chat.askSecondVideo, onDismiss: { if chat.video != nil, chat.projectID != nil { chat.cancelSecondVideo() } }) {
            secondVideoSheet.presentationDetents([.height(350)]).presentationCornerRadius(28)
        }
        .photosPicker(isPresented: $pickingBroll, selection: $brollPicks, maxSelectionCount: 10, selectionBehavior: .ordered,
                      matching: .any(of: [.videos, .images]), preferredItemEncoding: .current, photoLibrary: .shared())
        .onChange(of: brollPicks) { _, picks in
            let ids = picks.compactMap(\.itemIdentifier)
            brollPicks = []
            if !ids.isEmpty { Task { await chat.attachBroll(ids) } }
        }
    }

    /// The gallery opens once the Add menu has finished closing (presenting while it closes can be refused).
    private func pickAfterMenu(_ kind: PickKind) {
        Task { try? await Task.sleep(nanoseconds: 350_000_000); picking = kind }
    }

    // MARK: pieces

    private var topBar: some View {
        HStack {
            // Nav v2 (13 Dec): Selly is a tab now -- no Back (the bar is below).
            Spacer()
            if chat.started {
                Text(verbatim: "Selly").font(CS.jakarta(17, .bold)).foregroundStyle(.white)
                Spacer()
            }
            if chat.started {
                // Figma 3202:263: "+ New" starts another chat (84×40, white, blue letters).
                Button { chat.startNew() } label: {
                    Text(verbatim: "+ New").font(CS.jakarta(14, .heavy)).foregroundStyle(CS.accent)
                        .frame(width: 84, height: 40).background(Capsule().fill(.white))
                }
                .disabled(chat.working != nil)
                .accessibilityIdentifier("matchNewChat")
                .padding(.trailing, 10)
            }
            glassButton("clock.arrow.circlepath", label: "History") { showHistory = true }
        }
        .padding(.horizontal, 20).padding(.top, 8)
    }

    private func glassButton(_ symbol: String, label: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol).font(.system(size: 17, weight: .bold)).foregroundStyle(.white)
                .frame(width: 44, height: 44).background(Circle().fill(.white.opacity(0.22)))
        }
        .accessibilityLabel(label)
    }

    @ViewBuilder private func sellyStage(file: String, still: String) -> some View {
        ZStack {
            if let url = assets.sellyURL(file) {
                // PO 13 Dec: the same video as Home: Selly arrives, then the selfie loop.
                SellyVideo(url: url, loopSeconds: 4.0, poster: assets.sellyURL(still), skipIntro: false, neutralShadows: true).id(file)
            } else if let url = assets.sellyURL(still) {
                SellyStill(url: url, neutralShadows: true)
            }
        }
        // Build 132 (PO on 131: "en el video hay una raya"): the same soft edges as the Home stage, so the video's
        // first/last rows never show as a line; the shadows are keyed neutral (no blue blotches on this backdrop).
        .mask(LinearGradient(stops: [.init(color: .clear, location: 0), .init(color: .black, location: 0.07),
                                     .init(color: .black, location: 0.93), .init(color: .clear, location: 1)],
                             startPoint: .top, endPoint: .bottom))
        .mask(LinearGradient(stops: [.init(color: .clear, location: 0), .init(color: .black, location: 0.04),
                                     .init(color: .black, location: 0.96), .init(color: .clear, location: 1)],
                             startPoint: .leading, endPoint: .trailing))
        .aspectRatio(4.0 / 3.0, contentMode: .fit)
        .accessibilityHidden(true)
    }

    private var thread: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(spacing: 16) {
                    ForEach(chat.messages) { message in
                        row(message).id(message.id)
                    }
                    if let working = chat.working { workingView(working) .id("working") }
                }
                .padding(.horizontal, 16).padding(.vertical, 12)
            }
            .scrollDismissesKeyboard(.interactively)
            .onChange(of: chat.messages.count) { _, _ in
                if let last = chat.messages.last?.id { withAnimation { proxy.scrollTo(last, anchor: .bottom) } }
            }
        }
    }

    @ViewBuilder private func row(_ message: MatchChat.Message) -> some View {
        switch message {
        case .user(_, let text, let video, let reference):
            HStack {
                Spacer(minLength: 60)
                VStack(alignment: .leading, spacing: 8) {
                    if video != nil || reference != nil {
                        HStack(spacing: 6) {
                            ForEach([video, reference].compactMap { $0 }, id: \.self) { chip in
                                Text("▶ " + chip).font(CS.jakarta(11, .bold)).foregroundStyle(.white)
                                    .padding(.horizontal, 8).padding(.vertical, 5)
                                    .background(.white.opacity(0.28), in: RoundedRectangle(cornerRadius: 9))
                            }
                        }
                    }
                    if !text.isEmpty {
                        Text(text).font(CS.jakarta(14, .medium)).foregroundStyle(.white)
                    }
                }
                .padding(14)
                .background(.white.opacity(0.18), in: RoundedRectangle(cornerRadius: 22))
            }
        case .selly(_, let text):
            HStack(alignment: .top, spacing: 10) {
                avatar
                Text(text).font(CS.jakarta(15, .semibold)).foregroundStyle(.white)
                Spacer(minLength: 20)
            }
        case .result(_, let answer):
            resultView(answer)
        }
    }

    private var avatar: some View {
        Text(verbatim: "S").font(CS.jakarta(14, .bold)).foregroundStyle(CS.accent)
            .frame(width: 36, height: 36).background(Circle().fill(.white.opacity(0.9)))
    }

    private func workingView(_ working: (step: MatchChat.Step, percent: Int, label: String)) -> some View {
        VStack(spacing: 10) {
            sellyStage(file: CreateWithMode.create.videoFile, still: CreateWithMode.create.cardFile).frame(height: 220)
            Text(working.label).font(CS.jakarta(20, .heavy)).foregroundStyle(.white)
            Text("Step \(working.step.rawValue + 1) of 4  ·  \(working.percent) %")
                .font(CS.jakarta(13, .semibold)).foregroundStyle(.white.opacity(0.85))
            ZStack(alignment: .leading) {
                Capsule().fill(.white.opacity(0.3))
                Capsule().fill(.white).frame(width: 200 * CGFloat(working.percent) / 100)
            }
            .frame(width: 200, height: 6)
            HStack(spacing: 0) {
                ForEach(Array(["Cut", "Reference", "Graphics", "Style"].enumerated()), id: \.offset) { i, name in
                    VStack(spacing: 6) {
                        Circle().fill(.white.opacity(i <= working.step.rawValue ? 1 : 0.35)).frame(width: 10, height: 10)
                        Text(name).font(CS.jakarta(11, .semibold)).foregroundStyle(.white.opacity(i <= working.step.rawValue ? 1 : 0.7))
                    }
                    .frame(width: 66)
                }
            }
            Text(verbatim: "You can leave the app. I'll ping you when it's ready.")
                .font(CS.jakarta(12, .medium)).foregroundStyle(.white.opacity(0.85)).padding(.top, 8)
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
    }

    private func resultView(_ answer: MatchChat.Answer) -> some View {
        VStack(spacing: 14) {
            HStack(spacing: 10) {
                avatar
                Text(answer.question ?? (answer.done.isEmpty ? "I couldn't change anything this time." : "Ready! It sells now 🛒"))
                    .font(CS.jakarta(17, .heavy)).foregroundStyle(.white)
                Spacer(minLength: 0)
            }
            if answer.question == nil, !answer.done.isEmpty, let project = currentProject {
                Button { openEditor = project } label: {
                    ZStack {
                        RoundedRectangle(cornerRadius: 22).fill(Color(fixed: 0x22232F))
                        if let thumb = chat.videoThumb {
                            Image(uiImage: thumb).resizable().scaledToFill().clipShape(RoundedRectangle(cornerRadius: 22))
                        }
                        Image(systemName: "play.fill").font(.system(size: 18, weight: .bold)).foregroundStyle(CS.wiInk)
                            .frame(width: 48, height: 48).background(Circle().fill(.white.opacity(0.9)))
                    }
                    .frame(width: 200, height: 356)
                    .shadow(color: Color(fixed: 0x0E1F6B, opacity: 0.35), radius: 14, y: 10)
                }
                .accessibilityLabel("Play your video")
                HStack(spacing: 10) {
                    Button { openEditor = project } label: {
                        Text(verbatim: "Open in Edit").font(CS.jakarta(15, .bold)).foregroundStyle(CS.accent)
                            .frame(maxWidth: .infinity, minHeight: 46).background(Capsule().fill(.white))
                    }
                    Button { Task { await save(project.projectID) } } label: {
                        Text(saving ?? "Save video").font(CS.jakarta(15, .bold)).foregroundStyle(.white)
                            .frame(maxWidth: .infinity, minHeight: 46).background(Capsule().fill(.white.opacity(0.22)))
                    }
                    .disabled(saving != nil)
                }
            }
            if !answer.done.isEmpty {
                Button { showWhatIDid.toggle() } label: {
                    HStack {
                        Text(answer.copied.isEmpty
                             ? "✓  What I did · \(answer.done.count) change\(answer.done.count == 1 ? "" : "s")"
                             : "✓  What I copied · \(answer.copied.count) thing\(answer.copied.count == 1 ? "" : "s")")
                            .font(CS.jakarta(14, .bold))
                        Spacer()
                        Image(systemName: showWhatIDid ? "chevron.down" : "chevron.right").font(.system(size: 13, weight: .bold))
                    }
                    .foregroundStyle(.white).padding(.horizontal, 16).frame(minHeight: 48)
                    .background(.white.opacity(0.18), in: RoundedRectangle(cornerRadius: 18))
                }
                if showWhatIDid {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(answer.done, id: \.self) { Text("✓ " + $0) }
                    }
                    .font(CS.jakarta(13, .medium)).foregroundStyle(.white).frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            let couldnt = answer.notCopied + answer.cannot + answer.notDone
            if !couldnt.isEmpty || !answer.copied.isEmpty {
                HStack(alignment: .top, spacing: 8) {
                    if !couldnt.isEmpty {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(answer.copied.isEmpty
                                 ? (couldnt.count == 1 ? "1 thing I couldn't do yet" : "\(couldnt.count) things I couldn't do yet")
                                 : (couldnt.count == 1 ? "1 thing I couldn't copy" : "\(couldnt.count) things I couldn't copy"))
                                .font(CS.jakarta(12, .bold))
                            ForEach(couldnt, id: \.self) { Text("• " + $0).font(CS.jakarta(12, .medium)) }
                        }
                        .foregroundStyle(.white.opacity(0.9))
                    }
                    Spacer(minLength: 0)
                    if !answer.copied.isEmpty {
                        // Figma 3186:174: Save as my style (Mi kit)
                        Button { Task { await chat.saveStyle(appState: appState) } } label: {
                            Text(chat.savedStyle ? "★  Saved in My kit" : "☆  Save as my style")
                                .font(CS.jakarta(13, .semibold)).foregroundStyle(CS.accent)
                                .padding(.horizontal, 14).frame(minHeight: 30)
                                .background(Capsule().fill(CS.accentSoft))
                        }
                        .disabled(chat.savedStyle)
                        .accessibilityIdentifier("matchSaveStyle")
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            if answer.question == nil {
                HStack(spacing: 8) {
                    ForEach(["Shorter", "Bigger captions", "Add price tag"], id: \.self) { idea in
                        Button { chat.text = idea == "Add price tag" ? "Add a price tag" : idea == "Shorter" ? "Make it shorter" : "Make the captions bigger" } label: {
                            Text(idea).font(CS.jakarta(13, .semibold)).foregroundStyle(.white)
                                .padding(.horizontal, 12).frame(minHeight: 34)
                                .background(Capsule().fill(.white.opacity(0.22)))
                        }
                    }
                }
            }
        }
    }

    /// Figma 3202:303 "What should I do with it?".
    private var secondVideoSheet: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 12) {
                Group {
                    if let thumb = chat.videoThumb { Image(uiImage: thumb).resizable().scaledToFill() } else { Color(fixed: 0x22232F) }
                }
                .frame(width: 56, height: 72).clipShape(RoundedRectangle(cornerRadius: 10))
                VStack(alignment: .leading, spacing: 5) {
                    Text(verbatim: "New video · " + MatchChat.clock(chat.video?.duration ?? 0))
                        .font(CS.jakarta(15, .heavy)).foregroundStyle(Color(fixed: 0x0B1020))
                    Text(verbatim: "What should I do with it?").font(CS.jakarta(13, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                }
                Spacer(minLength: 0)
            }
            .padding(.top, 34)
            secondVideoOption("Edit this new video", "Selly cuts it. Your last video stays in History.", primary: true,
                              id: "matchSecondEdit") { Task { await chat.editNewVideo(appState: appState) } }
                .padding(.top, 18)
            secondVideoOption("Add it to my video", "As B-roll or another part of the video you're editing.", primary: false,
                              id: "matchSecondAdd") { Task { await chat.addToMyVideo(appState: appState) } }
                .padding(.top, 12)
            Button { chat.cancelSecondVideo() } label: {
                Text(verbatim: "Cancel").font(CS.jakarta(14, .bold)).foregroundStyle(Color(fixed: 0x6B7385)).frame(maxWidth: .infinity)
            }
            .padding(.top, 22).accessibilityIdentifier("matchSecondCancel")
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 24)
        .background(Color.white.ignoresSafeArea())
    }

    private func secondVideoOption(_ title: String, _ detail: String, primary: Bool, id: String,
                                   action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 6) {
                Text(verbatim: title).font(CS.jakarta(16, .heavy)).foregroundStyle(primary ? .white : Color(fixed: 0x0B1020))
                Text(verbatim: detail).font(CS.jakarta(12, .medium))
                    .foregroundStyle(primary ? Color.white.opacity(0.85) : Color(fixed: 0x6B7385))
            }
            .padding(.horizontal, 18).frame(maxWidth: .infinity, minHeight: 70, alignment: .leading)
            .background(primary ? Color(fixed: 0x1B46FA) : Color(fixed: 0xF2F5FF), in: RoundedRectangle(cornerRadius: 18))
        }
        .buttonStyle(.plain).accessibilityIdentifier(id)
    }

    private var currentProject: Project? {
        guard let id = chat.projectID else { return nil }
        return appState.projects.first { $0.projectID == id }
    }

    private var composer: some View {
        VStack(alignment: .leading, spacing: 10) {
            let hasAttachments = (!chat.items.isEmpty || chat.loadingVideo != nil) && chat.projectID == nil
                || chat.reference != nil || chat.loadingReference != nil
            if let notice = chat.notice {
                Text(notice).font(CS.jakarta(12, .semibold)).foregroundStyle(CS.accent)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityIdentifier("matchNotice")
            }
            if hasAttachments {
                ScrollView(.horizontal, showsIndicators: false) { HStack(spacing: 8) {
                    if chat.projectID == nil {
                        let titles = MatchSources.titles(chat.items)
                        ForEach(Array(chat.items.enumerated()), id: \.element.id) { index, item in
                            tile(item, title: titles[index])
                        }
                        if let percent = chat.loadingVideo { loadingChip(title: "Video", percent: percent) }
                    }
                    if let percent = chat.loadingReference {
                        loadingChip(title: "Reference", percent: percent)
                    } else if let reference = chat.reference {
                        chip(title: "Reference", detail: MatchChat.clock(reference.duration), thumb: chat.referenceThumb) { chat.reference = nil }
                    }
                } }
            }
            if chat.reference != nil {
                // Figma 3186:75: her promise, required to copy a style (kept with the time on the server).
                Button { chat.referenceConsent.toggle(); chat.notice = nil } label: {
                    HStack(spacing: 8) {
                        Image(systemName: chat.referenceConsent ? "checkmark.square.fill" : "square")
                            .font(.system(size: 18, weight: .semibold)).foregroundStyle(CS.accent)
                        Text(verbatim: "I use this video only as a style reference")
                            .font(CS.jakarta(13, .medium)).foregroundStyle(CS.wiInk.opacity(0.85))
                        Spacer(minLength: 0)
                    }
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("matchReferenceConsent")
            }
            HStack(alignment: .bottom, spacing: 10) {
                if !(typing || hasAttachments) {
                    Button { withAnimation(.spring(response: 0.3, dampingFraction: 0.8)) { showAddMenu.toggle() } } label: {
                        Image(systemName: "plus").font(.system(size: 18, weight: .bold)).foregroundStyle(darkBox ? Color.white : CS.wiInk)
                            .rotationEffect(.degrees(showAddMenu ? 45 : 0))
                            .frame(width: 40, height: 40).background(Circle().fill(darkBox ? Color(fixed: 0x2C2C34) : CS.accentSoft))
                    }
                    .accessibilityLabel("Add your video or a reference")
                    // 17 Dec (PO: the add menu covered Selly in the middle): the same white card as Home's +,
                    // opening up from the + (ChatGPT style).
                    .overlay(alignment: .bottomLeading) {
                        if showAddMenu {
                            PlusMenu(night: sun.isNight, items: [
                                PlusMenu.Item(title: "Your video", symbol: "video", id: "matchAddVideo",
                                              action: { showAddMenu = false; pickAfterMenu(.video) }),
                                PlusMenu.Item(title: "A style you love", symbol: "sparkles", id: "matchAddReference",
                                              action: { showAddMenu = false; pickAfterMenu(.reference) }),
                            ])
                            .fixedSize()
                            .offset(x: -10, y: -64)
                            .transition(.scale(scale: 0.7, anchor: .bottomLeading).combined(with: .opacity))
                        }
                    }
                }
                TextField(chat.working != nil ? "Selly is editing…" : talk.listening ? "Listening…" : chat.started ? "Ask for a change…" : "Type or hold to talk",
                          text: $chat.text, axis: .vertical)
                    .font(CS.jakarta(15, .medium)).foregroundStyle(darkBox ? Color.white : CS.wiInk)
                    .lineLimit(1...4).focused($typing).padding(.vertical, 10)
                    .disabled(chat.working != nil)
                    .accessibilityIdentifier("matchText")
                Image(systemName: "mic.fill").font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(talk.listening || darkBox ? .white : CS.wiInk)
                    .frame(width: 40, height: 40)
                    .background(Circle().fill(talk.listening ? CS.accent : darkBox ? Color(fixed: 0x2C2C34) : Self.soft))
                    .gesture(DragGesture(minimumDistance: 0)
                        .onChanged { _ in talk.start { words in chat.text = words } }
                        .onEnded { _ in talk.stop() })
                    .accessibilityLabel("Hold to talk")
                Button { typing = false; Task { await chat.send(appState: appState) } } label: {
                    Image(systemName: "arrow.up").font(.system(size: 18, weight: .bold)).foregroundStyle(.white)
                        .frame(width: 44, height: 44).background(Circle().fill(CS.brandGradient))
                        .opacity(chat.canSend ? 1 : 0.45)
                }
                .accessibilityLabel("Send")
            }
            if typing || hasAttachments {
                HStack(spacing: 8) {
                    if chat.projectID == nil {
                        addPill("🎙 + Talking") { picking = .video }
                        addPill("🎞 + B-roll") { pickingBroll = true }
                    }
                    addPill("+ Reference") { picking = .reference }
                }
            }
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 28).fill(darkBox ? Color(fixed: 0x1C1C22) : .white).shadow(color: Color(fixed: 0x1A1A4D, opacity: 0.15), radius: 20, y: 6))
        .overlay(RoundedRectangle(cornerRadius: 28).stroke(Color(fixed: darkBox ? 0x2C2C34 : 0xE6E9EF), lineWidth: 1))   // Nav v3: on white
    }

    private func chip(title: String, detail: String, thumb: UIImage?, remove: @escaping () -> Void) -> some View {
        HStack(spacing: 8) {
            Group {
                if let thumb { Image(uiImage: thumb).resizable().scaledToFill() } else { Color(fixed: 0x2E3040) }
            }
            .frame(width: 28, height: 28).clipShape(RoundedRectangle(cornerRadius: 7))
            VStack(alignment: .leading, spacing: 0) {
                Text(verbatim: title).font(CS.jakarta(12, .bold)).foregroundStyle(CS.wiInk)
                Text(detail).font(CS.jakarta(11, .medium)).foregroundStyle(CS.wiSecondary)
            }
            Spacer(minLength: 4)
            Button(action: remove) { Image(systemName: "xmark").font(.system(size: 11, weight: .bold)).foregroundStyle(CS.wiSecondary) }
                .accessibilityLabel("Remove \(title)")
        }
        .padding(.horizontal, 8).frame(width: 150, height: 40)
        .background(CS.accentSoft, in: RoundedRectangle(cornerRadius: 14))
    }

    private func loadingChip(title: String, percent: Int) -> some View {
        HStack(spacing: 8) {
            ProgressView().controlSize(.small).tint(CS.accent).frame(width: 28, height: 28)
            VStack(alignment: .leading, spacing: 0) {
                Text(verbatim: title).font(CS.jakarta(12, .bold)).foregroundStyle(CS.wiInk)
                Text(percent > 0 ? "Getting it… \(percent)%" : "Getting it…").font(CS.jakarta(11, .medium)).foregroundStyle(CS.wiSecondary)
            }
            Spacer(minLength: 4)
        }
        .padding(.horizontal, 8).frame(width: 150, height: 40)
        .background(CS.accentSoft, in: RoundedRectangle(cornerRadius: 14))
    }

    private func addPill(_ title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(L10n.tr(title)).font(CS.jakarta(12, .semibold)).foregroundStyle(CS.wiInk)
                .padding(.horizontal, 12).frame(minHeight: 28).background(Capsule().fill(Self.soft))
        }
    }

    /// Figma 3236:217: 102 x 64, radius 12, thumbnail 26, name + length, "×", and the tag (tap to change).
    private func tile(_ item: MatchItem, title: String) -> some View {
        ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 12).fill(Self.soft)
            Group {
                if let thumb = item.thumb { Image(uiImage: thumb).resizable().scaledToFill() } else { Color(fixed: 0x2E3040) }
            }
            .frame(width: 26, height: 26).clipShape(RoundedRectangle(cornerRadius: 6)).offset(x: 6, y: 6)
            VStack(alignment: .leading, spacing: 0) {
                Text(verbatim: title).font(CS.jakarta(12, .bold)).foregroundStyle(CS.wiInk).lineLimit(1)
                Text(item.video.isPhoto ? L10n.tr("Photo") : MatchChat.clock(item.video.duration))
                    .font(CS.jakarta(11, .medium)).foregroundStyle(CS.wiSecondary)
            }
            .offset(x: 38, y: 6)
            Button { chat.remove(item.id) } label: {
                Text(verbatim: "×").font(CS.jakarta(12, .medium)).foregroundStyle(CS.wiSecondary)
                    .frame(width: 22, height: 22)
            }
            .offset(x: 82, y: 0)
            .accessibilityLabel("Remove \(title)")
            Button { chat.toggleTag(item.id) } label: {
                Text(item.broll ? L10n.tr("🎞 B-roll") : L10n.tr("🎙 Talking"))
                    .font(CS.jakarta(11, .bold)).foregroundStyle(item.broll ? CS.wiInk : .white)
                    .padding(.horizontal, 8).frame(height: 20)
                    .background(RoundedRectangle(cornerRadius: 8).fill(item.broll ? Color(fixed: 0xEDF2F7) : CS.accent))
            }
            .buttonStyle(.plain)
            .offset(x: 6, y: 38)
            .accessibilityIdentifier("matchTag")
        }
        .frame(width: 102, height: 64)
    }

    /// Figma 3241:121: "Try:" and the suggestions, translucent, above the box; a tap writes it there.
    private var suggestions: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(L10n.tr("Try:")).font(CS.jakarta(12, .medium)).foregroundStyle(.white.opacity(0.85))
                .padding(.leading, 4).padding(.bottom, -6)
            ForEach(MatchSuggestions.all) { item in
                Button {
                    chat.text = item.text
                    CutSellDiagnostics.log("match_suggestion", ["id": item.icon])
                } label: {
                    Text(verbatim: item.icon + "  " + item.label)
                        .font(CS.jakarta(14, .heavy)).foregroundStyle(.white).lineLimit(1)
                        .padding(.horizontal, 15).frame(height: 40)
                        .background(RoundedRectangle(cornerRadius: 18).fill(.white.opacity(0.20)))
                        .overlay(RoundedRectangle(cornerRadius: 18).stroke(.white.opacity(0.35), lineWidth: 1))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("matchSuggestion")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 20).padding(.top, 8)
    }

    private var history: some View {
        NavigationStack {
            List {
                let projects = MatchHistory.ids.compactMap { id in appState.projects.first { $0.projectID == id } }
                if projects.isEmpty {
                    Text("Your matches show up here.").foregroundStyle(CS.wiSecondary)
                }
                ForEach(projects) { project in
                    Button(project.title) { showHistory = false; openEditor = project }
                }
            }
            .navigationTitle("Your matches")
        }
    }

    /// "Save video": the same export the editor uses, then into Photos.
    private func save(_ projectID: String) async {
        guard let session = appState.session else { return }
        saving = "Saving…"
        defer { Task { try? await Task.sleep(nanoseconds: 2_500_000_000); saving = nil } }
        do {
            let snap: DraftSnapshot = try await APIClient.shared.request("/v1/projects/\(projectID)/draft",
                                                                         query: [URLQueryItem(name: "user_id", value: session.userID)])
            let sources = snap.sources.compactMap { object -> JSONValue? in
                guard let sid = object["source_asset_id"], let uri = object["uri"] else { return nil }
                return .object(["source_asset_id": sid, "original_name": object["original_name"] ?? .string("video.mp4"), "uri": uri])
            }
            let response: ExportSubmitResponse = try await APIClient.shared.request(
                "/v1/exports/jobs", method: "POST",
                body: JSONValue.object(["project_id": .string(projectID), "user_id": .string(session.userID),
                                        "draft": snap.draft, "sources": .array(sources)]))
            var link: URL?
            for _ in 0..<600 {
                let job: JobStatus = try await APIClient.shared.request("/v1/jobs/\(response.jobID)")
                if job.state == "finished" { link = job.result?["download_url"]?.stringValue.flatMap(URL.init(string:)); break }
                if ["failed", "canceled"].contains(job.state) { break }
                try await Task.sleep(nanoseconds: 1_500_000_000)
            }
            guard let link else { saving = "Couldn't save"; return }
            let (temporary, _) = try await URLSession.shared.download(from: link)
            let file = FileManager.default.temporaryDirectory.appendingPathComponent("CutSell-Match-\(UUID().uuidString).mp4")
            try FileManager.default.moveItem(at: temporary, to: file)
            try await PHPhotoLibrary.shared().performChanges {
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: file)
            }
            try? FileManager.default.removeItem(at: file)
            saving = "Saved ✓"
        } catch {
            CutSellDiagnostics.log("match_save_failed", Retry.fields(error))
            saving = "Couldn't save"
        }
    }
}


/// Duplícate con Selly (PO 10 Dec): the words that ask for it (the server's duplicate_me.is_duplicate_request).
enum DuplicateHint {
    static func asks(_ text: String) -> Bool {
        text.range(of: #"\b(duplica\w*|duplicate\w*|dupl[ií]c\w*|cl[oó]n\w*|copies|copias|two of me|dos de m[ií]|tres de m[ií]|three of me|talk(ing)? to (my ?self|each other)|hablando (conmigo|entre))\b"#,
                   options: [.regularExpression, .caseInsensitive]) != nil
    }
}


/// One thing she added before the first cut (Figma 3236:121): a talking video or B-roll (video or photo).
struct MatchItem: Identifiable, Equatable {
    let id = UUID()
    var video: LocalVideo
    var thumb: UIImage?
    var broll: Bool

    static func == (a: MatchItem, b: MatchItem) -> Bool { a.id == b.id && a.broll == b.broll }
}

/// What goes to the cut from Match's tiles (pure, tested).
enum MatchSources {
    static func hasTalking(_ items: [MatchItem]) -> Bool { items.contains { !$0.broll } }

    static func clock(_ seconds: Double) -> String {
        let s = Int(seconds.rounded())
        return String(format: "%d:%02d", s / 60, s % 60)
    }

    /// The talking videos (joined in her order) + the B-roll (numbered, placed freely by meaning: Selly decides
    /// where, not her order) -> one project. Several sources = the multiple-videos cut.
    static func upload(_ items: [MatchItem]) -> (videos: [LocalVideo], multiple: Bool) {
        let talks = items.filter { !$0.broll }.map(\.video)
        let shots = items.filter(\.broll).map(\.video)
        let videos = shots.isEmpty ? talks : BrollAfterStop.uploadVideos(talks: talks, shots: shots, keepOrder: false)
        return (videos, videos.count > 1)
    }

    /// "Video 1", "Video 2", "Photo 1" (Figma 3236:121), counted by kind in her order.
    static func titles(_ items: [MatchItem]) -> [String] {
        var videos = 0, photos = 0
        return items.map { item in
            if item.video.isPhoto { photos += 1; return String(format: L10n.tr("Photo %d"), photos) }
            videos += 1
            return String(format: L10n.tr("Video %d"), videos)
        }
    }

    /// The line on her message: "Video 0:48" for one video, else "3 videos · 1 B-roll".
    static func summary(_ items: [MatchItem]) -> String? {
        guard !items.isEmpty else { return nil }
        if items.count == 1 { return "Video " + clock(items[0].video.duration) }
        let broll = items.filter(\.broll).count
        let line = String(format: L10n.tr("%d videos"), items.count)
        return broll > 0 ? line + " · " + String(format: L10n.tr("%d B-roll"), broll) : line
    }
}

/// Figma 3241:121 (PO 12 Dec): when she taps to write and the box is empty, suggestions rise above it; a tap
/// writes it in the box and she can change it. Only what Match really does (no "make an ad", no Clean Cut: the
/// app does that by itself).
enum MatchSuggestions {
    struct Item: Identifiable, Equatable {
        let icon: String
        let label: String      // what the pill shows
        let text: String       // what a tap writes
        var id: String { label }
    }

    static var all: [Item] { [
        Item(icon: "🎬", label: L10n.tr("Edit my video like this reference…"), text: L10n.tr("Edit my video like this reference")),
        Item(icon: "👯", label: L10n.tr("Duplicate me: two of me in the same room…"), text: L10n.tr("Duplicate me: two of me in the same room")),
    ] }

    static func show(typing: Bool, text: String, started: Bool) -> Bool {
        typing && !started && text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
}
