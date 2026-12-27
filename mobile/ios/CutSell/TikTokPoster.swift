import Photos
import SwiftUI
import UIKit
#if canImport(TikTokOpenShareSDK)
import TikTokOpenSDKCore
import TikTokOpenShareSDK
#endif

/// "Post to TikTok" (Export screen and Plan · Day).
/// Official path (TikTok Share Kit): when the app has a TikTok client key and a redirect link, TikTok opens with the video
/// already loaded. Until TikTok gives CutSell its key: the iPhone's share sheet with the file and the caption copied.
/// Then "Did you post it?" → Yes, posted / Not yet. Only her Yes marks it as posted.
@MainActor
final class TikTokPoster: ObservableObject {
    static let shared = TikTokPoster()

    /// "Caption copied, paste it in TikTok" (the screen that started the post shows it).
    @Published var notice: String?
    /// Back from TikTok: ask about this video.
    @Published var askPosted: PendingPost?
    @Published private(set) var busy = false

    struct PendingPost: Identifiable, Equatable { let id: String; let onPosted: (() async -> Void)? 
        static func == (a: PendingPost, b: PendingPost) -> Bool { a.id == b.id } }

    private var pending: PendingPost?
    private var leftApp = false
    #if canImport(TikTokOpenShareSDK)
    private var request: TikTokShareRequest?          // kept until TikTok answers (Share Kit asks for it)
    #endif

    /// The TikTok client key and the redirect link the app was built with (TestFlight secrets), if any.
    var clientKey: String? { Self.configured("TikTokClientKey") }
    var redirectURI: String? { Self.configured("CutSellTikTokRedirectURI") }
    var usesShareKit: Bool {
        #if canImport(TikTokOpenShareSDK)
        return clientKey != nil && redirectURI != nil
        #else
        return false
        #endif
    }

    private static func configured(_ key: String) -> String? {
        guard let value = Bundle.main.object(forInfoDictionaryKey: key) as? String else { return nil }
        let clean = value.trimmingCharacters(in: .whitespaces)
        return clean.isEmpty || clean.hasPrefix("$(") || clean == "unset" ? nil : clean
    }

    /// The whole post. With TikTok's key (Share Kit) TikTok opens with the video in it. Without it, nothing can open TikTok
    /// with a video by itself (27 Dec: it opened empty, and the video was marked as posted), so the iPhone's share sheet
    /// carries the file: she taps TikTok there and it opens with the video. The caption is copied either way.
    /// true = she sent it to an app. It is never marked as posted here: "Did you post it?" asks her.
    @discardableResult
    func post(video: URL, caption: String?, projectID: String, onNotice: ((String) -> Void)? = nil,
              onPosted: (() async -> Void)? = nil, askWhenBack: Bool = true) async -> Bool {
        guard !busy else { return false }
        busy = true
        defer { busy = false }
        copy(caption, onNotice: onNotice)
        let question = PendingPost(id: projectID, onPosted: onPosted)
        CutSellDiagnostics.log("tiktok_post_started", ["share_kit": usesShareKit ? "1" : "0", "caption": caption == nil ? "0" : "1"])
        if usesShareKit {
            guard let identifier = try? await Self.saveToPhotos(video) else {
                notice = "Allow CutSell to add videos to Photos, then try again."
                onNotice?(notice ?? "")
                return false
            }
            pending = askWhenBack ? question : nil
            leftApp = false
            try? await Task.sleep(nanoseconds: 1_200_000_000)       // she sees the notice before TikTok opens
            if shareKit(identifier) { return true }
            pending = nil
        }
        guard await shareSheet(video) else { return false }
        if askWhenBack { askPosted = question }
        return true
    }

    /// Asks "Did you post it?" when she comes back from another app that was opened with her video.
    func askWhenBack(_ projectID: String, onPosted: (() async -> Void)?) {
        pending = PendingPost(id: projectID, onPosted: onPosted)
        leftApp = false
    }

    private func copy(_ caption: String?, onNotice: ((String) -> Void)?) {
        guard let caption, !caption.isEmpty else { return }
        UIPasteboard.general.string = caption
        notice = "Caption copied, paste it in TikTok"
        onNotice?(notice ?? "")
    }

    /// The iPhone's share sheet with this file. true = an app took it (not cancelled, copied or only saved).
    func shareSheet(_ item: Any) async -> Bool {
        guard let root = UIApplication.shared.connectedScenes.compactMap({ ($0 as? UIWindowScene)?.keyWindow?.rootViewController }).first else { return false }
        var top = root
        while let presented = top.presentedViewController, !presented.isBeingDismissed { top = presented }
        return await withCheckedContinuation { continuation in
            let sheet = UIActivityViewController(activityItems: [item], applicationActivities: nil)
            sheet.popoverPresentationController?.sourceView = top.view
            var answered = false                                    // iOS can call this more than once
            sheet.completionWithItemsHandler = { activity, _, _, _ in
                guard !answered else { return }
                answered = true
                let took = Self.countsAsSent(activity)
                CutSellDiagnostics.log("share_sheet_done", ["app": activity?.rawValue ?? "none", "sent": took ? "1" : "0"])
                continuation.resume(returning: took)
            }
            top.present(sheet, animated: true)
        }
    }

    nonisolated static func countsAsSent(_ activity: UIActivity.ActivityType?) -> Bool {
        guard let activity else { return false }
        return ![.saveToCameraRoll, .copyToPasteboard, .airDrop, .addToReadingList, .print, .assignToContact].contains(activity)
    }

    /// Shop board (PO 11 Nov 2026): "Post as TikTok photo". The same path as a video: the picture is saved to Photos,
    /// the caption copied and TikTok opens (Share Kit with the photo when CutSell has its TikTok key).
    func postPhoto(_ image: UIImage, caption: String?, onNotice: ((String) -> Void)? = nil) async {
        guard !busy else { return }
        busy = true
        defer { busy = false }
        copy(caption, onNotice: onNotice)
        CutSellDiagnostics.log("tiktok_photo_post_started", ["share_kit": usesShareKit ? "1" : "0"])
        if usesShareKit {
            guard let identifier = try? await Self.savePhotoToPhotos(image) else {
                notice = "Allow CutSell to add photos to Photos, then try again."
                onNotice?(notice ?? "")
                return
            }
            pending = nil
            try? await Task.sleep(nanoseconds: 1_200_000_000)
            if shareKit(identifier, photo: true) { return }
        }
        _ = await shareSheet(image)
    }

    static func savePhotoToPhotos(_ image: UIImage) async throws -> String {
        let status = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
        guard status == .authorized || status == .limited else { throw CocoaError(.userCancelled) }
        var identifier: String?
        try await PHPhotoLibrary.shared().performChanges {
            identifier = PHAssetChangeRequest.creationRequestForAsset(from: image).placeholderForCreatedAsset?.localIdentifier
        }
        return identifier ?? ""
    }

    #if canImport(TikTokOpenShareSDK)
    private func shareKit(_ identifier: String, photo: Bool = false) -> Bool {
        guard let redirectURI else { return false }
        let request = TikTokShareRequest(localIdentifiers: [identifier], mediaType: photo ? .image : .video, redirectURI: redirectURI)
        self.request = request
        let sent = request.send { [weak self] response in
            Task { @MainActor in
                self?.request = nil
                if let share = response as? TikTokShareResponse, share.errorCode != .noError {
                    CutSellDiagnostics.log("tiktok_share_kit_failed", ["code": "\(share.errorCode.rawValue)"])
                }
            }
        }
        CutSellDiagnostics.log("tiktok_opened", ["how": sent ? "share_kit" : "share_kit_unavailable"])
        return sent
    }
    #else
    private func shareKit(_ identifier: String, photo: Bool = false) -> Bool { false }
    #endif

    /// Scene phases: leaving for TikTok, then coming back → "Did you post it?"
    func sceneChanged(_ phase: ScenePhase) {
        switch phase {
        case .background: if pending != nil { leftApp = true }
        case .active:
            if leftApp, let pending {
                askPosted = pending
                self.pending = nil
                leftApp = false
            }
        default: break
        }
    }

    /// TikTok Share Kit's answer (its URL scheme / redirect link). Anything else is not TikTok's.
    static func handle(_ url: URL) {
        #if canImport(TikTokOpenShareSDK)
        _ = TikTokURLHandler.handleOpenURL(url)
        #endif
    }

    /// Probe only: as if she came back from TikTok.
    func simulateReturn() {
        if let pending { askPosted = pending; self.pending = nil }
    }

    static func saveToPhotos(_ file: URL) async throws -> String {
        let status = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
        guard status == .authorized || status == .limited else { throw CocoaError(.userCancelled) }
        var identifier: String?
        try await PHPhotoLibrary.shared().performChanges {
            identifier = PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: file)?.placeholderForCreatedAsset?.localIdentifier
        }
        return identifier ?? ""
    }
}

/// The big "Post to TikTok" button. The official TikTok logo shows when the "TikTokLogo" asset from TikTok's brand
/// kit is in the app (never redrawn here); until then the button is text only.
struct PostToTikTokButton: View {
    let title: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                if UIImage(named: "TikTokLogo") != nil {
                    Image("TikTokLogo").resizable().scaledToFit().frame(height: 22)
                }
                Text(L10n.tr(title)).font(CS.inter(16, .bold))
            }
            .foregroundStyle(.white)
            .frame(maxWidth: .infinity).frame(height: 52)
            .softPuff(.blue, in: Capsule())     // White Indigo primary (Figma 1209:170)
        }
        .accessibilityIdentifier("postToTikTok")
    }
}

/// "Did you post it?" after coming back from TikTok (any screen).
struct TikTokReturnPrompt: ViewModifier {
    @ObservedObject private var poster = TikTokPoster.shared
    @Environment(\.scenePhase) private var phase

    func body(content: Content) -> some View {
        content
            .onChange(of: phase) { _, value in poster.sceneChanged(value) }
            .alert(L10n.tr("Did you post it?"), isPresented: Binding(get: { poster.askPosted != nil }, set: { if !$0 { poster.askPosted = nil } }),
                   presenting: poster.askPosted) { post in
                Button(L10n.tr("Yes, posted")) {
                    Task { await post.onPosted?() }
                    CutSellDiagnostics.log("tiktok_post_answer", ["posted": "1"])
                }
                Button(L10n.tr("Not yet"), role: .cancel) { CutSellDiagnostics.log("tiktok_post_answer", ["posted": "0"]) }
            } message: { _ in
                Text(L10n.tr("We'll mark the video as posted in your plan."))
            }
    }
}

extension View {
    func tiktokReturnPrompt() -> some View { modifier(TikTokReturnPrompt()) }
}
