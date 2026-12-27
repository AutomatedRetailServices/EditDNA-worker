import Photos
import SwiftUI

/// Sharing a planned video (PO 27 Dec 2026: a pop-up, no longer a screen). The video is made first and only once it is in
/// Photos does it count as posted; before, it was marked first, and a video that could not be made stayed as "Posted".
@MainActor
final class PlanPoster: ObservableObject {
    @Published var notice: String?
    @Published private(set) var busy = false

    /// true = the video is in Photos, the caption copied, and the network's app was opened.
    func share(_ slot: PlanSlot, caption: String?, session: CutSellSession?) async -> Bool {
        guard !busy else { return false }
        busy = true
        notice = nil
        defer { busy = false }
        let network = PostNetwork.of(slot.projectID)
        let file: URL
        do { file = try await PostExporter.shared.file(for: slot.projectID, session: session) } catch {
            notice = "The video couldn’t be prepared. Check your connection and try again."
            return false
        }
        if network == .tiktok {
            return await TikTokPoster.shared.post(video: file, caption: caption, projectID: slot.projectID, onNotice: { self.notice = $0 },
                                                  askWhenBack: false, onSaved: { await self.markPosted(slot, session: session) })
        }
        // Instagram / Facebook: the video in Photos, the caption copied, their app opens (she posts it there).
        guard await savedToPhotos(file) else { return false }
        UIPasteboard.general.string = caption ?? ""
        notice = "Caption copied · paste it in \(network.rawValue)"
        await markPosted(slot, session: session)
        try? await Task.sleep(nanoseconds: 1_000_000_000)
        for link in network.appURLs {
            if let url = URL(string: link), await UIApplication.shared.open(url) { break }
        }
        return true
    }

    func save(_ slot: PlanSlot, session: CutSellSession?) async {
        guard !busy else { return }
        busy = true
        notice = nil
        defer { busy = false }
        do {
            let file = try await PostExporter.shared.file(for: slot.projectID, session: session)
            if await savedToPhotos(file) { notice = "Saved to Photos" }
        } catch { notice = "The video couldn’t be prepared. Check your connection and try again." }
    }

    /// On this iPhone at once (Edits › Posted), then on the server; if that fails, the next one that reaches it wins.
    func markPosted(_ slot: PlanSlot, session: CutSellSession?) async {
        PostedLedger.add(slot.projectID)
        PlanMissedLedger.remove(slot.projectID)
        do { try await PlanWeekStore.shared.markPosted(projectID: slot.projectID, session: session) } catch {
            CutSellDiagnostics.log("plan_mark_posted_failed", Retry.fields(error))
        }
    }

    private func savedToPhotos(_ file: URL) async -> Bool {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            notice = "Allow CutSell to add videos to Photos."
            return false
        }
        do {
            try await PHPhotoLibrary.shared().performChanges { PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: file) }
            return true
        } catch {
            notice = "Couldn’t save the video. Please try again."
            return false
        }
    }
}

struct PlanSharePop: View {
    let slot: PlanSlot
    let onDone: () -> Void
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var store = PlanWeekStore.shared
    @ObservedObject private var exporter = PostExporter.shared
    @StateObject private var poster = PlanPoster()
    @State private var caption: String?
    @State private var draft = ""
    @State private var editing = false
    @State private var confirming = false

    private var network: String { PostNetwork.of(slot.projectID).rawValue }
    private var when: String {
        let day = slot.date == store.today ? L10n.tr("Today") : PlanPickPop.dayName(slot.date)
        return "\(day) · \(PlanDay.clock(slot.time)) · \(network)"
    }

    var body: some View {
        VStack(spacing: 0) {
            PlanPopVideo(projectID: slot.projectID, title: slot.product ?? L10n.tr("Video"), line: when)
            captionCard.padding(.top, 18)
            if let notice = poster.notice {
                Text(L10n.tr(notice)).font(CS.jakarta(13, .semibold)).foregroundStyle(PlanLook.blue)
                    .multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 12).accessibilityIdentifier("shareNotice")
            }
            HStack(spacing: 9) {
                quiet("arrow.down.to.line", "Save to Photos", id: "shareSave") { Task { await poster.save(slot, session: appState.session) } }
                quiet("checkmark", "Mark as posted", id: "sharePosted") {
                    Task { await poster.markPosted(slot, session: appState.session); onDone() }
                }
            }
            .disabled(poster.busy)
            .padding(.top, 16)
            shareButton.padding(.top, 12)
        }
        .task {
            caption = slot.caption
            if caption == nil { caption = await store.caption(for: slot.projectID, session: appState.session) }
        }
        // PO 26 Oct: she says she is posting it now; then the app opens.
        .alert(L10n.tr("Post on \(network) now?"), isPresented: $confirming) {
            Button(L10n.tr("Yes, I'm posting it")) {
                Task { if await poster.share(slot, caption: caption, session: appState.session) { onDone() } }
            }
            Button(L10n.tr("Not now"), role: .cancel) {}
        } message: {
            Text(L10n.tr("\(slot.product ?? "This video") will be marked as posted and move to Edits › Posted. We'll open \(network) with the video and the caption copied."))
        }
        .alert(L10n.tr("Edit caption"), isPresented: $editing) {
            TextField(L10n.tr("Caption"), text: $draft, axis: .vertical).accessibilityIdentifier("captionField")
            Button(L10n.tr("Save")) { Task { await saveCaption() } }
            Button(L10n.tr("Cancel"), role: .cancel) {}
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("sharePop")
    }

    private var shareButton: some View {
        let title = exporter.progress[slot.projectID].map { "Preparing… \(Int($0 * 100)) %" } ?? "Share to \(network)"
        return PlanPopButton(title: title, enabled: !poster.busy, id: "dayShare") { confirming = true }
    }

    private var captionCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 18) {
                Text(L10n.tr(slot.captionSource == "user" ? "Your caption" : "Suggested caption")).font(CS.jakarta(14, .semibold)).foregroundStyle(PlanLook.soft)
                Spacer(minLength: 0)
                Button(L10n.tr("Edit")) { draft = caption ?? ""; editing = true }.accessibilityIdentifier("captionEdit")
                Button(L10n.tr("Copy")) {
                    UIPasteboard.general.string = caption ?? ""
                    poster.notice = "Caption copied"
                }
                .disabled(caption == nil)
                .accessibilityIdentifier("captionCopy")
            }
            .font(CS.jakarta(14, .bold)).foregroundStyle(PlanLook.blue)
            Text(verbatim: caption ?? L10n.tr("Writing your caption…")).font(CS.jakarta(16, .medium)).foregroundStyle(PlanLook.ink)
                .lineSpacing(3).lineLimit(6).fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, minHeight: 72, alignment: .topLeading)
                .accessibilityIdentifier("dayCaption")
        }
        .padding(18)
        .background(Color(fixed: 0xF5F7FC), in: RoundedRectangle(cornerRadius: 26, style: .continuous))
    }

    private func quiet(_ icon: String, _ title: String, id: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: icon).font(.system(size: 14, weight: .semibold))
                Text(L10n.tr(title)).font(CS.jakarta(14, .bold)).lineLimit(1).minimumScaleFactor(0.7)
            }
            .foregroundStyle(PlanLook.ink)
            .padding(.horizontal, 8).frame(maxWidth: .infinity).frame(height: 50)
            .background(PlanLook.quiet, in: Capsule())
            .contentShape(Capsule())
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier(id)
    }

    private func saveCaption() async {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        do {
            try await store.saveCaption(slot, caption: text, session: appState.session)
            caption = text
            poster.notice = "Caption saved"
        } catch { poster.notice = "Couldn’t save the caption. Please try again." }
    }
}
