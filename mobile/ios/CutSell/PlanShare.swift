import SwiftUI

/// Sharing a planned video (PO 27 Dec 2026: a pop-up, no longer a screen). CutSell cannot see what happens inside TikTok or
/// Instagram, so nothing is marked as posted by itself: back here "Did you post it?" asks, and only her Yes counts.
@MainActor
final class PlanPoster: ObservableObject {
    @Published var notice: String?
    @Published private(set) var busy = false

    /// true = the video went to an app (the share sheet with the file, or the app opened on the video).
    func share(_ slot: PlanSlot, caption: String?, session: CutSellSession?) async -> Bool {
        guard !busy else { return false }
        busy = true
        notice = nil
        defer { busy = false }
        let file: URL
        do { file = try await PostExporter.shared.file(for: slot.projectID, session: session) } catch {
            notice = "The video couldn’t be prepared. Check your connection and try again."
            return false
        }
        let network = PostNetwork.of(slot.projectID)
        let posted: () async -> Void = { await Self.markPosted(slot.projectID, session: session) }
        if network == .instagram, let identifier = await savedToPhotos(file), let link = Self.instagram(identifier),
           UIApplication.shared.canOpenURL(link) {
            // Instagram opens on this video of Photos.
            UIPasteboard.general.string = caption ?? ""
            TikTokPoster.shared.askWhenBack(slot.projectID, onPosted: posted)
            return await UIApplication.shared.open(link)
        }
        return await TikTokPoster.shared.post(video: file, caption: caption, projectID: slot.projectID, onPosted: posted)
    }

    static func instagram(_ identifier: String) -> URL? {
        guard let id = identifier.addingPercentEncoding(withAllowedCharacters: .alphanumerics) else { return nil }
        return URL(string: "instagram://library?LocalIdentifier=\(id)")
    }

    func save(_ slot: PlanSlot, session: CutSellSession?) async {
        guard !busy else { return }
        busy = true
        notice = nil
        defer { busy = false }
        do {
            let file = try await PostExporter.shared.file(for: slot.projectID, session: session)
            if await savedToPhotos(file) != nil { notice = "Saved to Photos" }
        } catch { notice = "The video couldn’t be prepared. Check your connection and try again." }
    }

    /// On this iPhone at once (Edits › Posted), then on the server.
    static func markPosted(_ projectID: String, session: CutSellSession?) async {
        PostedLedger.add(projectID)
        PlanMissedLedger.remove(projectID)
        do { try await PlanWeekStore.shared.markPosted(projectID: projectID, session: session) } catch {
            CutSellDiagnostics.log("plan_mark_posted_failed", Retry.fields(error))
        }
        PlanWeekStore.shared.objectWillChange.send()
    }

    private func savedToPhotos(_ file: URL) async -> String? {
        do { return try await TikTokPoster.saveToPhotos(file) } catch {
            notice = "Allow CutSell to add videos to Photos."
            return nil
        }
    }
}

struct PlanSharePop: View {
    let slot: PlanSlot
    /// Its day, time or network.
    let onChange: () -> Void
    let onDone: () -> Void
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var store = PlanWeekStore.shared
    @ObservedObject private var exporter = PostExporter.shared
    @StateObject private var poster = PlanPoster()
    @State private var caption: String?
    @State private var draft = ""
    @State private var editing = false

    private var network: String { PostNetwork.of(slot.projectID).rawValue }
    private var when: String {
        let day = slot.date == store.today ? L10n.tr("Today") : PlanPickPop.dayName(slot.date)
        return "\(day) · \(PlanDay.clock(slot.time)) · \(network)"
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(alignment: .top) {
                PlanPopVideo(projectID: slot.projectID, title: slot.product ?? L10n.tr("Video"), line: when)
                Button(L10n.tr("Change"), action: onChange).font(CS.jakarta(14, .bold)).foregroundStyle(PlanLook.blue)
                    .buttonStyle(.plain).frame(height: 44).padding(.trailing, 6)
                    .accessibilityIdentifier("shareChange")
            }
            captionCard.padding(.top, 18)
            if let notice = poster.notice {
                Text(L10n.tr(notice)).font(CS.jakarta(13, .semibold)).foregroundStyle(PlanLook.blue)
                    .multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 12).accessibilityIdentifier("shareNotice")
            }
            HStack(spacing: 9) {
                quiet("arrow.down.to.line", "Save to Photos", id: "shareSave") { Task { await poster.save(slot, session: appState.session) } }
                quiet("checkmark", "Mark as posted", id: "sharePosted") {
                    Task { await PlanPoster.markPosted(slot.projectID, session: appState.session); onDone() }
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
        return VStack(spacing: 9) {
            PlanPopButton(title: title, enabled: !poster.busy, id: "dayShare") {
                Task { if await poster.share(slot, caption: caption, session: appState.session) { onDone() } }
            }
            Text(L10n.tr(network == "Instagram" ? "Instagram opens with your video. The caption is copied: paste it there."
                         : "Tap \(network) in the list: it opens with your video. The caption is copied: paste it there."))
                .font(CS.jakarta(12.5, .medium)).foregroundStyle(PlanLook.soft)
                .multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
        }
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

/// A video marked as posted: where and when it was planned, and "Not posted" to put it back.
struct PlanPostedPop: View {
    let slot: PlanSlot
    let onDone: () -> Void
    @EnvironmentObject private var appState: AppState
    @State private var working = false
    @State private var problem: String?

    var body: some View {
        VStack(spacing: 0) {
            PlanPopVideo(projectID: slot.projectID, title: slot.product ?? L10n.tr("Video"),
                         line: "\(L10n.tr("Posted")) · \(PostNetwork.of(slot.projectID).rawValue) · \(PlanPickPop.dayName(slot.date))")
            Text(L10n.tr("If you did not post it, put it back in your plan.")).font(CS.jakarta(14, .medium)).foregroundStyle(PlanLook.soft)
                .multilineTextAlignment(.center).padding(.top, 18)
            PlanError(text: problem)
            PlanPopButton(title: "Not posted", working: working, id: "postedUndo") {
                Task {
                    working = true
                    defer { working = false }
                    do {
                        try await PlanWeekStore.shared.unmarkPosted(projectID: slot.projectID, session: appState.session)
                        onDone()
                    } catch { problem = "Couldn’t save that. Please try again." }
                }
            }
            .padding(.top, 16)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("postedPop")
    }
}
