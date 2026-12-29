import Foundation
import SwiftUI

// MARK: - Voiceover, part 2: "Match with Selly" (PO 28 Dec, picture Voiceover_en_el_editor.png, screens 4-6)
//
// The server hears her voice and looks at a few still pictures of her clips; its answer is a list of pieces, applied
// here as ONE edit, so the undo arrow brings back what she had. The button shows only when the server can do it.

struct VoiceoverPiece: Equatable {
    let clipID: String
    let start: Double
    let end: Double

    static func list(_ result: JSONValue) -> [VoiceoverPiece] {
        (result["pieces"]?.arrayValue ?? []).compactMap { item in
            guard let id = item["clip_id"]?.stringValue, let start = item["start"]?.doubleValue,
                  let end = item["end"]?.doubleValue, end - start > 0.05 else { return nil }
            return VoiceoverPiece(clipID: id, start: start, end: end)
        }
    }

    /// Her clips cut and placed as the pieces say. The first piece of a clip keeps its id; more pieces of the same clip
    /// are new clips with everything she did to it. nil = a piece names a clip that is no longer there.
    static func apply(_ pieces: [VoiceoverPiece], to selected: [JSONValue]) -> [JSONValue]? {
        let clips = Dictionary(selected.compactMap { clip in clip["clip_id"]?.stringValue.map { ($0, clip) } }, uniquingKeysWith: { a, _ in a })
        var used: [String: Int] = [:]
        var out: [JSONValue] = []
        for piece in pieces {
            guard var clip = clips[piece.clipID]?.objectValue else { return nil }
            let count = (used[piece.clipID] ?? 0) + 1
            used[piece.clipID] = count
            if count > 1 { clip["clip_id"] = .string("\(piece.clipID)_vo\(count)") }
            clip["start"] = .number(piece.start)
            clip["end"] = .number(piece.end)
            clip["speed"] = nil                             // the plan is made at normal speed
            out.append(.object(clip))
        }
        return out.isEmpty ? nil : out
    }

    /// The same parts in the same order (to a hundredth of a second): there was nothing to cut.
    static func same(_ a: [JSONValue], _ b: [JSONValue]) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { x, y in
            x["clip_id"]?.stringValue == y["clip_id"]?.stringValue
                && abs((x["start"]?.doubleValue ?? 0) - (y["start"]?.doubleValue ?? 0)) < 0.011
                && abs((x["end"]?.doubleValue ?? 0) - (y["end"]?.doubleValue ?? 0)) < 0.011
                && (y["speed"]?.doubleValue ?? 1) == 1
        }
    }
}

enum VoiceoverOutcome {
    case changed, unchanged, failed

    var message: String {
        switch self {
        case .changed: return "Your clips follow your voice now"
        case .unchanged: return "Your clips already fit your voice. Nothing to cut."
        case .failed: return "Selly couldn't match your clips. Nothing changed."
        }
    }
}

extension ServerCapabilities {
    private static var voiceoverCached: (value: Bool, at: Date)?

    static func voiceoverMatch() async -> Bool {
        if let voiceoverCached, Date().timeIntervalSince(voiceoverCached.at) < 600 { return voiceoverCached.value }
        struct Answer: Decodable { let voiceover_match: Bool? }
        let answer: Answer? = try? await APIClient.shared.request("/v1/capabilities", timeout: 6)
        let value = answer?.voiceover_match == true
        voiceoverCached = (value, Date())
        return value
    }
}

@MainActor
final class VoiceoverMatcher: ObservableObject {
    /// One at a time in the whole app; the editor of another project does not show it.
    static let shared = VoiceoverMatcher()

    @Published private(set) var available = false
    @Published private(set) var projectID: String?
    var working: Bool { projectID != nil }

    func check() async { available = await ServerCapabilities.voiceoverMatch() }

    /// `say` = a message over the video.
    func start(_ model: DraftEditorViewModel, say: @escaping @MainActor (String) -> Void) {
        guard !working else { return }
        projectID = model.project.projectID
        Task { @MainActor in
            defer { projectID = nil }
            guard await AIConsentCenter.shared.ensure() else { return }
            let before = model.selectedClips
            do {
                struct Body: Encodable { let project_id: String; let user_id: String }
                struct Started: Decodable { let job_id: String }
                let started: Started = try await APIClient.shared.request(
                    "/v1/voiceover/match", method: "POST",
                    body: Body(project_id: model.project.projectID, user_id: model.session.userID), timeout: 30)
                for _ in 0..<200 {
                    let job: JobStatus = try await APIClient.shared.request("/v1/jobs/\(started.job_id)")
                    if job.state == "finished", let result = job.result {
                        guard model.selectedClips == before else { say("Your clips changed. Tap Match with Selly again."); return }
                        let done = await model.applyVoiceover(VoiceoverPiece.list(result))
                        CutSellDiagnostics.log("voiceover_match", ["outcome": "\(done)", "pieces": String(VoiceoverPiece.list(result).count)])
                        say(done.message)
                        return
                    }
                    if ["failed", "canceled", "stopped"].contains(job.state) { break }
                    try await Task.sleep(nanoseconds: 1_500_000_000)
                }
            } catch {
                CutSellDiagnostics.log("voiceover_match_failed", ["error": String("\(error)".prefix(120))])
            }
            say("Selly couldn't match your clips. Nothing changed.")
        }
    }

    #if DEBUG
    func sample(available: Bool, working: Bool) { self.available = available; projectID = working ? "sample" : nil }
    #endif
}

/// Under the timeline of a Voiceover project: what is missing, or "Match with Selly" once the voice is there and saved.
struct VoiceoverBar: View {
    @ObservedObject var model: DraftEditorViewModel
    @ObservedObject var matcher = VoiceoverMatcher.shared
    let onAddClip: () -> Void
    let onMatch: () -> Void

    var body: some View {
        // A VStack, not a Group: with nothing to show a Group is empty and `.task` never ran.
        VStack(spacing: 0) {
            if matcher.projectID == model.project.projectID {
                EmptyView()
            } else if let missing = model.voiceoverMissing {
                VoiceoverMissingBar(seconds: missing, onAdd: onAddClip).padding(.vertical, 8)
            } else if model.canMatchVoice, matcher.available {
                MatchWithSellyButton(action: onMatch).padding(.vertical, 6)
            }
        }
        .task { if model.isVoiceover, model.session.userID != "sample" { await matcher.check() } }
    }
}

struct MatchWithSellyButton: View {
    let action: () -> Void

    var body: some View {
        PrimaryButton(title: "Match with Selly", height: 48, cornerRadius: 24, fontSize: 16, action: action)
            .padding(.horizontal, 20)
            .accessibilityIdentifier("matchWithSelly")
    }
}

/// Over the video while Selly works.
struct SellyMatchingCover: View {
    let projectID: String
    @ObservedObject var matcher = VoiceoverMatcher.shared

    var body: some View {
        if matcher.projectID == projectID { cover }
    }

    private var cover: some View {
        ZStack {
            Color(fixed: 0x0A1020, opacity: 0.72)
            VStack(spacing: 14) {
                ProgressView().controlSize(.large).tint(Color(fixed: 0xFFFFFF))
                Text(L10n.tr("Selly is matching your clips"))
                    .font(CS.inter(15, .bold)).foregroundStyle(Color(fixed: 0xFFFFFF)).multilineTextAlignment(.center)
            }
            .padding(12)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("sellyMatching")
    }
}
