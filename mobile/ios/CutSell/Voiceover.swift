import Foundation
import SwiftUI

// MARK: - Voiceover (PO 28 Dec, approved picture Voiceover_en_el_editor.png)
//
// Her clips, in the order she taps them, open in the editor (LocalFirst: they upload behind); there she records her
// voice while the video plays without sound. "Match with Selly" is the second part and is not here yet.

/// The projects made with the Voiceover tool (this iPhone): the editor offers "Record your voice" and says when there
/// is less video than voice.
enum VoiceoverProjects {
    private static let key = "cutsell.voiceoverProjects"
    /// Design screenshots.
    static var sample = false

    static func contains(_ projectID: String) -> Bool {
        (sample && projectID == "sample") || (UserDefaults.standard.stringArray(forKey: key) ?? []).contains(projectID)
    }

    static func add(_ projectID: String) {
        let ids = (UserDefaults.standard.stringArray(forKey: key) ?? []).filter { $0 != projectID }
        UserDefaults.standard.set(Array((ids + [projectID]).suffix(300)), forKey: key)
    }
}

enum VoiceoverMath {
    /// Whole seconds of video missing under the voice (nil = enough; half a second more voice is not worth a warning).
    static func missing(voiceEnd: Double, cut: Double) -> Int? {
        let gap = voiceEnd - cut
        return gap > 0.5 ? Int(gap.rounded(.up)) : nil
    }

    static func missingText(_ seconds: Int) -> String {
        seconds == 1 ? "You need 1 more second" : "You need \(seconds) more seconds"
    }

    static func nextTitle(_ count: Int) -> String {
        count == 0 ? "Next" : count == 1 ? "Next · 1 clip" : "Next · \(count) clips"
    }
}

extension DraftEditorViewModel {
    var isVoiceover: Bool { VoiceoverProjects.contains(project.projectID) }

    /// No voice yet: the mic row says "Record your voice".
    var needsFirstVoice: Bool { isVoiceover && voiceClips.isEmpty && !pendingVoiceOvers.contains { !$0.isMusic } }

    var voiceoverMissing: Int? {
        guard isVoiceover, timelineDuration > 0 else { return nil }
        let ends = voiceClips.map(\.end) + pendingVoiceOvers.filter { !$0.isMusic }.map(\.end)
        return ends.max().flatMap { VoiceoverMath.missing(voiceEnd: $0, cut: timelineDuration) }
    }
}

/// On the empty mic row.
struct RecordYourVoicePill: View {
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Image(systemName: "mic").font(.system(size: 13, weight: .semibold))
                Text(L10n.tr("Record your voice")).font(CS.inter(13, .bold))
            }
            .foregroundStyle(Color(fixed: 0xFFFFFF))
            .padding(.horizontal, 14).frame(height: 30)
            .background(Color(fixed: 0x1B46FA), in: Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("recordYourVoice")
    }
}

/// Under the timeline: her voice is longer than her clips.
struct VoiceoverMissingBar: View {
    let seconds: Int
    let onAdd: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            Text(L10n.tr(VoiceoverMath.missingText(seconds)))
                .font(CS.inter(14, .semibold)).foregroundStyle(CS.wiInk)
                .lineLimit(1).minimumScaleFactor(0.8)
            Spacer(minLength: 0)
            Button(action: onAdd) {
                Text(L10n.tr("Add a clip")).font(CS.inter(14, .bold)).foregroundStyle(Color(fixed: 0xFFFFFF))
                    .padding(.horizontal, 14).frame(height: 34)
                    .background(Color(fixed: 0x1B46FA), in: Capsule())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("voiceoverAddClip")
        }
        .padding(.leading, 16).padding(.trailing, 7).frame(height: 48)
        .background(Color(fixed: 0xFFFFFF), in: Capsule())
        .overlay(Capsule().stroke(CS.wiBorder, lineWidth: 1))
        .padding(.horizontal, 16)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("voiceoverMissing")
    }
}
