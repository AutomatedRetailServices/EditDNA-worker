import AVFoundation
import Foundation
import Photos
import SwiftUI

// MARK: - Voiceover (PO 28 Dec, approved picture Voiceover_en_el_editor.png)
//
// Her clips, in the order she taps them, open in the editor (LocalFirst: they upload behind); there she records her
// voice while the video plays without sound. "Match with Selly" is the second part and is not here yet.

/// The projects made with the Voiceover tool (this iPhone): the editor offers "Add your voice" and says when there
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

    /// No voice yet: the mic row says "Add your voice".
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
                Text(L10n.tr("Add your voice")).font(CS.inter(13, .bold))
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

// MARK: - Where the voice comes from (PO 28 Dec, approved picture Voiceover_de_donde_viene_la_voz.png)

enum VoiceSource: String, CaseIterable, Identifiable {
    case record, video, file
    var id: String { rawValue }

    var title: String {
        switch self {
        case .record: return "Record now"
        case .video: return "From a video"
        case .file: return "Audio file"
        }
    }

    var detail: String {
        switch self {
        case .record: return "The video plays while you talk"
        case .video: return "We take only its sound"
        case .file: return "A voice you already have"
        }
    }

    var symbol: String {
        switch self {
        case .record: return "mic"
        case .video: return "video"
        case .file: return "music.note"
        }
    }
}

struct VoiceSourceSheet: View {
    static let height: CGFloat = 344
    let onPick: (VoiceSource) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(L10n.tr("Add your voice")).font(CS.jakarta(22, .bold)).foregroundStyle(CS.wiInk)
                .padding(.leading, 6).padding(.top, 32).padding(.bottom, 6)
            ForEach(VoiceSource.allCases) { source in
                Button { onPick(source) } label: {
                    HStack(spacing: 16) {
                        Image(systemName: source.symbol).font(.system(size: 22, weight: .regular))
                            .foregroundStyle(Color(fixed: 0x1B46FA)).frame(width: 28)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(L10n.tr(source.title)).font(CS.jakarta(16, .bold)).foregroundStyle(CS.wiInk)
                            Text(L10n.tr(source.detail)).font(CS.inter(13)).foregroundStyle(Color(fixed: 0x5B6478))
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, 16).frame(height: 76)
                    .background(Color(fixed: 0xFFFFFF), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 20, style: .continuous).stroke(Color(fixed: 0xE3E8F3), lineWidth: 1.5))
                    .contentShape(Rectangle())
                }
                .buttonStyle(BubblePress())
                .accessibilityIdentifier("voiceSource_\(source.rawValue)")
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 18)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// Once, before the first video or file (like the one of "Music from Files").
struct VoiceRightsAlert: ViewModifier {
    @Binding var source: VoiceSource?
    let onOK: (VoiceSource) -> Void

    func body(content: Content) -> some View {
        content.alert(L10n.tr("Add your voice"), isPresented: Binding(get: { source != nil }, set: { if !$0 { source = nil } }),
                      presenting: source) { chosen in
            Button(L10n.tr("OK")) { onOK(chosen) }
            Button(L10n.tr("Cancel"), role: .cancel) {}
        } message: { _ in
            Text(L10n.tr("Use only audio you own or have rights to."))
        }
    }
}

/// The sound of a gallery video as an .m4a. The copy of the video is thrown away; the one in Photos is never touched.
enum VoiceFromVideo {
    enum Failure: Error { case noSound }
    static let failed = "That video's sound couldn't be read. Nothing changed."

    static func sound(of asset: PHAsset) async throws -> URL {
        let copy = try await GalleryExport.export(asset, name: nil)
        defer { try? FileManager.default.removeItem(at: copy.url) }
        return try await sound(of: copy.url)
    }

    static func sound(of video: URL) async throws -> URL {
        do {
            let voice = try await AudioExtractor.extractWithPeak(from: video)
            guard voice.peak >= AudioExtractor.quietPeak else {
                try? FileManager.default.removeItem(at: voice.url)
                throw Failure.noSound
            }
            return voice.url
        } catch AudioExtractor.Failure.noAudioTrack {
            throw Failure.noSound
        }
    }
}
