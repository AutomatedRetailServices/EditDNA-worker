import SwiftUI
import UIKit

/// CutSell says which AI services receive the video and asks for "Agree". Without it nothing is uploaded or
/// processed (App Review 5.1.2). PO 27 Dec: it is asked once, right after signing in; whoever taps "Not now" is asked
/// again when they create a video.
@MainActor
final class AIConsentCenter: ObservableObject {
    static let shared = AIConsentCenter()
    /// v2 (27 Dec 2026): the first notice said no picture reached Claude; still pictures do. Everybody is asked again.
    static let key = "cutsell.aiConsent.v2"

    /// The notice was already shown when entering the app (whatever the answer was).
    static let startKey = "cutsell.aiConsent.v2.askedAtStart"

    @Published var asking = false
    @Published private(set) var startPending = AIConsentCenter.asksAtStart(
        agreed: UserDefaults.standard.bool(forKey: AIConsentCenter.key),
        askedBefore: UserDefaults.standard.bool(forKey: AIConsentCenter.startKey),
        environment: ProcessInfo.processInfo.environment)
    /// The notice is on screen as the app's first page: a cut that asks meanwhile waits for that answer.
    var startShowing = false
    private var waiting: [CheckedContinuation<Bool, Never>] = []
    private weak var presented: UIViewController?

    var agreed: Bool { UserDefaults.standard.bool(forKey: Self.key) }

    /// Once per iPhone. UI probes (launched with CUTSELL_* settings) meet it before their first cut, as before.
    nonisolated static func asksAtStart(agreed: Bool, askedBefore: Bool, environment: [String: String]) -> Bool {
        if environment["CUTSELL_CONSENT_START"] == "1" { return true }
        if environment.keys.contains(where: { $0.hasPrefix("CUTSELL_") }) { return false }
        return !agreed && !askedBefore
    }

    /// true when the creator agreed (now or before); false if they closed the notice.
    ///
    /// Build 19: the notice is presented by UIKit on top of WHATEVER is on screen. It used to be a
    /// SwiftUI `.sheet` on the app's root, and the upload screen (a full-screen cover) hid it: the
    /// first cut waited for an "Agree" that never appeared, at "Uploading 0 %", without ever
    /// calling the server (builds 16-18 on a real iPhone).
    func ensure() async -> Bool {
        if agreed { return true }
        CutSellDiagnostics.log("consent_asked", [:])
        return await withCheckedContinuation { continuation in
            waiting.append(continuation)
            guard !asking else { return }
            asking = true
            if !startShowing { present() }
        }
    }

    /// Presents the notice and makes sure it is really on screen: while iOS is still closing the
    /// gallery (or any sheet), a presentation is silently refused, so it tries again every 0.5 s.
    private func present(attempt: Int = 1) {
        guard asking else { return }
        if let presented, presented.viewIfLoaded?.window != nil { return }
        if let top = Self.topViewController(), top.transitionCoordinator == nil, !top.isBeingPresented, !top.isBeingDismissed {
            let host = presented ?? {
                let host = UIHostingController(rootView: AIConsentSheet())
                host.modalPresentationStyle = .pageSheet
                host.isModalInPresentation = true
                return host
            }()
            presented = host
            if host.presentingViewController == nil { top.present(host, animated: true) }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { [weak self] in
            guard let self, self.asking else { return }
            if let shown = self.presented, shown.viewIfLoaded?.window != nil {
                CutSellDiagnostics.log("consent_shown", ["attempt": String(attempt)])
                return
            }
            if attempt % 10 == 0 { CutSellDiagnostics.log("consent_not_shown_yet", ["attempt": String(attempt)]) }
            self.present(attempt: attempt + 1)
        }
    }

    func answer(_ agree: Bool) {
        if agree { UserDefaults.standard.set(true, forKey: Self.key) }
        CutSellDiagnostics.log(agree ? "consent_accepted" : "consent_declined", [:])
        UserDefaults.standard.set(true, forKey: Self.startKey)
        startShowing = false
        if startPending { withAnimation(.easeOut(duration: 0.25)) { startPending = false } }
        asking = false
        presented?.dismiss(animated: true)
        presented = nil
        let all = waiting
        waiting = []
        for continuation in all { continuation.resume(returning: agree) }
    }

    /// The view controller on top of everything (sheets and full-screen covers included).
    static func topViewController() -> UIViewController? {
        let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
        let window = scenes.flatMap(\.windows).first { $0.isKeyWindow } ?? scenes.first?.windows.first
        var top = window?.rootViewController
        while let next = top?.presentedViewController, !next.isBeingDismissed { top = next }
        return top
    }
}

enum AIConsentError: LocalizedError {
    case declined
    var errorDescription: String? { "To make a cut, agree to the AI processing notice." }
}

/// The notice (approved by the PO, 27 Dec: Aviso_de_IA_al_principio.png): short, with the whole explanation behind
/// "See details".
struct AIConsentSheet: View {
    var atStart = false
    @ObservedObject var center = AIConsentCenter.shared
    @State private var details = false

    var body: some View {
        ZStack {
            ScreenBackground()
            VStack(alignment: .leading, spacing: 0) {
                Text(L10n.tr("Selly uses AI to edit your videos"))
                    .font(CS.inter(31, .bold)).foregroundStyle(CS.wiInk)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 64).padding(.bottom, 28)
                VStack(spacing: 12) {
                    card("mic", "Deepgram", "Turns your voice into text.")
                    card("text.alignleft", "Claude, by Anthropic", "Reads that text and sees a few still pictures, never the whole video.")
                }
                Button(L10n.tr("See details")) { details = true }
                    .font(CS.inter(15, .bold)).foregroundStyle(CS.cyan)
                    .frame(maxWidth: .infinity, minHeight: 44)
                    .padding(.top, 12)
                    .accessibilityIdentifier("aiConsentDetails")
                Spacer(minLength: 12)
                PrimaryButton(title: "Agree", height: 56, cornerRadius: 28, fontSize: 17) { center.answer(true) }
                    .accessibilityIdentifier("aiConsentAgree")
                Button(L10n.tr("Not now")) { center.answer(false) }
                    .font(CS.inter(15, .semibold)).foregroundStyle(CS.wiSecondary)
                    .frame(maxWidth: .infinity, minHeight: 44)
                    .padding(.top, 8)
                    .accessibilityIdentifier("aiConsentNotNow")
            }
            .padding(.horizontal, 24).padding(.bottom, 16)
        }
        .presentationDetents([.large])
        .interactiveDismissDisabled()
        .appColorScheme()
        .sheet(isPresented: $details) { AIDetailsView() }
        .onAppear { if atStart { center.startShowing = true; CutSellDiagnostics.log("consent_shown", ["where": "start"]) } }
        .accessibilityIdentifier("aiConsentSheet")
    }

    private func card(_ icon: String, _ name: String, _ text: String) -> some View {
        HStack(alignment: .center, spacing: 16) {
            Image(systemName: icon).font(.system(size: 22, weight: .regular)).foregroundStyle(CS.cyan).frame(width: 28)
            VStack(alignment: .leading, spacing: 4) {
                Text(L10n.tr(name)).font(CS.inter(16, .bold)).foregroundStyle(CS.wiInk)
                Text(L10n.tr(text)).font(CS.inter(14)).foregroundStyle(CS.wiSecondary).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(18)
        .frame(maxWidth: .infinity, minHeight: 86)
        .background(CS.wiPage, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        .shadow(color: Color(fixed: 0x1A2650, opacity: 0.07), radius: 7, y: 4)
    }
}

/// The whole explanation: from the notice and from Profile → Privacy & Data.
struct AIDetailsView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var legal: LegalDocument?

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Text(L10n.tr("How we use AI")).font(CS.inter(23, .bold)).foregroundStyle(CS.wiInk)
                    part("Deepgram", "Turns the speech in your video into text.")
                    part("Claude, by Anthropic", "Reads that text to pick your best takes and to suggest a product if you did not pick one. It sees a few still pictures: from your video to aim the zooms, from your B-roll to place it, from your Voiceover clips to match them to your voice, and the screenshot you add in My idea. It never receives the whole video or the audio.")
                    part("Where your videos are", "Cloudflare and Amazon Web Services store them. Modal renders your cut. No other AI service receives your content.")
                    part("Your content is yours", "We never sell it. You can delete your cuts or your account at any time.")
                    HStack(spacing: 20) {
                        Button(L10n.tr("Privacy Policy")) { legal = .privacy }
                        Button(L10n.tr("Terms of Use")) { legal = .terms }
                    }
                    .font(CS.inter(14, .bold)).foregroundStyle(CS.cyan)
                    .padding(.top, 4)
                }
                .padding(24).padding(.top, 8)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            PrimaryButton(title: "Done", height: 56, cornerRadius: 28, fontSize: 17) { dismiss() }
                .padding(.horizontal, 20).padding(.vertical, 12)
                .accessibilityIdentifier("aiDetailsDone")
        }
        .background(CS.wiPage.ignoresSafeArea())
        .presentationDetents([.fraction(0.8), .large])
        .presentationDragIndicator(.visible)
        .appColorScheme()
        .sheet(item: $legal) { LegalView(document: $0) }
        .accessibilityIdentifier("aiDetails")
    }

    private func part(_ title: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(L10n.tr(title)).font(CS.inter(15, .bold)).foregroundStyle(CS.wiInk)
            Text(L10n.tr(text)).font(CS.inter(14)).foregroundStyle(CS.wiSecondary).fixedSize(horizontal: false, vertical: true)
        }
    }
}

// MARK: - Privacy Policy and Terms of Use inside the app

enum LegalDocument: String, Identifiable {
    case privacy = "privacy_policy"
    case terms = "terms_of_use"
    var id: String { rawValue }
    var title: String { self == .privacy ? "Privacy Policy" : "Terms of Use" }

    /// The text shipped with the app (Legal/*.md).
    var text: String {
        guard let url = Bundle.main.url(forResource: rawValue, withExtension: "md"),
              let text = try? String(contentsOf: url, encoding: .utf8) else { return "" }
        return text
    }
}

struct LegalView: View {
    let document: LegalDocument
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(Array(document.text.components(separatedBy: "\n").enumerated()), id: \.offset) { _, line in
                        lineView(line)
                    }
                }
                .padding(20)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .background(Color(hex: 0x050814).ignoresSafeArea())
            .navigationTitle(L10n.tr(document.title))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button(L10n.tr("Done")) { dismiss() } } }
        }
        .appColorScheme()
        .accessibilityIdentifier("legal_\(document.rawValue)")
    }

    @ViewBuilder
    private func lineView(_ line: String) -> some View {
        if line.hasPrefix("# ") {
            EmptyView()
        } else if line.hasPrefix("## ") {
            Text(line.dropFirst(3)).font(CS.inter(17, .semibold)).foregroundStyle(Color.ink).padding(.top, 8)
        } else if line.hasPrefix("- ") {
            Text(.init("•  " + line.dropFirst(2))).font(CS.inter(14)).foregroundStyle(CS.textSecondaryF)
        } else if !line.trimmingCharacters(in: .whitespaces).isEmpty {
            Text(.init(line)).font(CS.inter(14)).foregroundStyle(CS.textSecondaryF)
        }
    }
}
