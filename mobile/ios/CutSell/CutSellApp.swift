import SwiftUI
import UIKit

final class CutSellAppDelegate: NSObject, UIApplicationDelegate {
    func application(_ application: UIApplication,
                     didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        // Build 24: Background App Refresh checks cuts still being made.
        MainActor.assumeIsolated {
            BackgroundFollow.register()
            // Plan my week: tomorrow's videos exported at night (WiFi + charging); reminders open their Day.
            PostPrefetch.register()
            PostReminders.shared.install()
        }
        return true
    }

    func application(
        _ application: UIApplication,
        handleEventsForBackgroundURLSession identifier: String,
        completionHandler: @escaping () -> Void
    ) {
        guard identifier == BackgroundPartUploader.sessionIdentifier else {
            completionHandler()
            return
        }
        BackgroundPartUploader.shared.acceptBackgroundEventsCompletion(completionHandler)
        // Build 22: iOS woke CutSell because parts finished with the app closed: keep some time to
        // complete the upload and start the cut.
        MainActor.assumeIsolated { PendingUploadFinisher.wokeForUploads() }
    }
    // 23 Oct: Apple push token (the server sends "your videos are ready", also with CutSell closed).
    func application(_ application: UIApplication, didRegisterForRemoteNotificationsWithDeviceToken deviceToken: Data) {
        MainActor.assumeIsolated { PushRegistration.received(deviceToken) }
    }

    func application(_ application: UIApplication, didFailToRegisterForRemoteNotificationsWithError error: Error) {
        MainActor.assumeIsolated { PushRegistration.failed(error) }
    }
}

@main
struct CutSellApp: App {
    @UIApplicationDelegateAdaptor(CutSellAppDelegate.self) private var appDelegate
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var appState = AppState()
    @StateObject private var notificationCenter = NotificationCenterModel()
    @StateObject private var language = L10n.shared

    var body: some Scene {
        WindowGroup {
            #if DEBUG
            if let screen = DesignScreenshots.requestedScreen {
                DesignScreenshotRoot(screen: screen)
            } else {
                mainRoot
            }
            #else
            mainRoot
            #endif
        }
    }

    private var mainRoot: some View {
        // The AI notice is presented by AIConsentCenter itself (on top of any cover or sheet).
        RootView()
                // You → Language: the whole app re-draws in the new language at once.
                .id(language.code)
                .environment(\.locale, L10n.locale)
                .environmentObject(language)
                .onOpenURL { TikTokPoster.handle($0) }            // TikTok Share Kit answers here
                .onContinueUserActivity(NSUserActivityTypeBrowsingWeb) { activity in
                    if let url = activity.webpageURL { TikTokPoster.handle(url) }
                }
                .environmentObject(appState)
                .environmentObject(notificationCenter)
                .task {
                    EditorAudio.setUpAtLaunch()
                    await notificationCenter.requestPermission()
                    await appState.bootstrap()
                    if let session = appState.session {
                        await notificationCenter.refresh(session: session, surfaceLocalAlerts: false)
                    }
                    // PO 26 Nov ("¿por qué el ícono tiene 44 notificaciones?"): opening the app clears the red number.
                    notificationCenter.markAllRead()
                    await PushRegistration.start()
                    // Build 22: an upload whose parts are all on R2 is completed and its cut started.
                    if await PendingUploadFinisher.run(session: appState.session, reason: "launch", resumeUpload: { record in
                        await ResumeRunner.resume(record, appState: appState)
                    }) > 0 {
                        try? await appState.refreshProjects()
                    }
                }
                .onChange(of: scenePhase) { _, phase in
                    if phase == .background { BackgroundFollow.enteredBackground(); PostPrefetch.schedule() }
                    guard phase == .active, appState.session != nil else { return }
                    Task {
                        do {
                            try await appState.refreshProjects()
                        } catch {
                            await appState.recoverIfUnauthorized(error)
                        }
                        await PlanWeekStore.shared.refresh(session: appState.session)
                        if let current = appState.session {
                            await notificationCenter.refresh(session: current)
                        }
                        notificationCenter.markAllRead()
                        if await PendingUploadFinisher.run(session: appState.session, reason: "reopen", resumeUpload: { record in
                        await ResumeRunner.resume(record, appState: appState)
                    }) > 0 {
                            try? await appState.refreshProjects()
                        }
                    }
                }
    }
}

struct RootView: View {
    @EnvironmentObject private var appState: AppState
    /// 7 Dec (PO on build 135: "dura 1 seg y no se ve nada"): the splash stays until its animation has been seen
    /// (cart in, brake, dots: about 1.8 s), even when the app is ready sooner.
    @State private var splashSeen = false
    @ObservedObject private var consent = AIConsentCenter.shared

    var body: some View {
        Group {
            if appState.isBootstrapping || !splashSeen {
                // 2 Dec (PO): the new launch screen, the logo's cart rushes in and brakes on "CutSell.ai".
                SplashCartView()
                    .task {
                        try? await Task.sleep(nanoseconds: 1_800_000_000)
                        withAnimation(.easeOut(duration: 0.25)) { splashSeen = true }
                    }
            } else if let error = appState.bootstrapError {
                ContentUnavailableView {
                    Label(L10n.tr("Couldn’t start CutSell"), systemImage: "exclamationmark.triangle")
                } description: {
                    Text(L10n.tr(error))
                } actions: {
                    Button(L10n.tr("Try Again")) {
                        Task { await appState.bootstrap() }
                    }
                    .buttonStyle(.borderedProminent)
                }
            } else if appState.needsSignIn {
                WelcomeView()
            } else if consent.startPending {
                AIConsentSheet(atStart: true)          // once, right after signing in (PO 27 Dec)
            } else {
                MainTabView(initialTab: L10n.takeReopenTab() ?? .create)
            }
        }
        .appColorScheme()
        .alert(
            L10n.tr("Signed in"),
            isPresented: Binding(
                get: { appState.accountNotice != nil },
                set: { if !$0 { appState.accountNotice = nil } }
            )
        ) {
            Button(L10n.tr("OK"), role: .cancel) { appState.accountNotice = nil }
        } message: {
            Text(L10n.tr(appState.accountNotice ?? ""))
        }
    }
}
