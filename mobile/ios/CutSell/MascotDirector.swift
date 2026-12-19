import AVFoundation
import SwiftUI
import UIKit

// MARK: - Selly v4: the new mascot (PO 19 Dec)

/// 19 Dec (PO: "estos videos van a reemplazar el shopping cart mascot" + "determina cómo usar cada video: al
/// tocar la pantalla, cuando inicia el app y cuando la persona vuelve"): ten clips of the new mascot (the white robot
/// with the $ tag and its cart), keyed off her green screen once, all on the same clean blue -> white background,
/// the mascot in the same place and size in every clip (so one can follow another), with a soft floor shadow.
/// They live in R2 (assets/design/v1/), never in this public repository.
enum MascotClip: String, CaseIterable {
    case idle = "mascot_v1_07_idle.mp4"               // standing with the cart, blinking: the loop
    case idleAlt = "mascot_v1_01_idle_alt.mp4"        // the same, moving a little: every ~25 s of quiet
    case wave = "mascot_v1_05_wave.mp4"               // waves hello: opening the app / coming back soon
    case enter = "mascot_v1_03_enter.mp4"             // walks in with the cart, peeks: first launch / back after hours
    case nightA = "mascot_v1_02_night_wake_a.mp4"     // lying with the phone, gets up: back after a while / night
    case nightB = "mascot_v1_08_night_wake_b.mp4"     // same idea, other take
    case joy = "mascot_v1_09_joy.mp4"                 // jumps for joy: a tap / exported or posted
    case cartJump = "mascot_v1_04_cart_jump.mp4"      // hops into the cart: a tap
    case selfie = "mascot_v1_06_selfie.mp4"           // selfie with a product: a tap
    case ready = "mascot_v1_10_ready.mp4"             // looks at the phone, happy: "your video is ready"

    static var files: [String] { allCases.map(\.rawValue) }
}

/// Which clip plays when. Pure logic (no player, no clock of its own), so the tests can walk every case.
struct MascotDirector {
    /// Coming back within this time is "a moment" (a wave).
    static let shortAway: TimeInterval = 10 * 60
    /// Coming back after this long (a day or more) it walks in again, like the first time.
    static let longAway: TimeInterval = 24 * 60 * 60
    /// Quiet seconds on the loop before the small "alive" move.
    static let idleNudge: TimeInterval = 25
    /// What a tap plays, in turn (never the same one twice in a row).
    static let tapOrder: [MascotClip] = [.joy, .cartJump, .selfie]

    /// The clip that opens Home: the app was just started, or came back to the front.
    /// `lastSeen` = when Home was last on screen (nil = never: the first launch).
    static func opening(now: Date, lastSeen: Date?, isNight: Bool, calendar: Calendar = .current) -> MascotClip {
        guard let lastSeen else { return .enter }                 // first launch: walks in with the cart
        let away = now.timeIntervalSince(lastSeen)
        if away < shortAway { return .wave }                       // back in a moment: waves
        // 19 Dec (PO: "también el de acostada cuando vuelve al app"): back after a while (day or night) it was
        // lying down with its phone and gets up; two takes, one per day, so it is not the same each time.
        if away >= longAway && !isNight { return .enter }          // back after a day or more: walks in again
        let day = calendar.ordinality(of: .day, in: .era, for: now) ?? 0
        return day.isMultiple(of: 2) ? .nightA : .nightB
    }

    /// The reaction to a tap, after `last` (the previous tap's reaction, if any).
    static func tap(after last: MascotClip?) -> MascotClip {
        guard let last, let i = tapOrder.firstIndex(of: last) else { return tapOrder[0] }
        return tapOrder[(i + 1) % tapOrder.count]
    }

    enum Event { case videoReady, exported }
    static func clip(for event: Event) -> MascotClip {
        switch event {
        case .videoReady: return .ready
        case .exported: return .joy
        }
    }

    /// A one-shot already playing is never cut by a tap (taps while busy are ignored); events wait for it too.
    static func acceptsTap(busy: Bool) -> Bool { !busy }
}

/// Remembers when Home was last on screen (the opening clip depends on it).
enum MascotMemory {
    private static let key = "cutsell.mascot.lastSeen"
    static var lastSeen: Date? {
        get { UserDefaults.standard.object(forKey: key) as? Date }
        set { UserDefaults.standard.set(newValue, forKey: key) }
    }
}

/// Talks to the stage from the screens (taps, coming back, events).
@MainActor
final class MascotController: ObservableObject {
    static let shared = MascotController()
    fileprivate weak var stage: MascotStage.StageView?
    private var lastTap: MascotClip?

    func tap() {
        guard let stage, MascotDirector.acceptsTap(busy: stage.busy) else { return }
        let clip = MascotDirector.tap(after: lastTap)
        lastTap = clip
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        stage.play(clip)
    }

    /// The app came back to the front (or Home appeared again).
    func cameBack(isNight: Bool) {
        // the first "active" right after Home appeared is the launch itself: its opening clip is already on
        if let seen = MascotMemory.lastSeen, Date().timeIntervalSince(seen) < 5 { return }
        let clip = MascotDirector.opening(now: Date(), lastSeen: MascotMemory.lastSeen, isNight: isNight)
        MascotMemory.lastSeen = Date()
        stage?.play(clip, force: true)
    }

    func leaving() { MascotMemory.lastSeen = Date() }

    func event(_ event: MascotDirector.Event) { stage?.play(MascotDirector.clip(for: event)) }
}

/// Full-screen mascot: an opening clip, then the idle loop; one-shots (taps, events) play once and go back to the
/// loop. Gapless (a queue player); every clip has the mascot in the same place, so a hard cut lines up.
struct MascotStage: UIViewRepresentable {
    let assets: [MascotClip: URL]
    let opening: MascotClip

    func makeUIView(context: Context) -> StageView {
        let v = StageView()
        v.start(assets: assets, opening: opening)
        MascotController.shared.stage = v
        return v
    }
    func updateUIView(_ view: StageView, context: Context) {}
    static func dismantleUIView(_ view: StageView, coordinator: ()) { view.stop() }

    final class StageView: UIView {
        override class var layerClass: AnyClass { AVPlayerLayer.self }
        private var playerLayer: AVPlayerLayer { layer as! AVPlayerLayer }
        private let player = AVQueuePlayer()
        private var assets: [MascotClip: URL] = [:]
        private var observer: NSObjectProtocol?
        private var nudge: Timer?
        /// The clip on screen now (nil = the idle loop).
        private(set) var current: MascotClip?
        var busy: Bool { current != nil && current != .idleAlt }

        func start(assets: [MascotClip: URL], opening: MascotClip) {
            self.assets = assets
            player.isMuted = true
            player.actionAtItemEnd = .advance
            playerLayer.player = player
            playerLayer.videoGravity = .resizeAspectFill
            backgroundColor = .clear
            observer = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: nil, queue: .main) { [weak self] note in
                self?.ended(note.object as? AVPlayerItem)
            }
            play(opening, force: true)
            player.play()
        }

        /// Plays `clip` once, then the idle loop. `force` cuts whatever is on (opening / coming back).
        func play(_ clip: MascotClip, force: Bool = false) {
            guard let url = assets[clip], let loop = assets[.idle] else { return }
            if !force && busy { return }
            player.removeAllItems()
            if clip == .idle {
                current = nil
            } else {
                current = clip
                player.insert(item(url, tag: clip), after: nil)
            }
            player.insert(item(loop, tag: .idle), after: nil)
            player.insert(item(loop, tag: .idle), after: nil)
            player.play()
            scheduleNudge()
        }

        private func ended(_ item: AVPlayerItem?) {
            // the notification fires for every player in the app: only our tagged items count
            guard let item, let tag = item.accessibilityLabel.flatMap(MascotClip.init(rawValue:)) else { return }
            if tag != .idle {                       // a one-shot finished: the loop is next in the queue
                current = nil
                scheduleNudge()
            }
            if let loop = assets[.idle], player.items().count < 3 { player.insert(self.item(loop, tag: .idle), after: nil) }
        }

        /// After a quiet while on the loop, one small move (then the loop again).
        private func scheduleNudge() {
            nudge?.invalidate()
            nudge = Timer.scheduledTimer(withTimeInterval: MascotDirector.idleNudge, repeats: false) { [weak self] _ in
                guard let self, self.current == nil else { return }
                self.play(.idleAlt)
            }
        }

        private func item(_ url: URL, tag: MascotClip) -> AVPlayerItem {
            let item = AVPlayerItem(asset: AVURLAsset(url: url))
            item.accessibilityLabel = tag.rawValue
            return item
        }

        func stop() {
            nudge?.invalidate()
            player.pause(); player.removeAllItems()
            if let observer { NotificationCenter.default.removeObserver(observer) }
        }
    }
}

extension MascotClip {
    /// Every clip on this iPhone, or nil until all of them are (then the older Home show stays).
    @MainActor static func urls(_ assets: DesignAssetStore) -> [MascotClip: URL]? {
        var out: [MascotClip: URL] = [:]
        for clip in allCases { guard let u = assets.url(clip.rawValue) else { return nil }; out[clip] = u }
        return out
    }
}

/// Where the mascot stands in its 1080 × 2340 clips (the screen has the same shape): the tap area around it and
/// the bubble's tail over its head.
enum MascotLayout {
    /// The mascot and its cart: x 216–838, y 722–1314 of 1080 × 2340 (measured on the clips), with some margin.
    static let tapArea = CGRect(x: 0.16, y: 0.28, width: 0.68, height: 0.30)
    /// Over the left of its head (head top at 30.9 % of the height, head 59–77 % of the width).
    static let bubbleTip = CGPoint(x: 0.60, y: 0.296)
}
