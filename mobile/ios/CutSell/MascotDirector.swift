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
    /// PO 22 Dec: peeks from the right and the left, twice, then walks in with the cart (made from `enter`, for Home v3).
    case hide = "mascot_v2_01_hide.mp4"
    case enter = "mascot_v1_03_enter.mp4"             // walks in with the cart, peeks: first launch / back after hours
    case nightA = "mascot_v1_02_night_wake_a.mp4"     // lying with the phone, gets up: back after a while / night
    case nightB = "mascot_v1_08_night_wake_b.mp4"     // same idea, other take
    case joy = "mascot_v1_09_joy.mp4"                 // jumps for joy: a tap / exported or posted
    case cartJump = "mascot_v1_04_cart_jump.mp4"      // hops into the cart: a tap
    case selfie = "mascot_v1_06b_selfie.mp4"           // selfie with a product: a tap
    case ready = "mascot_v1_10_ready.mp4"             // looks at the phone, happy: "your video is ready"

    /// PO 24 Dec: lying down, editing on her phone -- the loop of "Selly is cutting your video" (made from nightB).
    case editing = "mascot_v3_01_editing.mp4"

    static var files: [String] { allCases.map(\.rawValue) }
}

/// Which clip plays when. Pure logic (no player, no clock of its own), so the tests can walk every case.
struct MascotDirector {
    /// Coming back within this time is "a moment" (a wave).
    static let shortAway: TimeInterval = 10 * 60
    /// Coming back after this long (a day or more) it walks in again, like the first time.
    static let longAway: TimeInterval = 24 * 60 * 60
    /// PO 20 Dec ("todos los videos deben estar en constante rotación, él haciendo algo, en Selly y en Home"): after
    /// each clip a short breath on the loop, then the next one of the rotation.
    static let idleNudge: TimeInterval = 1.5
    /// Every clip, in an order that mixes small and big moves (the peeking walk-in and the lying-down ones included).
    static let rotation: [MascotClip] = [.idleAlt, .wave, .hide, .joy, .cartJump, .nightA, .selfie, .ready, .idleAlt, .nightB]
    /// Clips that do not start in the standing pose: they fade in instead of cutting.
    static let fadesIn: Set<MascotClip> = [.enter, .hide, .nightA, .nightB]

    /// The next clip of the rotation after position `index` (wraps around).
    static func ambient(after index: Int) -> (clip: MascotClip, index: Int) {
        let next = (index + 1) % rotation.count
        return (rotation[next], next)
    }
    /// What a tap plays, in turn (never the same one twice in a row).
    static let tapOrder: [MascotClip] = [.joy, .cartJump, .selfie]

    /// PO 21 Dec ("el primer video debe ser ese… cuando aparece escondiéndose"): every launch opens with the walk-in.
    /// PO 22 Dec: "que empiece mirando primero, no caminando en el centro… 2 veces antes de entrar arrastrando el carrito".
    static let launchClip: MascotClip = .hide

    /// `hide` is made for Home (her body goes down behind the white panel); elsewhere, or until it has been
    /// downloaded, the older walk-in plays instead.
    static func playable(_ clip: MascotClip, home: Bool, has: (MascotClip) -> Bool) -> MascotClip {
        clip == .hide && !(home && has(.hide)) ? .enter : clip
    }

    /// The clip when the app comes back to the front (waves, lies and gets up, or walks in).
    /// `lastSeen` = when Home was last on screen (nil = never: the first launch).
    static func opening(now: Date, lastSeen: Date?, isNight: Bool, calendar: Calendar = .current) -> MascotClip {
        guard let lastSeen else { return .hide }                 // first launch: walks in with the cart
        let away = now.timeIntervalSince(lastSeen)
        if away < shortAway { return .wave }                       // back in a moment: waves
        // 19 Dec (PO: "también el de acostada cuando vuelve al app"): back after a while (day or night) it was
        // lying down with its phone and gets up; two takes, one per day, so it is not the same each time.
        if away >= longAway && !isNight { return .hide }          // back after a day or more: walks in again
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

    /// A tap's or an event's clip is never cut by a tap; a rotation clip is (the tap's reaction plays at once).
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
    /// Home's stage answers taps and events; the Selly tab's only plays the rotation.
    var answersTaps = true
    /// false = only the loop (the cutting screen); `celebrates` plays the happy clip once, at 100 %.
    var rotates = true
    var celebrates = false
    /// The clip that repeats underneath (the standing one until this one has been downloaded).
    var loop = MascotClip.idle

    func makeUIView(context: Context) -> StageView {
        let v = StageView()
        v.home = answersTaps
        v.rotates = rotates
        v.start(assets: assets, opening: opening, loop: loop)
        if answersTaps { MascotController.shared.stage = v }
        return v
    }
    func updateUIView(_ view: StageView, context: Context) {
        if celebrates, !view.celebrated { view.celebrated = true; view.play(.ready, force: true) }
    }
    static func dismantleUIView(_ view: StageView, coordinator: ()) { view.stop() }

    /// PO 20 Dec: no flash and no jump when the clip changes. The idle loop plays without a break on the bottom layer
    /// (AVPlayerLooper); each one-shot plays on a layer above it that only shows once its first frame is ready, and at
    /// its end the loop is set back to its first frame (the pose every clip ends in) before the top layer hides.
    final class StageView: UIView {
        private let baseLayer = AVPlayerLayer()
        private let topLayer = AVPlayerLayer()
        private let basePlayer = AVQueuePlayer()
        private let topPlayer = AVPlayer()
        private var looper: AVPlayerLooper?
        private var assets: [MascotClip: URL] = [:]
        private var observer: NSObjectProtocol?
        private var readyWatch: NSKeyValueObservation?
        private var baseWatch: NSKeyValueObservation?
        private var nudge: Timer?
        /// The clip on screen now (nil = the idle loop).
        private(set) var current: MascotClip?
        var home = true
        var rotates = true
        var celebrated = false
        /// The clip on screen is one of the rotation (a tap may cut it).
        private var currentIsAmbient = false
        private var rotationIndex = -1
        var busy: Bool { current != nil && !currentIsAmbient }

        override init(frame: CGRect) {
            super.init(frame: frame)
            backgroundColor = .clear
            for (layer, player) in [(baseLayer, basePlayer as AVPlayer), (topLayer, topPlayer)] {
                layer.player = player
                layer.videoGravity = .resizeAspectFill
                layer.backgroundColor = UIColor.clear.cgColor
                self.layer.addSublayer(layer)
            }
            basePlayer.isMuted = true
            topPlayer.isMuted = true
            topPlayer.actionAtItemEnd = .pause
            setOpacity(topLayer, 0)
        }

        required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

        override func layoutSubviews() {
            super.layoutSubviews()
            CATransaction.begin(); CATransaction.setDisableActions(true)
            baseLayer.frame = bounds
            topLayer.frame = bounds
            CATransaction.commit()
        }

        func start(assets: [MascotClip: URL], opening: MascotClip, loop wanted: MascotClip = .idle) {
            self.assets = assets
            guard let loop = assets[wanted] ?? assets[.idle] else { return }
            let item = AVPlayerItem(asset: AVURLAsset(url: loop))
            looper = AVPlayerLooper(player: basePlayer, templateItem: item)
            observer = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: nil, queue: .main) { [weak self] note in
                guard let self, let ended = note.object as? AVPlayerItem, ended === self.topPlayer.currentItem else { return }
                self.oneShotEnded()
            }
            if opening == .idle {
                // show the loop once its first frame is there (never an empty frame)
                setOpacity(baseLayer, 0)
                baseWatch = baseLayer.observe(\.isReadyForDisplay, options: [.initial, .new]) { [weak self] layer, _ in
                    guard layer.isReadyForDisplay else { return }
                    DispatchQueue.main.async { self?.setOpacity(layer, 1); self?.baseWatch = nil }
                }
            } else {
                setOpacity(baseLayer, 0)            // the opening shows first; the loop appears under it at its end
            }
            basePlayer.play()
            play(opening, force: true)
        }

        /// Plays `clip` once, then the idle loop. `force` cuts whatever is on (opening / coming back).
        func play(_ wanted: MascotClip, force: Bool = false, ambient: Bool = false) {
            let clip = MascotDirector.playable(wanted, home: home, has: { assets[$0] != nil })
            if !force && busy { return }
            currentIsAmbient = ambient
            guard clip != .idle, let url = assets[clip] else {
                current = nil
                setOpacity(baseLayer, 1)
                scheduleNudge()
                return
            }
            current = clip
            nudge?.invalidate()
            let item = AVPlayerItem(asset: AVURLAsset(url: url))
            readyWatch = nil
            topPlayer.replaceCurrentItem(with: item)
            if topLayer.opacity > 0 {
                // already showing a one-shot: the new one replaces it in place
                topPlayer.play()
                return
            }
            readyWatch = topLayer.observe(\.isReadyForDisplay, options: [.new]) { [weak self] layer, _ in
                guard layer.isReadyForDisplay else { return }
                DispatchQueue.main.async {
                    guard let self, self.topPlayer.currentItem === item else { return }
                    self.readyWatch = nil
                    self.topPlayer.play()
                    if MascotDirector.fadesIn.contains(clip), self.baseLayer.opacity > 0 {
                        CATransaction.begin(); CATransaction.setAnimationDuration(0.3)
                        self.topLayer.opacity = 1
                        CATransaction.commit()
                    } else {
                        self.setOpacity(self.topLayer, 1)
                    }
                }
            }
        }

        private func oneShotEnded() {
            // the loop back to its first frame (every clip ends in that pose), then the top layer hides
            basePlayer.seek(to: .zero, toleranceBefore: .zero, toleranceAfter: .zero) { [weak self] _ in
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) {
                    guard let self else { return }
                    self.setOpacity(self.baseLayer, 1)
                    self.setOpacity(self.topLayer, 0)
                    self.topPlayer.replaceCurrentItem(with: nil)
                    self.current = nil
                    self.scheduleNudge()
                }
            }
        }

        private func setOpacity(_ layer: CALayer, _ value: Float) {
            CATransaction.begin(); CATransaction.setDisableActions(true)
            layer.opacity = value
            CATransaction.commit()
        }

        /// After a quiet while on the loop, one small move (then the loop again).
        private func scheduleNudge() {
            nudge?.invalidate()
            guard rotates else { return }
            nudge = Timer.scheduledTimer(withTimeInterval: MascotDirector.idleNudge, repeats: false) { [weak self] _ in
                guard let self, self.current == nil else { return }
                let next = MascotDirector.ambient(after: self.rotationIndex)
                self.rotationIndex = next.index
                self.play(next.clip, ambient: true)
            }
        }

        func stop() {
            nudge?.invalidate()
            readyWatch = nil
            baseWatch = nil
            basePlayer.pause(); topPlayer.pause()
            looper?.disableLooping()
            if let observer { NotificationCenter.default.removeObserver(observer) }
        }
    }
}

extension MascotClip {
    /// Every clip on this iPhone, or nil until all of them are (`hide` may still be missing: `enter` plays instead).
    @MainActor static func urls(_ assets: DesignAssetStore) -> [MascotClip: URL]? {
        var out: [MascotClip: URL] = [:]
        for clip in allCases {
            if let u = assets.url(clip.rawValue) { out[clip] = u } else if clip != .hide && clip != .editing { return nil }
        }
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
