import SwiftUI
import UIKit

/// Home's sky by the real sun (PO 25 Dec: "que cambie los tonos del cielo… atardecer, anochecer"; no light blue: the
/// morning keeps the blue of the day). Worked out on the iPhone from its time zone (SunClock): no location permission.
enum HomeSky: String, CaseIterable {
    case day, sunset, night

    /// Sunset colours from 75 minutes before the sun sets until 40 minutes after; then night until it rises.
    static let before: TimeInterval = 75 * 60, after: TimeInterval = 40 * 60

    static func at(_ date: Date, in zone: TimeZone = .current) -> HomeSky {
        let place = SunClock.coordinates(for: zone)
        guard let (rise, set) = SunClock.sunTimes(on: date, latitude: place.lat, longitude: place.lon, zone: zone) else {
            return SunClock.isNight(at: date, in: zone) ? .night : .day          // polar day / night: by the clock
        }
        if date < rise || date >= set.addingTimeInterval(after) { return .night }
        return date >= set.addingTimeInterval(-before) ? .sunset : .day
    }

    /// The clock, the battery and the signal in white.
    var isDark: Bool { self != .day }

    /// The clips' own background, row by row of their 2340, so the screen is never empty before they arrive.
    var stops: [Gradient.Stop] {
        let rows: [(CGFloat, UInt32)]
        switch self {
        case .day: return HomeV3View.sky
        case .sunset: rows = [(82, 0x3B2BD6), (475, 0x5A35DE), (807, 0x9A4FDD), (1140, 0xF0709F), (1382, 0xFFAE8A), (1593, 0xFFE3CC)]
        case .night: rows = [(82, 0x070B2A), (535, 0x0D154A), (928, 0x1C2A86), (1261, 0x4452BE), (1593, 0xA9B1EC)]
        }
        return rows.map { Gradient.Stop(color: Color(fixed: $0.1), location: $0.0 / 2340) }
    }

    var top: Color {
        switch self {
        case .day: Color(fixed: 0x1941FC)
        case .sunset: Color(fixed: 0x3B2BD6)
        case .night: Color(fixed: 0x070B2A)
        }
    }
}

extension MascotClip {
    /// The same clip over another sky ("mascot_v1_07_idle_night.mp4"). `editing` (the cutting screen) has only the day one.
    func file(_ sky: HomeSky) -> String {
        sky == .day || self == .editing ? rawValue : rawValue.replacingOccurrences(of: ".mp4", with: "_\(sky.rawValue).mp4")
    }

    /// Every Home clip over this sky, or nil until all of them are on this iPhone (then Home keeps the day).
    @MainActor static func urls(_ assets: DesignAssetStore, sky: HomeSky) -> [MascotClip: URL]? {
        guard sky != .day else { return urls(assets) }
        var out: [MascotClip: URL] = [:]
        for clip in allCases where clip != .editing {
            guard let url = assets.url(clip.file(sky)) else { return nil }
            out[clip] = url
        }
        return out
    }
}

/// White clock and battery over a dark sky. SwiftUI only offers this by turning the whole app dark, so the answer of the
/// app's own root screen is changed instead; anything shown on top (camera, gallery, sheets) keeps its own.
@MainActor
enum StatusBarInk {
    private(set) static var isLight = false
    private static var installed = false

    static func set(light: Bool) {
        guard let root = UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene })
            .compactMap({ ($0.keyWindow ?? $0.windows.first)?.rootViewController }).first
        else { return }
        install(on: root)
        guard isLight != light else { return }
        isLight = light
        UIView.animate(withDuration: 0.3) { root.setNeedsStatusBarAppearanceUpdate() }
    }

    private static func install(on root: UIViewController) {
        guard !installed, let type = object_getClass(root) else { return }
        installed = true
        let style = #selector(getter: UIViewController.preferredStatusBarStyle)
        let child = #selector(getter: UIViewController.childForStatusBarStyle)
        guard let styleMethod = class_getInstanceMethod(type, style), let childMethod = class_getInstanceMethod(type, child) else { return }
        typealias Style = @convention(c) (UIViewController, Selector) -> UIStatusBarStyle
        typealias Child = @convention(c) (UIViewController, Selector) -> UIViewController?
        let oldStyle = unsafeBitCast(method_getImplementation(styleMethod), to: Style.self)
        let oldChild = unsafeBitCast(method_getImplementation(childMethod), to: Child.self)
        let newStyle: @convention(block) (UIViewController) -> UIStatusBarStyle = { vc in
            MainActor.assumeIsolated { isLight ? .lightContent : oldStyle(vc, style) }
        }
        let newChild: @convention(block) (UIViewController) -> UIViewController? = { vc in
            MainActor.assumeIsolated { isLight ? nil : oldChild(vc, child) }
        }
        class_replaceMethod(type, style, imp_implementationWithBlock(newStyle), method_getTypeEncoding(styleMethod))
        class_replaceMethod(type, child, imp_implementationWithBlock(newChild), method_getTypeEncoding(childMethod))
    }
}
