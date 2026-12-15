import Foundation

/// The two-line greeting on Home and Selly, like ChatGPT (PO 13 Dec 2026, Figma 3258:2 "Nav v2 · saludos").
/// Line 1 greets by sale date > day of the week > hour (with her first name about half the time); line 2 asks
/// something the app really does. Worked out on the iPhone from its clock: no server, no cost. Never promises sales.
enum SellyGreeting {
    struct Lines: Equatable { let first: String; let second: String }

    enum Moment: Equatable { case morning, afternoon, evening, lateNight }
    enum SaleDay: Equatable { case blackFridaySoon, cyberMonday, holidays, newYear }

    static func moment(_ date: Date, calendar: Calendar = .current) -> Moment {
        switch calendar.component(.hour, from: date) {
        case 5..<11: return .morning
        case 11..<17: return .afternoon
        case 17..<22: return .evening
        default: return .lateNight
        }
    }

    /// Black Friday = the day after the 4th Thursday of November.
    static func blackFriday(year: Int, calendar: Calendar = .current) -> Date? {
        var parts = DateComponents(year: year, month: 11, weekday: 5, weekdayOrdinal: 4)
        parts.hour = 12
        guard let thanksgiving = calendar.date(from: parts) else { return nil }
        return calendar.date(byAdding: .day, value: 1, to: thanksgiving)
    }

    static func saleDay(_ date: Date, calendar: Calendar = .current) -> SaleDay? {
        let day = calendar.startOfDay(for: date)
        let parts = calendar.dateComponents([.year, .month, .day], from: date)
        if let friday = blackFriday(year: parts.year ?? 0, calendar: calendar).map(calendar.startOfDay) {
            let days = calendar.dateComponents([.day], from: day, to: friday).day ?? 99
            if (0...6).contains(days) { return .blackFridaySoon }          // the week before, and the day itself
            if days == -3 { return .cyberMonday }                         // the Monday after
        }
        if parts.month == 12, (15...31).contains(parts.day ?? 0) { return .holidays }
        if parts.month == 1, (1...3).contains(parts.day ?? 0) { return .newYear }
        return nil
    }

    /// Every line 1 that fits now ({name} = her first name; those are left out when there is no name).
    static func firstOptions(_ date: Date, name: String, calendar: Calendar = .current) -> [String] {
        let named: [String]
        let plain: [String]
        if let sale = saleDay(date, calendar: calendar) {
            switch sale {
            case .blackFridaySoon: return ["Black Friday is coming 🛍"]
            case .cyberMonday: return ["Cyber Monday 💻"]
            case .holidays: return ["Happy holidays 🎄"]
            case .newYear: return ["Happy New Year 🎆"]
            }
        }
        switch calendar.component(.weekday, from: date) {
        case 2: return ["Happy Monday 💪"]
        case 6: return ["Happy Friday 🎉"]
        case 1: return ["Happy Sunday 🌱"]
        default: break
        }
        switch moment(date, calendar: calendar) {
        case .morning: (named, plain) = (["Morning, {name} ✌️"], ["Good morning ☕", "Rise and shine ☀️"])
        case .afternoon: (named, plain) = (["Hey, {name} 👋"], ["Good afternoon 🌤"])
        case .evening: (named, plain) = (["Evening, {name} 🌙"], ["Hey there ✨"])
        case .lateNight: (named, plain) = (["Still up, {name}? 🌙"], ["Night owl mode 🦉"])
        }
        return name.isEmpty ? plain : named + plain
    }

    static let anyDay = ["What are we selling today?", "Got a video for me?",
                         "Which product are we showing today?", "What should we make today?"]

    /// Every line 2 that fits now (always something the app does).
    static func secondOptions(_ date: Date, calendar: Calendar = .current) -> [String] {
        if saleDay(date, calendar: calendar) != nil { return ["Let's make your sale videos", "Ready for your holiday posts?"] }
        var options = anyDay
        switch calendar.component(.weekday, from: date) {
        case 1, 2: options += ["Ready to plan your week?", "Want to batch this week's videos?"]
        case 6: options += ["Let's get your weekend videos ready"]
        default: break
        }
        if moment(date, calendar: calendar) == .lateNight { options += ["Quick edit before bed?"] }
        return options
    }

    /// The greeting for now. `pick` chooses among the options (random in the app, fixed in tests); the last
    /// shown pair is never shown twice in a row. First time in the app: Selly introduces herself.
    static func lines(now: Date = Date(), name: String, firstTime: Bool, last: Lines?,
                      calendar: Calendar = .current, translate: (String) -> String = { $0 },
                      pick: (Int) -> Int = { Int.random(in: 0..<$0) }) -> Lines {
        if firstTime { return Lines(first: translate("Hi, I'm Selly 👋"), second: translate("Send me a video and I'll edit it for you")) }
        let firsts = firstOptions(now, name: name, calendar: calendar).map { translate($0).replacingOccurrences(of: "{name}", with: name) }
        let seconds = secondOptions(now, calendar: calendar).map(translate)
        var all: [Lines] = []
        for first in firsts { for second in seconds { all.append(Lines(first: first, second: second)) } }
        let fresh = all.filter { $0 != last }
        let pool = fresh.isEmpty ? all : fresh
        return pool[max(0, min(pool.count - 1, pick(pool.count)))]
    }
}

/// The greeting shared by Home and Selly (the same words on both), picked once per app visit and kept as "last"
/// so the next visit says something else.
@MainActor
final class GreetingStore {
    static let shared = GreetingStore()
    private(set) var current: SellyGreeting.Lines?

    private let lastKey = "cutsell.greeting.last"
    private let seenKey = "cutsell.greeting.seen"

    func lines(name: String) -> SellyGreeting.Lines {
        if let current { return current }
        let defaults = UserDefaults.standard
        let last = (defaults.array(forKey: lastKey) as? [String]).flatMap { $0.count == 2 ? SellyGreeting.Lines(first: $0[0], second: $0[1]) : nil }
        let next = SellyGreeting.lines(name: name, firstTime: !defaults.bool(forKey: seenKey), last: last,
                                      translate: { L10n.tr($0) })
        defaults.set(true, forKey: seenKey)
        defaults.set([next.first, next.second], forKey: lastKey)
        current = next
        return next
    }

    /// A new visit (the app came back to the front): pick again next time.
    func reset() { current = nil }
}

import SwiftUI

/// Figma 3256:121 / 3256:282: centred, two lines -- SemiBold 24 white, then Medium 22 white 72 %.
struct SellyGreetingView: View {
    let name: String
    var compact = false
    /// Kept for old callers; Nav v5 (PO 13 Dec, Figma 3267:2 / 3267:133) puts the greeting on the blue everywhere.
    var onLight = false
    @State private var lines: SellyGreeting.Lines?
    @ObservedObject private var sun = SunClock.shared

    /// Nav v5 (PO 13 Dec, measured from ChatGPT): SF Pro 20 Regular on both lines, tracking -0.45,
    /// baselines 29 pt apart; white over the soft lilac #BFC6EE so both read on the CutSell blue.
    static let size: CGFloat = 20
    static let lineGap: CGFloat = 29 - 24           // 29 pt baselines minus SF Pro 20's own line height (~24)
    static let secondColor: UInt32 = 0xBFC6EE
    /// Nav v7 (PO 15 Dec, Figma 3271:2): lower now, on the light part by day -> dark like ChatGPT by day.
    static let dayFirst: UInt32 = 0x0D0D0D
    static let daySecond: UInt32 = 0x5D5D5D

    var body: some View {
        let size = compact ? Self.size - 2 : Self.size
        VStack(spacing: Self.lineGap) {
            Text(verbatim: lines?.first ?? " ").font(.system(size: size, weight: .regular)).tracking(-0.45)
                .foregroundStyle(sun.isNight ? Color.white : Color(fixed: Self.dayFirst))
            Text(verbatim: lines?.second ?? " ").font(.system(size: size, weight: .regular)).tracking(-0.45)
                .foregroundStyle(Color(fixed: sun.isNight ? Self.secondColor : Self.daySecond))
        }
        .multilineTextAlignment(.center)
        .lineLimit(1)
        .minimumScaleFactor(0.8)
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("sellyGreeting")
        .onAppear { lines = GreetingStore.shared.lines(name: name) }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didEnterBackgroundNotification)) { _ in
            GreetingStore.shared.reset()
        }
    }
}
