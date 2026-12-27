import Foundation
import UIKit
import UserNotifications

// PO 27 Dec 2026: Plan, Batch and Single video on one system (one screen, the rest in pop-ups). The rules, without views
// (unit-tested): the time of each video, what is free to plan, and what was not posted on its day.

enum PlanRules {
    /// The times offered for a video ("Other" opens the clock).
    static let usual = ["09:00", "12:30", "19:00"]

    static func minutes(_ time: String) -> Int {
        let parts = time.split(separator: ":").compactMap { Int($0) }
        return (parts.first ?? 0) * 60 + (parts.count > 1 ? parts[1] : 0)
    }
    static func text(_ minutes: Int) -> String { String(format: "%02d:%02d", minutes / 60, minutes % 60) }

    /// `count` different free times of a day, in order: the usual ones first, then every hour, then every 5 minutes. Two
    /// videos never share a time. Fewer than `count` = the day has no room left.
    static func times(_ count: Int, taken: Set<String>, startAt: String? = nil, notBefore: Int = 0) -> [String] {
        guard count > 0 else { return [] }
        var used = Set(taken.map(minutes))
        var out: [Int] = []
        let first = max(notBefore, startAt.map(minutes) ?? 0)
        func take(_ minute: Int) {
            guard out.count < count, minute >= first, minute <= 23 * 60 + 55, !used.contains(minute) else { return }
            used.insert(minute)
            out.append(minute)
        }
        if let startAt { take(minutes(startAt)) }
        usual.forEach { take(minutes($0)) }
        for hour in stride(from: 9 * 60, through: 22 * 60, by: 60) { take(hour) }
        for minute in stride(from: 0, through: 23 * 60 + 55, by: 5) { take(minute) }
        return out.sorted().map(text)
    }

    /// Today only what is still to come; another day, all of it.
    static func notBefore(day: String, today: String, now: Date = Date()) -> Int {
        guard day == today else { return 0 }
        let c = Calendar.current.dateComponents([.hour, .minute], from: now)
        return (c.hour ?? 0) * 60 + (c.minute ?? 0) + 1
    }

    /// The seven days shown, `week` weeks after today's.
    static func days(from today: String, week: Int) -> [String] { (0..<7).map { PlanDates.adding(week * 7 + $0, to: today) } }

    /// Her ready videos that have no day yet, the ones just made first.
    static func free(_ picks: [PlanPick], slots: [PlanSlot], posted: Set<String>, today: String, first: [String]) -> [PlanPick] {
        let planned = Set(slots.filter { $0.postedAt != nil || $0.date >= today }.map(\.projectID))
        let left = picks.filter { !planned.contains($0.projectID) && !posted.contains($0.projectID) }
        let new = first.compactMap { id in left.first { $0.projectID == id } }
        return new + left.filter { !first.contains($0.projectID) }
    }
}

/// A video that was not posted on its day. Kept on this iPhone: the server forgets past days when the week is built again.
struct PlanMissed: Codable, Equatable, Identifiable {
    let projectID: String
    let date: String
    let time: String
    var id: String { projectID }
}

enum PlanMissedLedger {
    static let daysKept = 7
    private static let key: String = {
        guard ProcessInfo.processInfo.arguments.contains("-CutSellPlanMock") else { return "cutsell.plan.missed" }
        UserDefaults.standard.removeObject(forKey: "cutsell.plan.missed.mock")
        return "cutsell.plan.missed.mock"
    }()

    static var all: [PlanMissed] {
        guard let data = UserDefaults.standard.data(forKey: key) else { return [] }
        return (try? JSONDecoder().decode([PlanMissed].self, from: data)) ?? []
    }
    private static func save(_ list: [PlanMissed]) {
        if let data = try? JSONEncoder().encode(list) { UserDefaults.standard.set(data, forKey: key) }
    }

    /// Past and not posted joins; posted, with a new day, or older than a week leaves.
    static func updated(_ old: [PlanMissed], slots: [PlanSlot], today: String) -> [PlanMissed] {
        let oldest = PlanDates.adding(-daysKept, to: today)
        let gone = Set(slots.filter { $0.postedAt != nil || $0.date >= today }.map(\.projectID))
        let past = slots.filter { $0.postedAt == nil && $0.date < today }
            .map { PlanMissed(projectID: $0.projectID, date: $0.date, time: $0.time) }
        let kept = old.filter { missed in !past.contains { $0.projectID == missed.projectID } }
        return (kept + past).filter { !gone.contains($0.projectID) && $0.date >= oldest && $0.date < today }
            .sorted { ($0.date, $0.time) < ($1.date, $1.time) }
    }

    static func record(_ state: PlanState?) {
        guard let state else { return }
        let now = updated(all, slots: state.week?.slots ?? [], today: state.today)
        if now != all { save(now) }
    }
    static func remove(_ projectID: String) { save(all.filter { $0.projectID != projectID }) }
}

// MARK: - The store's side

extension PlanWeekStore {
    var today: String { state?.today ?? PlanDay.iso.string(from: Date()) }
    var slots: [PlanSlot] { state?.week?.slots ?? [] }
    var remindersOn: Bool { state?.prefs.remind ?? true }

    func slots(on day: String) -> [PlanSlot] { slots.filter { $0.date == day }.sorted { $0.time < $1.time } }

    enum PutError: Error { case dayIsFull }

    /// Puts these videos on a day, each at its own free time, saved at once. Returns the times.
    @discardableResult
    func put(_ ids: [String], on day: String, startAt: String? = nil, session: CutSellSession?) async throws -> [String] {
        let taken = Set(slots(on: day).filter { !ids.contains($0.projectID) }.map(\.time))
        let times = PlanRules.times(ids.count, taken: taken, startAt: startAt, notBefore: PlanRules.notBefore(day: day, today: today))
        guard times.count == ids.count else { throw PutError.dayIsFull }
        try await put(zip(ids, times).map { ($0, day, $1) }, session: session)
        return times
    }

    /// Several videos, each with its day and time (also "Fill it for me").
    func put(_ items: [(projectID: String, date: String, time: String)], session: CutSellSession?) async throws {
        // Keeps going if she locks the iPhone or leaves the app while the plan is saved (PO 4 Nov).
        let task = UIApplication.shared.beginBackgroundTask(withName: "plan-week")
        defer { if task != .invalid { UIApplication.shared.endBackgroundTask(task) } }
        try await schedule(items, times: state?.prefs.postingTimes ?? PlanRules.usual, days: state?.prefs.days ?? Array(0..<7),
                           start: today, session: session)
        for item in items { PlanLater.remove(item.projectID); PlanMissedLedger.remove(item.projectID) }
        PostPrefetch.schedule()
        if remindersOn { await Self.askForReminders() }
    }

    static func askForReminders() async {
        _ = try? await UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound, .badge])
        PostReminders.shared.schedule(shared.state)
    }

    /// Out of the plan (also one that was not posted on its day): free again.
    func takeOut(_ projectID: String, session: CutSellSession?) async throws {
        if let slot = slots.first(where: { $0.projectID == projectID }) { try await remove(slot, session: session) }
        PlanMissedLedger.remove(projectID)
        objectWillChange.send()
    }

    func freeVideos(projects: [Project], catalog: CatalogStore) -> [PlanPick] {
        PlanRules.free(plannable(projects: projects, catalog: catalog), slots: slots, posted: Set(PostedLedger.all.keys), today: today,
                       first: preselect + PlanLater.all.filter { !preselect.contains($0) })
    }

    /// Not posted on their day (still ready, not personal).
    func missed(projects: [Project], catalog: CatalogStore) -> [PlanSlot] {
        let picks = Dictionary(plannable(projects: projects, catalog: catalog).map { ($0.projectID, $0) }, uniquingKeysWith: { a, _ in a })
        return PlanMissedLedger.all.compactMap { missed in
            guard let pick = picks[missed.projectID], !PostedLedger.contains(missed.projectID) else { return nil }
            return slots.first { $0.projectID == missed.projectID }
                ?? PlanSlot(date: missed.date, time: missed.time, projectID: missed.projectID, pinned: true, product: pick.product, brand: pick.brand,
                            productID: nil, mixCode: nil, source: nil, postedAt: nil, caption: nil, captionSource: nil, durationSec: nil)
        }
    }
}
