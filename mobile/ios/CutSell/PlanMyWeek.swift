import SwiftUI
import UserNotifications

// The model of Week Plan: her Ready videos, the automatic distribution ("Fill it for me"), where each one is posted and
// what she already posted. The screens are in PlanView, WeekPlanView and PlanShare.

/// A Ready video she can plan.
struct PlanPick: Identifiable, Hashable {
    let projectID: String
    let brand: String?
    let product: String?
    var id: String { projectID }
    /// The tile's name and the filter chip (Figma: the brand, e.g. "CeraVe").
    var label: String { brand ?? product ?? L10n.tr("No product") }
    /// Same product = same key (for "Fill it for me").
    var productKey: String { [brand, product].compactMap { $0 }.joined(separator: "·").lowercased() }
}

enum PlanScheduler {
    /// "Fill it for me": keeps her order, but never the same product twice in a row when another one is left.
    static func mixed(_ picks: [PlanPick]) -> [PlanPick] {
        var left = picks
        var out: [PlanPick] = []
        while !left.isEmpty {
            let previous = out.last?.productKey
            let index = left.firstIndex { $0.productKey != previous || previous == nil } ?? 0
            out.append(left.remove(at: index))
        }
        return out
    }
}

/// Where she will post each planned video (Export › Add to Plan › Post on). Kept on this iPhone; TikTok when not chosen.
/// CutSell never posts by itself: at the time it reminds her and opens that app with the video in Photos and the caption
/// copied (posting for her needs each network's permission; TikTok's needs the App Store-approved app).
enum PostNetwork: String, CaseIterable, Identifiable {
    case tiktok = "TikTok", instagram = "Instagram", facebook = "Facebook"
    var id: String { rawValue }
    private static let key = "cutsell.plan.networks"

    static func of(_ projectID: String) -> PostNetwork {
        let all = UserDefaults.standard.dictionary(forKey: key) as? [String: String] ?? [:]
        return all[projectID].flatMap(PostNetwork.init(rawValue:)) ?? .tiktok
    }
    static func set(_ network: PostNetwork, for projectID: String) {
        var all = UserDefaults.standard.dictionary(forKey: key) as? [String: String] ?? [:]
        all[projectID] = network.rawValue
        UserDefaults.standard.set(all, forKey: key)
    }
    /// Instagram / Facebook open with their own app (the video is in Photos, the caption copied).
    var appURLs: [String] {
        switch self {
        case .tiktok: return []
        case .instagram: return ["instagram://library", "instagram://app", "https://www.instagram.com"]
        case .facebook: return ["fb://", "https://www.facebook.com"]
        }
    }
}

/// "Decide later" (Export › Add to Plan): ready to schedule, without a day yet. Kept on this iPhone.
enum PlanLater {
    private static let key = "cutsell.plan.later"
    static var all: [String] { UserDefaults.standard.stringArray(forKey: key) ?? [] }
    static func add(_ projectID: String) {
        var list = all.filter { $0 != projectID }; list.insert(projectID, at: 0)
        UserDefaults.standard.set(list, forKey: key)
    }
    static func remove(_ projectID: String) { UserDefaults.standard.set(all.filter { $0 != projectID }, forKey: key) }
}

/// A project id as a sheet item.
struct PlanPickID: Identifiable { let id: String }

/// Videos she already posted (TikTok or any network), with the day: Edits › Posted (by month) and never offered again in
/// Plan my week. Filled from the plan (a slot marked posted) and kept on this iPhone, because the plan only returns the
/// current week.
enum PostedLedger {
    /// The simulator probe (-CutSellPlanMock) keeps its own list, emptied at each launch.
    private static let key: String = {
        guard ProcessInfo.processInfo.arguments.contains("-CutSellPlanMock") else { return "cutsell.posted" }
        UserDefaults.standard.removeObject(forKey: "cutsell.posted.mock")
        return "cutsell.posted.mock"
    }()
    static var all: [String: String] { UserDefaults.standard.dictionary(forKey: key) as? [String: String] ?? [:] }
    static func contains(_ projectID: String) -> Bool { all[projectID] != nil }
    static func remove(_ projectID: String) {
        var values = all
        values[projectID] = nil
        UserDefaults.standard.set(values, forKey: key)
    }

    static func add(_ projectID: String, day: String = PlanDay.iso.string(from: Date())) {
        var values = all
        guard values[projectID] == nil else { return }
        values[projectID] = day
        UserDefaults.standard.set(values, forKey: key)
    }

    static func record(_ state: PlanState?) {
        guard let slots = state?.week?.slots else { return }
        var values = all
        var changed = false
        for slot in slots where slot.postedAt != nil && values[slot.projectID] == nil {
            let stamp = String((slot.postedAt ?? "").prefix(10))
            values[slot.projectID] = PlanDay.date(stamp) != nil ? stamp : slot.date
            changed = true
        }
        if changed { UserDefaults.standard.set(values, forKey: key) }
    }

    /// "October 2026" → videos, newest month first.
    static func byMonth(_ projects: [Project]) -> [(month: String, projects: [Project])] {
        let posted = all
        let f = DateFormatter(); f.locale = L10n.locale; f.dateFormat = "LLLL yyyy"
        var groups: [String: (date: Date, projects: [Project])] = [:]
        for project in projects {
            guard let day = posted[project.projectID], let date = PlanDay.date(day) else { continue }
            let name = f.string(from: date).capitalizedFirst
            var entry = groups[name] ?? (date, [])
            entry.projects.append(project)
            entry.date = max(entry.date, date)
            groups[name] = entry
        }
        return groups.sorted { $0.value.date > $1.value.date }
            .map { ($0.key, $0.value.projects.sorted { (posted[$0.projectID] ?? "") > (posted[$1.projectID] ?? "") }) }
    }
}
