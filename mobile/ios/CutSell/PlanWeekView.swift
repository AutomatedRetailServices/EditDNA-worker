import Network
import BackgroundTasks
import Photos
import SwiftUI
import UIKit
import UserNotifications

// MARK: - Model (/v1/plan …)

struct PlanReminder: Codable, Hashable {
    var label: String
    var time: String          // "HH:mm"
    var on: Bool
}

struct PlanPrefs: Codable, Hashable {
    var perDay: Int
    var days: [Int]           // Monday = 0
    var reminders: [PlanReminder]
    var tz: String?
    // Goal v2 (flexible, Figma 1140:2773): her own posting times (one video each), how many videos, start day, reminders
    var times: [String]? = nil
    var count: Int? = nil
    var start: String? = nil
    var remind: Bool? = nil
    enum CodingKeys: String, CodingKey { case perDay = "per_day", days, reminders, tz, times, count, start, remind }

    /// The posting times: hers (Goal v2), else the old reminders that are on.
    var postingTimes: [String] {
        if let times, !times.isEmpty { return times.sorted() }
        let on = reminders.filter(\.on).map(\.time).sorted()
        return on.isEmpty ? ["09:00", "19:00"] : Array(on.prefix(max(1, perDay)))
    }
}

struct PlanSlot: Codable, Hashable, Identifiable {
    let date: String          // yyyy-MM-dd
    let time: String
    let projectID: String
    var pinned: Bool?
    let product: String?
    let brand: String?
    let productID: String?
    let mixCode: String?
    let source: String?
    var postedAt: String?
    var caption: String?
    var captionSource: String?
    let durationSec: Double?
    var id: String { projectID }
    enum CodingKeys: String, CodingKey {
        case date, time, projectID = "project_id", pinned, product, brand, productID = "product_id", mixCode = "mix_code"
        case source, postedAt = "posted_at", caption, captionSource = "caption_source", durationSec = "duration_sec"
    }
}

struct PlanMissing: Codable, Hashable {
    let days: [String]
    let videos: Int
    let coveredDays: Int
    let totalDays: Int
    enum CodingKeys: String, CodingKey { case days, videos, coveredDays = "covered_days", totalDays = "total_days" }
}

struct PlanWeek: Codable, Hashable {
    let start: String
    var slots: [PlanSlot]
    let missing: PlanMissing?
    // Goal v2: the plan's last day, how many videos she asked for and how many fit the rules
    var end: String? = nil
    var flex: Bool? = nil
    var asked: Int? = nil
    var placed: Int? = nil
    var endsEarly: Bool? = nil
    enum CodingKeys: String, CodingKey { case start, slots, missing, end, flex, asked, placed, endsEarly = "ends_early" }
}

struct PlanSummary: Codable, Hashable {
    let ready: Int
    let products: Int
    var noProduct: Int? = nil          // videos without a product: "no product", never counted as products
    let perDay: Int
    let coversDays: Int
    enum CodingKeys: String, CodingKey { case ready, products, noProduct = "no_product", perDay = "per_day", coversDays = "covers_days" }
}

struct PlanState: Codable, Hashable {
    var prefs: PlanPrefs
    let today: String
    let summary: PlanSummary
    var week: PlanWeek?
    /// Her personal videos (seen in Edits, never planned). Absent on an older server.
    var personal: [String]? = nil
}

enum PlanDay {
    static let iso: DateFormatter = {
        let f = DateFormatter(); f.calendar = Calendar(identifier: .gregorian); f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd"; return f
    }()
    static func date(_ day: String) -> Date? { iso.date(from: day) }
    /// "Tue 21"
    static func short(_ day: String) -> String {
        guard let d = date(day) else { return day }
        let f = DateFormatter(); f.locale = L10n.locale; f.dateFormat = "EEE d"
        return f.string(from: d).replacingOccurrences(of: ".", with: "").capitalizedFirst
    }
    static func weekdayName(_ day: String) -> String {
        guard let d = date(day) else { return day }
        let f = DateFormatter(); f.locale = L10n.locale; f.dateFormat = "EEE"
        return f.string(from: d).replacingOccurrences(of: ".", with: "").capitalizedFirst
    }
    /// "09:00" -> "9:00 AM"
    static func clock(_ time: String) -> String {
        let parts = time.split(separator: ":").compactMap { Int($0) }
        guard parts.count >= 2 else { return time }
        let hour = parts[0] % 12 == 0 ? 12 : parts[0] % 12
        let es = L10nState.code == "es"
        return String(format: "%d:%02d %@", hour, parts[1], parts[0] < 12 ? (es ? "a. m." : "AM") : (es ? "p. m." : "PM"))
    }
    static let dots = ["PlanDotCyan", "PlanDotMagenta", "PlanDotGreen", "PlanDotAmber"]
}

// MARK: - Store

/// The creator's posting plan. `-CutSellPlanMock` (simulator probe) answers from memory.
@MainActor
final class PlanWeekStore: ObservableObject {
    static let shared = PlanWeekStore()

    @Published private(set) var state: PlanState? { didSet { PostedLedger.record(state); PlanMissedLedger.record(state) } }
    @Published var lastError: String?
    /// A reminder was tapped: the Plan tab opens this day.
    @Published var requestedDay: String?
    /// The videos she just made (the "Plan week" notice, Export): first in "Ready to post", with "New".
    var preselect: [String] = []
    /// Edits › Select and a product's videos: "Which day?" over the whole app.
    @Published var askDay: PlanWhichDay?
    /// The reminder's own video, when it says which one.
    var requestedProject: String?
    let mock = ProcessInfo.processInfo.arguments.contains("-CutSellPlanMock")
    private var mockSlots: [PlanSlot] = []
    private var mockPrefs = PlanPrefs(perDay: 2, days: [0, 1, 2, 3, 4, 5],
                                      reminders: [PlanReminder(label: "Morning", time: "09:00", on: true),
                                                  PlanReminder(label: "Evening", time: "19:00", on: true),
                                                  PlanReminder(label: "Night", time: "22:00", on: false)], tz: nil)
    private var mockBuilt = false

    var hasWeek: Bool { !(state?.week?.slots.isEmpty ?? true) }
    private var mockPersonal: Set<String> = []

    func isPersonal(_ projectID: String) -> Bool { state?.personal?.contains(projectID) ?? false }

    /// Edits ••• → "Personal · don't plan" / "Use in Plan" (POST /v1/plan/personal).
    func setPersonal(_ projectID: String, _ personal: Bool, session: CutSellSession?) async throws {
        if mock {
            if personal { mockPersonal.insert(projectID); mockSlots.removeAll { $0.projectID == projectID } }
            else { mockPersonal.remove(projectID) }
            state = mockState(); return
        }
        guard let session else { throw APIError.invalidResponse }
        struct Body: Encodable { let user_id: String; let project_id: String; let personal: Bool }
        state = try await APIClient.shared.request("/v1/plan/personal", method: "POST",
                                                   body: Body(user_id: session.userID, project_id: projectID, personal: personal))
        PostReminders.shared.schedule(state)
        CutSellDiagnostics.log("plan_personal", ["personal": personal ? "1" : "0"])
    }

    /// A stable color dot per product (the same product, the same color everywhere).
    func dot(for slot: PlanSlot) -> String {
        let products = Array(Set((state?.week?.slots ?? []).map { $0.productID ?? $0.projectID })).sorted()
        let index = products.firstIndex(of: slot.productID ?? slot.projectID) ?? 0
        return PlanDay.dots[index % PlanDay.dots.count]
    }

    /// Simulator only (-CutSellPlanMock + CUTSELL_PLAN_FIXTURE): her real plan computed read-only on the server,
    /// before and after "Build my plan" (base64 JSON {"before": PlanState, "after": PlanState}).
    private lazy var fixture: (before: PlanState, after: PlanState)? = {
        guard mock, let raw = ProcessInfo.processInfo.environment["CUTSELL_PLAN_FIXTURE"], let data = Data(base64Encoded: raw) else { return nil }
        struct Pair: Decodable { let before: PlanState; let after: PlanState }
        guard let pair = try? JSONDecoder().decode(Pair.self, from: data) else { return nil }
        return (pair.before, pair.after)
    }()
    private var fixtureBuilt = false

    func refresh(session: CutSellSession?) async {
        if let fixture { state = fixtureBuilt ? fixture.after : fixture.before; return }
        if mock { state = mockState(); return }
        guard let session else { return }
        do {
            state = try await APIClient.shared.request("/v1/plan", query: [URLQueryItem(name: "user_id", value: session.userID)],
                                                       timeout: 20)
            PostReminders.shared.schedule(state)
        } catch APIError.http(404, _) {
            state = nil
        } catch { lastError = error.localizedDescription }
    }

    func savePrefs(_ prefs: PlanPrefs, session: CutSellSession?) async throws {
        if fixture != nil { return }
        if mock { mockPrefs = prefs; state = mockState(); return }
        guard let session else { throw APIError.invalidResponse }
        struct Body: Encodable {
            let user_id: String; let days: [Int]; let tz: String
            let times: [String]; let count: Int?; let start: String?; let remind: Bool
        }
        state = try await APIClient.shared.request("/v1/plan/prefs", method: "PUT",
                                                   body: Body(user_id: session.userID, days: prefs.days, tz: TimeZone.current.identifier,
                                                              times: prefs.postingTimes, count: prefs.count, start: prefs.start,
                                                              remind: prefs.remind ?? true))
    }

    func build(session: CutSellSession?) async throws {
        if let fixture { fixtureBuilt = true; state = fixture.after; PostReminders.shared.schedule(state); return }
        if mock { mockBuild(); state = mockState(); PostReminders.shared.schedule(state); return }
        guard let session else { throw APIError.invalidResponse }
        struct Body: Encodable { let user_id: String }
        state = try await APIClient.shared.request("/v1/plan/week/build", method: "POST", body: Body(user_id: session.userID), timeout: 30)
        PostReminders.shared.schedule(state)
        CutSellDiagnostics.log("plan_week_built", ["videos": String(state?.week?.slots.count ?? 0)])
    }

    func move(_ slot: PlanSlot, to day: String, time: String, session: CutSellSession?) async throws {
        if mock {
            if let i = mockSlots.firstIndex(where: { $0.projectID == slot.projectID }) {
                let s = mockSlots[i]
                mockSlots[i] = PlanSlot(date: day, time: time, projectID: s.projectID, pinned: true, product: s.product, brand: s.brand,
                                        productID: s.productID, mixCode: s.mixCode, source: s.source, postedAt: s.postedAt,
                                        caption: s.caption, captionSource: s.captionSource, durationSec: s.durationSec)
                mockSlots.sort { ($0.date, $0.time) < ($1.date, $1.time) }
            }
            state = mockState(); return
        }
        guard let session else { throw APIError.invalidResponse }
        struct Body: Encodable { let user_id: String; let project_id: String; let date: String; let time: String }
        state = try await APIClient.shared.request("/v1/plan/slots/move", method: "POST",
                                                   body: Body(user_id: session.userID, project_id: slot.projectID, date: day, time: time))
        PostReminders.shared.schedule(state)
    }

    func remove(_ slot: PlanSlot, session: CutSellSession?) async throws {
        if mock { mockSlots.removeAll { $0.projectID == slot.projectID }; state = mockState(); return }
        guard let session else { throw APIError.invalidResponse }
        struct Body: Encodable { let user_id: String; let project_id: String }
        state = try await APIClient.shared.request("/v1/plan/slots/remove", method: "POST",
                                                   body: Body(user_id: session.userID, project_id: slot.projectID))
        PostReminders.shared.schedule(state)
    }

    /// One video's posting caption (Export · Post to TikTok). nil when there is none or the server is older.
    func caption(for projectID: String, session: CutSellSession?) async -> String? {
        if let slot = state?.week?.slots.first(where: { $0.projectID == projectID }), let caption = slot.caption { return caption }
        if mock { return "So good on my skin ✨ #tiktokshop" }
        guard let session else { return nil }
        struct Video: Decodable { let caption: String? }
        let video: Video? = try? await APIClient.shared.request(
            "/v1/plan/video", query: [URLQueryItem(name: "user_id", value: session.userID), URLQueryItem(name: "project_id", value: projectID)],
            timeout: 15)
        return video?.caption
    }

    /// "Did you post it? → Yes, posted" for any video (Export screen too).
    func markPosted(projectID: String, session: CutSellSession?) async throws {
        PostedLedger.add(projectID)
        if let slot = state?.week?.slots.first(where: { $0.projectID == projectID }) { try await markPosted(slot, session: session); return }
        if mock { return }
        guard let session else { throw APIError.invalidResponse }
        struct Body: Encodable { let user_id: String; let project_id: String; let posted: Bool }
        state = try await APIClient.shared.request("/v1/plan/posted", method: "POST",
                                                   body: Body(user_id: session.userID, project_id: projectID, posted: true))
        PostReminders.shared.schedule(state)
    }

    /// Edits › Posted › "Not posted": back to Ready (and to Plan my week); the server forgets the posted date.
    func unmarkPosted(projectID: String, session: CutSellSession?) async throws {
        if mock {
            if let i = mockSlots.firstIndex(where: { $0.projectID == projectID }) { mockSlots[i].postedAt = nil }
            state = mockState()
        } else {
            guard let session else { throw APIError.invalidResponse }
            struct Body: Encodable { let user_id: String; let project_id: String; let posted: Bool }
            state = try await APIClient.shared.request("/v1/plan/posted", method: "POST",
                                                       body: Body(user_id: session.userID, project_id: projectID, posted: false))
        }
        PostedLedger.remove(projectID)
        PostReminders.shared.schedule(state)
        CutSellDiagnostics.log("plan_unmarked_posted", [:])
    }

    func markPosted(_ slot: PlanSlot, session: CutSellSession?) async throws {
        if mock {
            if let i = mockSlots.firstIndex(where: { $0.projectID == slot.projectID }) { mockSlots[i].postedAt = "now" }
            state = mockState(); return
        }
        guard let session else { throw APIError.invalidResponse }
        struct Body: Encodable { let user_id: String; let project_id: String; let posted: Bool }
        state = try await APIClient.shared.request("/v1/plan/posted", method: "POST",
                                                   body: Body(user_id: session.userID, project_id: slot.projectID, posted: true))
        PostReminders.shared.schedule(state)
        CutSellDiagnostics.log("plan_marked_posted", [:])
    }

    func saveCaption(_ slot: PlanSlot, caption: String, session: CutSellSession?) async throws {
        if mock {
            if let i = mockSlots.firstIndex(where: { $0.projectID == slot.projectID }) {
                mockSlots[i].caption = caption; mockSlots[i].captionSource = "user"
            }
            state = mockState(); return
        }
        guard let session else { throw APIError.invalidResponse }
        struct Body: Encodable { let user_id: String; let project_id: String; let caption: String }
        struct Done: Decodable {}
        let _: Done = try await APIClient.shared.request("/v1/plan/caption", method: "PUT",
                                                         body: Body(user_id: session.userID, project_id: slot.projectID, caption: caption))
        await refresh(session: session)
    }

    // MARK: Plan my week · SIMPLE (Figma 1258:3101): her own videos, in her order

    /// Probe library (the same nine videos as the probe's plan).
    static let mockLibrary: [(brand: String, product: String, productID: String, source: String, mix: String?)] = [
        ("CeraVe", "Hydrating Cleanser", "p1", "single", nil), ("Glow Recipe", "Watermelon Toner", "p5", "mix", "H1 · B1 · C1"),
        ("Dior", "Lip Glow", "p2", "combine", nil), ("Glow Recipe", "Watermelon Toner", "p5", "mix", "H2 · B2 · C2"),
        ("Old Navy", "Denim Jacket", "p3", "bulk", nil), ("Glow Recipe", "Watermelon Toner", "p5", "mix", "H1 · B2 · C1"),
        ("Rhino", "Power Bank", "p4", "bulk", nil), ("Glow Recipe", "Watermelon Toner", "p5", "mix", "H2 · B1 · C2"),
        ("CeraVe", "Moisturizing Cream", "p6", "single", nil)]

    /// Her Ready videos that can be planned (not personal, not posted), newest first, with brand and product.
    func plannable(projects: [Project], catalog: CatalogStore) -> [PlanPick] {
        if mock {
            let posted = Set(mockSlots.filter { $0.postedAt != nil }.map(\.projectID))
            // Her mock cuts when the probe has them (Edits › Select uses their ids), else the nine sample videos.
            let ready = projects.filter { $0.state == "draft_ready" }.map(\.projectID)
            let ids = ready.isEmpty ? (0..<Self.mockLibrary.count).map { "plan_\($0)" } : ready
            return ids.enumerated().compactMap { k, id in
                mockIndex[id] = k % Self.mockLibrary.count
                let v = Self.mockLibrary[k % Self.mockLibrary.count]
                return posted.contains(id) ? nil : PlanPick(projectID: id, brand: v.brand, product: v.product)
            }
        }
        let personal = Set(state?.personal ?? [])
        let posted = Set((state?.week?.slots ?? []).filter { $0.postedAt != nil }.map(\.projectID))
        let products = Dictionary(catalog.allProducts.map { ($0.product.productID, ($0.brand.name, $0.product.name)) },
                                  uniquingKeysWith: { a, _ in a })
        let links = catalog.overview.videos ?? [:]
        return projects.filter { $0.state == "draft_ready" && !personal.contains($0.projectID) && !posted.contains($0.projectID) }
            .map { project in
                let found = links[project.projectID]?.productID.flatMap { products[$0] }
                return PlanPick(projectID: project.projectID, brand: found?.0, product: found?.1)
            }
    }

    /// Puts each video on its day and time (pinned), keeps what is already planned, saves her times / days and builds
    /// the week again (the server keeps every pinned slot and adds nothing: count = the videos planned).
    func schedule(_ items: [(projectID: String, date: String, time: String)], times: [String], days: [Int], start: String,
                  session: CutSellSession?) async throws {
        let today = state?.today ?? PlanDay.iso.string(from: Date())
        let open = (state?.week?.slots ?? []).filter { $0.postedAt == nil && $0.date >= today }
        if mock {
            for item in items { mockAdd(item.projectID, date: item.date, time: item.time) }
            mockPrefs.times = Array(times.prefix(8)); mockPrefs.days = days; mockPrefs.start = start
            mockBuilt = true
            state = mockState(); PostReminders.shared.schedule(state); return
        }
        guard let session else { throw APIError.invalidResponse }
        // PO 4 Nov: one request for everything (before: one /slots/move per video, ~11 s each, then /prefs and
        // /week/build; a long wait was cut when the iPhone locked, leaving half a plan). What is already planned
        // stays where it is (pinned), then her new videos.
        struct Item: Encodable { let project_id: String; let date: String; let time: String }
        struct Schedule: Encodable {
            let user_id: String; let items: [Item]; let times: [String]; let days: [Int]; let start: String
            let count: Int; let remind: Bool; let tz: String
        }
        let kept = open.filter { slot in slot.pinned != true && !items.contains(where: { $0.projectID == slot.projectID }) }
        let all = kept.map { Item(project_id: $0.projectID, date: $0.date, time: $0.time) }
            + items.map { Item(project_id: $0.projectID, date: $0.date, time: $0.time) }
        let total = Set(open.map(\.projectID)).union(items.map(\.projectID)).count
        do {
            state = try await APIClient.shared.request("/v1/plan/schedule", method: "POST",
                body: Schedule(user_id: session.userID, items: all, times: Array(times.prefix(8)), days: days, start: start,
                               count: max(1, total), remind: state?.prefs.remind ?? true, tz: TimeZone.current.identifier),
                timeout: 120)
            PostReminders.shared.schedule(state)
            CutSellDiagnostics.log("plan_simple_built", ["videos": String(items.count), "one_request": "1"])
            return
        } catch APIError.http(let code, let detail) where code == 405 || (code == 404 && detail == "Not Found") {
            // An older server without /schedule: the step-by-step way below.
        }
        struct Move: Encodable { let user_id: String; let project_id: String; let date: String; let time: String }
        for slot in open where slot.pinned != true && !items.contains(where: { $0.projectID == slot.projectID }) {
            let _: PlanState = try await APIClient.shared.request("/v1/plan/slots/move", method: "POST",
                body: Move(user_id: session.userID, project_id: slot.projectID, date: slot.date, time: slot.time))
        }
        for item in items {
            let _: PlanState = try await APIClient.shared.request("/v1/plan/slots/move", method: "POST",
                body: Move(user_id: session.userID, project_id: item.projectID, date: item.date, time: item.time))
        }
        var prefs = state?.prefs ?? PlanPrefs(perDay: 1, days: days, reminders: [], tz: nil)
        prefs.times = Array(times.prefix(8))
        prefs.days = days
        prefs.start = start
        prefs.count = Set(open.map(\.projectID)).union(items.map(\.projectID)).count
        if prefs.remind == nil { prefs.remind = true }
        try await savePrefs(prefs, session: session)
        try await build(session: session)
        CutSellDiagnostics.log("plan_simple_built", ["videos": String(items.count)])
    }

    /// Reminders on / off (This week › Settings).
    func setReminders(_ on: Bool, session: CutSellSession?) async throws {
        guard var prefs = state?.prefs else { return }
        prefs.remind = on
        try await savePrefs(prefs, session: session)
        PostReminders.shared.schedule(state)
    }

    /// One video on a day and time (Export › Add to Plan · Swap video): pinned; the week is made if there is none.
    func add(projectID: String, date: String, time: String, replacing old: String? = nil, session: CutSellSession?) async throws {
        if mock {
            if let old { mockSlots.removeAll { $0.projectID == old } }
            mockAdd(projectID, date: date, time: time); mockBuilt = true
            if mockPrefs.times == nil { mockPrefs.times = [time] }
            state = mockState(); PostReminders.shared.schedule(state); return
        }
        guard let session else { throw APIError.invalidResponse }
        if let old {
            struct Body: Encodable { let user_id: String; let project_id: String }
            state = try await APIClient.shared.request("/v1/plan/slots/remove", method: "POST", body: Body(user_id: session.userID, project_id: old))
        }
        try await schedule([(projectID, date, time)], times: state?.prefs.times ?? [time],
                           days: state?.prefs.days ?? Array(0..<7), start: state?.prefs.start ?? date, session: session)
    }

    private var mockIndex: [String: Int] = [:]

    private func mockAdd(_ projectID: String, date: String, time: String) {
        let k = mockIndex[projectID] ?? Int(projectID.replacingOccurrences(of: "plan_", with: "")) ?? 0
        let v = Self.mockLibrary[min(max(0, k), Self.mockLibrary.count - 1)]
        mockSlots.removeAll { $0.projectID == projectID }
        mockSlots.append(PlanSlot(date: date, time: time, projectID: projectID, pinned: true, product: v.product, brand: v.brand,
                                  productID: v.productID, mixCode: v.mix, source: v.source, postedAt: nil,
                                  caption: "So good on my skin ✨ #\(v.brand.lowercased().filter(\.isLetter)) #tiktokshop",
                                  captionSource: "ai", durationSec: 31 + Double(k)))
        mockSlots.sort { ($0.date, $0.time) < ($1.date, $1.time) }
    }

    // MARK: Probe-only plan (videos of the four origins, built like the server: no product twice in a row)

    private func mockState() -> PlanState {
        let today = PlanDay.iso.string(from: Date())
        let ready = 9 - mockSlots.filter { $0.postedAt != nil }.count
        let flex = mockPrefs.times != nil
        let week = mockBuilt ? PlanWeek(start: mockSlots.first?.date ?? today, slots: mockSlots, missing: flex ? nil : mockMissing(),
                                        end: mockSlots.last?.date, flex: flex, asked: mockSlots.count, placed: mockSlots.count,
                                        endsEarly: false) : nil
        return PlanState(prefs: mockPrefs, today: today,
                         summary: PlanSummary(ready: ready, products: 6, noProduct: 0, perDay: mockPrefs.postingTimes.count,
                                              coversDays: ready / max(1, mockPrefs.perDay)), week: week,
                         personal: mockPersonal.sorted())
    }

    private func mockBuild() {
        let library: [(String, String, String, String, String?)] = [
            ("CeraVe", "Hydrating Cleanser", "p1", "single", nil), ("Glow Recipe", "Watermelon Toner", "p5", "mix", "H1 · B1 · C1"),
            ("Dior", "Lip Glow", "p2", "combine", nil), ("Glow Recipe", "Watermelon Toner", "p5", "mix", "H2 · B2 · C2"),
            ("Old Navy", "Denim Jacket", "p3", "bulk", nil), ("Glow Recipe", "Watermelon Toner", "p5", "mix", "H1 · B2 · C1"),
            ("Rhino", "Power Bank", "p4", "bulk", nil), ("Glow Recipe", "Watermelon Toner", "p5", "mix", "H2 · B1 · C2"),
            ("CeraVe", "Moisturizing Cream", "p6", "single", nil)]
        let calendar = Calendar(identifier: .gregorian)
        let times = mockPrefs.postingTimes
        let wanted = min(mockPrefs.count ?? library.count, library.count)
        var day = calendar.startOfDay(for: mockPrefs.start.flatMap { PlanDay.date($0) } ?? Date())
        var out: [PlanSlot] = []
        var k = 0
        while k < wanted {
            let weekday = (calendar.component(.weekday, from: day) + 5) % 7
            if mockPrefs.days.contains(weekday) {
                for time in times where k < wanted {
                    let v = library[k]
                    out.append(PlanSlot(date: PlanDay.iso.string(from: day), time: time, projectID: "plan_\(k)", pinned: false,
                                        product: v.1, brand: v.0, productID: v.2, mixCode: v.4, source: v.3, postedAt: nil,
                                        caption: k == 8 ? nil : "So good on my skin ✨ #\(v.0.lowercased().filter(\.isLetter)) #tiktokshop",
                                        captionSource: k == 8 ? nil : "ai", durationSec: 31 + Double(k)))
                    k += 1
                }
            }
            day = calendar.date(byAdding: .day, value: 1, to: day) ?? day
            if out.count > 40 { break }
        }
        // Built again: what she already posted stays posted, her own captions stay hers.
        let old = Dictionary(uniqueKeysWithValues: mockSlots.map { ($0.projectID, $0) })
        mockSlots = out.map { slot in
            var slot = slot
            if let before = old[slot.projectID] {
                slot.postedAt = before.postedAt
                if before.captionSource == "user" { slot.caption = before.caption; slot.captionSource = "user" }
            }
            return slot
        }
        mockBuilt = true
    }

    private func mockMissing() -> PlanMissing {
        let used = Set(mockSlots.map(\.date))
        let calendar = Calendar(identifier: .gregorian)
        let today = calendar.startOfDay(for: Date())
        var short: [String] = []
        var videos = 0
        for offset in 0..<7 {
            guard let day = calendar.date(byAdding: .day, value: offset, to: today) else { continue }
            let weekday = (calendar.component(.weekday, from: day) + 5) % 7
            if weekday == 0 && offset > 0 { break }                    // this week only (Monday starts the next)
            guard mockPrefs.days.contains(weekday) else { continue }
            let key = PlanDay.iso.string(from: day)
            let count = mockSlots.filter { $0.date == key }.count
            if count < mockPrefs.perDay { short.append(key); videos += mockPrefs.perDay - count }
        }
        let total = used.union(short).count
        return PlanMissing(days: short, videos: videos, coveredDays: total - short.count, totalDays: total)
    }
}

// MARK: - The video file to post (exported once, kept on the iPhone)

@MainActor
final class PostExporter: ObservableObject {
    static let shared = PostExporter()
    @Published var progress: [String: Double] = [:]

    private var folder: URL {
        let url = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("PostVideos", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    func localFile(_ projectID: String) -> URL? {
        let url = folder.appendingPathComponent("\(projectID).mp4")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// The finished video of a planned cut: the file already exported (at night) or exported now, with its progress.
    func file(for projectID: String, session: CutSellSession?) async throws -> URL {
        if let ready = localFile(projectID) { return ready }
        let target = folder.appendingPathComponent("\(projectID).mp4")
        if PlanWeekStore.shared.mock {
            #if DEBUG
            for step in 1...5 { progress[projectID] = Double(step) / 5; try await Task.sleep(nanoseconds: 150_000_000) }
            if let made = await ProbeMedia.makeVideo(seconds: 3) {
                try? FileManager.default.removeItem(at: target)
                try FileManager.default.copyItem(at: made, to: target)
                progress[projectID] = nil
                return target
            }
            #endif
            throw APIError.invalidResponse
        }
        guard let session else { throw APIError.invalidResponse }
        progress[projectID] = 0.02
        defer { progress[projectID] = nil }
        // 22 Oct: made on this iPhone from the original (the server only when this iPhone can't).
        if let made = await DeviceExport.postFile(projectID: projectID, session: session, progress: { [weak self] value in
            self?.progress[projectID] = max(0.03, min(0.99, value))
        }) {
            try? FileManager.default.removeItem(at: target)
            try FileManager.default.moveItem(at: made, to: target)
            return target
        }
        let snap: DraftSnapshot = try await APIClient.shared.request("/v1/projects/\(projectID)/draft",
                                                                     query: [URLQueryItem(name: "user_id", value: session.userID)])
        let sources = snap.sources.compactMap { object -> JSONValue? in
            guard let sid = object["source_asset_id"], let uri = object["uri"] else { return nil }
            return .object(["source_asset_id": sid, "original_name": object["original_name"] ?? .string("video.mp4"), "uri": uri])
        }
        let response: ExportSubmitResponse = try await APIClient.shared.request(
            "/v1/exports/jobs", method: "POST",
            body: JSONValue.object(["project_id": .string(projectID), "user_id": .string(session.userID), "draft": snap.draft,
                                    "sources": .array(sources)]))
        var link: URL?
        for _ in 0..<800 {
            let job: JobStatus = try await APIClient.shared.request("/v1/jobs/\(response.jobID)")
            progress[projectID] = max(0.03, min(0.9, Double(job.progress ?? 0) / 100 * 0.9))
            if job.state == "finished" { link = job.result?["download_url"]?.stringValue.flatMap(URL.init(string:)); break }
            if ["failed", "canceled"].contains(job.state) { break }
            try await Task.sleep(nanoseconds: 1_500_000_000)
        }
        guard let link else { throw APIError.invalidResponse }
        let (temporary, _) = try await URLSession.shared.download(from: link)
        try? FileManager.default.removeItem(at: target)
        try FileManager.default.moveItem(at: temporary, to: target)
        CutSellDiagnostics.log("post_video_exported", ["mb": String(((try? FileManager.default.attributesOfItem(atPath: target.path)[.size] as? Int) ?? 0) / 1_048_576)])
        return target
    }

    /// She opened this video in the editor: a file made before (the night before) may no longer be what she sees, so it is
    /// made again when she posts it (27 Dec; before, an old version could be posted).
    func forget(_ projectID: String) {
        guard let url = localFile(projectID) else { return }
        try? FileManager.default.removeItem(at: url)
        CutSellDiagnostics.log("post_video_forgotten", [:])
    }

    /// Files of videos already posted or no longer planned are removed.
    func clean(keeping ids: Set<String>) {
        for url in (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [] {
            if !ids.contains(url.deletingPathExtension().lastPathComponent) { try? FileManager.default.removeItem(at: url) }
        }
    }
}

/// The night before: with WiFi and the iPhone charging, tomorrow's videos are exported and downloaded, so
/// "Share to TikTok" is instant. iOS decides the exact moment (BGProcessingTask).
@MainActor
enum PostPrefetch {
    static let taskID = "ai.cutsell.app.prefetch-posts"

    static func register() {
        BGTaskScheduler.shared.register(forTaskWithIdentifier: taskID, using: nil) { task in
            let work = Task { @MainActor in
                let done = await run()
                task.setTaskCompleted(success: done)
                schedule()
            }
            task.expirationHandler = { work.cancel() }
        }
    }

    static func schedule() {
        guard PlanWeekStore.shared.hasWeek else { return }
        let request = BGProcessingTaskRequest(identifier: taskID)
        request.requiresNetworkConnectivity = true
        request.requiresExternalPower = true
        var evening = Calendar.current.date(bySettingHour: 21, minute: 0, second: 0, of: Date()) ?? Date()
        if evening < Date() { evening = Date().addingTimeInterval(15 * 60) }
        request.earliestBeginDate = evening
        try? BGTaskScheduler.shared.submit(request)
    }

    /// Exports tomorrow's (and today's remaining) unposted videos. True when all of them are on the iPhone.
    static func run() async -> Bool {
        // 22 Oct: the night export runs on this iPhone, so only on WiFi (iOS already waits for the charger).
        guard await WiFiCheck.onWiFi() else { CutSellDiagnostics.log("post_prefetch", ["skipped": "not_wifi"]); return false }
        if await APIClient.shared.session == nil, let saved = try? KeychainStore.load() {
            await APIClient.shared.setSession(saved)
        }
        let session = await APIClient.shared.session
        await PlanWeekStore.shared.refresh(session: session)
        guard let state = PlanWeekStore.shared.state, let week = state.week else { return true }
        let tomorrow = PlanDay.iso.string(from: Date().addingTimeInterval(86_400))
        let wanted = week.slots.filter { $0.postedAt == nil && ($0.date == tomorrow || $0.date == state.today) }
        var ok = true
        for slot in wanted where PostExporter.shared.localFile(slot.projectID) == nil {
            do { _ = try await PostExporter.shared.file(for: slot.projectID, session: session) } catch { ok = false }
        }
        PostExporter.shared.clean(keeping: Set(week.slots.filter { $0.postedAt == nil }.map(\.projectID)))
        CutSellDiagnostics.log("post_prefetch", ["videos": String(wanted.count), "ok": ok ? "yes" : "no"])
        return ok
    }
}

/// Local reminders at the times she chose ("Time to post: <product>"); tapping one opens that day, ready to share.
@MainActor
final class PostReminders: NSObject, UNUserNotificationCenterDelegate {
    static let shared = PostReminders()
    static let prefix = "cutsell-post-"

    func install() { UNUserNotificationCenter.current().delegate = self }

    private var lastState: PlanState?

    /// You → Preferences → "Time to post reminders" was switched: on schedules the plan's reminders again, off removes them.
    func remindersChanged() { schedule(lastState) }

    func schedule(_ state: PlanState?) {
        lastState = state
        let remindersOn = AppPrefs.remindersOn
        let center = UNUserNotificationCenter.current()
        center.getPendingNotificationRequests { requests in
            let old = requests.map(\.identifier).filter { $0.hasPrefix(Self.prefix) }
            center.removePendingNotificationRequests(withIdentifiers: old)
            guard remindersOn, let state, let week = state.week else { return }
            // Goal v2: "Remind me at each time" (one reminder per planned video); old Goal: the reminders that are on
            let on = state.prefs.times != nil ? ((state.prefs.remind ?? true) ? Set(week.slots.map(\.time)) : [])
                                              : Set(state.prefs.reminders.filter(\.on).map(\.time))
            for slot in week.slots where slot.postedAt == nil && on.contains(slot.time) {
                guard let day = PlanDay.date(slot.date) else { continue }
                let parts = slot.time.split(separator: ":").compactMap { Int($0) }
                guard parts.count == 2, let when = Calendar.current.date(bySettingHour: parts[0], minute: parts[1], second: 0, of: day),
                      when > Date() else { continue }
                let content = UNMutableNotificationContent()
                content.title = L10n.tr("Time to post: \(slot.product ?? L10n.tr("your video")) on \(PostNetwork.of(slot.projectID).rawValue)")
                content.body = [slot.brand, L10n.tr("Caption and video are ready.")].compactMap { $0 }.joined(separator: " · ")
                content.sound = .default
                content.userInfo = ["plan_day": slot.date, "project_id": slot.projectID]
                let trigger = UNCalendarNotificationTrigger(
                    dateMatching: Calendar.current.dateComponents([.year, .month, .day, .hour, .minute], from: when), repeats: false)
                center.add(UNNotificationRequest(identifier: Self.prefix + slot.projectID, content: content, trigger: trigger))
            }
        }
    }

    /// Probe / "Test reminder": one reminder in a few seconds.
    func test(_ slot: PlanSlot, seconds: TimeInterval = 4) {
        let content = UNMutableNotificationContent()
        content.title = L10n.tr("Time to post: \(slot.product ?? "your video") on \(PostNetwork.of(slot.projectID).rawValue)")
        content.body = "Caption and video are ready."
        content.userInfo = ["plan_day": slot.date, "project_id": slot.projectID]
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: Self.prefix + "test",
                                                                     content: content,
                                                                     trigger: UNTimeIntervalNotificationTrigger(timeInterval: seconds, repeats: false)))
    }

    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter, willPresent notification: UNNotification,
                                            withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void) {
        // 23 Oct: a "ready" push while CutSell is on screen: the in-app notice shows it (no banner on top).
        if PushRegistration.isReadyPush(notification.request.content.userInfo) { completionHandler([.list]); return }
        completionHandler([.banner, .sound, .list])
    }

    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter, didReceive response: UNNotificationResponse,
                                            withCompletionHandler completionHandler: @escaping () -> Void) {
        let info = response.notification.request.content.userInfo
        let day = info["plan_day"] as? String, project = info["project_id"] as? String
        Task { @MainActor in
            if let day {
                PlanWeekStore.shared.requestedProject = project
                PlanWeekStore.shared.requestedDay = day
                CutSellDiagnostics.log("post_reminder_opened", [:])
            }
            completionHandler()
        }
    }
}

// MARK: - Dates and times

enum PlanDates {
    /// "Thu 22"
    static func dayLabel(_ day: String) -> String { PlanDay.short(day) }
    static func tomorrow() -> String {
        PlanDay.iso.string(from: Calendar.current.date(byAdding: .day, value: 1, to: Date()) ?? Date())
    }
    static func adding(_ days: Int, to day: String) -> String {
        guard let date = PlanDay.date(day), let next = Calendar(identifier: .gregorian).date(byAdding: .day, value: days, to: date) else { return day }
        return PlanDay.iso.string(from: next)
    }
}

struct TimePickerSheet: View {
    let time: String
    var title: String? = nil
    /// "Delete this time" (Goal v2: tapping a time lets her change it or remove it).
    var onDelete: (() -> Void)? = nil
    let onDone: (String) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var value = Date()

    var body: some View {
        VStack(spacing: 12) {
            if let title { Text(L10n.tr(title)).font(CS.inter(15, .semibold)).foregroundStyle(Color.ink) }
            DatePicker("", selection: $value, displayedComponents: .hourAndMinute).datePickerStyle(.wheel).labelsHidden()
            Button(L10n.tr("Save")) {
                let c = Calendar.current.dateComponents([.hour, .minute], from: value)
                onDone(String(format: "%02d:%02d", c.hour ?? 9, c.minute ?? 0))
                dismiss()
            }
            .font(CS.inter(15, .semibold)).foregroundStyle(CS.cyan)
            .accessibilityIdentifier("timeSave")
            if let onDelete {
                Button(L10n.tr("Delete this time"), role: .destructive) { onDelete(); dismiss() }
                    .font(CS.inter(14, .semibold))
                    .accessibilityIdentifier("timeDelete")
            }
        }
        .padding(.top, 20)
        .appColorScheme()
        .onAppear {
            let parts = time.split(separator: ":").compactMap { Int($0) }
            value = Calendar.current.date(bySettingHour: parts.first ?? 9, minute: parts.count > 1 ? parts[1] : 0, second: 0, of: Date()) ?? Date()
        }
    }
}

/// The iPhone's share sheet (TikTok, Instagram, Messages, Files…).
struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}

/// WiFi (not cellular / not a hotspot) right now.
enum WiFiCheck {
    static func onWiFi() async -> Bool {
        await withCheckedContinuation { continuation in
            let monitor = NWPathMonitor()
            let once = Flag()
            monitor.pathUpdateHandler = { path in
                monitor.cancel()
                guard !once.value else { return }
                once.set()
                continuation.resume(returning: path.status == .satisfied && path.usesInterfaceType(.wifi) && !path.isExpensive)
            }
            monitor.start(queue: DispatchQueue(label: "cutsell.wifi"))
        }
    }
}
