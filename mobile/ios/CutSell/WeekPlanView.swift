import SwiftUI

/// Week Plan (PO 27 Dec 2026): one screen, her week. "+" on a day opens "Ready to post" (the ready videos of Edits); each
/// video is saved at once with its own time; tapping one changes its day, time or network, or takes it out.
/// "Fill it for me" spreads the free videos over the week, as the old Week Plan did.
struct WeekPlanView: View {
    let selectTab: (MainTab) -> Void
    let onBack: () -> Void
    /// Nothing is ready: Single video or Batch, from the pop-up.
    let onMake: (NewVideoKind) -> Void
    var startPop: Pop? = nil

    enum Pop: Equatable { case pick(String), slot(String), fill }

    @EnvironmentObject private var appState: AppState
    @ObservedObject private var store = PlanWeekStore.shared
    @ObservedObject private var catalog = CatalogStore.shared
    @State private var week = 0
    @State private var pop: Pop?
    @State private var note: String?

    private var days: [String] { PlanRules.days(from: store.today, week: week) }

    var body: some View {
        VStack(spacing: 0) {
            PlanTopBar(title: "Week Plan", onBack: onBack) {
                Button(L10n.tr("Fill it for me")) { pop = .fill }
                    .font(CS.jakarta(14, .bold)).foregroundStyle(PlanLook.blue)
                    .frame(height: 44)
                    .accessibilityIdentifier("weekFill")
            }
            weekBar
            ScrollView {
                VStack(spacing: 8) {
                    ForEach(days, id: \.self) { day in row(day) }
                }
                .padding(.horizontal, 20).padding(.top, 14).padding(.bottom, 20)
            }
            .refreshable { await store.refresh(session: appState.session) }
        }
        .background(PlanLook.page.ignoresSafeArea())
        .toolbar(.hidden, for: .navigationBar)
        .safeAreaInset(edge: .bottom) {
            VStack(spacing: 8) {
                if let note {
                    Text(L10n.tr(note)).font(CS.jakarta(14, .bold)).foregroundStyle(.white)
                        .padding(.horizontal, 18).frame(height: 40).background(PlanLook.ink, in: Capsule())
                        .transition(.opacity).accessibilityIdentifier("weekNote")
                }
                CSTabBar(current: .plan, select: { tab in if tab == .plan { onBack() } else { selectTab(tab) } })
            }
        }
        .planPop(isPresented: pop != nil, onClose: { pop = nil }) { tallest in popContent(tallest) }
        .task {
            await store.refresh(session: appState.session)
            await catalog.refresh(session: appState.session, projects: appState.projects)
        }
        .onAppear { if let startPop { pop = startPop } }
        .environment(\.colorScheme, .light)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("weekPlan")
    }

    private var weekBar: some View {
        HStack(spacing: 10) {
            round("chevron.left", id: "weekPrevious", label: "Previous week") { week -= 1 }
                .disabled(week == 0).opacity(week == 0 ? 0.35 : 1)
            Text(verbatim: Self.range(days)).font(CS.jakarta(15.5, .bold)).foregroundStyle(PlanLook.ink)
                .frame(maxWidth: .infinity).lineLimit(1).minimumScaleFactor(0.8)
                .accessibilityIdentifier("weekRange")
            round("chevron.right", id: "weekNext", label: "Next week") { week += 1 }
                .disabled(week >= 7).opacity(week >= 7 ? 0.35 : 1)
            round(store.remindersOn ? "bell.fill" : "bell.slash", id: "weekReminders", label: "Remind me at each time") { switchReminders() }
                .foregroundStyle(store.remindersOn ? PlanLook.blue : PlanLook.soft)
                .accessibilityValue(store.remindersOn ? "On" : "Off")
        }
        .foregroundStyle(PlanLook.ink)
        .padding(.horizontal, 20).padding(.top, 12)
    }

    /// "Dec 27 – Jan 2"
    static func range(_ days: [String]) -> String {
        guard let first = days.first.flatMap(PlanDay.date), let last = days.last.flatMap(PlanDay.date) else { return "" }
        let f = DateFormatter(); f.locale = L10n.locale; f.setLocalizedDateFormatFromTemplate("MMMd")
        return "\(f.string(from: first)) – \(f.string(from: last))"
    }

    private func round(_ icon: String, id: String, label: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon).font(.system(size: 15, weight: .bold)).frame(width: 40, height: 40)
                .background(Circle().fill(.white).shadow(color: Color(fixed: 0x0D1433, opacity: 0.09), radius: 5, y: 3))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(L10n.tr(label)).accessibilityIdentifier(id)
    }

    private func row(_ day: String) -> some View {
        let slots = store.slots(on: day)
        return HStack(alignment: .top, spacing: 9) {
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: PlanDay.weekdayName(day)).font(CS.jakarta(12, .semibold)).foregroundStyle(PlanLook.soft)
                Text(verbatim: "\(Int(day.suffix(2)) ?? 0)").font(CS.jakarta(21, .heavy)).foregroundStyle(PlanLook.ink)
            }
            .frame(width: 44, alignment: .leading).padding(.top, 9)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(alignment: .top, spacing: 9) {
                    ForEach(slots) { slot in video(slot) }
                    Button { pop = .pick(day) } label: {
                        Image(systemName: "plus").font(.system(size: 20, weight: .semibold)).foregroundStyle(PlanLook.blue)
                            .frame(width: 48, height: 64)
                            .background(PlanLook.sky, in: RoundedRectangle(cornerRadius: 13, style: .continuous))
                    }
                    .buttonStyle(BubblePress())
                    .accessibilityLabel(L10n.tr("Add videos") + " " + PlanDay.short(day))
                    .accessibilityIdentifier("weekAdd_\(day)")
                }
            }
        }
        .padding(.leading, 16).padding(.trailing, 12).padding(.vertical, 9)
        .planCard(22)
    }

    private func video(_ slot: PlanSlot) -> some View {
        Button { if slot.postedAt == nil { pop = .slot(slot.projectID) } } label: {
            VStack(spacing: 4) {
                PlanThumb(projectID: slot.projectID, radius: 13).frame(width: 48, height: 64)
                    .overlay {
                        if slot.postedAt != nil {
                            Color.white.opacity(0.55).clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
                            Image(systemName: "checkmark.circle.fill").font(.system(size: 20)).foregroundStyle(CS.wiSuccess)
                        }
                    }
                Text(verbatim: PlanDay.clock(slot.time)).font(CS.jakarta(10.5, .semibold)).foregroundStyle(PlanLook.soft)
                    .lineLimit(1).minimumScaleFactor(0.7)
            }
            .frame(width: 52)
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(slot.product ?? L10n.tr("Video")) \(PlanDay.clock(slot.time))")
        .accessibilityIdentifier("weekSlot")
    }

    @ViewBuilder private func popContent(_ tallest: CGFloat) -> some View {
        switch pop {
        case .pick(let day):
            PlanPickPop(day: day, tallest: tallest, onMake: { kind in pop = nil; onMake(kind) }, onDone: { pop = nil })
        case .slot(let id):
            if let slot = store.slots.first(where: { $0.projectID == id }) {
                PlanSlotPop(slot: slot, days: days, onDone: { pop = nil })
            }
        case .fill:
            PlanFillPop(days: days, onMake: { kind in pop = nil; onMake(kind) }, onDone: { pop = nil })
        case nil: EmptyView()
        }
    }

    private func switchReminders() {
        let on = !store.remindersOn
        Task { @MainActor in
            do {
                try await store.setReminders(on, session: appState.session)
                if on { await PlanWeekStore.askForReminders() }
                show(on ? "Reminders on" : "Reminders off")
            } catch { show("Couldn’t save that. Please try again.") }
        }
    }

    private func show(_ text: String) {
        withAnimation { note = text }
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 1_800_000_000)
            if note == text { withAnimation { note = nil } }
        }
    }
}

// MARK: - Ready to post

/// The ready videos of Edits without a day yet: she marks the ones of this day.
struct PlanPickPop: View {
    let day: String
    let tallest: CGFloat
    let onMake: (NewVideoKind) -> Void
    let onDone: () -> Void
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var store = PlanWeekStore.shared
    @ObservedObject private var catalog = CatalogStore.shared
    @State private var chosen: [String] = []
    @State private var filter: String?
    @State private var working = false
    @State private var problem: String?

    private var videos: [PlanPick] { store.freeVideos(projects: appState.projects, catalog: catalog) }

    var body: some View {
        let all = videos
        if all.isEmpty { PlanNoVideos(onMake: onMake) } else { picker(all) }
    }

    private func picker(_ all: [PlanPick]) -> some View {
        let names = Array(NSOrderedSet(array: all.map(\.label))).compactMap { $0 as? String }
        let shown = all.filter { filter == nil || $0.label == filter }
        let rows = CGFloat((shown.count + 2) / 3)
        return VStack(spacing: 0) {
            PlanPopTitle(title: "Ready to post", note: "For \(Self.dayName(day))")
            if names.count > 1 { chips(names).padding(.bottom, 12) }
            ScrollView {
                LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 8), count: 3), spacing: 10) {
                    ForEach(shown) { video in tile(video) }
                }
                .padding(3)
            }
            .frame(height: min(rows * 180 + 6, max(180, tallest - 260)))
            PlanError(text: problem)
            PlanPopButton(title: chosen.isEmpty ? "Add videos" : "Add \(chosen.count) video\(chosen.count == 1 ? "" : "s")",
                          enabled: !chosen.isEmpty, working: working, id: "pickAdd") { Task { await add() } }
                .padding(.top, 14)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("pickPop")
    }

    /// "Sunday 27"
    static func dayName(_ day: String) -> String {
        guard let date = PlanDay.date(day) else { return day }
        let f = DateFormatter(); f.locale = L10n.locale; f.dateFormat = "EEEE d"
        return f.string(from: date)
    }

    private func chips(_ names: [String]) -> some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                chip(L10n.tr("All products"), on: filter == nil) { filter = nil }
                ForEach(names, id: \.self) { name in chip(name, on: filter == name) { filter = name } }
            }
            .padding(.horizontal, 2)
        }
    }

    private func chip(_ title: String, on: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(verbatim: title).font(CS.jakarta(14, .semibold)).foregroundStyle(on ? .white : PlanLook.ink)
                .padding(.horizontal, 15).frame(height: 36)
                .background(on ? PlanLook.ink : .white, in: Capsule())
                .overlay(Capsule().stroke(on ? .clear : Color(fixed: 0xE1E6F0), lineWidth: 1))
        }
        .buttonStyle(.plain)
    }

    private func tile(_ video: PlanPick) -> some View {
        let on = chosen.contains(video.projectID)
        return Button {
            if let i = chosen.firstIndex(of: video.projectID) { chosen.remove(at: i) } else { chosen.append(video.projectID) }
            problem = nil
        } label: {
            VStack(spacing: 6) {
                PlanThumb(projectID: video.projectID, radius: 20).frame(height: 148)
                    .overlay(RoundedRectangle(cornerRadius: 20, style: .continuous).stroke(on ? PlanLook.blue : .clear, lineWidth: 3))
                    .overlay(alignment: .topTrailing) { PlanTick(on: on).padding(8) }
                    .overlay(alignment: .bottomLeading) {
                        if store.preselect.contains(video.projectID) {
                            Text(L10n.tr("New")).font(CS.jakarta(11, .heavy)).foregroundStyle(PlanLook.blue)
                                .padding(.horizontal, 9).frame(height: 22).background(.white, in: Capsule()).padding(8)
                        }
                    }
                Text(verbatim: video.product ?? video.label).font(CS.jakarta(12, .semibold)).foregroundStyle(PlanLook.ink).lineLimit(1)
                    .frame(height: 16)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(on ? .isSelected : [])
        .accessibilityIdentifier("pickVideo")
    }

    private func add() async {
        working = true
        defer { working = false }
        do {
            try await store.put(chosen, on: day, session: appState.session)
            onDone()
        } catch PlanWeekStore.PutError.dayIsFull {
            problem = "No time left on that day. Choose another one."
        } catch {
            problem = "Couldn’t save it. Check your connection and try again."
        }
    }
}

/// The round mark of a picture: blue with its check, or an empty ring.
struct PlanTick: View {
    let on: Bool
    var number: Int? = nil
    var body: some View {
        ZStack {
            if on {
                Circle().fill(PlanLook.blue)
                if let number { Text(verbatim: "\(number)").font(CS.jakarta(13, .heavy)).foregroundStyle(.white) }
                else { Image(systemName: "checkmark").font(.system(size: 13, weight: .heavy)).foregroundStyle(.white) }
            } else {
                Circle().fill(.black.opacity(0.15)).overlay(Circle().stroke(.white, lineWidth: 2))
            }
        }
        .frame(width: 26, height: 26)
    }
}

/// Nothing ready: make some, right here.
struct PlanNoVideos: View {
    let onMake: (NewVideoKind) -> Void
    var body: some View {
        VStack(spacing: 0) {
            PlanPopTitle(title: "No videos ready yet", note: "Make some and they show up here.")
            PlanMakeSquares(onPick: onMake)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("noVideosPop")
    }
}

// MARK: - One planned video

struct PlanSlotPop: View {
    let slot: PlanSlot
    let days: [String]
    let onDone: () -> Void
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var store = PlanWeekStore.shared
    @State private var day = ""
    @State private var time = ""
    @State private var network = PostNetwork.tiktok
    @State private var working = false
    @State private var problem: String?

    var body: some View {
        VStack(spacing: 0) {
            PlanPopVideo(projectID: slot.projectID, title: slot.product ?? L10n.tr("Video"),
                         line: "\(PlanPickPop.dayName(slot.date)) · \(PlanDay.clock(slot.time))")
            PlanLabel(text: "Day").padding(.top, 18)
            PlanDayChoices(days: days, day: $day).padding(.top, 9)
            PlanLabel(text: "Time").padding(.top, 16)
            PlanTimeChoices(time: $time).padding(.top, 9)
            PlanLabel(text: "Post on").padding(.top, 16)
            HStack(spacing: 7) {
                ForEach(PostNetwork.allCases) { n in
                    PlanChoice(title: n.rawValue, on: n == network, id: "popNetwork_\(n.rawValue)") { network = n }
                }
            }
            .padding(.top, 9)
            PlanError(text: problem)
            HStack(spacing: 10) {
                Button { Task { await remove() } } label: {
                    Text(L10n.tr("Remove")).font(CS.jakarta(16, .bold)).foregroundStyle(Color(fixed: 0xD92D3A))
                        .lineLimit(1).minimumScaleFactor(0.7)
                        .frame(width: 112, height: 58).background(Color(fixed: 0xFDECEE), in: Capsule())
                }
                .buttonStyle(BubblePress()).disabled(working)
                .accessibilityIdentifier("slotRemove")
                PlanPopButton(title: "Save", working: working, id: "slotSave") { Task { await save() } }
            }
            .padding(.top, 20)
        }
        .onAppear {
            // One that was not posted on its day starts on today.
            day = days.contains(slot.date) ? slot.date : (days.first ?? slot.date)
            time = slot.time
            network = PostNetwork.of(slot.projectID)
        }
        .onChange(of: day) { _, _ in problem = nil }
        .onChange(of: time) { _, _ in problem = nil }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("slotPop")
    }

    private func save() async {
        guard !store.slots(on: day).contains(where: { $0.projectID != slot.projectID && $0.time == time }) else {
            problem = "Another video is at that time."
            return
        }
        working = true
        defer { working = false }
        do {
            PostNetwork.set(network, for: slot.projectID)
            if day != slot.date || time != slot.time {
                try await store.put([(slot.projectID, day, time)], session: appState.session)
            }
            PostReminders.shared.schedule(store.state)           // the reminder says the network
            onDone()
        } catch { problem = "Couldn’t save it. Check your connection and try again." }
    }

    private func remove() async {
        working = true
        defer { working = false }
        do {
            try await store.takeOut(slot.projectID, session: appState.session)
            onDone()
        } catch { problem = "Couldn’t save it. Check your connection and try again." }
    }
}

// MARK: - Fill it for me

/// Spreads the free videos over the week shown: never two at the same time, never the same product twice in a row when
/// another one is left.
struct PlanFillPop: View {
    let days: [String]
    let onMake: (NewVideoKind) -> Void
    let onDone: () -> Void
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var store = PlanWeekStore.shared
    @ObservedObject private var catalog = CatalogStore.shared
    @State private var perDay = 2
    @State private var working = false
    @State private var problem: String?

    /// `perDay` videos a day counting the ones she already put there, on each day of `days` from the first.
    static func place(_ videos: [PlanPick], days: [String], perDay: Int, slots: [PlanSlot], today: String, now: Date = Date())
        -> [(projectID: String, date: String, time: String)] {
        var left = PlanScheduler.mixed(videos)[...]
        var out: [(projectID: String, date: String, time: String)] = []
        for day in days {
            let there = slots.filter { $0.date == day }
            let times = PlanRules.times(max(0, perDay - there.count), taken: Set(there.map(\.time)),
                                        notBefore: PlanRules.notBefore(day: day, today: today, now: now))
            for time in times {
                guard let video = left.popFirst() else { return out }
                out.append((video.projectID, day, time))
            }
        }
        return out
    }

    var body: some View {
        let videos = store.freeVideos(projects: appState.projects, catalog: catalog)
        if videos.isEmpty { PlanNoVideos(onMake: onMake) } else { content(videos) }
    }

    private func content(_ videos: [PlanPick]) -> some View {
        let placed = Self.place(videos, days: days, perDay: perDay, slots: store.slots, today: store.today)
        return VStack(spacing: 0) {
            PlanPopTitle(title: "Fill it for me", note: "Selly spreads your ready videos over these days. You can change any of them.")
            PlanLabel(text: "Videos per day")
            HStack(spacing: 7) {
                ForEach(1...4, id: \.self) { n in PlanChoice(title: "\(n)", on: n == perDay, id: "fill_\(n)") { perDay = n } }
            }
            .padding(.top, 9)
            PlanError(text: placed.isEmpty ? "These days are already full." : problem)
            PlanPopButton(title: "Add \(placed.count) video\(placed.count == 1 ? "" : "s")", enabled: !placed.isEmpty, working: working, id: "fillAdd") {
                Task {
                    working = true
                    defer { working = false }
                    do {
                        try await store.put(placed, session: appState.session)
                        onDone()
                    } catch { problem = "Couldn’t save it. Check your connection and try again." }
                }
            }
            .padding(.top, 20)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("fillPop")
    }
}

// MARK: - Which day? (Edits › Select, a product's videos)

struct PlanWhichDay: Identifiable {
    let id = UUID()
    let projectIDs: [String]
}

struct PlanWhichDayPop: View {
    let projectIDs: [String]
    let onDone: (Bool) -> Void
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var store = PlanWeekStore.shared
    @State private var day = ""
    @State private var time = PlanRules.usual[0]
    @State private var working = false
    @State private var problem: String?

    var body: some View {
        VStack(spacing: 0) {
            HStack(alignment: .top) {
                PlanPopTitle(title: "Which day?", note: "\(projectIDs.count) video\(projectIDs.count == 1 ? "" : "s")")
                HStack(spacing: 7) {
                    ForEach(projectIDs.prefix(3), id: \.self) { PlanThumb(projectID: $0, radius: 14).frame(width: 52, height: 68) }
                }
                .padding(.trailing, 6)
            }
            PlanLabel(text: "Day").padding(.top, 8)
            PlanDayChoices(days: PlanRules.days(from: store.today, week: 0), day: $day).padding(.top, 9)
            PlanLabel(text: projectIDs.count == 1 ? "Time" : "Start at").padding(.top, 16)
            PlanTimeChoices(time: $time).padding(.top, 9)
            PlanError(text: problem)
            PlanPopButton(title: "Add to \(day.isEmpty ? "" : PlanPickPop.dayName(day))", enabled: !day.isEmpty, working: working, id: "whichDayAdd") {
                Task { await add() }
            }
            .padding(.top, 20)
        }
        .task { await store.refresh(session: appState.session); if day.isEmpty { day = store.today } }
        .onAppear { day = store.today }
        .onChange(of: day) { _, _ in problem = nil }
        .onChange(of: time) { _, _ in problem = nil }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("whichDayPop")
    }

    private func add() async {
        working = true
        defer { working = false }
        do {
            try await store.put(projectIDs, on: day, startAt: time, session: appState.session)
            onDone(true)
        } catch PlanWeekStore.PutError.dayIsFull {
            problem = "No time left on that day. Choose another one."
        } catch { problem = "Couldn’t save it. Check your connection and try again." }
    }
}

extension View {
    /// "Which day?" over the whole screen; once saved, Week Plan opens with them in it.
    func planWhichDay(_ request: Binding<PlanWhichDay?>) -> some View {
        planPop(isPresented: request.wrappedValue != nil, onClose: { request.wrappedValue = nil }) { _ in
            if let value = request.wrappedValue {
                PlanWhichDayPop(projectIDs: value.projectIDs) { saved in
                    request.wrappedValue = nil
                    if saved { AppRouter.shared.pending = .thisWeek }
                }
            }
        }
    }
}
