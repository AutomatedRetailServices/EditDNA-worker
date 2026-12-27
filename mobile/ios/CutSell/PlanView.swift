import SwiftUI

/// Plan (PO 27 Dec 2026): her week, and nothing else (Batch makes the videos). On top what to post today with its Share, and
/// what was not posted on its day; under it the days, each with its videos and "+" (the ready videos of Edits). Everything
/// else is a pop-up over it.
struct PlanView: View {
    let selectTab: (MainTab) -> Void
    /// Design screenshots: one of its pop-ups open.
    var startPop: Pop? = nil
    var startShare = false

    enum Pop: Equatable { case pick(String), slot(PlanSlot), fill, share(PlanSlot), posted(PlanSlot) }

    @EnvironmentObject private var appState: AppState
    @ObservedObject private var week = PlanWeekStore.shared
    @ObservedObject private var catalog = CatalogStore.shared
    @ObservedObject private var queue = ProcessingQueue.shared
    @ObservedObject private var tracker = CutTracker.shared
    /// Weeks after this one.
    @State private var shown = 0
    @State private var pop: Pop?
    @State private var toast: String?
    @State private var composer: NewVideoKind?
    /// Made in Single video: starts once that screen has closed.
    @State private var nextJob: CreateJob?

    private var days: [String] { PlanRules.days(from: week.today, week: shown) }
    private var missed: [PlanSlot] { week.missed(projects: appState.projects, catalog: catalog) }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                header
                if let attention {
                    NeedsAttentionSection(summary: attention.summary, rows: attention.rows, onRetry: retry).padding(.top, 16)
                }
                if shown == 0 { today }
                weekSection
            }
            .padding(.horizontal, 20).padding(.bottom, 24)
        }
        .refreshable { await week.refresh(session: appState.session) }
        .wiBelowStatusBar()
        .background(PlanLook.page.ignoresSafeArea())
        .wiStatusBarCover()
        .safeAreaInset(edge: .bottom) {
            VStack(spacing: 8) {
                if let toast {
                    Text(L10n.tr(toast)).font(CS.jakarta(14, .bold)).foregroundStyle(.white)
                        .padding(.horizontal, 18).frame(height: 40).background(PlanLook.ink, in: Capsule())
                        .transition(.opacity).accessibilityIdentifier("weekNote")
                }
                CSTabBar(current: .plan, select: selectTab)
            }
        }
        .planPop(isPresented: pop != nil, onClose: { pop = nil }) { tallest in popContent(tallest) }
        .fullScreenCover(item: $composer, onDismiss: startJob) { kind in
            PlanComposerView(kind: kind, onClose: { composer = nil }, onCreate: { job in nextJob = job; composer = nil })
                .environmentObject(appState)
        }
        .task {
            await week.refresh(session: appState.session)
            await catalog.refresh(session: appState.session, projects: appState.projects)
            if startShare, let slot = week.slots.first { pop = .share(slot) }
        }
        .onAppear { if let startPop { pop = startPop }; openReminder() }
        // A reminder was tapped: its video, ready to share.
        .onChange(of: week.requestedDay) { _, _ in openReminder() }
        .onChange(of: week.state) { _, _ in openReminder() }
        .environment(\.colorScheme, .light)
    }

    /// The week may still be loading when the reminder opens the app: it opens as soon as its video is known.
    private func openReminder() {
        guard let day = week.requestedDay, week.state != nil else { return }
        week.requestedDay = nil
        let project = week.requestedProject
        week.requestedProject = nil
        let open = week.slots(on: day).filter { $0.postedAt == nil }
        if let slot = open.first(where: { $0.projectID == project }) ?? open.first { pop = .share(slot) }
    }

    /// Home owns the uploads (it stays alive in every tab): the job starts there.
    private func startJob() {
        guard let job = nextJob else { return }
        nextJob = nil
        CreateMenuState.shared.start(job)
        selectTab(.create)
    }

    /// Nothing ready: Batch is its own tab; Single video opens over Plan.
    private func make(_ kind: NewVideoKind) {
        pop = nil
        if kind == .manyClips { selectTab(.batch) } else { composer = kind }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline) {
            WIScreenTitle(title: "Plan")
            Spacer()
            Button(L10n.tr("Fill it for me")) { pop = .fill }
                .font(CS.jakarta(14, .bold)).foregroundStyle(PlanLook.blue)
                .buttonStyle(.plain)
                .accessibilityIdentifier("weekFill")
        }
        .padding(.top, 14)
    }

    @ViewBuilder private func popContent(_ tallest: CGFloat) -> some View {
        switch pop {
        case .pick(let day): PlanPickPop(day: day, tallest: tallest, onMake: make, onDone: { pop = nil })
        case .slot(let slot): PlanSlotPop(slot: slot, days: days, onDone: { pop = nil })
        case .fill: PlanFillPop(days: days, onMake: make, onDone: { pop = nil })
        case .share(let slot): PlanSharePop(slot: slot, onChange: { pop = .slot(slot) }, onDone: { pop = nil })
        case .posted(let slot): PlanPostedPop(slot: slot, onDone: { pop = nil })
        case nil: EmptyView()
        }
    }

    // MARK: Today

    @ViewBuilder private var today: some View {
        let late = missed, slots = week.slots(on: week.today)
        if !late.isEmpty { missedSection(late, today: week.today).padding(.top, 22) }
        if !slots.isEmpty { todaySection(slots, big: late.isEmpty).padding(.top, 22) }
    }

    private func todaySection(_ slots: [PlanSlot], big: Bool) -> some View {
        let open = slots.filter { $0.postedAt == nil }
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                title("Today")
                Spacer()
                Text(L10n.tr(open.isEmpty ? "All posted" : "\(open.count) to post")).font(CS.jakarta(14, .bold))
                    .foregroundStyle(open.isEmpty ? CS.wiSuccess : PlanLook.blue)
                    .accessibilityIdentifier("planTodayCount")
                Button { pop = .pick(week.today) } label: {
                    Image(systemName: "plus").font(.system(size: 15, weight: .bold)).foregroundStyle(PlanLook.blue)
                        .frame(width: 38, height: 38).background(PlanLook.sky, in: Circle())
                }
                .buttonStyle(BubblePress())
                .accessibilityLabel(L10n.tr("Add videos")).accessibilityIdentifier("weekAdd_\(week.today)")
            }
            ForEach(slots) { slot in
                if big, slot.projectID == open.first?.projectID { bigCard(slot) } else { row(slot) }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("planToday")
    }

    private func title(_ text: String) -> some View {
        Text(L10n.tr(text)).font(CS.jakarta(20, .heavy)).tracking(-0.3).foregroundStyle(PlanLook.ink)
    }

    private func missedSection(_ late: [PlanSlot], today: String) -> some View {
        let yesterday = PlanDates.adding(-1, to: today)
        return VStack(alignment: .leading, spacing: 10) {
            title(late.allSatisfy { $0.date == yesterday } ? "Not posted yesterday" : "Not posted")
            ForEach(late) { slot in
                VStack(spacing: 12) {
                    HStack(spacing: 13) {
                        PlanThumb(projectID: slot.projectID).frame(width: 52, height: 68)
                        VStack(alignment: .leading, spacing: 4) {
                            Text(verbatim: slot.product ?? L10n.tr("Video")).font(CS.jakarta(16.5, .bold)).foregroundStyle(PlanLook.ink).lineLimit(1)
                            Text(verbatim: "\(PlanDay.short(slot.date)) · \(PlanDay.clock(slot.time))").font(CS.jakarta(14, .medium)).foregroundStyle(PlanLook.soft)
                        }
                        Spacer(minLength: 0)
                    }
                    HStack(spacing: 9) {
                        Button { pop = .share(slot) } label: {
                            Text(L10n.tr("Post now")).font(CS.jakarta(14.5, .bold)).foregroundStyle(.white)
                                .frame(maxWidth: .infinity).frame(height: 44).background(PlanLook.gradient, in: Capsule())
                        }
                        .accessibilityIdentifier("missedPost")
                        Button { pop = .slot(slot) } label: {
                            Text(L10n.tr("Change day")).font(CS.jakarta(14.5, .bold)).foregroundStyle(PlanLook.ink)
                                .frame(maxWidth: .infinity).frame(height: 44).background(PlanLook.quiet, in: Capsule())
                        }
                        .accessibilityIdentifier("missedMove")
                    }
                    .buttonStyle(BubblePress())
                }
                .padding(14).planCard(26)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("planMissed")
    }

    private func bigCard(_ slot: PlanSlot) -> some View {
        HStack(alignment: .top, spacing: 16) {
            PlanThumb(projectID: slot.projectID, radius: 18).frame(width: 132, height: 198)
            VStack(alignment: .leading, spacing: 0) {
                Text(verbatim: PlanDay.clock(slot.time)).font(CS.jakarta(24, .heavy)).tracking(-0.4).foregroundStyle(PlanLook.ink)
                    .lineLimit(1).minimumScaleFactor(0.7)
                Text(verbatim: PostNetwork.of(slot.projectID).rawValue).font(CS.jakarta(12.5, .bold)).foregroundStyle(PlanLook.blue)
                    .padding(.horizontal, 10).frame(height: 24).background(PlanLook.sky, in: Capsule()).padding(.top, 6)
                Text(verbatim: slot.product ?? L10n.tr("Video")).font(CS.jakarta(16.5, .bold)).foregroundStyle(PlanLook.ink)
                    .lineLimit(2).padding(.top, 14)
                if let brand = slot.brand {
                    Text(verbatim: brand).font(CS.jakarta(14, .medium)).foregroundStyle(PlanLook.soft).lineLimit(1).padding(.top, 3)
                }
                Spacer(minLength: 8)
                Button { pop = .share(slot) } label: {
                    Text(L10n.tr("Share")).font(CS.jakarta(15.5, .bold)).foregroundStyle(.white)
                        .frame(maxWidth: .infinity).frame(height: 46).background(PlanLook.gradient, in: Capsule())
                        .shadow(color: Color(fixed: 0x1B46FA, opacity: 0.22), radius: 8, y: 6)
                }
                .buttonStyle(BubblePress())
                .accessibilityIdentifier("planShare")
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(height: 198)
        .padding(12).planCard(26)
    }

    private func row(_ slot: PlanSlot) -> some View {
        Button { pop = slot.postedAt == nil ? .share(slot) : .posted(slot) } label: {
            HStack(spacing: 13) {
                PlanThumb(projectID: slot.projectID).frame(width: 50, height: 66)
                VStack(alignment: .leading, spacing: 4) {
                    Text(verbatim: slot.product ?? L10n.tr("Video")).font(CS.jakarta(16, .bold)).foregroundStyle(PlanLook.ink).lineLimit(1)
                    Text(verbatim: "\(PlanDay.clock(slot.time)) · \(PostNetwork.of(slot.projectID).rawValue)")
                        .font(CS.jakarta(14, .medium)).foregroundStyle(PlanLook.soft).lineLimit(1)
                }
                Spacer(minLength: 0)
                if slot.postedAt != nil {
                    Label(L10n.tr("Posted"), systemImage: "checkmark").font(CS.jakarta(13, .bold)).foregroundStyle(CS.wiSuccess)
                } else {
                    Image(systemName: "chevron.right").font(.system(size: 14, weight: .bold)).foregroundStyle(Color(fixed: 0x9AA3B5))
                }
            }
            .padding(10).padding(.trailing, 6).planCard(24).contentShape(Rectangle())
        }
        .buttonStyle(BubblePress())
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("planDayVideo")
    }

    // MARK: The week

    private var weekSection: some View {
        // Today has its own place on top once it has videos.
        let list = days.filter { shown > 0 || $0 != week.today || week.slots(on: $0).isEmpty }
        return VStack(alignment: .leading, spacing: 0) {
            weekBar.padding(.top, 22)
            if week.slots.allSatisfy({ $0.postedAt != nil || $0.date < week.today }) {
                Text(L10n.tr("Tap + on a day to add videos.")).font(CS.jakarta(14, .medium)).foregroundStyle(PlanLook.soft).padding(.top, 10)
                    .accessibilityIdentifier("planHint")
            }
            VStack(spacing: 8) { ForEach(list, id: \.self) { day in dayRow(day) } }.padding(.top, 12)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("weekPlan")
    }

    private var weekBar: some View {
        HStack(spacing: 8) {
            title(shown == 0 ? "This week" : shown == 1 ? "Next week" : Self.range(days))
            Spacer(minLength: 4)
            round("chevron.left", id: "weekPrevious", label: "Previous week") { shown -= 1 }
                .disabled(shown == 0).opacity(shown == 0 ? 0.35 : 1)
            round("chevron.right", id: "weekNext", label: "Next week") { shown += 1 }
                .disabled(shown >= 7).opacity(shown >= 7 ? 0.35 : 1)
            round(week.remindersOn ? "bell.fill" : "bell.slash", id: "weekReminders", label: "Remind me at each time") { switchReminders() }
                .foregroundStyle(week.remindersOn ? PlanLook.blue : PlanLook.soft)
                .accessibilityValue(week.remindersOn ? "On" : "Off")
        }
        .foregroundStyle(PlanLook.ink)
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

    private func dayRow(_ day: String) -> some View {
        let slots = week.slots(on: day)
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
        Button { pop = slot.postedAt == nil ? .slot(slot) : .posted(slot) } label: {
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

    private func switchReminders() {
        let on = !week.remindersOn
        Task { @MainActor in
            do {
                try await week.setReminders(on, session: appState.session)
                if on { await PlanWeekStore.askForReminders() }
                show(on ? "Reminders on" : "Reminders off")
            } catch { show("Couldn’t save that. Please try again.") }
        }
    }

    private func show(_ text: String) {
        withAnimation { toast = text }
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 1_800_000_000)
            if toast == text { withAnimation { toast = nil } }
        }
    }

    // MARK: A Batch with a video that needs her

    /// Figma 1233:3243 / 1233:3354: the newest Batch where a video really failed (a video without a voice is not a failure).
    private var attention: (summary: NeedsAttentionSummary, rows: [ProcessingQueue.Row])? {
        let rows = queue.rows(projects: appState.projects, tracker: tracker)
        for group in queue.bulkGroups.sorted(by: { $0.startedAt > $1.startedAt }) {
            let mine = rows.filter { $0.group == group.id }
            let failed = mine.contains { if case .failed(let why) = $0.state { return why != ProcessingQueue.noSpeech }; return false }
            guard failed else { continue }
            // Ready videos leave the list once the whole send is done: the send's size says how many are ready.
            var summary = NeedsAttentionSummary(rows: mine)
            summary.ready = max(summary.ready, group.total - summary.active - summary.queued - summary.failed)
            return (summary, mine)
        }
        return nil
    }

    /// The same Retry as Edits › Processing.
    private func retry(_ row: ProcessingQueue.Row) {
        if let item = row.itemID, queue.canRetry(item) { queue.retry(item); return }
        if let id = row.projectID { Task { _ = await tracker.retry(projectID: id) } }
    }
}
