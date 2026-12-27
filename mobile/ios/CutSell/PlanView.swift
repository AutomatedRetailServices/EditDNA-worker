import SwiftUI

/// Plan (PO 27 Dec 2026). With nothing planned: Single video and Batch on top, and Week Plan under them. With a week: what to
/// post today (and what was not posted on its day) with its Share, then Week Plan and Add videos. Everything else is a pop-up
/// over it, or Week Plan.
struct PlanView: View {
    let selectTab: (MainTab) -> Void

    @EnvironmentObject private var appState: AppState
    @ObservedObject private var week = PlanWeekStore.shared
    @ObservedObject private var catalog = CatalogStore.shared
    @ObservedObject private var queue = ProcessingQueue.shared
    @ObservedObject private var tracker = CutTracker.shared
    @ObservedObject private var router = AppRouter.shared
    @State private var path: [PlanRoute] = []
    /// The day she tapped in the week strip (nil = today).
    @State private var shownDay: String?
    @State private var pop: Pop?
    @State private var composer: NewVideoKind?
    /// Made in Single video / Batch: starts once that screen has closed.
    @State private var nextJob: CreateJob?
    /// Design screenshots: Week Plan with one of its pop-ups open, or Share.
    var startWeek: WeekPlanView.Pop? = nil
    var startOnWeek = false
    var startShare = false

    enum PlanRoute: Hashable { case week }
    enum Pop: Equatable { case share(PlanSlot), move(PlanSlot), make }

    var body: some View {
        NavigationStack(path: $path) {
            home
                .navigationDestination(for: PlanRoute.self) { _ in
                    WeekPlanView(selectTab: selectTab, onBack: { path = [] }, onMake: { composer = $0 }, startPop: startWeek)
                        .environmentObject(appState)
                }
        }
        .tint(CS.accent)
        .fullScreenCover(item: $composer, onDismiss: startJob) { kind in
            PlanComposerView(kind: kind, onClose: { composer = nil }, onCreate: { job in nextJob = job; composer = nil })
                .environmentObject(appState)
        }
        .task {
            await week.refresh(session: appState.session)
            await catalog.refresh(session: appState.session, projects: appState.projects)
        }
        .onAppear { openAsked(); openReminder() }
        // The notices, Edits and the guides open Week Plan.
        .onChange(of: router.pending) { _, _ in openAsked() }
        // A reminder was tapped: its video, ready to share.
        .onChange(of: week.requestedDay) { _, _ in openReminder() }
        .onChange(of: week.state) { _, _ in openReminder() }
    }

    private func openAsked() {
        if startWeek != nil || startOnWeek { path = [.week] }
        guard router.pending == .planWeek || router.pending == .thisWeek else { return }
        router.pending = nil
        pop = nil
        path = [.week]
    }

    /// The week may still be loading when the reminder opens the app: it opens as soon as its video is known.
    private func openReminder() {
        guard let day = week.requestedDay, week.state != nil else { return }
        week.requestedDay = nil
        let project = week.requestedProject
        week.requestedProject = nil
        path = []
        shownDay = day
        let open = week.slots(on: day).filter { $0.postedAt == nil }
        if let slot = open.first(where: { $0.projectID == project }) ?? open.first { pop = .share(slot) }
    }

    /// Home owns the uploads (it stays alive in every tab): the job starts there.
    private func startJob() {
        guard let job = nextJob else { return }
        nextJob = nil
        CreateMenuState.shared.mode = .create
        CreateMenuState.shared.goHome()
        selectTab(.create)
        CreateMenuState.shared.planJob = job
    }

    private var missed: [PlanSlot] { week.missed(projects: appState.projects, catalog: catalog) }
    private var hasPlan: Bool { !missed.isEmpty || week.slots.contains { $0.date >= week.today } }

    private var home: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                WIScreenTitle(title: "Plan").padding(.top, 14)
                if let attention {
                    NeedsAttentionSection(summary: attention.summary, rows: attention.rows, onRetry: retry).padding(.top, 16)
                }
                if hasPlan { planned } else { empty }
            }
            .padding(.horizontal, 20).padding(.bottom, 24)
        }
        .refreshable { await week.refresh(session: appState.session) }
        .wiBelowStatusBar()
        .background(PlanLook.page.ignoresSafeArea())
        .wiStatusBarCover()
        .toolbar(.hidden, for: .navigationBar)
        .safeAreaInset(edge: .bottom) { CSTabBar(current: .plan, select: selectTab) }
        .planPop(isPresented: pop != nil, onClose: { pop = nil }) { _ in popContent }
        .environment(\.colorScheme, .light)
        .onAppear {
            Task {
                await week.refresh(session: appState.session)
                if startShare, let slot = week.slots.first { pop = .share(slot) }
            }
        }
    }

    @ViewBuilder private var popContent: some View {
        switch pop {
        case .share(let slot):
            PlanSharePop(slot: slot, onDone: { pop = nil })
        case .move(let slot):
            PlanSlotPop(slot: slot, days: PlanRules.days(from: week.today, week: 0), onDone: { pop = nil })
        case .make:
            VStack(spacing: 0) {
                PlanPopTitle(title: "Add videos")
                PlanMakeSquares { kind in pop = nil; composer = kind }
            }
        case nil: EmptyView()
        }
    }

    // MARK: Nothing planned yet

    private var empty: some View {
        let ready = week.freeVideos(projects: appState.projects, catalog: catalog).count
        return VStack(alignment: .leading, spacing: 0) {
            title("Add videos").padding(.top, 20)
            PlanMakeSquares { composer = $0 }.padding(.top, 12)
            title("Ready to schedule").padding(.top, 26)
            weekCard(ready: ready).padding(.top, 12)
        }
    }

    private func title(_ text: String) -> some View {
        Text(L10n.tr(text)).font(CS.jakarta(20, .heavy)).tracking(-0.3).foregroundStyle(PlanLook.ink)
    }

    private func weekCard(ready: Int) -> some View {
        let on = ready > 0
        return Button { path = [.week] } label: {
            HStack(spacing: 14) {
                Image("Plan_calendar").resizable().scaledToFit().frame(width: 92, height: 92).opacity(on ? 1 : 0.55)
                VStack(alignment: .leading, spacing: 5) {
                    Text(L10n.tr("Week Plan")).font(CS.jakarta(21, .heavy)).tracking(-0.3)
                    Text(L10n.tr(on ? "Pick your videos for each day" : "Your edited videos show up here"))
                        .font(CS.jakarta(14, .medium)).opacity(0.9).multilineTextAlignment(.leading).lineLimit(2)
                    if on {
                        Text(L10n.tr("\(ready) video\(ready == 1 ? "" : "s") ready")).font(CS.jakarta(13, .bold))
                            .padding(.horizontal, 12).frame(height: 28).background(.white.opacity(0.2), in: Capsule()).padding(.top, 4)
                            .accessibilityIdentifier("planReadyCount")
                    }
                }
                Spacer(minLength: 0)
                Image(systemName: "chevron.right").font(.system(size: 16, weight: .bold)).opacity(0.8)
            }
            .foregroundStyle(on ? .white : PlanLook.soft)
            .padding(.leading, 14).padding(.trailing, 18)
            .frame(maxWidth: .infinity).frame(height: 132)
            .background {
                RoundedRectangle(cornerRadius: 30, style: .continuous)
                    .fill(on ? AnyShapeStyle(PlanLook.gradient) : AnyShapeStyle(Color.white))
                    .shadow(color: Color(fixed: 0x1B46FA, opacity: on ? 0.22 : 0.06), radius: 12, y: 9)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(BubblePress())
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("planMyWeek")
    }

    // MARK: Her week

    private var planned: some View {
        let today = week.today, late = missed, day = shownDay ?? today
        return VStack(alignment: .leading, spacing: 0) {
            strip(today: today, chosen: day).padding(.top, 16)
            if !late.isEmpty, day == today { missedSection(late, today: today).padding(.top, 24) }
            daySection(day, today: today, big: late.isEmpty).padding(.top, 24)
            HStack(spacing: 12) {
                pill("calendar", "Week Plan", id: "planSeeWeek") { path = [.week] }
                pill("plus", "Add videos", id: "planAddVideos") { pop = .make }
            }
            .padding(.top, 20)
        }
    }

    private func pill(_ icon: String, _ text: String, id: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: icon).font(.system(size: 17, weight: .semibold)).foregroundStyle(PlanLook.blue)
                Text(L10n.tr(text)).font(CS.jakarta(15.5, .bold)).foregroundStyle(PlanLook.ink).lineLimit(1).minimumScaleFactor(0.7)
            }
            .padding(.horizontal, 10).frame(maxWidth: .infinity).frame(height: 58)
            .planCard(29).contentShape(Capsule())
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier(id)
    }

    private func strip(today: String, chosen: String) -> some View {
        HStack(spacing: 2) {
            ForEach(PlanRules.days(from: today, week: 0), id: \.self) { day in
                let on = day == chosen
                let left = week.slots(on: day).count
                Button { withAnimation(.easeOut(duration: 0.2)) { shownDay = day } } label: {
                    VStack(spacing: 2) {
                        Text(verbatim: PlanDay.weekdayName(day)).font(CS.jakarta(12, .semibold)).foregroundStyle(on ? .white : PlanLook.soft)
                        Text(verbatim: "\(Int(day.suffix(2)) ?? 0)").font(CS.jakarta(17, .heavy)).foregroundStyle(on ? .white : PlanLook.ink)
                        HStack(spacing: 3) {
                            ForEach(0..<min(left, 4), id: \.self) { _ in Circle().fill(on ? .white : PlanLook.blue).frame(width: 5, height: 5) }
                        }
                        .frame(height: 5).padding(.top, 3)
                    }
                    .lineLimit(1).minimumScaleFactor(0.7)
                    .frame(maxWidth: .infinity).frame(height: 68)
                    .background(on ? PlanLook.blue : .clear, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(on ? .isSelected : [])
                .accessibilityIdentifier("planDay_\(day)")
            }
        }
        .padding(7).planCard(26)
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
                        Button { pop = .move(slot) } label: {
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

    @ViewBuilder private func daySection(_ day: String, today: String, big: Bool) -> some View {
        let slots = week.slots(on: day)
        let open = slots.filter { $0.postedAt == nil }
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                title(day == today ? "Today" : PlanPickPop.dayName(day))
                Spacer()
                if !open.isEmpty {
                    Text(L10n.tr("\(open.count) to post")).font(CS.jakarta(14, .bold)).foregroundStyle(PlanLook.blue)
                }
            }
            if slots.isEmpty { note("Nothing planned", icon: nil) }
            else if open.isEmpty {
                note(day == today ? "All posted today" : "All posted", icon: "checkmark",
                     line: "\(slots.count) video\(slots.count == 1 ? "" : "s")")
            } else {
                ForEach(slots) { slot in
                    if big, day == today, slot.projectID == open.first?.projectID { bigCard(slot) } else { row(slot) }
                }
            }
            if open.isEmpty, day == today, let next = week.slots.filter({ $0.date > today && $0.postedAt == nil }).min(by: { ($0.date, $0.time) < ($1.date, $1.time) }) {
                title("Next · \(PlanDay.short(next.date))").padding(.top, 14)
                row(next)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("planThisWeek")
    }

    private func note(_ text: String, icon: String?, line: String? = nil) -> some View {
        VStack(spacing: 5) {
            if let icon {
                Image(systemName: icon).font(.system(size: 20, weight: .bold)).foregroundStyle(CS.wiSuccess)
                    .frame(width: 46, height: 46).background(Color(fixed: 0xDDF6E8), in: Circle()).padding(.bottom, 6)
            }
            Text(L10n.tr(text)).font(CS.jakarta(icon == nil ? 16 : 19, .heavy)).foregroundStyle(icon == nil ? PlanLook.soft : PlanLook.ink)
                .accessibilityIdentifier("planDayNote")
            if let line { Text(L10n.tr(line)).font(CS.jakarta(14, .medium)).foregroundStyle(PlanLook.soft) }
        }
        .frame(maxWidth: .infinity).padding(.vertical, 24).planCard(26)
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
        Button { pop = .share(slot) } label: {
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
        .disabled(slot.postedAt != nil)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("planDayVideo")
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
