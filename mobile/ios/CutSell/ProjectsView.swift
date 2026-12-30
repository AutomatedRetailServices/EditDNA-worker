import SwiftUI
import Combine

/// Edits filters (Figma 1134:2683 / 1134:2885): Processing (N) · Ready (N) · Drafts (N) · All (N).
/// Build 24 (Product Owner, 18 Oct): "Processing" is shown only while something is being made; a
/// cut leaves it the moment it is ready and is in Ready at once.
enum EditsTab: String, CaseIterable, Identifiable, Hashable {
    case processing = "Processing", ready = "Ready", products = "Products", drafts = "Drafts", posted = "Posted", all = "All"
    var id: String { rawValue }

    /// Figma chip widths (12 pt SF semibold, height 38).
    var chipWidth: CGFloat {
        switch self {
        case .processing: return 100
        case .ready, .drafts, .posted: return 84
        case .products: return 80
        case .all: return 66
        }
    }
}

/// Edits tab (Figma 05 Edits, 195:39; empty state 207:92): the saved cuts as a grid with the
/// All / Ready / Drafts filters. Opening a cut keeps the existing processing / editor screens.
struct ProjectsView: View {
    var selectTab: (MainTab) -> Void = { _ in }
    /// Opens on this filter (design screenshots).
    var initialTab: EditsTab? = nil
    /// Design screenshots only: opens marking the videos that share a product.
    var previewMarking = false

    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var notificationCenter: NotificationCenterModel
    @State private var pendingCuts: [PendingCutRecord] = []
    @State private var resumeCut: PendingCutRecord?
    @State private var projectPendingDelete: Project?
    /// A video without a voice, deleted from its Processing row.
    @State private var videoPendingDelete: Project?
    @State private var errorMessage: String?
    @State private var selectedTab: EditsTab = .ready
    @ObservedObject private var router = AppRouter.shared
    @State private var showingSearch = false
    @State private var searchText = ""
    @ObservedObject private var queue = ProcessingQueue.shared
    @ObservedObject private var tracker = CutTracker.shared
    @ObservedObject private var catalog = CatalogStore.shared
    @ObservedObject private var mixCenter = MixCenter.shared
    @State private var assigning: AssignRequest?
    /// Processing: marking the videos that share a product (row ids).
    @State private var markingProduct = false
    @State private var marked: Set<String> = []
    /// PO 25 Oct: pick several videos by hand (in order) and send them to Plan.
    @State private var selecting = false
    @State private var picked: [String] = []
    @State private var schedulingOne: String?
    /// Redraws Ready / Posted after an undo (the posted list lives on this iPhone).
    @State private var postedVersion = 0
    @State private var mixRoute: ProductRoute?

    private var columns: [GridItem] { Array(repeating: GridItem(.flexible(), spacing: 10), count: 3) }

    private var visibleProjects: [Project] {
        switch selectedTab {
        case .all, .processing, .products:
            return appState.projects
        case .ready:
            // PO 26 Oct: a posted video leaves Ready (it lives in Posted).
            return appState.projects.filter { $0.state == "draft_ready" && !PostedLedger.contains($0.projectID) }
        case .posted:
            return appState.projects.filter { PostedLedger.contains($0.projectID) }
        case .drafts:
            return appState.projects.filter {
                !Project.processingStates.contains($0.state) && $0.state != "draft_ready"
            }
        }
    }

    private var shownProjects: [Project] {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return visibleProjects }
        return visibleProjects.filter { $0.title.localizedCaseInsensitiveContains(query) }
    }

    /// The Processing rows, in order: this iPhone's uploads and cuts, cuts still processing on the
    /// server, and uploads that stopped (FAILED · Retry continues where they stopped).
    private var processingRows: [ProcessingQueue.Row] {
        // Mix: its videos are one group (MixGroupRow), not one row each; its upload project is not a cut.
        let mixVideos = mixCenter.activeProjectIDs
        var rows = queue.rows(projects: appState.projects.filter { !mixVideos.contains($0.projectID) }, tracker: tracker)
            .filter { row in row.projectID.map { !mixVideos.contains($0) && !mixCenter.mixIDs.contains($0) } ?? true }
        let listed = Set(rows.compactMap(\.projectID))
        // A record whose upload is running in CutSell right now is not "paused" (its queue row already
        // shows Uploading); only a really interrupted upload is listed as Failed with Retry.
        for pending in pendingCuts where !listed.contains(pending.projectID)
            && !ActiveUploads.shared.contains(pending.projectID) && !mixCenter.mixIDs.contains(pending.projectID) {
            rows.append(ProcessingQueue.Row(id: "pending-" + pending.projectID, itemID: nil, projectID: pending.projectID,
                                            name: pending.title.isEmpty ? "Interrupted Cut" : pending.title,
                                            duration: pending.videos.reduce(0) { $0 + $1.duration },
                                            thumbnail: ThumbnailStore.shared.image(for: pending.projectID),
                                            state: .failed("Upload paused")))
        }
        return rows
    }

    /// Plan · "In progress": only the rows of the group tapped there (a Bulk send); a Mix shows only its group row.
    private var focusedRows: [ProcessingQueue.Row] {
        guard let focus = queue.focus else { return processingRows }
        if mixCenter.mixIDs.contains(focus) { return [] }
        let ids = Set(queue.items.filter { $0.group == focus }.map(\.id))
        return processingRows.filter { row in row.itemID.map { ids.contains($0) } ?? false }
    }

    /// Figma 1135:2686: Processing · Ready · Products · Drafts · All, sliding sideways. Processing only while
    /// something is being made.
    /// White Indigo (Figma 1166:4): one full-width bar, Processing · Ready · Products · Drafts (no "All").
    private var visibleTabs: [EditsTab] {
        let base: [EditsTab] = processingRows.isEmpty && mixCenter.active.isEmpty ? [.ready, .products, .drafts] : [.processing, .ready, .products, .drafts]
        return base + [.posted]
    }

    private func chipTitle(_ tab: EditsTab) -> String {
        tab == .products ? "Products" : "\(tab.rawValue) (\(count(tab)))"
    }

    private func count(_ tab: EditsTab) -> Int {
        switch tab {
        case .processing: return processingRows.count + mixCenter.active.count
        case .products: return catalog.overview.brands.count
        case .all: return appState.projects.count
        case .ready: return appState.projects.filter { $0.state == "draft_ready" && !PostedLedger.contains($0.projectID) }.count
        case .posted: return appState.projects.filter { PostedLedger.contains($0.projectID) }.count
        case .drafts:
            return appState.projects.filter {
                !Project.processingStates.contains($0.state) && $0.state != "draft_ready"
            }.count
        }
    }

    var body: some View {
        NavigationStack {
            ZStack {
                ScreenBackground()
                ScrollView {
                    VStack(alignment: .leading, spacing: 0) {
                        header
                        Text(L10n.tr(selectedTab == .processing ? (markingProduct ? "Pick the ones with the same product." : "Cuts being edited now. You can leave the app.")
                                        : selectedTab == .products ? "Your cuts, organized by brand and product."
                                        : "Your saved cuts, ready to review or share."))
                            .font(CS.inter(15, .medium)).foregroundStyle(CS.wiSecondary)
                            .fixedSize(horizontal: false, vertical: true)

                        if showingSearch {
                            HStack(spacing: 8) {
                                Image("WISearch").renderingMode(.template).resizable().frame(width: 18, height: 18)
                                    .foregroundStyle(CS.wiSecondary)
                                TextField("", text: $searchText, prompt: Text(L10n.tr("Search edits")).foregroundStyle(CS.wiSecondary))
                                    .font(CS.inter(14, .medium))
                                    .foregroundStyle(CS.wiInk)
                                    .accessibilityIdentifier("editsSearchField")
                            }
                            .padding(.horizontal, 13)
                            .frame(height: 44)
                            .wiCard()
                            .padding(.top, 12)
                        }

                        // Figma 1173:2: full width, every segment visible.
                        WISegmented(items: visibleTabs.map { tab in
                            .init(id: tab, title: tab.rawValue, count: tab == .products ? nil : count(tab),
                                  accessibilityID: "editsFilter\(tab.rawValue)")
                        }, selection: $selectedTab)
                        .accessibilityElement(children: .contain)
                        .accessibilityIdentifier("editsTabPicker")
                        .padding(.top, 13)

                        if selectedTab == .processing {
                            processingList
                        } else if selectedTab == .products {
                            ProductsList(store: catalog, projects: appState.projects) { ids, suggestion in
                                assigning = AssignRequest(projectIDs: ids, suggestion: suggestion)
                            }
                        } else if selectedTab == .posted {
                            postedList
                        } else {
                        if !pendingCuts.isEmpty {
                            VStack(spacing: 8) {
                                ForEach(pendingCuts) { pending in
                                    Button { resumeCut = pending } label: { resumeRow(pending) }
                                        .buttonStyle(.plain)
                                }
                            }
                            .padding(.top, 16)
                        }

                        if shownProjects.isEmpty {
                            emptyState
                                .padding(.top, 24)
                        } else {
                            HStack {
                                Spacer()
                                Button(L10n.tr(selecting ? "Cancel" : "Select")) { selecting.toggle(); picked = [] }
                                    .font(CS.inter(14, .semibold)).foregroundStyle(CS.accent)
                                    .accessibilityIdentifier("editsSelect")
                            }
                            .padding(.top, 12)
                            LazyVGrid(columns: columns, spacing: 8) {
                                ForEach(shownProjects) { project in
                                    if selecting {
                                        selectableTile(project)
                                    } else {
                                    // The ••• menu sits OVER the link (not inside it): a tap on ••• opens the menu, never the cut.
                                    ZStack(alignment: .topTrailing) {
                                        NavigationLink(value: project) {
                                            EditTile(project: project, showsMenu: false) { projectPendingDelete = project }
                                        }
                                        .buttonStyle(.plain)
                                        EditTileMenu(project: project) { projectPendingDelete = project }
                                    }
                                    }
                                }
                            }
                            .padding(.top, 8)
                        }
                        }
                    }
                    .padding(.horizontal, 20)
                    .padding(.bottom, 20)
                }
                .refreshable { await refreshAll() }
                .wiBelowStatusBar()
            // Cuts still being made: follow them on the server until they are Ready
            // (the card then turns green and gets its thumbnail).
            .task(id: appState.projects.filter { Project.processingStates.contains($0.state) }.map(\.id)) {
                for project in appState.projects where Project.processingStates.contains(project.state)
                    && !mixCenter.activeProjectIDs.contains(project.projectID) {
                    CutTracker.shared.follow(project: project)
                }
            }
            }
            .wiStatusBarCover()
            .toolbar(.hidden, for: .navigationBar)
            .safeAreaInset(edge: .bottom) {
                VStack(spacing: 8) {
                    if selecting && !picked.isEmpty { addToPlanBar }
                    if markingProduct && selectedTab == .processing { chooseProductBar } else { CSTabBar(current: .edits, select: selectTab) }
                }
            }
            .sheet(item: Binding(get: { schedulingOne.map { PlanPickID(id: $0) } }, set: { schedulingOne = $0?.id })) { item in
                ScrollView {
                    ExportScheduleContent(projectID: item.id, seconds: 0, onDone: { schedulingOne = nil })
                        .padding(.horizontal, 20).padding(.top, 24)
                }
                .environmentObject(appState)
                .environment(\.colorScheme, .light)
                .presentationDetents([.large])
                .presentationBackground(CS.wiPage)
            }
            .onChange(of: selectedTab) { _, _ in selecting = false; picked = []; markingProduct = false; marked = [] }
            .navigationDestination(for: Project.self) { project in
                ProjectDetailView(project: project)
            }
            .navigationDestination(for: ProductRoute.self) { route in
                ProductDetailView(route: route).environmentObject(appState)
                    .safeAreaInset(edge: .bottom) { CSTabBar(current: .edits, select: selectTab) }   // Figma 1213:191
            }
            .navigationDestination(item: $mixRoute) { route in
                ProductDetailView(route: route).environmentObject(appState)
                    .safeAreaInset(edge: .bottom) { CSTabBar(current: .edits, select: selectTab) }
            }
            .task { await mixCenter.refresh(session: appState.session) }
            // A Mix video just got made: it joins Ready (and its group moves on).
            .onReceive(NotificationCenter.default.publisher(for: .mixProgress)) { _ in
                Task { try? await appState.refreshProjects() }
            }
            // A guide's "Try Products now".
            .onAppear { if router.pending == .products { router.pending = nil; selectedTab = .products } }
            .onChange(of: router.pending) { _, d in if d == .products { router.pending = nil; selectedTab = .products } }
            // Mix · Results: "Make videos" opens Processing; a finished Mix opens its videos.
            .onChange(of: queue.requestedMix) { _, mix in
                guard let mix else { return }
                queue.requestedMix = nil
                selectedTab = .processing
                if let product = mix.productID, !mix.isActive { mixRoute = ProductRoute(productID: product, mixID: mix.mixID) }
            }
            .assignProduct($assigning, onDismiss: { markingProduct = false; marked = []; Task { await refreshCatalog() } })
            .task(id: selectedTab) { if selectedTab == .products { await refreshCatalog() } }
            // Selly names the product right after each cut: ask again when one is ready, and once more a little later.
            .task(id: finishedCount) {
                guard finishedCount > 0 else { return }
                await refreshCatalog()
                try? await Task.sleep(nanoseconds: 20_000_000_000)
                if !Task.isCancelled { await refreshCatalog() }
            }
            .sheet(item: $resumeCut) { pending in
                NewCutView(pending: pending)
                    .environmentObject(appState)
                    .onDisappear { Task { await refreshPendingCuts() } }
            }
            .task {
                await refreshPendingCuts()
                // PO 26 Oct: what is new (Posted, products, the plan) shows at once, without pulling down to refresh.
                await PlanWeekStore.shared.refresh(session: appState.session)
                await refreshCatalog()
            }
            // Build 24: the paused-upload list follows the queue (a cut that started from its voice or
            // finished uploading leaves it right away instead of staying as a stale "Failed").
            .onReceive(queue.$items.dropFirst()) { _ in Task { await refreshPendingCuts() } }
            .onReceive(tracker.$cuts.dropFirst()) { _ in Task { await refreshPendingCuts() } }
            // "Go to Edits" (Bulk sheet / Processing screen) opens on Processing.
            .onAppear { if let initialTab { selectedTab = initialTab }; takeRequestedFilter() }
            .task {
                guard previewMarking else { return }
                try? await Task.sleep(nanoseconds: 1_500_000_000)
                markingProduct = true
                marked = Set(focusedRows.filter { product(of: $0) == .none }.map(\.id))
            }
            .onChange(of: queue.requestedEditsFilter) { _, _ in takeRequestedFilter() }
            // The last cut finished: Processing disappears, Ready shows it.
            .onChange(of: processingRows.isEmpty && mixCenter.active.isEmpty) { _, empty in
                if empty && selectedTab == .processing { selectedTab = .ready }
            }
            .confirmationDialog(
                L10n.tr("Delete project?"),
                isPresented: Binding(
                    get: { projectPendingDelete != nil },
                    set: { if !$0 { projectPendingDelete = nil } }
                ),
                titleVisibility: .visible
            ) {
                Button(L10n.tr("Delete Project"), role: .destructive) {
                    guard let project = projectPendingDelete else { return }
                    projectPendingDelete = nil
                    Task { await deleteProject(project) }
                }
                Button(L10n.tr("Cancel"), role: .cancel) { projectPendingDelete = nil }
            } message: {
                Text(L10n.tr("This permanently removes the project, its uploaded media, exports, overlays, timeline assets and feedback."))
            }
            .alert(L10n.tr("CutSell"), isPresented: Binding(
                get: { errorMessage != nil },
                set: { if !$0 { errorMessage = nil } }
            )) { Button(L10n.tr("OK"), role: .cancel) {} } message: { Text(L10n.tr(errorMessage ?? "")) }
        }
        .tint(CS.accent)
    }

    private func refreshCatalog() async {
        await catalog.refresh(session: appState.session, projects: appState.projects)
        await ProductNaming.sync(appState: appState)
    }

    // MARK: The product of each video (24 Dec)

    private var finishedCount: Int { queue.items.filter { $0.state == .ready }.count + appState.projects.filter { $0.state == "draft_ready" }.count }

    private func product(of row: ProcessingQueue.Row) -> VideoProduct {
        VideoProduct.of(projectID: row.projectID, pick: row.itemID.flatMap { queue.products[$0] }, overview: catalog.overview)
    }

    /// A video already known by the server is placed now; one still waiting to upload keeps the choice.
    private func request(_ rows: [ProcessingQueue.Row], suggestion: CatalogSuggestion? = nil) -> AssignRequest {
        // A choice made before the upload also stays with its item, so the new one replaces it there too.
        AssignRequest(projectIDs: rows.compactMap { row in row.itemID.flatMap { queue.products[$0] } == nil ? row.projectID : nil },
                      suggestion: suggestion,
                      itemIDs: rows.compactMap { row in row.projectID == nil || row.itemID.flatMap { queue.products[$0] } != nil ? row.itemID : nil },
                      saves: true)
    }

    private func confirm(_ row: ProcessingQueue.Row, brand: String, product: String) {
        guard let id = row.projectID else { return }
        Task {
            do {
                try await catalog.assign([id], brand: brand, product: product, session: appState.session, projects: appState.projects)
                ProductNaming.watch([id])
                await ProductNaming.sync(appState: appState)
            } catch { errorMessage = "Couldn’t save the product. Please try again." }
        }
    }

    private var chooseProductBar: some View {
        Button {
            assigning = request(focusedRows.filter { marked.contains($0.id) })
        } label: {
            Text(L10n.tr("Choose product · \(marked.count) video\(marked.count == 1 ? "" : "s")"))
                .font(CS.inter(16, .semibold)).foregroundStyle(Color(fixed: 0xFFFFFF))
                .frame(maxWidth: .infinity).frame(height: 54).softPuff(.blue, in: Capsule())
        }
        .buttonStyle(BubblePress())
        .disabled(marked.isEmpty).opacity(marked.isEmpty ? 0.5 : 1)
        .padding(.horizontal, 20).padding(.bottom, 8)
        .accessibilityIdentifier("chooseProduct")
    }

    private func takeRequestedFilter() {
        // 23 Oct: the Bulk notice's "View" opens Ready.
        if queue.requestedEditsFilter == "ready" {
            queue.requestedEditsFilter = nil
            selectedTab = .ready
            return
        }
        guard queue.requestedEditsFilter == "processing" else { return }
        queue.requestedEditsFilter = nil
        selectedTab = .processing
        Task { await refreshPendingCuts() }
    }

    /// 23 Oct: a Bulk or a Mix is in the list (its message, no times).
    private var hasGroups: Bool {
        focusedRows.contains { $0.group != nil } || mixCenter.active.contains { queue.focus == nil || queue.focus == $0.mixID }
    }

    /// Only Bulk / Mix videos are listed (the Single note "as each cut is ready" is left out).
    private var onlyGroups: Bool { hasGroups && !focusedRows.contains { $0.group == nil } }

    /// Figma 1134:2825-2884: "In order", the rows, and the note.
    private var processingList: some View {
        let rows = focusedRows
        let products = rows.map(product(of:))
        let names = ProductNaming.rowNames(zip(rows, products).map { row, product in
            if case .chosen(_, let name) = product { return (row.name, name) }
            return (row.name, nil)
        })
        return VStack(alignment: .leading, spacing: 0) {
            WISectionTitle(title: "In order", note: onlyGroups ? nil : "Each one moves to Ready when it’s done")
                .padding(.top, 20)
            if let focus = queue.focus {
                HStack {
                    Text(L10n.tr(mixCenter.mixes.contains { $0.mixID == focus } ? "Showing this Sales Mix" : "Showing this Batch"))
                        .font(CS.inter(12, .semibold)).foregroundStyle(CS.wiSecondary)
                    Spacer()
                    Button(L10n.tr("Show all")) { queue.focus = nil }
                        .font(CS.inter(12, .semibold)).foregroundStyle(CS.accent)
                        .accessibilityIdentifier("processingShowAll")
                }
                .padding(.top, 10)
                .accessibilityIdentifier("processingFocus")
            }
            if hasGroups {
                // 23 Oct (PO): Bulk and Mix say this from the first moment, with no times.
                WINote(title: nil, text: ProcessingQueue.groupMessage)
                    .padding(.top, 12)
                    .accessibilityIdentifier("processingGroupMessage")
            }
            VStack(spacing: 8) {
                ForEach(mixCenter.active.filter { queue.focus == nil || queue.focus == $0.mixID }) { mix in
                    MixGroupRow(mix: mix, onRetry: { Task { await mixCenter.retry(mix, session: appState.session) } }) {
                        if let product = mix.productID { mixRoute = ProductRoute(productID: product, mixID: mix.mixID) }
                    }
                }
                ForEach(Array(rows.enumerated()), id: \.element.id) { index, row in
                    if let group = row.group, index == 0 || rows[index - 1].group != group,
                       let bulk = queue.bulk(of: row.itemID) {
                        let missing = zip(rows, products).contains { $0.group == group && !$1.isChosen }
                        BulkGroupHeader(total: bulk.group.total, ready: bulk.ready,
                                        button: markingProduct ? "Cancel" : missing ? "Add products" : nil) {
                            markingProduct.toggle()
                            marked = []
                        }
                    }
                    if markingProduct {
                        markRow(index + 1, row, name: names[index], product: products[index])
                    } else {
                        processingRow(index + 1, row, name: names[index], product: products[index])
                    }
                }
            }
            .padding(.top, 12)
            if !onlyGroups {
            // Figma 1177:157 "Note".
            WINote(title: "You can close the app", text: "Editing keeps going on our servers. We’ll notify you as each cut is ready.")
                .padding(.top, 16)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("editsProcessingList")
        .confirmationDialog(L10n.tr("Delete this video?"),
                            isPresented: Binding(get: { videoPendingDelete != nil }, set: { if !$0 { videoPendingDelete = nil } }),
                            titleVisibility: .visible) {
            Button(L10n.tr("Delete video"), role: .destructive) {
                guard let project = videoPendingDelete else { return }
                videoPendingDelete = nil
                Task { await deleteProject(project) }
            }
            Button(L10n.tr("Cancel"), role: .cancel) { videoPendingDelete = nil }
        } message: { Text(L10n.tr("It is removed from CutSell. Nothing is deleted from your Photos.")) }
    }

    private func markRow(_ order: Int, _ row: ProcessingQueue.Row, name: String, product: VideoProduct) -> some View {
        let on = marked.contains(row.id)
        return Button {
            if on { marked.remove(row.id) } else { marked.insert(row.id) }
        } label: {
            HStack(spacing: 10) {
                Image(systemName: on ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 24, weight: on ? .semibold : .regular))
                    .foregroundStyle(on ? CS.accent : Color(fixed: 0xC9CFDA))
                QueueRowView(order: order, row: row, name: name, product: product)
                    .allowsHitTesting(false)
                    .overlay(RoundedRectangle(cornerRadius: 20, style: .continuous).stroke(CS.accent, lineWidth: on ? 2 : 0))
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(on ? .isSelected : [])
        .accessibilityIdentifier("markProductRow")
    }

    @ViewBuilder
    private func processingRow(_ order: Int, _ row: ProcessingQueue.Row, name: String, product: VideoProduct) -> some View {
        let choose: () -> Void = {
            if case .suggested(let brand, let name) = product {
                assigning = request([row], suggestion: CatalogSuggestion(brand: brand, product: name, category: nil, confidence: nil))
            } else { assigning = request([row]) }
        }
        let remove: (() -> Void)? = row.projectID.map { id in
            { videoPendingDelete = appState.projects.first { $0.projectID == id }
                ?? Project(projectID: id, userID: appState.session?.userID ?? "", title: name, state: "failed") }
        }
        let accept: () -> Void = { if case .suggested(let brand, let name) = product { confirm(row, brand: brand, product: name) } }
        let retry: () -> Void = {
            if let item = row.itemID, queue.canRetry(item) {
                queue.retry(item)                                   // the upload stopped: sent again from this iPhone
            } else if let pending = pendingCuts.first(where: { $0.projectID == row.projectID }) {
                resumeCut = pending
            } else if let id = row.projectID {
                // The server could not finish it: "Retry processing" makes it again from the videos it has.
                Task {
                    if !(await tracker.retry(projectID: id)) { errorMessage = "Couldn’t retry this cut. Please upload it again." }
                }
            }
        }
        if let id = row.projectID, let project = appState.projects.first(where: { $0.projectID == id }),
           pendingCuts.first(where: { $0.projectID == id }) == nil {
            NavigationLink(value: project) {
                QueueRowView(order: order, row: row, onRetry: retry, name: name, product: product, onProduct: choose, onConfirmProduct: accept, onDelete: remove)
            }
                .buttonStyle(.plain)
        } else {
            QueueRowView(order: order, row: row, onRetry: retry, name: name, product: product, onProduct: choose, onConfirmProduct: accept, onDelete: remove)
        }
    }

    /// PO 26 Oct: Edits › Posted — what she already posted, by month (newest first), apart from Ready.
    @ViewBuilder private var postedList: some View {
        let _ = postedVersion
        let groups = PostedLedger.byMonth(shownProjects)
        if groups.isEmpty {
            emptyState.padding(.top, 24)
        } else {
            VStack(alignment: .leading, spacing: 18) {
                ForEach(groups, id: \.month) { group in
                    VStack(alignment: .leading, spacing: 10) {
                        WISectionTitle(title: group.month, note: "\(group.projects.count) posted")
                        LazyVGrid(columns: columns, spacing: 8) {
                            ForEach(group.projects) { project in
                                ZStack(alignment: .topTrailing) {
                                    NavigationLink(value: project) {
                                        EditTile(project: project, showsMenu: false) { projectPendingDelete = project }
                                    }
                                    .buttonStyle(.plain)
                                    // PO 26 Oct: undo by hand ("I didn't post it after all").
                                    Menu {
                                        Button(L10n.tr("Not posted · back to Ready"), systemImage: "arrow.uturn.backward") {
                                            Task { try? await PlanWeekStore.shared.unmarkPosted(projectID: project.projectID,
                                                                                               session: appState.session)
                                                   postedVersion += 1 }
                                        }
                                    } label: {
                                        Image(systemName: "ellipsis").font(.system(size: 13, weight: .bold)).foregroundStyle(CS.wiInk)
                                            .frame(width: 28, height: 28).background(Color(fixed: 0xFFFFFF), in: Circle())
                                            .padding(6)
                                    }
                                    .accessibilityIdentifier("postedMenu")
                                }
                            }
                        }
                    }
                    .accessibilityElement(children: .contain)
                    .accessibilityIdentifier("postedMonth")
                }
            }
            .padding(.top, 16)
        }
    }

    /// Selecting: a Ready video gets a blue border and its number (the order she tapped); others can't be picked.
    private func selectableTile(_ project: Project) -> some View {
        let order = picked.firstIndex(of: project.projectID).map { $0 + 1 }
        let ready = project.state == "draft_ready"
        return Button {
            guard ready else { return }
            if let i = picked.firstIndex(of: project.projectID) { picked.remove(at: i) } else { picked.append(project.projectID) }
        } label: {
            EditTile(project: project, showsMenu: false) {}
                .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(order != nil ? CS.accent : .clear, lineWidth: 3))
                .overlay(alignment: .topTrailing) {
                    Group {
                        if let order {
                            Text(verbatim: "\(order)").font(CS.inter(12, .bold)).foregroundStyle(Color(fixed: 0xFFFFFF))
                                .frame(width: 24, height: 24).background(CS.accent, in: Circle())
                        } else if ready {
                            Circle().fill(Color(fixed: 0xFFFFFF, opacity: 0.9)).frame(width: 24, height: 24)
                                .overlay(Circle().stroke(CS.wiBorder, lineWidth: 1))
                        }
                    }
                    .padding(7)
                }
                .opacity(ready ? 1 : 0.45)
        }
        .buttonStyle(.plain)
        .disabled(!ready)
        .accessibilityIdentifier("editsPick")
        .accessibilityValue(order.map { "\($0)" } ?? "")
    }

    /// "Add to Plan · N": their day and the first time, in her order.
    private var addToPlanBar: some View {
        HStack(spacing: 10) {
            // 24 Dec: the same product for several ready videos.
            Button { assigning = AssignRequest(projectIDs: picked, suggestion: nil, saves: true) } label: {
                Text(L10n.tr("+ Product")).font(CS.inter(15, .semibold)).foregroundStyle(CS.accent)
                    .padding(.horizontal, 18).frame(height: 50)
                    .background(Color(fixed: 0xFFFFFF), in: Capsule())
                    .overlay(Capsule().stroke(CS.accent, lineWidth: 1.5))
            }
            .buttonStyle(BubblePress())
            .accessibilityIdentifier("editsPickedProduct")
            planButton
        }
        .padding(.horizontal, 20)
    }

    private var planButton: some View {
        Button {
            // PO 27 Dec: a pop-up asks the day; then Week Plan opens with them in it.
            PlanWeekStore.shared.askDay = PlanWhichDay(projectIDs: picked)
            selecting = false
            picked = []
        } label: {
            Text(L10n.tr("Add to Plan · \(picked.count) video\(picked.count == 1 ? "" : "s")"))
                .font(CS.inter(16, .semibold)).foregroundStyle(Color(fixed: 0xFFFFFF))
                .frame(maxWidth: .infinity).frame(height: 50).softPuff(.blue, in: Capsule())
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier("editsAddToPlan")
    }

    /// 24 Dec (PO): no CutSell logo here; the title with search and ••• (40 pt) on its line.
    private var header: some View {
        HStack(alignment: .center, spacing: 10) {
            WIScreenTitle(title: "Edits")
            Button {
                showingSearch.toggle()
                if !showingSearch { searchText = "" }
            } label: { WIHeaderIcon(image: "WISearch") }
            .buttonStyle(.plain)
            .accessibilityLabel(L10n.tr("Search"))
            Menu {
                Button(L10n.tr("New cut")) { selectTab(.create) }
                Button(L10n.tr("Refresh")) { Task { await refreshAll() } }
            } label: { WIHeaderIcon(image: "WIMore") }
            .accessibilityLabel(L10n.tr("More"))
        }
        .padding(.top, 12)
    }

    private func resumeRow(_ pending: PendingCutRecord) -> some View {
        HStack(spacing: 12) {
            Image(systemName: "arrow.clockwise.icloud")
                .foregroundStyle(CS.accent)
            VStack(alignment: .leading, spacing: 3) {
                Text(L10n.tr(pending.title.isEmpty ? "Interrupted Cut" : pending.title))
                    .font(CS.inter(14, .bold))
                    .foregroundStyle(CS.wiInk)
                Text(L10n.tr("\(pending.videos.count) clip\(pending.videos.count == 1 ? "" : "s") • Resume upload"))
                    .font(CS.inter(12))
                    .foregroundStyle(CS.textSecondary)
            }
            Spacer()
            Image(systemName: "chevron.right").font(.caption).foregroundStyle(CS.textMuted)
        }
        .padding(14)
        .wiCard()
    }

    private var emptyState: some View {
        HStack(spacing: 18) {
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(CS.accentSoft)
                .overlay(Image(systemName: "play.fill").font(.system(size: 22)).foregroundStyle(CS.accent))
                .frame(width: 72, height: 120)
            VStack(alignment: .leading, spacing: 6) {
                Text(L10n.tr(emptyTitle))
                    .font(CS.cardTitle)
                    .foregroundStyle(CS.wiInk)
                Text(L10n.tr(emptyMessage))
                    .font(CS.inter(13, .medium))
                    .foregroundStyle(CS.wiSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(18)
        .frame(maxWidth: .infinity)
        .wiCard()
    }

    private var emptyTitle: String {
        if !searchText.isEmpty { return "No matches" }
        switch selectedTab {
        case .all, .processing: return "No edits yet"
        case .ready: return "No ready edits"
        case .drafts: return "No drafts"
        case .posted: return "Nothing posted yet"
        case .products: return "No products yet"
        }
    }

    private var emptyMessage: String {
        if !searchText.isEmpty { return "Try another name." }
        return "Your finished and draft edits will appear here."
    }

    @MainActor
    private func refreshAll() async {
        do {
            try await appState.refreshProjects()
            if let session = appState.session {
                await notificationCenter.refresh(session: session, surfaceLocalAlerts: false)
            }
            await refreshPendingCuts()
            await refreshCatalog()
            await mixCenter.refresh(session: appState.session)
            await PlanWeekStore.shared.refresh(session: appState.session)   // the ••• menu knows her personal videos
        } catch { errorMessage = error.localizedDescription }
    }

    @MainActor
    private func refreshPendingCuts() async {
        // Build 23: a cut that already started from its voice is not "Resume upload" (its video
        // uploads by itself in the background).
        pendingCuts = await PendingCutStore.shared.list().filter { $0.jobID == nil }
    }

    @MainActor
    private func deleteProject(_ project: Project) async {
        do {
            try await appState.deleteProject(project)
            queue.deleted(projectID: project.projectID)
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

/// One saved cut in the Edits grid (Figma tile: status dot, "•••" menu, radius 12).
struct EditTile: View {
    let project: Project
    var showsMenu: Bool = true
    let onDelete: () -> Void
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var thumbnails = ThumbnailStore.shared
    @ObservedObject private var plan = PlanWeekStore.shared

    private var isReady: Bool { project.state == "draft_ready" }
    private var isProcessing: Bool { Project.processingStates.contains(project.state) }

    /// White Indigo (Figma 1213:2): 9:12 thumbnail, radius 16, green (ready) or grey dot, white "…" button.
    var body: some View {
        let image = thumbnails.image(for: project.projectID)
        RoundedRectangle(cornerRadius: 16, style: .continuous)
            .fill(CS.wiSurface2)
            .aspectRatio(110.0 / 150.0, contentMode: .fit)
            .overlay {
                if let image {
                    Image(uiImage: image).resizable().scaledToFill()
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(CS.wiBorder, lineWidth: image == nil ? 1 : 0))
            .task(id: project.state) {
                await thumbnails.load(project: project, session: appState.session)
                if project.state == "draft_ready" {
                    await EditorPrewarm.prewarm(projectID: project.projectID, session: appState.session)
                }
            }
            .overlay(alignment: .topLeading) {
                Circle()
                    .fill(isReady ? CS.wiReady : Color(fixed: 0x9AA3B5))
                    .frame(width: 8, height: 8)
                    .overlay(Circle().stroke(Color(fixed: 0xFFFFFF), lineWidth: 1.5))
                    .padding(11)
            }
            .overlay(alignment: .topTrailing) {
                if showsMenu { EditTileMenu(project: project, onDelete: onDelete) }
            }
            .overlay {
                if isProcessing {
                    ProgressView().tint(image == nil ? CS.accent : Color(fixed: 0xFFFFFF))
                }
            }
            .overlay(alignment: .bottomLeading) {
                // Planned: its day and time, the same as in Week Plan.
                if isReady, let slot = plan.slots.first(where: { $0.projectID == project.projectID && $0.postedAt == nil && $0.date >= plan.today }) {
                    Text(verbatim: "\(PlanDay.short(slot.date)) · \(PlanDay.clock(slot.time))")
                        .font(CS.jakarta(10.5, .bold)).foregroundStyle(.white).lineLimit(1).minimumScaleFactor(0.7)
                        .padding(.horizontal, 8).frame(height: 22).background(CS.accent, in: Capsule()).padding(7)
                        .accessibilityIdentifier("editTilePlanned")
                } else if image == nil {
                    Text(CutNaming.readable(project: project))
                        .font(CS.inter(11, .semibold))
                        .foregroundStyle(CS.wiInk)
                        .lineLimit(2)
                        .multilineTextAlignment(.leading)
                        .padding(.horizontal, 9)
                        .padding(.bottom, 8)
                }
            }
            .contentShape(Rectangle())
            // .contain (not .combine): the ••• menu stays its own button for VoiceOver and the UI tests
            .accessibilityElement(children: .contain)
            .accessibilityLabel(L10n.tr("\(project.title), \(isReady ? "ready" : isProcessing ? "processing" : "draft")"))
    }
}

struct ProjectDetailView: View {
    let project: Project
    /// "Edits" on the Processing screen (from the Home Hub it switches to the Edits tab).
    var onOpenEdits: (() -> Void)?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        Group {
            if LocalFirst.shared.isOpen(project.projectID) {
                DraftEditorView(project: project)      // Selly Editor: its video is on this iPhone
            } else if project.state == Project.uploadNotFinishedState {
                // No video reached the server yet, so there is no cut and no draft to edit.
                UploadNotFinishedView(project: project)
            } else if Project.processingStates.contains(project.state) || project.state == "failed" {
                // Figma Processing → Ready, following the cut's real state on the server. A cut that failed has
                // no draft yet (the editor would only say "Couldn't open this cut"): it opens on the same
                // screen's "Processing issue" state with Try again (PO 14 Nov 2026).
                CutProgressView(
                    projectID: project.projectID, fileName: project.title, thumbnail: nil,
                    onClose: { dismiss() }, onOpenEdits: { if let open = onOpenEdits { open() } else { dismiss() } }
                )
                .onAppear { CutTracker.shared.follow(project: project) }
            } else {
                DraftEditorView(project: project)
            }
        }
        .navigationTitle(project.title)
        .navigationBarTitleDisplayMode(.inline)
    }
}

/// A project whose video never finished uploading (state "created"): there is nothing to edit yet.
/// Offers to resume the saved upload instead of opening an editor that can only fail.
struct UploadNotFinishedView: View {
    let project: Project
    @EnvironmentObject private var appState: AppState
    @State private var pending: PendingCutRecord?
    @State private var checked = false
    @State private var resuming: PendingCutRecord?

    var body: some View {
        ZStack {
            ScreenBackground()
            VStack(spacing: 14) {
                Text(L10n.tr("!"))
                    .font(CS.inter(46, .bold))
                    .foregroundStyle(CS.alert)
                Text(L10n.tr("This video didn’t finish uploading"))
                    .font(CS.inter(22, .bold))
                    .foregroundStyle(Color.ink)
                    .multilineTextAlignment(.center)
                Text(pending != nil
                     ? "Your video is saved on this iPhone. Resume the upload and CutSell will make the cut."
                     : (checked ? "The video isn’t on this iPhone anymore. Create a new cut from Create." : ""))
                    .font(CS.inter(15))
                    .foregroundStyle(CS.textSecondary)
                    .multilineTextAlignment(.center)
                if let pending {
                    PrimaryButton(title: "Resume upload", height: 54, cornerRadius: 16, fontSize: 16) {
                        resuming = pending
                    }
                    .frame(width: 270)
                    .padding(.top, 20)
                    .accessibilityIdentifier("resumeUploadButton")
                }
            }
            .padding(.horizontal, 28)
        }
        .task {
            pending = await PendingCutStore.shared.list().first { $0.projectID == project.projectID && $0.jobID == nil }
            checked = true
        }
        .sheet(item: $resuming, onDismiss: {
            Task {
                pending = await PendingCutStore.shared.list().first { $0.projectID == project.projectID && $0.jobID == nil }
                try? await appState.refreshProjects()
            }
        }) { record in
            NewCutView(pending: record)
                .environmentObject(appState)
        }
    }
}


/// Edits filter chip as drawn in Figma 1134:2817 (38 pt high, 12 pt SF semibold; selected = cyan→blue
/// gradient with a cyan stroke; others dark with a blue stroke).
struct EditsFilterChip: View {
    let title: String
    let isSelected: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Text(L10n.tr(title))
                .font(CS.inter(12, .semibold))
                .foregroundStyle(Color(hex: 0xF0F7FF))
                .lineLimit(1)
                .minimumScaleFactor(0.85)
                .padding(.horizontal, 12)
                .frame(maxWidth: .infinity)
                .frame(height: 38)
                .background {
                    if isSelected {
                        Capsule().fill(LinearGradient(colors: [Color(hex: 0x0DCCFF), Color(hex: 0x1459FF)],
                                                      startPoint: .leading, endPoint: .trailing))
                    } else {
                        Capsule().fill(Color(hex: 0x03060F))
                    }
                }
                .overlay(Capsule().stroke(isSelected ? Color(hex: 0x0DE5FF) : Color(hex: 0x1F4794), lineWidth: 1.3))
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}


/// The "•••" of an Edits tile: Personal · don't plan / Use in Plan (Ready cuts), Delete.
struct EditTileMenu: View {
    let project: Project
    let onDelete: () -> Void
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var plan = PlanWeekStore.shared

    var body: some View {
        Menu {
            if project.state == "draft_ready" {
                let personal = plan.isPersonal(project.projectID)
                Button(personal ? "Use in Plan" : "Personal · don't plan") {
                    Task {
                        do { try await plan.setPersonal(project.projectID, !personal, session: appState.session) }
                        catch { plan.lastError = error.localizedDescription }
                    }
                }
            }
            Button(L10n.tr("Delete"), role: .destructive, action: onDelete)
        } label: {
            Image(systemName: "ellipsis")
                .font(.system(size: 12, weight: .bold))
                .foregroundStyle(CS.wiInk)
                .frame(width: 26, height: 26)
                .background(Color(fixed: 0xFFFFFF, opacity: 0.92), in: Circle())
                .padding(6)
                .contentShape(Rectangle())
        }
        .accessibilityLabel(L10n.tr("Options for \(project.title)"))
        .accessibilityIdentifier(project.state == "draft_ready" ? "editTileMenuReady" : "editTileMenu")
    }
}
