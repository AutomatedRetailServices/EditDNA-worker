import SwiftUI

// 24 Dec 2026 (PO approved "Batch_productos"): a Batch never asks for one product. Each video shows its own in Edits ›
// Processing and in the editor: the one Selly placed, the one she doubts about ("… ? Confirm"), or "+ Product". Several
// videos can take the same product at once, also before they have started to upload.

/// What a video's product button says.
enum VideoProduct: Equatable {
    case chosen(brand: String, product: String)
    case suggested(brand: String, product: String)
    case none

    static func of(projectID: String?, pick: PromotingChoice.Pick?, overview: CatalogOverview) -> VideoProduct {
        if let pick { return .chosen(brand: pick.brand, product: pick.product) }
        guard let projectID else { return .none }
        if let id = overview.videos?[projectID]?.productID {
            for brand in overview.brands {
                if let product = brand.products.first(where: { $0.productID == id }) { return .chosen(brand: brand.name, product: product.name) }
            }
        }
        if let guess = overview.uncategorized.first(where: { $0.projectID == projectID })?.suggestion, guess.label != nil {
            return .suggested(brand: guess.brand ?? "", product: guess.product ?? "")
        }
        return .none
    }

    var isChosen: Bool { if case .chosen = self { return true }; return false }
}

enum ProductNaming {
    /// A name nobody wrote: a file name or "Cut 24 Dec". Only these change to the product's name.
    static func isAutomatic(_ title: String) -> Bool {
        CutNaming.isInternal(title)
            || title.range(of: #"^(Cut|Corte) (\d{1,2} \p{L}+|\p{L}+ \d{1,2})( \(\d+\))?$"#, options: .regularExpression) != nil
    }

    /// "Sparkling Energy", then "Sparkling Energy 2", "Sparkling Energy 3"…
    static func next(_ product: String, taken: Set<String>) -> String {
        if !taken.contains(product) { return product }
        var n = 2
        while taken.contains("\(product) \(n)") { n += 1 }
        return "\(product) \(n)"
    }

    /// The names of the rows on screen: her own names stay, a video with a product takes it, the rest are "Video N".
    static func rowNames(_ rows: [(name: String, product: String?)]) -> [String] {
        var taken = Set(rows.filter { !isAutomatic($0.name) }.map(\.name))
        return rows.enumerated().map { index, row in
            guard isAutomatic(row.name) else { return row.name }
            if let product = row.product, !product.isEmpty {
                let name = next(product, taken: taken)
                taken.insert(name)
                return name
            }
            return CutNaming.isInternal(row.name) ? L10n.tr("Video \(index + 1)") : row.name
        }
    }

    private static let key = "cutsell.product.names.waiting.v1"

    /// These videos take their product's name when they are ready (never her older videos on their own).
    static func watch(_ ids: [String]) {
        let now = UserDefaults.standard.stringArray(forKey: key) ?? []
        UserDefaults.standard.set(Array((now + ids.filter { !now.contains($0) }).suffix(300)), forKey: key)
    }

    @MainActor private static var working = false

    /// Renames the watched videos that are ready, have a product and still have an automatic name. While a video is being
    /// made its title is left alone (the server is writing that record). Returns the new names.
    @MainActor @discardableResult
    static func sync(appState: AppState) async -> [String: String] {
        guard !working, let session = appState.session else { return [:] }
        let waiting = Set(UserDefaults.standard.stringArray(forKey: key) ?? [])
        guard !waiting.isEmpty else { return [:] }
        working = true
        defer { working = false }
        struct Body: Encodable { let user_id: String; let title: String }
        var taken = Set(appState.projects.map(\.title)), done: [String: String] = [:], finished = Set<String>()
        for project in appState.projects where waiting.contains(project.projectID) && project.state == "draft_ready" {
            guard isAutomatic(project.title) else { finished.insert(project.projectID); continue }
            guard case .chosen(_, let product) = VideoProduct.of(projectID: project.projectID, pick: nil, overview: CatalogStore.shared.overview)
            else { continue }
            let name = String(next(product, taken: taken).prefix(120))
            do {
                let _: Project = try await APIClient.shared.request("/v1/projects/\(project.projectID)", method: "PATCH",
                                                                    body: Body(user_id: session.userID, title: name))
                taken.insert(name)
                done[project.projectID] = name
                finished.insert(project.projectID)
            } catch { CutSellDiagnostics.log("product_name_failed", Retry.fields(error)) }
        }
        let left = (UserDefaults.standard.stringArray(forKey: key) ?? []).filter { !finished.contains($0) }
        UserDefaults.standard.set(left, forKey: key)
        if !done.isEmpty { try? await appState.refreshProjects() }
        return done
    }
}

/// The product of one row in Edits › Processing.
struct VideoProductTag: View {
    let state: VideoProduct
    let onChoose: () -> Void
    let onConfirm: () -> Void

    var body: some View {
        switch state {
        case .chosen(_, let product):
            Button(action: onChoose) {
                HStack(spacing: 5) {
                    Image(systemName: "checkmark").font(.system(size: 11, weight: .bold)).foregroundStyle(CS.accent)
                    Text(verbatim: product).foregroundStyle(CS.wiInk).lineLimit(1)
                }
                .modifier(Chip(fill: Color(fixed: 0xEEF1F7)))
            }
            .buttonStyle(.plain).accessibilityIdentifier("videoProductChosen")
        case .suggested(_, let product):
            HStack(spacing: 8) {
                Button(action: onChoose) { Text(verbatim: product + "?").lineLimit(1) }
                    .buttonStyle(.plain).accessibilityIdentifier("videoProductSuggested")
                Button(action: onConfirm) { Text(L10n.tr("Confirm")).fixedSize() }
                    .buttonStyle(.plain).accessibilityIdentifier("videoProductConfirm")
            }
            .foregroundStyle(CS.accent)
            .modifier(Chip(fill: Color(fixed: 0xE8EEFF)))
        case .none:
            Button(action: onChoose) {
                Text(L10n.tr("+ Product")).foregroundStyle(CS.accent).fixedSize()
                    .modifier(Chip(fill: CS.wiPage, stroke: CS.accent))
            }
            .buttonStyle(.plain).accessibilityIdentifier("videoProductAdd")
        }
    }

    struct Chip: ViewModifier {
        let fill: Color
        var stroke: Color = .clear
        func body(content: Content) -> some View {
            content.font(CS.inter(12, .bold)).padding(.horizontal, 12).frame(height: 32)
                .background(fill, in: Capsule())
                .overlay(Capsule().stroke(stroke, lineWidth: 1.5))
        }
    }
}

/// "+ Product" under the cut's name in the editor (one video). Keeps its own state, so the editor is not redrawn.
struct EditorProductChip: View {
    let projectID: String
    let onRenamed: (String) -> Void
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var store = CatalogStore.shared
    @State private var request: AssignRequest?

    private var state: VideoProduct { VideoProduct.of(projectID: projectID, pick: nil, overview: store.overview) }
    private var label: String {
        switch state {
        case .chosen(_, let product): return "✓ " + product
        case .suggested(_, let product): return product + "?"
        case .none: return L10n.tr("+ Product")
        }
    }

    var body: some View {
        Button {
            var guess: CatalogSuggestion?
            if case .suggested(let brand, let product) = state { guess = CatalogSuggestion(brand: brand, product: product, category: nil, confidence: nil) }
            request = AssignRequest(projectIDs: [projectID], suggestion: guess, saves: true)
        } label: {
            Text(verbatim: label).font(CS.inter(11, .bold)).lineLimit(1).truncationMode(.tail)
                .foregroundStyle(state.isChosen ? Color(fixed: 0x1A1F36) : Color(fixed: 0x1B46FA))
                .padding(.horizontal, 7).frame(width: 68, height: 30)
                .background(Color(fixed: 0xFFFFFF), in: Capsule())
                .overlay(Capsule().stroke(Color(fixed: 0x1B46FA), lineWidth: state.isChosen ? 0 : 1.5))
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("editorProduct")
        .task { if store.overview.videos?[projectID] == nil { await store.refresh(session: appState.session, projects: appState.projects) } }
        .sheet(item: $request, onDismiss: {
            Task { if let name = await ProductNaming.sync(appState: appState)[projectID] { onRenamed(name) } }
        }) { request in
            AssignProductSheet(request: request).environmentObject(appState)
                .presentationDetents([.height(560), .large]).presentationBackground(CS.wiPage)
        }
    }
}
