import SwiftUI

// MARK: - Auto-anuncio on the iPhone (PO 6 Dec 2026, Figma 3202:239 cards 14 and 15)
//
// The ad itself is made on the server from her words (auto_ad.py). Here: knowing when she asks for it in Match,
// Selly's 3 questions about the product (once per product, kept in Mi kit), and the shot list before recording.

enum AutoAd {
    /// "haz mi anuncio", "make my ad", "conviértelo en anuncio"...
    static func isAdRequest(_ text: String) -> Bool {
        let t = text.lowercased()
        if t.contains("anuncio") { return true }
        return t.range(of: #"\b(make|turn|do|create)\b.{0,20}\b(ad|advert|commercial)\b"#, options: .regularExpression) != nil
    }

    /// The product of this cut (Edits › Products), or of the flow being made now; its kit key and name.
    @MainActor
    static func product(projectID: String?) -> (key: String, name: String) {
        let catalog = CatalogStore.shared
        let id = projectID.flatMap { catalog.overview.videos?[$0]?.productID } ?? PromotingChoice.current?.productID
        let name = id.flatMap { pid in catalog.allProducts.first { $0.product.productID == pid }?.product.name }
            ?? PromotingChoice.current?.product ?? ""
        return (id ?? "project-\(projectID ?? "new")", name)
    }

    /// What she answered before for this product (nil = ask).
    static func saved(key: String, session: CutSellSession) async -> KitProduct? {
        let kit: KitView? = try? await APIClient.shared.request("/v1/kit", query: [URLQueryItem(name: "user_id", value: session.userID)])
        return kit?.products?[key]
    }

    static func save(_ product: KitProduct, key: String, session: CutSellSession) async {
        do {
            let _: KitView = try await APIClient.shared.request("/v1/kit/products", method: "PUT", body: JSONValue.object([
                "user_id": .string(session.userID), "product_key": .string(key), "name": .string(product.name),
                "price": .string(product.price), "benefit": .string(product.benefit)]))
        } catch {
            CutSellDiagnostics.log("auto_ad_product_save_failed", Retry.fields(error))
        }
    }
}

/// Figma 3202:198 "3 datos de tu producto".
struct ProductQuestionsSheet: View {
    let onDone: (KitProduct?) -> Void            // nil = Skip
    @State var product: KitProduct
    @FocusState private var focus: Int?

    private static let ink = Color(fixed: 0x0B1020), gray = Color(fixed: 0x6B7385)

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 4) {
                Text(verbatim: "Selly").font(CS.jakarta(15, .bold)).foregroundStyle(.white)
                Text(L10n.tr("3 facts about your product")).font(CS.jakarta(24, .heavy)).foregroundStyle(.white)
            }
            .padding(.horizontal, 24).padding(.top, 56).frame(maxWidth: .infinity, minHeight: 150, alignment: .topLeading)
            .background(CS.ctaGradient)
            Text(L10n.tr("So your cards use real facts. Only once per product."))
                .font(CS.jakarta(13, .medium)).foregroundStyle(Color(fixed: 0x3A4152)).padding(.top, 16).padding(.horizontal, 24)
            field("Product name", text: $product.name, index: 0).padding(.top, 16)
            field("Price", text: $product.price, index: 1, keyboard: .numbersAndPunctuation).padding(.top, 22)
            field("What is it for?", text: $product.benefit, index: 2).padding(.top, 22)
            Text(L10n.tr("Tip: paste the product title from TikTok Shop (just the text)"))
                .font(CS.jakarta(12, .medium)).foregroundStyle(Self.gray).padding(.top, 32).padding(.horizontal, 24)
            Spacer(minLength: 20)
            Button { onDone(product) } label: {
                Text(L10n.tr("Done, make my ad")).font(CS.jakarta(16, .heavy)).foregroundStyle(.white)
                    .frame(maxWidth: .infinity).frame(height: 52).background(Color(fixed: 0x1B46FA), in: Capsule())
            }
            .disabled(product.name.trimmingCharacters(in: .whitespaces).isEmpty)
            .padding(.horizontal, 24).accessibilityIdentifier("autoAdDone")
            Button { onDone(nil) } label: {
                Text(L10n.tr("Skip this")).font(CS.jakarta(14, .bold)).foregroundStyle(Self.gray).frame(maxWidth: .infinity)
            }
            .padding(.top, 12).padding(.bottom, 20).accessibilityIdentifier("autoAdSkip")
        }
        .background(Color(fixed: 0xF4F6FF).ignoresSafeArea())
    }

    private func field(_ title: String, text: Binding<String>, index: Int,
                       keyboard: UIKeyboardType = .default) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(L10n.tr(title)).font(CS.jakarta(13, .bold)).foregroundStyle(Self.ink)
            TextField("", text: text).font(CS.jakarta(16, .semibold)).foregroundStyle(Self.ink)
                .keyboardType(keyboard).focused($focus, equals: index)
                .padding(.horizontal, 16).frame(height: 48)
                .background(Color.white, in: RoundedRectangle(cornerRadius: 14))
                .overlay(RoundedRectangle(cornerRadius: 14).stroke(Color(fixed: 0xE5E8F0), lineWidth: 1))
        }
        .padding(.horizontal, 24)
    }
}

/// Figma 3202:217 "Antes de grabar": the shots that make the Auto-anuncio better, shown when she taps Record.
enum ShotList {
    private static let key = "cutsell.shotlist.hidden"
    static var hidden: Bool {
        get { UserDefaults.standard.bool(forKey: key) }
        set { UserDefaults.standard.set(newValue, forKey: key) }
    }
    static let shots = ["3 s of the product in your hand", "Using it (apply it on camera)",
                        "The result (before and after)", "Say the price out loud",
                        "End with: \"tap the orange basket\""]
}

struct ShotListSheet: View {
    let onRecord: () -> Void
    let onNeverAgain: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(L10n.tr("Before you record")).font(CS.jakarta(28, .heavy)).foregroundStyle(Color(fixed: 0x0B1020))
                .padding(.top, 44)
            Text(L10n.tr("Record these short shots and your ad gets better:"))
                .font(CS.jakarta(14, .medium)).foregroundStyle(Color(fixed: 0x6B7385)).padding(.top, 6)
            VStack(alignment: .leading, spacing: 34) {
                ForEach(ShotList.shots, id: \.self) { shot in
                    HStack(spacing: 12) {
                        Text("✓").font(CS.jakarta(13, .heavy)).foregroundStyle(.white)
                            .frame(width: 22, height: 22).background(Color(fixed: 0x1B46FA), in: Circle())
                        Text(L10n.tr(shot)).font(CS.jakarta(16, .semibold)).foregroundStyle(Color(fixed: 0x0B1020))
                            .lineLimit(1).minimumScaleFactor(0.8)
                    }
                }
            }
            .padding(.horizontal, 16).padding(.vertical, 20).frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(fixed: 0xF4F6FF), in: RoundedRectangle(cornerRadius: 20))
            .padding(.top, 14)
            Spacer(minLength: 20)
            Button(action: onRecord) {
                Text(L10n.tr("Start recording")).font(CS.jakarta(16, .heavy)).foregroundStyle(.white)
                    .frame(maxWidth: .infinity).frame(height: 52).background(Color(fixed: 0x1B46FA), in: Capsule())
            }
            .accessibilityIdentifier("shotListRecord")
            Button(action: onNeverAgain) {
                Text(L10n.tr("Don't show again")).font(CS.jakarta(13, .bold)).foregroundStyle(Color(fixed: 0x6B7385))
                    .frame(maxWidth: .infinity)
            }
            .padding(.top, 12).padding(.bottom, 20).accessibilityIdentifier("shotListNever")
        }
        .padding(.horizontal, 24)
        .background(Color.white.ignoresSafeArea())
    }
}
