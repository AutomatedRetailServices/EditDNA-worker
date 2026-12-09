import SwiftUI
import UIKit
import WebKit

// MARK: - "Paste your Amazon link" (PO 9 Dec 2026, TEST build)
//
// She pastes her Amazon link (amzn.to or the long one with her affiliate tag). The iPhone opens it in a hidden
// browser, like a person would (servers get Amazon's robot check, a person's iPhone does not), and reads the
// product's photos, name and price. She picks the photos; each one goes on the board with its background removed.
// Her link is kept as it was (her affiliate tag). If Amazon does not show the product, she adds the photo from her
// gallery instead -- never stuck.

struct AmazonProduct: Equatable {
    var title: String
    var price: String
    var images: [URL]
    var finalURL: URL?
}

enum AmazonReadError: Error, Equatable { case notAmazon, blocked, nothingFound, timeout }

enum AmazonPage {
    /// What the page shows: title, price and every product photo (largest version), read inside the page.
    static let script = """
    (function(){
      const out = {title:'', price:'', images:[], url: location.href,
                   blocked: !!document.querySelector('form[action*="validateCaptcha"]') || /Robot Check/i.test(document.title)};
      const t = document.querySelector('#productTitle, #title, #title_feature_div h1');
      if (t) out.title = t.innerText.trim();
      const p = document.querySelector('#corePrice_feature_div .a-offscreen, .a-price .a-offscreen, #priceblock_ourprice, #price_inside_buybox');
      if (p) out.price = p.textContent.trim();
      const html = document.documentElement.innerHTML;
      let m; const hi = /"hiRes":"(https:[^"]+)"/g; while ((m = hi.exec(html))) out.images.push(m[1]);
      const lg = /"large":"(https:[^"]+)"/g; while ((m = lg.exec(html))) out.images.push(m[1]);
      document.querySelectorAll('img[data-old-hires], img[data-a-hires]').forEach(i => {
        const u = i.getAttribute('data-old-hires') || i.getAttribute('data-a-hires'); if (u) out.images.push(u); });
      document.querySelectorAll('img[data-a-dynamic-image]').forEach(i => {
        try { Object.keys(JSON.parse(i.getAttribute('data-a-dynamic-image'))).forEach(u => out.images.push(u)); } catch (e) {} });
      const og = document.querySelector('meta[property="og:image"]'); if (og && og.content) out.images.push(og.content);
      return JSON.stringify(out);
    })()
    """

    /// The page's answer → the product: photos deduplicated (same photo in several sizes = one), largest size, in order.
    static func product(fromJSON text: String) -> (AmazonProduct, blocked: Bool)? {
        guard let data = text.data(using: .utf8),
              let raw = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        var seen = Set<String>(), images: [URL] = []
        for case let link as String in (raw["images"] as? [Any] ?? []) {
            guard link.hasPrefix("https://"), link.contains("/images/I/") else { continue }
            let key = photoKey(link)
            guard !seen.contains(key), let url = URL(string: largest(link)) else { continue }
            seen.insert(key)
            images.append(url)
        }
        let product = AmazonProduct(title: String((raw["title"] as? String ?? "").prefix(160)),
                                    price: raw["price"] as? String ?? "", images: images,
                                    finalURL: (raw["url"] as? String).flatMap(URL.init(string:)))
        return (product, raw["blocked"] as? Bool ?? false)
    }

    /// "…/I/81asarRw30L._AC_SX679_.jpg" → "81asarRw30L" (one photo, whatever its size).
    static func photoKey(_ link: String) -> String {
        let name = (link as NSString).lastPathComponent
        return String(name.split(separator: ".").first ?? Substring(name))
    }

    /// The same photo at 1500 px (Amazon's size codes sit between the id and the extension).
    static func largest(_ link: String) -> String {
        guard let range = link.range(of: #"\._[^/]*_\."#, options: .regularExpression) else { return link }
        return link.replacingCharacters(in: range, with: "._AC_SL1500_.")
    }
}

/// A hidden browser that opens her link like a person and reads the product page.
@MainActor
final class AmazonLinkReader: NSObject, WKNavigationDelegate {
    private var web: WKWebView?
    private var finished: CheckedContinuation<Void, Never>?

    func read(_ link: URL, timeout: Double = 25) async throws -> AmazonProduct {
        guard ShopLink.isAmazon(link) else { throw AmazonReadError.notAmazon }
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        let view = WKWebView(frame: CGRect(x: 0, y: 0, width: 390, height: 844), configuration: config)
        view.navigationDelegate = self
        view.alpha = 0.01
        view.isUserInteractionEnabled = false
        // in a window (hidden) so the page runs like a real one
        (UIApplication.shared.connectedScenes.first as? UIWindowScene)?.windows.first?.addSubview(view)
        web = view
        defer { view.removeFromSuperview(); web = nil }
        view.load(URLRequest(url: link))
        let started = Date()
        await withCheckedContinuation { finished = $0 }
        // the photo list is filled in by the page's scripts: look a few times
        var best: (AmazonProduct, blocked: Bool)?
        while Date().timeIntervalSince(started) < timeout {
            try? await Task.sleep(nanoseconds: 1_200_000_000)
            if let text = try? await view.evaluateJavaScript(AmazonPage.script) as? String,
               let found = AmazonPage.product(fromJSON: text) {
                best = found
                if found.blocked || found.0.images.count >= 2 { break }
            }
        }
        guard let best else { throw AmazonReadError.timeout }
        if best.blocked { throw AmazonReadError.blocked }
        if best.0.images.isEmpty { throw AmazonReadError.nothingFound }
        return best.0
    }

    nonisolated func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        Task { @MainActor in self.done() }
    }

    nonisolated func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        Task { @MainActor in self.done() }
    }

    nonisolated func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        Task { @MainActor in self.done() }
    }

    private func done() {
        finished?.resume()
        finished = nil
    }
}

// MARK: - The sheet

struct AmazonLinkSheet: View {
    let limit: Int
    /// Her link (as she pasted it), the product's name, and the photos she picked.
    let onAdd: (URL, String, [UIImage]) -> Void
    let onGallery: () -> Void
    let onClose: () -> Void

    enum Phase: Equatable { case paste, reading, picked(AmazonProduct), failed, adding }

    @State private var text = ""
    @State private var phase: Phase = .paste
    @State private var chosen: Set<URL> = []
    @State private var reader = AmazonLinkReader()

    private static let blue = Color(fixed: 0x1B46FA), ink = Color(fixed: 0x0B1020), gray = Color(fixed: 0x6B7385)

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    switch phase {
                    case .paste, .failed: pasteView
                    case .reading: progress("Reading the product…")
                    case .adding: progress("Adding your photos…")
                    case .picked(let product): picked(product)
                    }
                }
                .padding(20)
            }
            .navigationTitle(L10n.tr("Amazon link"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button(L10n.tr("Cancel"), action: onClose) } }
        }
        .onAppear {
            if let pasted = UIPasteboard.general.string, let url = ShopLink.url(from: pasted), ShopLink.isAmazon(url) {
                text = url.absoluteString
            }
        }
        .accessibilityIdentifier("amazonLinkSheet")
    }

    private var pasteView: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(L10n.tr("Paste your Amazon link (your affiliate link works too). We bring the product's photos."))
                .font(CS.inter(14, .medium)).foregroundStyle(Self.gray)
            HStack {
                TextField(L10n.tr("amzn.to/… or amazon.com/…"), text: $text)
                    .textInputAutocapitalization(.never).autocorrectionDisabled().keyboardType(.URL)
                    .font(CS.inter(15, .medium))
                Button(L10n.tr("Paste")) { if let s = UIPasteboard.general.string { text = s } }
                    .font(CS.inter(14, .bold)).foregroundStyle(Self.blue)
            }
            .padding(14)
            .background(Color(fixed: 0xF2F4FF), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            if phase == .failed {
                Text(L10n.tr("We couldn't read this link. Add the photo from your gallery instead."))
                    .font(CS.inter(13, .semibold)).foregroundStyle(Color(fixed: 0xD93A3A))
                Button(L10n.tr("Add from my gallery"), action: onGallery)
                    .font(CS.inter(15, .bold)).foregroundStyle(Self.blue)
            }
            button("Get photos", enabled: ShopLink.url(from: text).map(ShopLink.isAmazon) ?? false) { Task { await read() } }
                .accessibilityIdentifier("amazonGetPhotos")
        }
    }

    private func picked(_ product: AmazonProduct) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            if !product.title.isEmpty {
                Text(product.title).font(CS.inter(15, .bold)).foregroundStyle(Self.ink).lineLimit(3)
            }
            if !product.price.isEmpty {
                Text(product.price).font(CS.inter(15, .heavy)).foregroundStyle(Self.blue)
            }
            Text(String(format: L10n.tr("Pick the photos for your board · up to %d"), limit))
                .font(CS.inter(13, .semibold)).foregroundStyle(Self.gray)
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10), GridItem(.flexible())],
                      spacing: 10) {
                ForEach(product.images, id: \.self) { url in
                    Button { toggle(url) } label: {
                        AsyncImage(url: url) { image in image.resizable().scaledToFit() } placeholder: { ProgressView() }
                            .frame(height: 104).frame(maxWidth: .infinity)
                            .background(Color.white)
                            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .stroke(chosen.contains(url) ? Self.blue : Color(fixed: 0xE6E9EF), lineWidth: chosen.contains(url) ? 3 : 1))
                            .overlay(alignment: .topTrailing) {
                                if chosen.contains(url) {
                                    Image(systemName: "checkmark.circle.fill").foregroundStyle(Self.blue)
                                        .background(Color.white, in: Circle()).padding(6)
                                }
                            }
                    }
                    .buttonStyle(.plain)
                }
            }
            button(String(format: L10n.tr("Add %d to my board"), chosen.count), enabled: !chosen.isEmpty) {
                Task { await add(product) }
            }
            .accessibilityIdentifier("amazonAddPhotos")
        }
    }

    private func progress(_ title: String) -> some View {
        VStack(spacing: 12) {
            ProgressView().tint(Self.blue)
            Text(L10n.tr(title)).font(CS.inter(15, .bold)).foregroundStyle(Self.ink)
        }
        .frame(maxWidth: .infinity).padding(.top, 60)
    }

    private func button(_ title: String, enabled: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(L10n.tr(title)).font(CS.inter(16, .bold)).foregroundStyle(.white)
                .frame(maxWidth: .infinity).frame(height: 52)
                .background(Self.blue.opacity(enabled ? 1 : 0.4), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        }
        .buttonStyle(.plain).disabled(!enabled)
    }

    private func toggle(_ url: URL) {
        if chosen.contains(url) { chosen.remove(url) } else if chosen.count < limit { chosen.insert(url) }
    }

    private func read() async {
        guard let url = ShopLink.url(from: text) else { return }
        phase = .reading
        let started = Date()
        do {
            let product = try await reader.read(url)
            chosen = Set(product.images.prefix(1))
            phase = .picked(product)
            CutSellDiagnostics.log("amazon_link_read", ["photos": "\(product.images.count)",
                                                       "ms": "\(Int(Date().timeIntervalSince(started) * 1000))",
                                                       "price": product.price.isEmpty ? "0" : "1"])
        } catch {
            phase = .failed
            CutSellDiagnostics.log("amazon_link_failed", ["why": "\(error)"])
        }
    }

    private func add(_ product: AmazonProduct) async {
        guard let link = ShopLink.url(from: text) else { return }
        let urls = product.images.filter(chosen.contains)
        phase = .adding
        var images: [UIImage] = []
        for url in urls {
            if let (data, _) = try? await URLSession.shared.data(from: url), let image = UIImage(data: data) { images.append(image) }
        }
        guard !images.isEmpty else { phase = .failed; return }
        onAdd(link, product.title, images)
    }
}
