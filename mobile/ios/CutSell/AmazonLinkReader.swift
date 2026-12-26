import SwiftUI
import UIKit
import WebKit

// MARK: - "Paste your Amazon link" (PO 9 Dec 2026, TEST build)
//
// She pastes her Amazon link (amzn.to or the long one with her affiliate tag). The iPhone opens it in a hidden
// browser, like a person would (servers get Amazon's robot check, a person's iPhone does not), and reads the
// product's photos, name and price. She picks the photos; each one goes on the board with its background removed.
// Her link is kept as it was (her affiliate tag).
//
// 26 Dec (PO: "los links no están funcionando"): Amazon asks new visitors to tap "Continue shopping" before the product,
// and the hidden browser was a new visitor every time, so nothing came. Now the page is SHOWN when Amazon asks: she taps
// it herself (the app never answers that check for her) and the photos come by themselves. The browser keeps Amazon's
// cookies, so it is not asked every time. Her gallery is always one tap away.

struct AmazonProduct: Equatable {
    var title: String
    var price: String
    var images: [URL]
    var finalURL: URL?

    /// A product's page (not Amazon's home, a search or its check): only then its photos are the product's.
    var isProductPage: Bool {
        guard let path = finalURL?.path else { return !title.isEmpty }
        return !title.isEmpty || path.contains("/dp/") || path.contains("/gp/product/") || path.contains("/gp/aw/d/")
    }
}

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
      document.querySelectorAll('#landingImage, #main-image, #image-block img, #imageBlock img, #main-image-container img').forEach(i => {
        if (i.src) out.images.push(i.src); });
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
            guard link.hasPrefix("https://"), link.contains("/images/I/"), !link.contains("play-icon"), !link.contains("play-button") else { continue }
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

/// What to do with what the page shows, second by second (no web view here, so it is tested).
enum AmazonStep: Equatable {
    case wait, show, done

    /// `seen`: photos at the last look. Two or more that stopped growing, or one after a few seconds, are the product's.
    static func next(photos: Int, seen: Int, isProduct: Bool, blocked: Bool, shown: Bool, seconds: Double, sincePhoto: Double) -> AmazonStep {
        if !blocked, isProduct, photos > 0, (photos >= 2 && photos == seen) || sincePhoto >= 4 { return .done }
        if !shown, blocked || seconds >= 12 { return .show }
        return .wait
    }
}

/// The browser that opens her link on her iPhone and reads the product page.
@MainActor
final class AmazonLinkReader: NSObject, WKNavigationDelegate {
    private(set) var web: WKWebView?

    func open(_ link: URL) {
        close()
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .default()         // Amazon remembers her: the check is not asked every time
        let view = WKWebView(frame: CGRect(x: 0, y: 0, width: 390, height: 844), configuration: config)
        view.navigationDelegate = self
        view.alpha = 0.01
        view.isUserInteractionEnabled = false
        // in a window (hidden) so the page runs like a real one
        UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first?.windows.first?.addSubview(view)
        web = view
        view.load(URLRequest(url: link))
    }

    func look() async -> (AmazonProduct, blocked: Bool)? {
        guard let web, let text = try? await web.evaluateJavaScript(AmazonPage.script) as? String else { return nil }
        return AmazonPage.product(fromJSON: text)
    }

    func close() {
        web?.stopLoading()
        web?.removeFromSuperview()
        web = nil
    }

    /// Only web pages: a short a.co link must not try to jump to the Amazon app.
    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction) async -> WKNavigationActionPolicy {
        let scheme = navigationAction.request.url?.scheme?.lowercased() ?? ""
        return ["http", "https", "about", "blob", "data"].contains(scheme) ? .allow : .cancel
    }
}

/// The same browser, now in front of her.
private struct AmazonPageView: UIViewRepresentable {
    let web: WKWebView

    func makeUIView(context: Context) -> UIView {
        let box = UIView()
        web.removeFromSuperview()
        web.alpha = 1
        web.isUserInteractionEnabled = true
        web.frame = box.bounds
        web.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        box.addSubview(web)
        return box
    }

    func updateUIView(_ view: UIView, context: Context) {}
}

// MARK: - The sheet

struct AmazonLinkSheet: View {
    let limit: Int
    /// Her link (as she pasted it), the product's name, and the photos she picked.
    let onAdd: (URL, String, [UIImage]) -> Void
    let onGallery: () -> Void
    let onClose: () -> Void

    enum Phase: Equatable { case paste, reading, page(check: Bool), picked(AmazonProduct), failed, adding }

    @State private var text = ""
    @State private var phase: Phase = .paste
    @State private var chosen: Set<URL> = []
    @State private var reader = AmazonLinkReader()
    @State private var job: Task<Void, Never>?

    private static let blue = Color(fixed: 0x1B46FA), ink = Color(fixed: 0x0B1020), gray = Color(fixed: 0x6B7385)

    var body: some View {
        NavigationStack {
            Group {
              if case .page(let check) = phase, let web = reader.web {
                pageView(web, check: check)
              } else {
              ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    switch phase {
                    case .paste, .failed: pasteView
                    case .reading, .page: progress("Reading the product…")
                    case .adding: progress("Adding your photos…")
                    case .picked(let product): picked(product)
                    }
                }
                .padding(20)
              }
              }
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
        .onDisappear { job?.cancel(); reader.close() }
        .accessibilityIdentifier("amazonLinkSheet")
    }

    /// Amazon's own page: she answers its check (or opens the product) and the photos come by themselves.
    private func pageView(_ web: WKWebView, check: Bool) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(L10n.tr(check ? "Amazon wants to check it's you" : "Open your product here"))
                .font(CS.inter(17, .heavy)).foregroundStyle(Self.ink)
            Text(L10n.tr(check ? "Tap the button on Amazon's page. The photos come by themselves." : "When you see your product, the photos come by themselves."))
                .font(CS.inter(14, .medium)).foregroundStyle(Self.gray).fixedSize(horizontal: false, vertical: true)
            AmazonPageView(web: web)
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(Color(fixed: 0xE6E9EF), lineWidth: 1))
            Button(L10n.tr("Add from my gallery"), action: onGallery)
                .font(CS.inter(15, .bold)).foregroundStyle(Self.blue).frame(maxWidth: .infinity)
        }
        .padding(.horizontal, 20).padding(.vertical, 12)
        .accessibilityIdentifier("amazonPage")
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
            button("Get photos", enabled: ShopLink.url(from: text).map(ShopLink.isAmazon) ?? false) { job?.cancel(); job = Task { await read() } }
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
        guard let url = ShopLink.url(from: text), ShopLink.isAmazon(url) else { return }
        phase = .reading
        reader.open(url)
        let started = Date()
        var firstPhoto: Date?, seen = 0, shown = false
        // Up to five minutes: she may be answering Amazon's check or looking for the product.
        while !Task.isCancelled, Date().timeIntervalSince(started) < 300 {
            try? await Task.sleep(nanoseconds: 1_000_000_000)
            let found = await reader.look()
            if Task.isCancelled { return }
            let photos = found?.0.images.count ?? 0, product = found?.0.isProductPage ?? false
            if photos > 0, product { firstPhoto = firstPhoto ?? Date() } else { firstPhoto = nil }
            let seconds = Date().timeIntervalSince(started)
            switch AmazonStep.next(photos: photos, seen: seen, isProduct: product, blocked: found?.blocked ?? false, shown: shown,
                                   seconds: seconds, sincePhoto: firstPhoto.map { Date().timeIntervalSince($0) } ?? 0) {
            case .done:
                guard let item = found?.0 else { continue }
                chosen = Set(item.images.prefix(1))
                phase = .picked(item)
                reader.close()
                CutSellDiagnostics.log("amazon_link_read", ["photos": "\(photos)", "ms": "\(Int(seconds * 1000))",
                                                           "price": item.price.isEmpty ? "0" : "1", "shown": shown ? "1" : "0"])
                return
            case .show:
                shown = true
                phase = .page(check: found?.blocked ?? false)
                CutSellDiagnostics.log("amazon_link_shown", ["check": found?.blocked == true ? "1" : "0", "photos": "\(photos)",
                                                            "product": product ? "1" : "0", "answered": found == nil ? "0" : "1"])
            case .wait: break
            }
            seen = photos
        }
        guard !Task.isCancelled else { return }
        reader.close()
        phase = .failed
        CutSellDiagnostics.log("amazon_link_failed", ["why": "timeout"])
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
