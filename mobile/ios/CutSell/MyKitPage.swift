import SwiftUI
import UniformTypeIdentifiers

// MARK: - Mi kit (PO 5 Dec 2026; Figma 3186:642 screen, 3186:820 add sheet)
//
// Her rules in words (Selly follows them in every Match), her saved styles ("Save as my style" after a Match)
// and her files: fonts, sounds, music, logo & stickers, colour filters (.cube), transitions (video with
// transparency). Each file is uploaded to HER kit folder with "I have the right to use this file" (the server
// keeps the time). Server: cutsell_app/kit_routes.py.

struct KitFile: Decodable, Identifiable, Hashable {
    let file_id: String
    let kind: String
    let name: String
    let size: Int?
    var id: String { file_id }
}

struct KitStyle: Decodable, Identifiable, Hashable {
    let style_id: String
    let name: String
    let created_at: String?
    var id: String { style_id }
}

struct KitView: Decodable {
    let rules: String
    let styles: [KitStyle]
    let files: [KitFile]
    /// Auto-anuncio (6 Dec): Selly's 3 answers per product (product id -> name, price, benefit).
    var products: [String: KitProduct]? = nil
}

struct KitProduct: Codable, Hashable {
    var name: String
    var price: String
    var benefit: String
}

/// A request waiting in Match (e.g. "Use my style Fast & bold"), filled into the chat box when Match opens.
enum MatchPrefill {
    private static let key = "cutsell.match.prefill"
    static func set(_ text: String) { UserDefaults.standard.set(text, forKey: key) }
    static func take() -> String? {
        let text = UserDefaults.standard.string(forKey: key)
        UserDefaults.standard.removeObject(forKey: key)
        return text
    }
}

enum KitKind: String, CaseIterable, Identifiable {
    case font, sound, music, logo, sticker, filter, transition
    var id: String { rawValue }

    /// The rows of "My files" (logo and sticker share one row).
    static let rows: [KitKind] = [.font, .sound, .music, .logo, .filter, .transition]

    var icon: String {
        switch self {
        case .font: return "Aa"
        case .sound: return "♪"
        case .music: return "♫"
        case .logo, .sticker: return "◎"
        case .filter: return "◐"
        case .transition: return "⇄"
        }
    }
    var title: String {
        switch self {
        case .font: return "Fonts"
        case .sound: return "Sounds"
        case .music: return "Music"
        case .logo, .sticker: return "Logo & stickers"
        case .filter: return "Color filters"
        case .transition: return "Transitions"
        }
    }
    var addTitle: String {
        switch self {
        case .font: return "Add a font"
        case .sound: return "Add a sound"
        case .music: return "Add music"
        case .logo, .sticker: return "Add a logo or sticker"
        case .filter: return "Add a color filter"
        case .transition: return "Add a transition"
        }
    }
    var hint: String {
        switch self {
        case .font: return "From Files · .ttf .otf · up to 5 MB"
        case .sound: return "From Files or your iPhone · .m4a .mp3 .wav · up to 10 MB"
        case .music: return "From Files · .m4a .mp3 .wav · up to 30 MB"
        case .logo, .sticker: return "From Files · .png .jpg · up to 10 MB"
        case .filter: return "From Files · .cube · up to 3 MB"
        case .transition: return "From Files · a .mov with transparency · up to 50 MB"
        }
    }
    var types: [UTType] {
        switch self {
        case .font: return [.font]
        case .sound, .music: return [.audio, .mpeg4Audio, .mp3, .wav]
        case .logo, .sticker: return [.png, .jpeg]
        case .filter: return [UTType(filenameExtension: "cube") ?? .data]
        case .transition: return [.quickTimeMovie, .movie]
        }
    }
    func count(_ files: [KitFile]) -> String {
        let n = files.filter { self == .logo ? ($0.kind == "logo" || $0.kind == "sticker") : $0.kind == rawValue }.count
        switch self {
        case .font: return n == 0 ? "None yet" : n == 1 ? "1 font" : "\(n) fonts"
        case .sound: return n == 0 ? "None yet" : n == 1 ? "1 sound" : "\(n) sounds"
        case .music: return n == 0 ? "None yet" : n == 1 ? "1 song" : "\(n) songs"
        case .logo, .sticker: return n == 0 ? "None yet" : n == 1 ? "1 picture" : "\(n) pictures"
        case .filter: return n == 0 ? "None yet" : n == 1 ? "1 filter (.cube)" : "\(n) filters (.cube)"
        case .transition: return n == 0 ? "None yet · a video with transparency" : n == 1 ? "1 transition" : "\(n) transitions"
        }
    }
}

@MainActor
final class KitStore: ObservableObject {
    @Published var kit = KitView(rules: "", styles: [], files: [])
    @Published var loading = false
    @Published var problem: String?

    func load(session: CutSellSession?) async {
        guard let session else { return }
        loading = true
        defer { loading = false }
        do {
            kit = try await APIClient.shared.request("/v1/kit", query: [URLQueryItem(name: "user_id", value: session.userID)])
            problem = nil
        } catch {
            problem = "I couldn't load your kit. Pull to try again."
            CutSellDiagnostics.log("kit_load_failed", Retry.fields(error))
        }
    }

    func saveRules(_ text: String, session: CutSellSession?) async {
        guard let session else { return }
        do {
            kit = try await APIClient.shared.request("/v1/kit/rules", method: "PUT",
                                                     body: JSONValue.object(["user_id": .string(session.userID),
                                                                             "rules": .string(String(text.prefix(600)))]))
        } catch { problem = "Couldn't save your rules. Try again." }
    }

    func removeStyle(_ id: String, session: CutSellSession?) async {
        guard let session else { return }
        do {
            kit = try await APIClient.shared.request("/v1/kit/styles/\(id)", method: "DELETE",
                                                     query: [URLQueryItem(name: "user_id", value: session.userID)])
        } catch { problem = "Couldn't remove that style. Try again." }
    }

    func removeFile(_ id: String, session: CutSellSession?) async {
        guard let session else { return }
        do {
            kit = try await APIClient.shared.request("/v1/kit/files/\(id)", method: "DELETE",
                                                     query: [URLQueryItem(name: "user_id", value: session.userID)])
        } catch { problem = "Couldn't remove that file. Try again." }
    }

    /// Upload into her kit folder (signed by the server), then add it to her kit with the rights tick.
    func add(file: URL, kind: KitKind, name: String, session: CutSellSession?) async -> Bool {
        guard let session else { return false }
        let ownKind: KitKind = kind == .logo && name.lowercased().contains("sticker") ? .sticker : kind
        do {
            let size = try file.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
            let type = UTType(filenameExtension: file.pathExtension)?.preferredMIMEType ?? "application/octet-stream"
            struct Signed: Decodable { let method: String; let upload_url: String; let fields: [String: String]?
                let headers: [String: String]?; let uri: String; let content_type: String }
            let signed: Signed = try await APIClient.shared.request(
                "/v1/kit/uploads", method: "POST",
                body: JSONValue.object(["user_id": .string(session.userID), "kind": .string(ownKind.rawValue),
                                        "file_name": .string(file.lastPathComponent), "content_type": .string(type),
                                        "size_bytes": .number(Double(size)), "rights_confirmed": .bool(true)]))
            guard let url = URL(string: signed.upload_url) else { throw OverlayUploadError.invalidUploadURL }
            if DirectPutUpload.isPut(signed.method) {
                let status = try await DirectPutUpload.send(fileURL: file, to: url, contentType: signed.content_type,
                                                            headers: signed.headers ?? [:])
                guard (200..<300).contains(status) else { throw OverlayUploadError.uploadFailed(status) }
            } else {
                let boundary = "CutSellKit-\(UUID().uuidString)"
                var request = URLRequest(url: url)
                request.httpMethod = "POST"
                request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
                var body = Data()
                for key in (signed.fields ?? [:]).keys.sorted() {
                    body.appendFormField(name: key, value: signed.fields?[key] ?? "", boundary: boundary)
                }
                body.append("--\(boundary)\r\n")
                body.append("Content-Disposition: form-data; name=\"file\"; filename=\"\(file.lastPathComponent)\"\r\n")
                body.append("Content-Type: \(signed.content_type)\r\n\r\n")
                body.append(try Data(contentsOf: file, options: .mappedIfSafe))
                body.append("\r\n--\(boundary)--\r\n")
                let (_, response) = try await URLSession.shared.upload(for: request, from: body)
                let code = (response as? HTTPURLResponse)?.statusCode ?? -1
                guard (200..<300).contains(code) else { throw OverlayUploadError.uploadFailed(code) }
            }
            struct Added: Decodable { let rules: String; let styles: [KitStyle]; let files: [KitFile] }
            let added: Added = try await APIClient.shared.request(
                "/v1/kit/files", method: "POST",
                body: JSONValue.object(["user_id": .string(session.userID), "kind": .string(ownKind.rawValue),
                                        "uri": .string(signed.uri), "name": .string(name),
                                        "size_bytes": .number(Double(size)), "rights_confirmed": .bool(true)]))
            kit = KitView(rules: added.rules, styles: added.styles, files: added.files)
            CutSellDiagnostics.log("kit_file_added", ["kind": ownKind.rawValue])
            return true
        } catch {
            problem = "Couldn't add that file. Check its type and size, then try again."
            CutSellDiagnostics.log("kit_file_add_failed", Retry.fields(error, ["kind": kind.rawValue]))
            return false
        }
    }
}

struct MyKitPage: View {
    let back: () -> Void
    @EnvironmentObject private var appState: AppState
    @StateObject private var store = KitStore()
    @State private var editingRules = false
    @State private var rulesDraft = ""
    @State private var importing: KitKind?
    @State private var picked: (url: URL, kind: KitKind)?
    @State private var showAdd = false

    var body: some View {
        YouScreen(title: "My kit", subtitle: "Your brand, in every video. Selly uses it in Match.", back: back) {
            VStack(spacing: 14) {
                if let problem = store.problem {
                    Text(L10n.tr(problem)).font(CS.inter(12, .semibold)).foregroundStyle(CS.accent)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                rulesCard
                if SellyPro.open { stylesCard }     // styles come from Selly AI PRO: hidden with it (27 Dec)
                filesCard
            }
            .padding(.top, 18)
        }
        .task { await store.load(session: appState.session) }
        .fileImporter(isPresented: Binding(get: { importing != nil }, set: { if !$0 { importing = nil } }),
                      allowedContentTypes: importing?.types ?? [.data]) { result in
            guard let kind = importing, case .success(let url) = result else { importing = nil; return }
            importing = nil
            // a copy we may read later (the picked file is security-scoped)
            let access = url.startAccessingSecurityScopedResource()
            defer { if access { url.stopAccessingSecurityScopedResource() } }
            let copy = FileManager.default.temporaryDirectory.appendingPathComponent("kit-\(UUID().uuidString)-\(url.lastPathComponent)")
            if (try? FileManager.default.copyItem(at: url, to: copy)) != nil {
                picked = (copy, kind)
                showAdd = true
            }
        }
        .sheet(isPresented: $showAdd) {
            if let picked {
                KitAddSheet(file: picked.url, kind: picked.kind, store: store)
                    .presentationDetents([.height(380)])
            }
        }
        .sheet(isPresented: $editingRules) {
            rulesEditor.presentationDetents([.medium])
        }
    }

    private var rulesCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(L10n.tr("My rules")).font(CS.cardTitle).foregroundStyle(CS.wiInk)
                Spacer()
                Button { rulesDraft = store.kit.rules; editingRules = true } label: {
                    Text(L10n.tr("Edit")).font(CS.inter(13, .semibold)).foregroundStyle(CS.accent)
                }
                .accessibilityIdentifier("kitRulesEdit")
            }
            Text(store.kit.rules.isEmpty ? L10n.tr("Write how you like your videos, e.g. “Yellow captions, whoosh on every cut, my logo at the end.”")
                 : store.kit.rules)
                .font(CS.inter(13, .regular)).foregroundStyle(store.kit.rules.isEmpty ? CS.wiSecondary : CS.wiInk)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(12)
                .background(CS.accentSoft.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .wiCard(shadow: false)
    }

    private var rulesEditor: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(L10n.tr("My rules")).font(CS.inter(20, .bold)).foregroundStyle(CS.wiInk)
            Text(L10n.tr("Selly follows these in every Match.")).font(CS.inter(12, .regular)).foregroundStyle(CS.wiSecondary)
            TextEditor(text: $rulesDraft)
                .font(CS.inter(14, .regular)).frame(minHeight: 120)
                .padding(8).background(CS.accentSoft.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
                .accessibilityIdentifier("kitRulesText")
            Text("\(rulesDraft.count)/600").font(CS.inter(11, .regular)).foregroundStyle(CS.wiSecondary)
            Button {
                Task { await store.saveRules(rulesDraft, session: appState.session); editingRules = false }
            } label: {
                Text(L10n.tr("Save")).font(CS.inter(16, .semibold)).foregroundStyle(.white)
                    .frame(maxWidth: .infinity, minHeight: 52).background(Capsule().fill(CS.accent))
            }
            .disabled(rulesDraft.count > 600)
        }
        .padding(24)
    }

    private var stylesCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(L10n.tr("My styles")).font(CS.cardTitle).foregroundStyle(CS.wiInk)
            if store.kit.styles.isEmpty {
                Text(L10n.tr("After a Match you like, tap “Save as my style”."))
                    .font(CS.inter(12, .regular)).foregroundStyle(CS.wiSecondary)
            }
            ForEach(store.kit.styles) { style in
                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(style.name).font(CS.inter(14, .semibold)).foregroundStyle(CS.wiInk).lineLimit(1)
                        Text(L10n.tr("From a Match")).font(CS.inter(11, .regular)).foregroundStyle(CS.wiSecondary)
                    }
                    Spacer()
                    Button {
                        MatchPrefill.set("Use my style \u{201C}\(style.name)\u{201D}")
                        back()
                        NotificationCenter.default.post(name: .openMatchTab, object: nil)
                    } label: {
                        Text(L10n.tr("Use")).font(CS.inter(13, .semibold)).foregroundStyle(.white)
                            .frame(width: 56, height: 28).background(Capsule().fill(CS.accent))
                    }
                    .accessibilityIdentifier("kitStyleUse")
                    Button { Task { await store.removeStyle(style.style_id, session: appState.session) } } label: {
                        Image(systemName: "trash").font(.system(size: 14)).foregroundStyle(CS.wiSecondary)
                    }
                }
                .padding(.horizontal, 12).frame(height: 48)
                .background(CS.accentSoft.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .wiCard(shadow: false)
    }

    private var filesCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(L10n.tr("My files")).font(CS.cardTitle).foregroundStyle(CS.wiInk)
            ForEach(KitKind.rows) { kind in
                VStack(spacing: 6) {
                    HStack(spacing: 10) {
                        Text(kind.icon).font(CS.inter(13, .bold)).foregroundStyle(CS.accent)
                            .frame(width: 32, height: 32).background(CS.accentSoft, in: RoundedRectangle(cornerRadius: 9))
                        VStack(alignment: .leading, spacing: 2) {
                            Text(L10n.tr(kind.title)).font(CS.inter(14, .semibold)).foregroundStyle(CS.wiInk)
                            Text(L10n.tr(kind.count(store.kit.files))).font(CS.inter(11, .regular)).foregroundStyle(CS.wiSecondary)
                                .lineLimit(1)
                        }
                        Spacer()
                        Button { importing = kind } label: {
                            Text(L10n.tr("+ Add")).font(CS.inter(12, .semibold)).foregroundStyle(CS.accent)
                                .frame(width: 62, height: 26).background(Capsule().fill(CS.accentSoft))
                        }
                        .accessibilityIdentifier("kitAdd_\(kind.rawValue)")
                    }
                    ForEach(store.kit.files.filter { kind == .logo ? ($0.kind == "logo" || $0.kind == "sticker") : $0.kind == kind.rawValue }) { file in
                        HStack {
                            Text(file.name).font(CS.inter(12, .medium)).foregroundStyle(CS.wiInk).lineLimit(1)
                            Spacer()
                            Button { Task { await store.removeFile(file.file_id, session: appState.session) } } label: {
                                Image(systemName: "xmark").font(.system(size: 11, weight: .bold)).foregroundStyle(CS.wiSecondary)
                            }
                        }
                        .padding(.leading, 42)
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .wiCard(shadow: false)
    }
}

/// Figma 3186:820: the picked file, its name, the rights tick (required) and Add to my kit.
struct KitAddSheet: View {
    let file: URL
    let kind: KitKind
    @ObservedObject var store: KitStore
    @EnvironmentObject private var appState: AppState
    @Environment(\.dismiss) private var dismiss
    @State private var name: String = ""
    @State private var rights = false
    @State private var adding = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(L10n.tr(kind.addTitle)).font(CS.inter(20, .bold)).foregroundStyle(CS.wiInk)
            Text(L10n.tr(kind.hint)).font(CS.inter(12, .regular)).foregroundStyle(CS.wiSecondary)
            HStack(spacing: 10) {
                Text(kind.icon).font(CS.inter(15, .bold)).foregroundStyle(CS.accent)
                    .frame(width: 36, height: 36).background(CS.accentSoft, in: RoundedRectangle(cornerRadius: 10))
                VStack(alignment: .leading, spacing: 2) {
                    Text(file.lastPathComponent).font(CS.inter(14, .semibold)).foregroundStyle(CS.wiInk).lineLimit(1)
                    Text(ByteCountFormatter.string(fromByteCount: Int64((try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0),
                                                   countStyle: .file))
                        .font(CS.inter(11, .regular)).foregroundStyle(CS.wiSecondary)
                }
                Spacer()
            }
            .padding(10).background(CS.accentSoft.opacity(0.55), in: RoundedRectangle(cornerRadius: 14))
            HStack(spacing: 10) {
                Text(L10n.tr("Name")).font(CS.inter(12, .medium)).foregroundStyle(CS.wiSecondary)
                TextField("", text: $name).font(CS.inter(14, .semibold)).foregroundStyle(CS.wiInk)
                    .accessibilityIdentifier("kitAddName")
            }
            .padding(.horizontal, 12).frame(height: 44)
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(CS.wiBorder, lineWidth: 1))
            Button { rights.toggle() } label: {
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: rights ? "checkmark.square.fill" : "square").font(.system(size: 20)).foregroundStyle(CS.accent)
                    Text(L10n.tr("I have the right to use this file (I made it or I have a licence)."))
                        .font(CS.inter(13, .medium)).foregroundStyle(CS.wiInk).multilineTextAlignment(.leading)
                }
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("kitAddRights")
            Button {
                adding = true
                Task {
                    let ok = await store.add(file: file, kind: kind, name: name, session: appState.session)
                    adding = false
                    if ok { dismiss() }
                }
            } label: {
                Group { if adding { ProgressView().tint(.white) } else { Text(L10n.tr("Add to my kit")) } }
                    .font(CS.inter(16, .semibold)).foregroundStyle(.white)
                    .frame(maxWidth: .infinity, minHeight: 52)
                    .background(Capsule().fill(rights ? CS.accent : CS.accent.opacity(0.4)))
            }
            .disabled(!rights || adding)
            .accessibilityIdentifier("kitAddButton")
        }
        .padding(24)
        .onAppear { name = file.deletingPathExtension().lastPathComponent.components(separatedBy: "-").dropFirst(6).joined(separator: "-") }
    }
}

extension Notification.Name {
    /// Mi kit "Use": open the Match tab (its box is filled from MatchPrefill).
    static let openMatchTab = Notification.Name("cutsell.openMatchTab")
}

private extension Data {
    mutating func append(_ string: String) {
        if let data = string.data(using: .utf8) { append(data) }
    }

    mutating func appendFormField(name: String, value: String, boundary: String) {
        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n")
        append("\(value)\r\n")
    }
}
