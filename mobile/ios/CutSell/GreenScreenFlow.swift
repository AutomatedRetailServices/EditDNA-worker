import PhotosUI
import SwiftUI
import UIKit

// MARK: - Green screen mode (6 Dec 2026, PO; Figma 3201:837 start, 3201:885 editor panel)
//
// She picks the background BEFORE choosing her video (one of her photos or a colour). The pick travels with the
// job like "What are you promoting?": when the project is created it is kept for that project, and the first time
// the editor opens that cut the photo is uploaded to the project and the draft gets `background`. The cut-out
// itself is done on the iPhone (GreenScreen in MatchMotor.swift): free, no server cost.

enum GreenScreenChoice {
    struct Pick: Codable, Equatable {
        /// "photo" (a .jpg on this iPhone, in `folder`) or "color" (RRGGBB).
        var kind: String
        var file: String?
        var color: String?
        var name: String

        var localURL: URL? { file.map { GreenScreenChoice.folder.appendingPathComponent($0) } }
    }

    /// Plain colours (the Colors tab). Not drawn in Figma: shown with the same tiles as My photos.
    static let colors: [(hex: String, name: String)] = [("FFFFFF", "White"), ("0B1020", "Black"),
                                                        ("1B46FA", "Blue"), ("FFB3D9", "Pink")]

    /// The pick of the Green screen flow being opened now; captured by each job when it is made.
    nonisolated(unsafe) static var current: Pick?

    static let folder: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let url = base.appendingPathComponent("GreenScreen", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    // MARK: Her background photos (newest first)

    private static let libraryKey = "greenscreen.library.v1"

    static var library: [Pick] {
        get {
            guard let data = UserDefaults.standard.data(forKey: libraryKey),
                  let list = try? JSONDecoder().decode([Pick].self, from: data) else { return [] }
            return list.filter { $0.localURL.map { FileManager.default.fileExists(atPath: $0.path) } ?? false }
        }
        set { UserDefaults.standard.set(try? JSONEncoder().encode(Array(newValue.prefix(12))), forKey: libraryKey) }
    }

    /// Saves her photo as a .jpg (max 1920 px, the server only accepts .jpg backgrounds) and adds it first.
    @discardableResult
    static func addPhoto(_ data: Data, name: String) -> Pick? {
        guard let image = UIImage(data: data), let jpg = resized(image, longSide: 1920).jpegData(compressionQuality: 0.85)
        else { return nil }
        let file = "bg_\(UUID().uuidString.prefix(8)).jpg"
        guard (try? jpg.write(to: folder.appendingPathComponent(file))) != nil else { return nil }
        let pick = Pick(kind: "photo", file: file, color: nil, name: name)
        library = [pick] + library
        return pick
    }

    static func resized(_ image: UIImage, longSide: CGFloat) -> UIImage {
        let size = image.size
        let scale = min(1, longSide / max(size.width, size.height, 1))
        let target = CGSize(width: (size.width * scale).rounded(), height: (size.height * scale).rounded())
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        return UIGraphicsImageRenderer(size: target, format: format).image { _ in image.draw(in: CGRect(origin: .zero, size: target)) }
    }

    // MARK: Pending per project (set when the project is made, used when the editor opens it)

    private static let pendingKey = "greenscreen.pending.v1"

    static var pending: [String: Pick] {
        get {
            guard let data = UserDefaults.standard.data(forKey: pendingKey),
                  let map = try? JSONDecoder().decode([String: Pick].self, from: data) else { return [:] }
            return map
        }
        set { UserDefaults.standard.set(try? JSONEncoder().encode(newValue), forKey: pendingKey) }
    }

    static func place(projectID: String, pick: Pick?) {
        guard let pick else { return }
        pending[projectID] = pick
        CutSellDiagnostics.log("greenscreen_picked", ["kind": pick.kind])
    }

    /// The draft value for a colour, or for a photo already uploaded to the project (`uri`).
    static func draftValue(_ pick: Pick, uri: String? = nil) -> JSONValue? {
        if pick.kind == "color", let hex = pick.color { return .object(["kind": .string("color"), "color": .string(hex)]) }
        guard let uri, uri.lowercased().hasSuffix(".jpg") || uri.lowercased().hasSuffix(".jpeg") else { return nil }
        return .object(["kind": .string("photo"), "uri": .string(uri), "media_id": .string(pick.name)])
    }
}

extension DraftEditorViewModel {
    /// Puts `pick` behind her in this cut (uploads the photo to the project first). Returns false when it failed.
    @discardableResult
    func applyGreenScreen(_ pick: GreenScreenChoice.Pick) async -> Bool {
        var uri: String?
        if pick.kind == "photo" {
            guard let local = pick.localURL else { return false }
            do {
                uri = try await OverlayUploadManager.shared.upload(fileURL: local, projectID: project.projectID,
                                                                   session: session).uri
            } catch {
                CutSellDiagnostics.log("greenscreen_upload_failed", Retry.fields(error, [:]))
                return false
            }
            if let uri, let image = CIImage(contentsOf: local, options: [.applyOrientationProperty: true]) {
                BackgroundStore.shared.put(uri: uri, image: image)   // the preview draws it right away
            }
        }
        guard let value = GreenScreenChoice.draftValue(pick, uri: uri) else { return false }
        await setDraftValue("background", value)
        return true
    }

    func removeGreenScreen() async {
        await setDraftValue("background", .null)
    }

    /// The first time the editor opens a cut made in Green screen mode: put the background she chose.
    func adoptPendingGreenScreen() async {
        let id = project.projectID
        guard let pick = GreenScreenChoice.pending[id], displayDraft != nil else { return }
        if hasGreenScreen { GreenScreenChoice.pending[id] = nil; return }
        if await applyGreenScreen(pick) { GreenScreenChoice.pending[id] = nil }
    }
}

// MARK: - Start screen (Figma 3201:837)

struct GreenScreenStartView: View {
    /// The button's next step (the gallery or the camera); `GreenScreenChoice.current` is set first.
    let onContinue: () -> Void
    let onClose: () -> Void

    @State private var tab = 0          // 0 My photos, 1 Colors
    @State private var photos: [GreenScreenChoice.Pick] = GreenScreenChoice.library
    @State private var chosen: GreenScreenChoice.Pick?
    @State private var adding: PhotosPickerItem?

    private static let ink = Color(fixed: 0x0B1020), gray = Color(fixed: 0x6B7385), blue = Color(fixed: 0x1B46FA)
    static let tips = ["Stand one step away from the wall", "Good light on your face",
                       "Wear a color different from your background", "Works best with one person on camera"]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button(action: onClose) {
                Text("✕").font(CS.jakarta(18, .bold)).foregroundStyle(Self.ink).frame(width: 34, height: 34, alignment: .leading)
            }
            .buttonStyle(.plain).padding(.top, 10).accessibilityIdentifier("greenScreenClose")
            HStack(spacing: 12) {
                Text(L10n.tr("Green screen")).font(CS.jakarta(32, .heavy)).foregroundStyle(Self.ink)
                Text(L10n.tr("NEW")).font(CS.jakarta(12, .heavy)).foregroundStyle(.white)
                    .frame(width: 43, height: 19).background(Self.blue, in: RoundedRectangle(cornerRadius: 4))
            }
            .padding(.top, 10)
            Text(L10n.tr("A new background behind you: your photo or a color. Free, on your iPhone."))
                .font(CS.jakarta(15, .medium)).foregroundStyle(Self.gray).fixedSize(horizontal: false, vertical: true)
                .padding(.top, 10)
            segmented.padding(.top, 18)
            Text(L10n.tr("Pick your background")).font(CS.jakarta(15, .bold)).foregroundStyle(Self.ink).padding(.top, 18)
            tiles.padding(.top, 9)
            tipsCard.padding(.top, 20)
            Spacer(minLength: 12)
            Button {
                GreenScreenChoice.current = chosen
                onContinue()
            } label: {
                Text(L10n.tr("Choose your video")).font(CS.jakarta(16, .bold)).foregroundStyle(.white)
                    .frame(maxWidth: .infinity).frame(height: 52)
                    .background(CS.ctaGradient, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            }
            .buttonStyle(BubblePress()).disabled(chosen == nil).opacity(chosen == nil ? 0.5 : 1)
            .accessibilityIdentifier("greenScreenContinue")
            .padding(.bottom, 24)
        }
        .padding(.horizontal, 24)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color.white.ignoresSafeArea())
        .onAppear { if chosen == nil { chosen = photos.first } }
        .onChange(of: adding) { _, item in
            guard let item else { return }
            Task {
                if let data = try? await item.loadTransferable(type: Data.self),
                   let pick = GreenScreenChoice.addPhoto(data, name: "Photo \(photos.count + 1)") {
                    photos = GreenScreenChoice.library
                    chosen = pick
                }
                adding = nil
            }
        }
    }

    private var segmented: some View {
        HStack(spacing: 6) {
            ForEach(Array(["My photos", "Colors"].enumerated()), id: \.offset) { index, title in
                Button { tab = index } label: {
                    Text(L10n.tr(title)).font(CS.jakarta(14, .bold)).foregroundStyle(tab == index ? .white : Self.gray)
                        .frame(maxWidth: .infinity).frame(height: 36)
                        .background(tab == index ? Self.blue : .clear, in: RoundedRectangle(cornerRadius: 18))
                }
                .buttonStyle(.plain).accessibilityIdentifier(index == 0 ? "greenScreenPhotos" : "greenScreenColors")
            }
        }
        .padding(4).frame(height: 44)
        .background(Color(fixed: 0xF0F0F7), in: RoundedRectangle(cornerRadius: 22))
    }

    /// Four tiles 78×104 (picture 62×64 inside, name under it), as in Figma.
    private var tiles: some View {
        HStack(spacing: 10) {
            if tab == 0 {
                ForEach(photos.prefix(3), id: \.file) { pick in
                    tile(name: pick.name, on: chosen == pick, action: { chosen = pick }) {
                        if let url = pick.localURL, let image = UIImage(contentsOfFile: url.path) {
                            Image(uiImage: image).resizable().scaledToFill()
                        }
                    }
                }
                PhotosPicker(selection: $adding, matching: .images) {
                    tileBody(name: "+ Add", on: false) { Color(fixed: 0xF2F5FA).overlay(Text("+").font(CS.jakarta(26, .semibold)).foregroundStyle(Color(fixed: 0x3A4152))) }
                }
                .accessibilityIdentifier("greenScreenAdd")
                if photos.count < 3 { Spacer(minLength: 0) }
            } else {
                ForEach(GreenScreenChoice.colors, id: \.hex) { colour in
                    let pick = GreenScreenChoice.Pick(kind: "color", file: nil, color: colour.hex, name: colour.name)
                    tile(name: colour.name, on: chosen == pick, action: { chosen = pick }) {
                        Color(fixed: UInt32(colour.hex, radix: 16) ?? 0)
                    }
                }
            }
        }
    }

    private func tile<Picture: View>(name: String, on: Bool, action: @escaping () -> Void,
                                     @ViewBuilder picture: () -> Picture) -> some View {
        Button(action: action) { tileBody(name: name, on: on, picture: picture) }.buttonStyle(.plain)
    }

    private func tileBody<Picture: View>(name: String, on: Bool, @ViewBuilder picture: () -> Picture) -> some View {
        VStack(spacing: 6) {
            picture().frame(width: 62, height: 64).clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color(fixed: 0xE5E8F0), lineWidth: 1))
            Text(L10n.tr(name)).font(CS.jakarta(12, .bold)).foregroundStyle(on ? Self.blue : Self.ink).lineLimit(1)
                .minimumScaleFactor(0.8)
        }
        .padding(.top, 8).frame(width: 78, height: 104, alignment: .top)
        .background(Color.white, in: RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(on ? Self.blue : Color(fixed: 0xE5E8F0), lineWidth: on ? 2 : 1))
    }

    private var tipsCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            ForEach(Self.tips, id: \.self) { tip in
                HStack(alignment: .top, spacing: 10) {
                    Text("✓").font(CS.jakarta(12, .bold)).foregroundStyle(.white)
                        .frame(width: 20, height: 20).background(Self.blue, in: Circle())
                    Text(L10n.tr(tip)).font(CS.jakarta(15, .medium)).foregroundStyle(Self.ink)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .padding(16).frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white, in: RoundedRectangle(cornerRadius: 18))
        .overlay(RoundedRectangle(cornerRadius: 18).stroke(Color(fixed: 0xE5E8F0), lineWidth: 1))
    }
}

// MARK: - Editor panel "Background" (Figma 3201:885)

struct BackgroundPanelV5: View {
    @ObservedObject var model: DraftEditorViewModel
    let onClose: () -> Void

    @State private var tab: Int          // 0 Off, 1 Your photo, 2 Color
    @State private var photos: [GreenScreenChoice.Pick] = GreenScreenChoice.library
    @State private var chosen: GreenScreenChoice.Pick?
    @State private var adding: PhotosPickerItem?
    @State private var working = false

    private static let ink = Color(fixed: 0x0B1020), gray = Color(fixed: 0x6B7385), blue = Color(fixed: 0x1B46FA)
    private static let label = Color(fixed: 0x3A4152)

    init(model: DraftEditorViewModel, onClose: @escaping () -> Void) {
        self.model = model
        self.onClose = onClose
        let kind = model.displayDraft?["background"]?["kind"]?.stringValue
        _tab = State(initialValue: kind == "color" ? 2 : (kind == "photo" ? 1 : 1))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(L10n.tr("Background")).font(CS.jakarta(17, .heavy)).foregroundStyle(Self.ink)
                    Text(L10n.tr("She stays, the background changes")).font(CS.jakarta(12, .medium)).foregroundStyle(Self.gray)
                }
                Spacer()
                Button { apply() } label: {
                    Group {
                        if working { ProgressView().tint(.white) } else {
                            Text(L10n.tr("Apply")).font(CS.jakarta(13, .bold)).foregroundStyle(.white)
                        }
                    }
                    .frame(width: 110, height: 34).background(Self.blue, in: Capsule())
                }
                .buttonStyle(.plain).disabled(working || (tab != 0 && chosen == nil))
                .accessibilityIdentifier("backgroundApply")
            }
            HStack(spacing: 0) {
                ForEach(Array(["Off", "Your photo", "Color"].enumerated()), id: \.offset) { index, title in
                    Button { tab = index; chosen = nil } label: {
                        Text(L10n.tr(title)).font(CS.jakarta(13, .bold)).foregroundStyle(tab == index ? .white : Self.label)
                            .frame(maxWidth: .infinity).frame(height: 32)
                            .background(tab == index ? Self.blue : .clear, in: RoundedRectangle(cornerRadius: 16))
                    }
                    .buttonStyle(.plain).accessibilityIdentifier("background_\(index)")
                }
            }
            .padding(3).frame(height: 38)
            .background(Color(fixed: 0xEEF2F8), in: RoundedRectangle(cornerRadius: 19))
            .padding(.top, 12)
            if tab != 0 { tiles.padding(.top, 12) }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 18).padding(.top, 16)
        .frame(maxWidth: .infinity, alignment: .topLeading).frame(height: 250)
        .background(Color.white, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 22, style: .continuous).stroke(Color(fixed: 0xE5E8F0), lineWidth: 1))
        .padding(.horizontal, 10)
        .onChange(of: adding) { _, item in
            guard let item else { return }
            Task {
                if let data = try? await item.loadTransferable(type: Data.self),
                   let pick = GreenScreenChoice.addPhoto(data, name: "Photo \(photos.count + 1)") {
                    photos = GreenScreenChoice.library
                    chosen = pick
                }
                adding = nil
            }
        }
        .accessibilityIdentifier("backgroundPanel")
    }

    /// Four tiles 72×72 with the name under them (Figma).
    private var tiles: some View {
        HStack(alignment: .top, spacing: 12) {
            if tab == 1 {
                ForEach(photos.prefix(3), id: \.file) { pick in
                    tile(pick) {
                        if let url = pick.localURL, let image = UIImage(contentsOfFile: url.path) {
                            Image(uiImage: image).resizable().scaledToFill()
                        }
                    }
                }
                PhotosPicker(selection: $adding, matching: .images) {
                    VStack(spacing: 4) {
                        Color(fixed: 0xF3F5F9).overlay(Text("+").font(CS.jakarta(26, .semibold)).foregroundStyle(Self.label))
                            .frame(width: 72, height: 72).clipShape(RoundedRectangle(cornerRadius: 14))
                        Text(" ").font(CS.jakarta(11, .semibold))
                    }
                }
                .accessibilityIdentifier("backgroundAdd")
            } else {
                ForEach(GreenScreenChoice.colors, id: \.hex) { colour in
                    tile(GreenScreenChoice.Pick(kind: "color", file: nil, color: colour.hex, name: colour.name)) {
                        Color(fixed: UInt32(colour.hex, radix: 16) ?? 0)
                    }
                }
            }
        }
    }

    private func tile<Picture: View>(_ pick: GreenScreenChoice.Pick, @ViewBuilder picture: () -> Picture) -> some View {
        Button { chosen = pick } label: {
            VStack(spacing: 4) {
                picture().frame(width: 72, height: 72).clipShape(RoundedRectangle(cornerRadius: 14))
                    .overlay(RoundedRectangle(cornerRadius: 14)
                        .stroke(chosen == pick ? Self.blue : Color(fixed: 0xE5E8F0), lineWidth: chosen == pick ? 2 : 1))
                Text(L10n.tr(pick.name)).font(CS.jakarta(11, .semibold)).foregroundStyle(Self.label).lineLimit(1)
            }
            .frame(width: 72)
        }
        .buttonStyle(.plain)
    }

    private func apply() {
        working = true
        Task {
            if tab == 0 {
                await model.removeGreenScreen()
            } else if let chosen {
                _ = await model.applyGreenScreen(chosen)
            }
            working = false
            onClose()
        }
    }
}
