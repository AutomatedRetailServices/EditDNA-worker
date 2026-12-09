import Combine
import PhotosUI
import SwiftUI
import UIKit

// Shop board screens (PO 11 Nov 2026), Figma page "💡 10 · Shop board (propuesta)":
// 1 Home card (3032:3) · 2 Add products (3032:73) · 2b Shape it (3033:77) · 3 Choose a style (3032:143) ·
// 4 Your board (3032:237) · 4a Title & fonts (3039:152) · 4b/4c Background (3035:71 / 3035:146) · 5 Share (3032:286).

// MARK: - Shared pieces

/// The Figma cards: white → #F7F9FF (selected: 2 pt #1769FF border, white → #EEF3FF), a #D3DDF5 base 3 pt below and
/// a soft shadow (0 10 24, #0D1433 8 %).
struct ShopCard: ViewModifier {
    var radius: CGFloat
    var selected = false
    var border: CGFloat = 2

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        return content
            .background {
                shape.fill(LinearGradient(colors: [Color(fixed: 0xFFFFFF), Color(fixed: selected ? 0xE3EAFF : 0xF7F9FF)],
                                          startPoint: .top, endPoint: .bottom))
                    .shadow(color: Color(fixed: 0xD3DDF5), radius: 0, x: 0, y: 3)
                    .shadow(color: Color(fixed: 0x0D1433, opacity: 0.08), radius: 12, x: 0, y: 10)
            }
            .overlay { if selected { shape.strokeBorder(Color(fixed: 0x1B46FA), lineWidth: border) } }
    }
}

extension View {
    func shopCard(radius: CGFloat, selected: Bool = false, border: CGFloat = 2) -> some View {
        modifier(ShopCard(radius: radius, selected: selected, border: border))
    }
}

/// "‹" in a white 3D circle (40 pt), as on the B-roll summary.
struct ShopBackButton: View {
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            Text(verbatim: "‹")
                .font(CS.inter(22, .bold))
                .foregroundStyle(Color(fixed: 0x0B1020))
                .frame(width: 40, height: 40)
                .softPuff(.white, in: Circle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(L10n.tr("Back"))
        .accessibilityIdentifier("shopBack")
    }
}

/// "App · Botón 3D / Azul" (blue) and "/ Blanco" (white): 52 high, radius 26, Bold 16.
struct ShopBigButton: View {
    let title: String
    var white = false
    var enabled = true
    var id: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Text(L10n.tr(title))
                .font(CS.inter(16, .bold))
                .foregroundStyle(white ? Color(fixed: 0x0B1020) : .white)
                .frame(maxWidth: .infinity)
                .frame(height: 52)
                .softPuff(white ? .white : .blue, in: Capsule())
                .opacity(enabled ? 1 : 0.45)
        }
        .buttonStyle(BubblePress())
        .disabled(!enabled)
        .accessibilityIdentifier(id)
    }
}

/// A short notice at the bottom (saved, copied…).
struct ShopNotice: View {
    let text: String
    var body: some View {
        Text(verbatim: text)
            .font(CS.inter(13, .semibold))
            .foregroundStyle(.white)
            .multilineTextAlignment(.center)
            .padding(.horizontal, 16).padding(.vertical, 10)
            .background(Color(fixed: 0x0B1020, opacity: 0.88), in: Capsule())
            .padding(.horizontal, 24)
            .accessibilityIdentifier("shopNotice")
    }
}

/// The iPhone's photo library, photos only.
/// Photos picker. It hands back the picked items right away (PO 14 Nov: with PNGs the picker stayed up "uploading"
/// while every photo loaded); each photo then loads on its own with a time limit (`ShopPhotoLoader`).
struct ShopPhotoPicker: UIViewControllerRepresentable {
    var limit: Int
    /// Wear it (PO 14 Nov): a photo OR a short video.
    var videos = false
    let onPicked: ([NSItemProvider]) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeUIViewController(context: Context) -> PHPickerViewController {
        var configuration = PHPickerConfiguration()
        configuration.filter = videos ? .any(of: [.images, .videos]) : .images
        configuration.selectionLimit = max(1, limit)
        let picker = PHPickerViewController(configuration: configuration)
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ uiViewController: PHPickerViewController, context: Context) { context.coordinator.parent = self }

    final class Coordinator: NSObject, PHPickerViewControllerDelegate {
        var parent: ShopPhotoPicker
        init(_ parent: ShopPhotoPicker) { self.parent = parent }

        func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
            // The sheet's binding closes the picker. Calling picker.dismiss here as well closed the sheet
            // AND the screen under it (build 81: Shop board closed right after picking a photo).
            CutSellDiagnostics.log("shop_photo_picked", ["count": String(results.count)])
            parent.onPicked(results.map(\.itemProvider))
        }
    }
}

/// Wear it: the picked photo or video becomes the background.
enum ShopWearItMedia {
    @MainActor
    static func use(_ provider: NSItemProvider, in model: ShopBoardModel) async {
        if ShopVideoBackground.isVideo(provider) {
            guard let loaded = await ShopVideoBackground.load(provider) else { model.photoFailures += 1; return }
            model.useVideo(loaded)
        } else {
            guard let image = await ShopPhotoLoader.load(provider) else { model.photoFailures += 1; return }
            model.usePhoto(image)
        }
    }
}

// MARK: - 1 Home card

/// Figma 1 (3032:65): 350 × 70, radius 22, 2 pt #1769FF border, white → #EEF3FF, 🛍 on a pink → violet circle, "NEW".
struct ShopBoardHomeCard: View {
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 12) {
                Circle()
                    .fill(LinearGradient(colors: [Color(fixed: 0xFF7DBA), Color(fixed: 0xB83DFF)], startPoint: .top, endPoint: .bottom))
                    .frame(width: 42, height: 42)
                    .overlay(Text(verbatim: "🛍").font(CS.inter(18, .bold)))
                VStack(alignment: .leading, spacing: 4) {
                    Text(L10n.tr("Shop board"))
                        .font(CS.inter(16, .heavy))
                        .foregroundStyle(Color(fixed: 0x0B1020))
                    Text(L10n.tr("Shoppable outfit posts for TikTok & Instagram"))
                        .font(CS.inter(12, .medium))
                        .foregroundStyle(Color(fixed: 0x6B7385))
                        .lineLimit(1).minimumScaleFactor(0.8)
                }
                Spacer(minLength: 0)
            }
            .padding(.leading, 12)
            .padding(.trailing, 12)
            .frame(height: 70)
            .overlay(alignment: .topTrailing) {
                Text(L10n.tr("NEW"))
                    .font(CS.inter(10, .heavy))
                    .foregroundStyle(.white)
                    .frame(width: 40, height: 20)
                    .background(Color(fixed: 0x1B46FA), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .padding(.top, 8).padding(.trailing, 14)
            }
            .shopCard(radius: 22, selected: true)
            .contentShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier("hubShopBoard")
    }
}

// MARK: - The flow

struct ShopBoardFlowView: View {
    let onClose: () -> Void

    enum Step: Equatable { case add, shape(UUID), style, board, share }
    /// "Add another photo or item" on Your board (PO 17 Nov): the add screen's button goes straight back to the board.
    @State private var addingFromBoard = false

    @StateObject private var model: ShopBoardModel
    @State private var step: Step

    /// A new board (Home, Edits "+ New Shop board"), or a saved one opening on "Your board".
    init(saved: ShopBoardModel? = nil, onClose: @escaping () -> Void) {
        self.onClose = onClose
        _model = StateObject(wrappedValue: saved ?? ShopBoardModel())
        _step = State(initialValue: saved == nil ? .add : .board)
    }
    @State private var showingTitle = false
    @State private var showingBackground = false
    @State private var pickingWearPhoto = false

    var body: some View {
        ZStack {
            switch step {
            case .add:
                ShopAddProductsView(model: model, onBack: addingFromBoard ? { addingFromBoard = false; step = .board } : onClose,
                                    onShape: { step = .shape($0) },
                                    onNext: {
                                        if addingFromBoard { addingFromBoard = false; step = .board } else { step = .style }
                                    },
                                    nextTitle: addingFromBoard ? "Back to my board" : "Choose a style")
            case .shape(let id):
                if let item = model.items.first(where: { $0.id == id }) {
                    ShopShapeView(item: item, onBack: { step = .add }, onUse: { model.useShaped($0, for: id); step = .add },
                                  onKeepFlat: { model.keepFlat(id); step = .add })
                }
            case .style:
                ShopStyleView(model: model, onBack: { step = .add }, onNext: {
                    // Wear it (PO 14 Nov): the gallery opens by itself for her photo wearing the outfit.
                    if model.template == .wearIt && model.photoBackground == nil { pickingWearPhoto = true }
                    else { step = .board }
                })
            case .board:
                ShopBoardScreen(model: model, onBack: { step = .style }, onTitle: { showingTitle = true },
                                onBackground: { showingBackground = true }, onNext: { model.prepareShare(); step = .share },
                                onAdd: { model.pinPlaces(); addingFromBoard = true; step = .add })
            case .share:
                ShopShareView(model: model, onBack: { step = .board })
            }
            BottomSheetOverlay(isPresented: $showingTitle) { ShopTitleDesignSheet(model: model, onDone: { showingTitle = false }) }
            BottomSheetOverlay(isPresented: $showingBackground) {
                ShopBackgroundSheet(model: model, onDone: { showingBackground = false })
            }
        }
        .sheet(isPresented: $pickingWearPhoto) {
            ShopPhotoPicker(limit: 1, videos: true) { providers in
                pickingWearPhoto = false
                step = .board
                guard let provider = providers.first else { return }
                Task { await ShopWearItMedia.use(provider, in: model) }
            }
            .ignoresSafeArea()
        }
        .environment(\.colorScheme, .light)
        .animation(.easeOut(duration: 0.2), value: step)
        .onAppear { ShopFonts.registerIfNeeded() }
        // Saves itself (Edits › Shop boards) a moment after each change, and when the flow closes.
        .onReceive(model.objectWillChange.debounce(for: .seconds(1), scheduler: RunLoop.main)) { _ in saveBoard() }
        // New products coming in never move the ones she already placed (PO 17 Nov).
        .onChange(of: model.items.map { $0.cutout != nil }) { _, _ in model.reapplyPins() }
        .onChange(of: model.busy) { _, _ in model.reapplyPins() }
        .onDisappear { saveBoard() }
    }

    private func saveBoard() {
        guard model.busy.isEmpty, !model.items.isEmpty else { return }
        let thumb = model.items.contains(where: { $0.cutout != nil }) ? ShopBoardThumbnail.image(model.snapshot()) : nil
        ShopBoardStore.shared.save(model, thumbnail: thumb)
    }
}

/// Title row of each screen: back circle, then the big title under it (Figma: back at 20,56 · title 29 at 24,112).
private struct ShopHeader: View {
    let title: String
    var subtitle: String? = nil
    let onBack: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ShopBackButton(action: onBack)
                .padding(.leading, -4)
                .padding(.top, 8)
            Text(L10n.tr(title))
                .font(CS.inter(29, .heavy))
                .foregroundStyle(Color(fixed: 0x0B1020))
                .padding(.top, 16)
            if let subtitle {
                Text(L10n.tr(subtitle))
                    .font(CS.inter(15, .medium))
                    .foregroundStyle(Color(fixed: 0x6B7385))
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 2)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 24)
    }
}

// MARK: - 2 Add products

struct ShopAddProductsView: View {
    @ObservedObject var model: ShopBoardModel
    let onBack: () -> Void
    let onShape: (UUID) -> Void
    let onNext: () -> Void
    var nextTitle: String = "Choose a style"

    @EnvironmentObject private var appState: AppState
    @State private var pickingPhotos = false
    /// PO 9 Dec (test build): "Paste your Amazon link" brings the product's photos.
    @State private var pastingAmazon = false
    /// Photos for this one item (a product from the list or a pasted link).
    @State private var photoFor: UUID?
    /// The item that asks for its photo once the current sheet has finished closing.
    @State private var notice: String?

    private let columns = [GridItem(.fixed(102), spacing: 12), GridItem(.fixed(102), spacing: 12), GridItem(.fixed(102), spacing: 12)]

    var body: some View {
        ZStack(alignment: .bottom) {
            HomeBackdrop()
            VStack(spacing: 0) {
                // Figma S2-A 3086:268 / S2-A0 3086:335 (PO 19 Nov: "solo from photos… me gusta la A").
                ShopHeader(title: "Add products", subtitle: "Photos of your products · we cut them out", onBack: onBack)
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        addPhotosCard
                        amazonLinkCard
                        if !model.items.isEmpty {
                            Text(verbatim: String(format: L10n.tr("Your items · %d · tap × to remove"), model.items.count))
                                .font(CS.inter(13, .bold))
                                .foregroundStyle(Color(fixed: 0x6B7385))
                                .padding(.top, 6)
                            LazyVGrid(columns: columns, alignment: .leading, spacing: 12) {
                                ForEach(model.items) { item in tile(item) }
                            }
                            if ShopShapeFeature.isOn && model.items.contains(where: { $0.kind.canShape }) {
                                Text(L10n.tr("✦ Shape it = gives clothes & shoes a real 3D shape (AI)"))
                                    .font(CS.inter(11, .semibold))
                                    .foregroundStyle(Color(fixed: 0x1B46FA))
                                    .padding(.top, 4)
                            }
                        }
                    }
                    .padding(.horizontal, 24)
                    .padding(.top, 26)
                    .padding(.bottom, 24)
                }
                ShopBigButton(title: nextTitle, enabled: ShopBoardRules.canChooseStyle(model.items) && model.busy.isEmpty,
                              id: "shopChooseStyle", action: onNext)
                    .padding(.horizontal, 20)
                    .padding(.bottom, 24)
            }
            if let notice { ShopNotice(text: notice).padding(.bottom, 96).transition(.opacity) }
        }
        .sheet(isPresented: $pickingPhotos) {
            ShopPhotoPicker(limit: ShopBoardRules.remaining(model.items)) { providers in
                pickingPhotos = false
                model.addPhotos(providers)
            }
            .ignoresSafeArea()
        }
        .sheet(item: Binding(get: { photoFor.map(PhotoTarget.init) }, set: { photoFor = $0?.id })) { target in
            ShopPhotoPicker(limit: 1) { providers in
                photoFor = nil
                if let provider = providers.first { model.attach(provider, to: target.id) }
            }
            .ignoresSafeArea()
        }
        .sheet(isPresented: $pastingAmazon) {
            AmazonLinkSheet(limit: ShopBoardRules.remaining(model.items), onAdd: { link, name, images in
                pastingAmazon = false
                model.addFromAmazon(link: link, name: name, images: images)
            }, onGallery: {
                pastingAmazon = false
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { pickingPhotos = true }
            }, onClose: { pastingAmazon = false })
        }
        .onChange(of: model.photoFailures) { _, _ in show(L10n.tr("A photo couldn't be opened. Try another one.")) }
        .accessibilityIdentifier("shopAddProducts")
    }

    private struct PhotoTarget: Identifiable { let id: UUID }

    private func show(_ text: String) {
        withAnimation { notice = text }
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) { withAnimation { if notice == text { notice = nil } } }
    }

    /// PO 9 Dec (test build, design to follow in Figma): her Amazon link brings the product's photos.
    private var amazonLinkCard: some View {
        let left = ShopBoardRules.remaining(model.items)
        return Button { pastingAmazon = true } label: {
            HStack(spacing: 14) {
                Circle().fill(Color(fixed: 0xFF9900)).frame(width: 44, height: 44)
                    .overlay(Image(systemName: "link").font(.system(size: 18, weight: .bold)).foregroundStyle(.white))
                VStack(alignment: .leading, spacing: 3) {
                    Text(L10n.tr("Paste an Amazon link")).font(CS.inter(16, .heavy)).foregroundStyle(Color(fixed: 0x0B1020))
                    Text(L10n.tr("Your affiliate link works · we bring the photos"))
                        .font(CS.inter(12, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                }
                Spacer()
            }
            .padding(.horizontal, 18).frame(height: 76)
            .background(Color.white.opacity(0.85), in: RoundedRectangle(cornerRadius: 22, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 22, style: .continuous).stroke(Color(fixed: 0xE6E9EF), lineWidth: 1))
            .opacity(left == 0 ? 0.5 : 1)
        }
        .buttonStyle(BubblePress())
        .disabled(left == 0)
        .accessibilityIdentifier("shopSource_amazon")
    }

    /// Figma S2-A: the dashed "Add photos" card (342 wide, radius 22, #1769FF 2 pt dashes 8/6, white 85 %): a 56 pt blue
    /// circle with a photo, "Add photos" ExtraBold 17, a Medium 12 grey line. Tall (300) while there is nothing yet.
    private var addPhotosCard: some View {
        let left = ShopBoardRules.remaining(model.items)
        let empty = model.items.isEmpty
        return Button { pickingPhotos = true } label: {
            VStack(spacing: 0) {
                Circle()
                    .fill(LinearGradient(colors: [Color(fixed: 0x2F7BFF), Color(fixed: 0x1B46FA)], startPoint: .top, endPoint: .bottom))
                    .frame(width: 56, height: 56)
                    .overlay(Image(systemName: "photo.on.rectangle").font(.system(size: 22, weight: .semibold)).foregroundStyle(.white))
                Text(L10n.tr("Add photos")).font(CS.inter(17, .heavy)).foregroundStyle(Color(fixed: 0x0B1020)).padding(.top, 10)
                Text(empty ? L10n.tr("From your camera roll · up to 12\nWe remove the background")
                           : String(format: L10n.tr("Up to 12 · %d left"), left))
                    .font(CS.inter(12, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                    .multilineTextAlignment(.center).padding(.top, 4)
            }
            .frame(maxWidth: .infinity)
            .frame(height: empty ? 300 : 146)
            .background(Color.white.opacity(0.85), in: RoundedRectangle(cornerRadius: 22, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 22, style: .continuous)
                .strokeBorder(Color(fixed: 0x1B46FA), style: StrokeStyle(lineWidth: 2, dash: [8, 6])))
            .contentShape(Rectangle())
            .opacity(left == 0 ? 0.5 : 1)
        }
        .buttonStyle(BubblePress())
        .disabled(left == 0)
        .accessibilityIdentifier("shopSource_photos")
    }

    /// Figma 2 thumbnails: 102 × 116, white, #E6E9EF border, radius 16; "✓ No background", "×", "✦ Shape it".
    private func tile(_ item: ShopItem) -> some View {
        ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Color(fixed: 0xFFFFFF))
            if let cutout = item.cutout {
                Image(decorative: cutout, scale: 1).resizable().interpolation(.high).scaledToFit()
                    .frame(width: 84, height: 80)
                    .frame(width: 102, height: 80)
                    .offset(y: 7)
            } else if model.busy.contains(item.id) {
                ProgressView().tint(CS.accent).frame(width: 102, height: 94)
            } else {
                // A product from the list or a link: its photo still has to come from Photos.
                Button { photoFor = item.id } label: {
                    VStack(spacing: 6) {
                        Text(verbatim: item.name.isEmpty ? L10n.tr("Product") : item.name)
                            .font(CS.inter(11, .bold)).foregroundStyle(Color(fixed: 0x0B1020))
                            .lineLimit(2).multilineTextAlignment(.center)
                        Text(L10n.tr("+ Add photo"))
                            .font(CS.inter(10, .bold)).foregroundStyle(Color(fixed: 0x1B46FA))
                    }
                    .frame(width: 92, height: 86)
                    .offset(x: 5, y: 22)
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("shopAddPhoto")
            }
            if item.backgroundRemoved {
                Text(L10n.tr("✓ No background"))
                    .font(CS.inter(9, .bold)).foregroundStyle(Color(fixed: 0x1FA971))
                    .frame(width: 86, height: 18)
                    .background(Color(fixed: 0xEAF8F1), in: Capsule())
                    .offset(x: 7, y: 91)
            }
            if ShopShapeFeature.isOn && item.kind.canShape && item.cutout != nil {
                Button { onShape(item.id) } label: {
                    Text(L10n.tr("✦ Shape it"))
                        .font(CS.inter(9, .bold)).foregroundStyle(.white)
                        .frame(width: 64, height: 18)
                        .background(Capsule().fill(LinearGradient(colors: [Color(fixed: 0x2F7BFF), Color(fixed: 0x1B46FA)],
                                                                  startPoint: .top, endPoint: .bottom)))
                }
                .buttonStyle(.plain)
                .offset(x: 5, y: 3)
                .accessibilityIdentifier("shopShapeIt")
            }
            Button { model.remove(item.id) } label: {
                Text(verbatim: "×").font(CS.inter(12, .bold)).foregroundStyle(.white)
                    .frame(width: 20, height: 20)
                    .background(Color(fixed: 0x0B1020), in: Circle())
            }
            .buttonStyle(.plain)
            .offset(x: 77, y: 3)
            .accessibilityLabel(L10n.tr("Remove"))
            .accessibilityIdentifier("shopRemoveItem")
        }
        .frame(width: 102, height: 116)
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(Color(fixed: 0xE6E9EF), lineWidth: 1))
    }
}

/// "From my products": her product list (Edits › Products), one product at a time.
struct ShopProductListSheet: View {
    let onPick: (String, String) -> Void
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var catalog = CatalogStore.shared
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                if catalog.allProducts.isEmpty {
                    Text(L10n.tr("No products yet. Add products in Edits › Products."))
                        .font(CS.inter(13, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                }
                ForEach(Array(catalog.allProducts.enumerated()), id: \.offset) { _, entry in
                    Button { onPick(entry.product.name, entry.product.productID) } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(verbatim: entry.product.name).font(CS.inter(15, .bold)).foregroundStyle(Color(fixed: 0x0B1020))
                            Text(verbatim: entry.brand.name).font(CS.inter(12, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                        }
                    }
                    .accessibilityIdentifier("shopProduct")
                }
            }
            .navigationTitle(L10n.tr("From my products"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button(L10n.tr("Cancel")) { dismiss() } } }
        }
        .task { await catalog.refresh(session: appState.session, projects: appState.projects) }
    }
}

// MARK: - 2b Shape it

/// PO 16 Nov 2026: "trabajaremos sin shape it ahora mismo.. eso nos cuesta dinero". The button and its hint are
/// hidden; the screen and the client stay in the code (and the server side stays undeployed) for later.
enum ShopShapeFeature {
    static let isOn = false
}

/// "My idea" (the AI copies a screenshot) is off (PO 18 Nov 2026: "NO nos interesa poner esto... mejor que ella pueda
/// agregar solo sin costos"): the carousel shows only Collage and Wear it. The code stays for later.
enum ShopIdeaFeature {
    static let isOn = false
}


struct ShopShapeView: View {
    let item: ShopItem
    let onBack: () -> Void
    let onUse: (CGImage) -> Void
    let onKeepFlat: () -> Void

    enum Phase { case working, shaped(CGImage), failed(ShopShapeFailure) }
    @State private var phase: Phase = .working

    var body: some View {
        ZStack {
            HomeBackdrop()
            VStack(alignment: .leading, spacing: 0) {
                ShopHeader(title: "Shape it", onBack: onBack)
                ScrollView {
                    VStack(alignment: .leading, spacing: 0) {
                        Text(L10n.tr("We give it a real body shape. Same color, fabric and details."))
                            .font(CS.inter(14, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                            .fixedSize(horizontal: false, vertical: true)
                        HStack(spacing: 18) {
                            card(label: "Before · flat", after: false) {
                                if let flat = item.flat ?? item.cutout {
                                    Image(decorative: flat, scale: 1).resizable().interpolation(.high).scaledToFit()
                                }
                            }
                            card(label: "After · shaped", after: true) { afterContent }
                        }
                        .padding(.top, 14)
                        Text(L10n.tr("Works on")).font(CS.inter(13, .bold)).foregroundStyle(Color(fixed: 0x6B7385)).padding(.top, 20)
                        Text(L10n.tr("Pants · tops · sweaters · dresses · shoes"))
                            .font(CS.inter(14, .semibold)).foregroundStyle(Color(fixed: 0x0B1020)).padding(.top, 6)
                        Text(L10n.tr("Shoes come out filled and standing, like someone is wearing them. Bags and accessories stay as they are."))
                            .font(CS.inter(12, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                            .fixedSize(horizontal: false, vertical: true).padding(.top, 6)
                        Text(L10n.tr("✦ Uses AI · 1 credit per item"))
                            .font(CS.inter(13, .bold)).foregroundStyle(Color(fixed: 0xB26A00))
                            .padding(.horizontal, 14)
                            .frame(maxWidth: .infinity, minHeight: 40, alignment: .leading)
                            .background(Color(fixed: 0xFFF4E0), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                            .padding(.top, 26)
                    }
                    .padding(.horizontal, 24)
                    .padding(.top, 4)
                }
                VStack(spacing: 12) {
                    ShopBigButton(title: "Use shaped", enabled: shapedImage != nil, id: "shopUseShaped") {
                        if let shapedImage { onUse(shapedImage) }
                    }
                    ShopBigButton(title: "Keep flat", white: true, id: "shopKeepFlat", action: onKeepFlat)
                    Button(L10n.tr("Retry")) { Task { await run() } }
                        .font(CS.inter(14, .bold))
                        .foregroundStyle(Color(fixed: 0x1B46FA))
                        .disabled(isWorking)
                        .accessibilityIdentifier("shopShapeRetry")
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 20)
            }
        }
        .task { await run() }
        .accessibilityIdentifier("shopShape")
    }

    private var shapedImage: CGImage? { if case .shaped(let image) = phase { return image }; return nil }
    private var isWorking: Bool { if case .working = phase { return true }; return false }

    @ViewBuilder
    private var afterContent: some View {
        switch phase {
        case .working: ProgressView().tint(CS.accent)
        case .shaped(let image): Image(decorative: image, scale: 1).resizable().interpolation(.high).scaledToFit()
        case .failed(let failure):
            Text(verbatim: failure.message)
                .font(CS.inter(12, .semibold)).foregroundStyle(CS.wiError)
                .multilineTextAlignment(.center)
                .padding(10)
                .background(CS.wiErrorBg2, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                .accessibilityIdentifier("shopShapeError")
        }
    }

    private func run() async {
        guard let kind = item.kind.shapeKind, let image = item.flat ?? item.cutout else { phase = .failed(.failed); return }
        phase = .working
        switch await ShopShapeClient.shape(image, kind: kind) {
        case .success(let shaped): phase = .shaped(shaped)
        case .failure(let failure): phase = .failed(failure)
        }
    }

    /// 162 × 300 cards on #F3EEE6 → #E6DFD4, radius 22; "After" with a 2.5 pt #1769FF border and a blue label.
    private func card<C: View>(label: String, after: Bool, @ViewBuilder content: () -> C) -> some View {
        let shape = RoundedRectangle(cornerRadius: 22, style: .continuous)
        return ZStack(alignment: .topLeading) {
            content()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .padding(.horizontal, 22).padding(.top, 46).padding(.bottom, 18)
            Text(L10n.tr(label))
                .font(CS.inter(11, .bold))
                .foregroundStyle(after ? .white : Color(fixed: 0x0B1020))
                .padding(.horizontal, 12)
                .frame(height: 24)
                .frame(minWidth: after ? 122 : 115, alignment: .leading)
                .background(after ? Color(fixed: 0x1B46FA) : .white, in: Capsule())
                .padding(after ? 7.5 : 10)
        }
        .frame(maxWidth: .infinity)
        .frame(height: 300)
        .background {
            shape.fill(LinearGradient(colors: [Color(fixed: 0xF3EEE6), Color(fixed: 0xE6DFD4)], startPoint: .top, endPoint: .bottom))
                .shadow(color: Color(fixed: 0xD3DDF5), radius: 0, x: 0, y: 3)
                .shadow(color: Color(fixed: 0x0D1433, opacity: 0.08), radius: 12, x: 0, y: 10)
        }
        .clipShape(shape)
        .overlay { if after { shape.strokeBorder(Color(fixed: 0x1B46FA), lineWidth: 2.5) } }
    }
}

// MARK: - 3 Choose a style

struct ShopStyleView: View {
    @ObservedObject var model: ShopBoardModel
    let onBack: () -> Void
    let onNext: () -> Void
    /// PO 18 Nov 2026 (Figma S3p-B 3078:319, option B): swipe left / right through HER board in each style, like
    /// picking a wallpaper; the cards beside peek in. Only Collage, Wear it, her saved styles and "＋ My idea"
    /// (PO: "solo collage, wear it and the upload the idea"); the old colour variants still open for saved boards.
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var ideas = ShopIdeaStore.shared
    @State private var page: Page?
    @State private var pickingIdea = false
    @State private var reading: ShopIdeaPicture?
    @State private var renaming: ShopIdeaStyle?
    @State private var newName = ""

    enum Page: Hashable { case template(ShopTemplate), style(UUID), add }

    static let choices: [ShopTemplate] = [.everydayChic, .wearIt]

    private var pages: [Page] {
        Self.choices.map { .template($0) } + (ShopIdeaFeature.isOn ? ideas.styles.map { .style($0.id) } + [.add] : [])
    }

    var body: some View {
        ZStack {
            HomeBackdrop()
            VStack(alignment: .leading, spacing: 0) {
                ShopHeader(title: "Choose a style", onBack: onBack)
                Text(L10n.tr("Swipe to see your board in each style"))
                    .font(CS.inter(13, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                    .padding(.horizontal, 24).padding(.top, 6)
                GeometryReader { geo in
                    let height = max(200, geo.size.height - 12)
                    let width = min(geo.size.width - 104, height * 9 / 16)
                    ScrollView(.horizontal, showsIndicators: false) {
                        LazyHStack(spacing: 14) {
                            ForEach(pages, id: \.self) { p in
                                card(p, width: width)
                                    .frame(width: width)
                                    .scrollTransition { content, phase in
                                        content.scaleEffect(phase.isIdentity ? 1 : 0.86).opacity(phase.isIdentity ? 1 : 0.55)
                                    }
                                    .id(p)
                            }
                        }
                        .scrollTargetLayout()
                    }
                    .scrollTargetBehavior(.viewAligned)
                    .scrollPosition(id: $page)
                    .contentMargins(.horizontal, (geo.size.width - width) / 2, for: .scrollContent)
                    .frame(height: height)
                }
                .padding(.top, 14)
                nameAndDots
                    .padding(.top, 10)
                ShopBigButton(title: page == .add ? "Upload an idea" : "Create board", id: "shopCreateBoard") {
                    if page == .add { pickingIdea = true } else { onNext() }
                }
                .padding(.horizontal, 20)
                .padding(.top, 14)
                .padding(.bottom, 24)
            }
        }
        .onAppear {
            if let idea = model.idea, ideas.styles.contains(where: { $0.id == idea.id }) { page = .style(idea.id); return }
            let start = Self.choices.contains(model.template) ? model.template : .everydayChic
            if model.idea != nil || start != model.template { model.choose(start) }
            page = .template(start)
        }
        .onChange(of: page) { _, now in apply(now) }
        .sheet(isPresented: $pickingIdea) {
            ShopPhotoPicker(limit: 1) { providers in
                pickingIdea = false
                guard let provider = providers.first, provider.canLoadObject(ofClass: UIImage.self) else { return }
                provider.loadObject(ofClass: UIImage.self) { object, _ in
                    guard let image = object as? UIImage else { return }
                    Task { @MainActor in reading = ShopIdeaPicture(image: image) }
                }
            }
            .ignoresSafeArea()
        }
        .fullScreenCover(item: $reading) { picture in
            ShopIdeaFlowView(model: model, picture: picture.image, onClose: { reading = nil }, onUse: { style in
                reading = nil
                model.use(style)
                page = .style(style.id)
            })
            .environmentObject(appState)
        }
        .alert(L10n.tr("Rename style"), isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField(L10n.tr("Name"), text: $newName)
            Button(L10n.tr("Save")) { if let r = renaming { ideas.rename(r.id, to: newName) }; renaming = nil }
            Button(L10n.tr("Cancel"), role: .cancel) { renaming = nil }
        }
        .accessibilityIdentifier("shopChooseStyleScreen")
    }

    private func apply(_ now: Page?) {
        switch now {
        case .template(let t):
            if model.idea != nil || t != model.template { model.choose(t) }
        case .style(let id):
            if let style = ideas.styles.first(where: { $0.id == id }), model.idea?.id != id { model.use(style) }
        default: break
        }
    }

    @ViewBuilder
    private func card(_ p: Page, width: CGFloat) -> some View {
        switch p {
        case .template(let template):
            ShopBoardCanvas(snapshot: model.snapshot(template: template), width: width)
                .shopCarouselCard(selected: page == p)
                .accessibilityLabel(L10n.tr(Self.name(template)))
                .accessibilityIdentifier("shopTemplate_\(template.rawValue)")
                .onTapGesture { withAnimation(.snappy) { page = p } }
        case .style(let id):
            if let style = ideas.styles.first(where: { $0.id == id }) {
                ShopBoardCanvas(snapshot: model.snapshot(idea: style), width: width)
                    .shopCarouselCard(selected: page == p)
                    .accessibilityLabel(style.name)
                    .accessibilityIdentifier("shopMyStyle")
                    .onTapGesture { withAnimation(.snappy) { page = p } }
                    .contextMenu {
                        Button(L10n.tr("Rename"), systemImage: "pencil") { newName = style.name; renaming = style }
                        Button(L10n.tr("Delete"), systemImage: "trash", role: .destructive) {
                            ideas.delete(id)
                            if page == p { page = .template(.everydayChic) }
                        }
                    }
            }
        case .add:
            Button { pickingIdea = true } label: {
                VStack(spacing: 12) {
                    Image(systemName: "photo.badge.plus").font(.system(size: 40, weight: .semibold))
                        .foregroundStyle(Color(fixed: 0x1B46FA))
                    Text(L10n.tr("My idea")).font(CS.inter(20, .heavy)).foregroundStyle(Color(fixed: 0x0B1020))
                    Text(L10n.tr("Upload a screenshot of a board you like. We copy it exactly, with your products."))
                        .font(CS.inter(13, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                        .multilineTextAlignment(.center).padding(.horizontal, 18)
                    Text(L10n.tr("Saved on this iPhone only")).font(CS.inter(11, .bold))
                        .foregroundStyle(Color(fixed: 0x1B46FA))
                }
                .frame(width: width, height: width * 16 / 9)
                .background(RoundedRectangle(cornerRadius: 18, style: .continuous).fill(.white))
                .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .strokeBorder(Color(fixed: 0x1B46FA), style: StrokeStyle(lineWidth: 1.5, dash: [6, 4])))
                .shadow(color: Color(fixed: 0x1B46FA).opacity(0.14), radius: 15, x: 0, y: 14)
            }
            .buttonStyle(BubblePress())
            .accessibilityIdentifier("shopMyIdea")
        }
    }

    static func name(_ template: ShopTemplate) -> String { template == .wearIt ? "Wear it" : "Collage" }

    private func label(_ p: Page) -> (icon: String, name: String) {
        switch p {
        case .template(let t): (t == .wearIt ? "figure.stand" : "square.grid.2x2", L10n.tr(Self.name(t)))
        case .style(let id): ("sparkles", ideas.styles.first { $0.id == id }?.name ?? L10n.tr("My style"))
        case .add: ("plus", L10n.tr("My idea"))
        }
    }

    /// The style's name in a white pill (with its icon), the page dots, then the list of styles.
    private var nameAndDots: some View {
        let current = page ?? .template(model.template)
        let shown = label(current)
        return VStack(spacing: 10) {
            HStack(spacing: 6) {
                Image(systemName: shown.icon).font(.system(size: 13, weight: .bold)).foregroundStyle(Color(fixed: 0x1B46FA))
                Text(verbatim: shown.name).font(CS.inter(13, .bold)).foregroundStyle(Color(fixed: 0x0B1020)).lineLimit(1)
            }
            .padding(.horizontal, 14).padding(.vertical, 7)
            .background(Capsule().fill(.white).shadow(color: Color(fixed: 0x1B46FA).opacity(0.14), radius: 6, x: 0, y: 4))
            .accessibilityIdentifier("shopStyleName")
            HStack(spacing: 7) {
                ForEach(pages, id: \.self) { p in
                    Capsule().fill(p == current ? Color(fixed: 0x1B46FA) : Color(fixed: 0xC7D1E6))
                        .frame(width: p == current ? 18 : 7, height: 7)
                }
            }
            .animation(.snappy, value: current)
            // PO 19 Nov: "sigue el texto de + my idea · debe eliminarse" (My idea is off).
            Text(verbatim: (Self.choices.map { L10n.tr(Self.name($0)) }
                            + (ShopIdeaFeature.isOn ? (ideas.styles.isEmpty ? [] : [L10n.tr("My styles")]) + ["＋ " + L10n.tr("My idea")] : []))
                .joined(separator: "  ·  "))
                .font(CS.inter(11, .semibold)).foregroundStyle(Color(fixed: 0x6B7385))
        }
        .frame(maxWidth: .infinity)
    }
}

private extension View {
    func shopCarouselCard(selected: Bool) -> some View {
        clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .shadow(color: Color(fixed: 0x1B46FA).opacity(0.18), radius: 15, x: 0, y: 14)
            .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

// MARK: - 4 Your board

struct ShopBoardScreen: View {
    @ObservedObject var model: ShopBoardModel
    let onBack: () -> Void
    let onTitle: () -> Void
    let onBackground: () -> Void
    let onNext: () -> Void
    /// Figma S4+ (PO 17 Nov, option 3): "Add another photo or item" opens Add products; back on the board after.
    var onAdd: () -> Void = {}
    /// The product being moved by hand (Figma S4e 3053:196): blue outline, pinch and twist apply to it.
    @State private var selected: UUID?

    var body: some View {
        ZStack {
            HomeBackdrop()
            VStack(spacing: 0) {
                HStack(spacing: 12) {
                    ShopBackButton(action: onBack)
                    Text(L10n.tr("Your board")).font(CS.inter(20, .heavy)).foregroundStyle(Color(fixed: 0x0B1020))
                    Spacer()
                }
                .padding(.horizontal, 20)
                .padding(.top, 8)
                GeometryReader { geo in
                    // As big as the space allows (PO 13 Nov: the 218-wide board was too small to edit by hand):
                    // all the height between the header and the cards, at most the screen width minus 20 a side.
                    let width = min(geo.size.width - 40, (geo.size.height - 8) * 9 / 16)
                    ShopBoardHandEditor(model: model, selected: $selected, width: width)
                        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                        // The bin lives under the board, outside it (PO 19 Nov), over the cards while dragging.
                        .overlay(alignment: .bottom) {
                            if let hot = model.trashHot {
                                ShopTrashBin(hot: hot)
                                    .offset(y: ShopTrashBin.gap + 26)
                                    .transition(.scale.combined(with: .opacity))
                            }
                        }
                        .shadow(color: Color(fixed: 0xD3DDF5), radius: 0, x: 0, y: 3)
                        .shadow(color: Color(fixed: 0x0D1433, opacity: 0.08), radius: 12, x: 0, y: 10)
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                        .accessibilityIdentifier("shopBoardPreview")
                }
                .padding(.top, 16)
                .zIndex(1)
                HStack(spacing: 10) {
                    actionCard("Title", detail: model.bigTitle, id: "shopTitle", action: onTitle)
                    actionCard("Shuffle", detail: L10n.tr("New layout"), id: "shopShuffle") {
                        selected = nil
                        withAnimation(.spring(response: 0.4, dampingFraction: 0.8)) { model.shuffle() }
                    }
                    actionCard("Background", detail: model.isVideoBoard ? L10n.tr("Your video")
                               : model.style.matchBackground ? L10n.tr("✨ Match") : model.backgroundName,
                               id: "shopBackground", action: onBackground)
                }
                .padding(.horizontal, 24)
                .padding(.top, 14)
                // Figma S4 / S4e: Medium 12, centred, #6B7385 (nothing picked) or #1769FF (a product picked).
                Text(L10n.tr(selected == nil ? "Drag a product or the title · pinch to resize · twist to turn"
                                             : "Pinch to resize · twist to turn · hold for more · tap outside to finish"))
                    .font(CS.inter(12, .medium))
                    .foregroundStyle(Color(fixed: selected == nil ? 0x6B7385 : 0x1B46FA))
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: .infinity)
                    .padding(.horizontal, 24)
                    .padding(.top, 14)
                    .accessibilityIdentifier("shopMoveHint")
                if ShopBoardRules.remaining(model.items) > 0 {
                    Button(action: onAdd) {
                        HStack(spacing: 7) {
                            Image(systemName: "plus.square").font(.system(size: 17, weight: .semibold))
                            Text(L10n.tr("Add another photo or item")).font(CS.inter(14, .bold))
                        }
                        .foregroundStyle(Color(fixed: 0x1B46FA))
                        .frame(maxWidth: .infinity, minHeight: 44)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .padding(.top, 10)
                    .accessibilityIdentifier("shopAddAnother")
                }
                Spacer(minLength: 12)
                ShopBigButton(title: "Next: share", id: "shopNextShare", action: onNext)
                    .padding(.horizontal, 20)
                    .padding(.bottom, 24)
            }
        }
        .onChange(of: selected) { _, id in model.selectedDecor = id }
        .onChange(of: model.selectedDecor) { _, id in if selected != id { selected = id } }
        .accessibilityIdentifier("shopBoardScreen")
    }

    /// 106 × 52 cards, radius 16: Bold 13 + Medium 10.
    private func actionCard(_ title: String, detail: String, id: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 4) {
                Text(L10n.tr(title)).font(CS.inter(13, .bold)).foregroundStyle(Color(fixed: 0x0B1020))
                // One line, cut with "…" (build 88: long titles wrapped and broke the card).
                Text(verbatim: detail).font(CS.inter(10, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                    .lineLimit(1).truncationMode(.tail).minimumScaleFactor(0.85)
            }
            .padding(.horizontal, 12)
            .frame(maxWidth: .infinity, minHeight: 52, maxHeight: 52, alignment: .leading)
            .shopCard(radius: 16)
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier(id)
    }
}

/// The board on "Your board", with every product movable by hand (Figma S4e 3053:196).
/// One UIKit layer reads all touches together (build 87 feedback: pinch and twist were hard): one finger moves the
/// product under it, two fingers resize and turn it at the same time — the pinch can start right on any product, no
/// tap first. The picked product comes to the front with the blue outline; a tap on the empty board finishes.
struct ShopBoardHandEditor: View {
    @ObservedObject var model: ShopBoardModel
    @Binding var selected: UUID?
    let width: CGFloat
    /// Hold › menu (Front · Back · Duplicate · Delete) for this one (PO 18 Nov, Figma T3).
    @State private var held: UUID?
    @State private var editingWords: UUID?
    @State private var words = ""
    /// Something is being dragged (the trash bin under the board shows: model.trashHot).
    @State private var dragging: UUID?

    var body: some View {
        let snapshot = model.snapshot()
        let size = CGSize(width: width, height: width * 16 / 9)
        ZStack(alignment: .topLeading) {
            if model.isVideoBoard, let video = model.videoBackground {
                // Figma W2 (3065:301): her video plays behind the board, everything on top from the first frame.
                ShopVideoBackgroundView(url: video, duration: model.videoDuration)
                    .frame(width: size.width, height: size.height)
                    .clipped()
                    .allowsHitTesting(false)
                ShopBoardCanvas(snapshot: snapshot, width: width, transparent: true)
                ShopVideoChip(seconds: model.videoDuration)
                    .padding(8)
                    .allowsHitTesting(false)
            } else {
                ShopBoardCanvas(snapshot: snapshot, width: width)
            }
            if selected == ShopBoardModel.titleID {
                let placed = snapshot.titleFrame(board: size)
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .stroke(Color(fixed: 0x1B46FA), lineWidth: 2)
                    .frame(width: placed.rect.width + 8, height: placed.rect.height + 8)
                    .rotationEffect(.degrees(placed.rotation))
                    .position(x: placed.rect.midX, y: placed.rect.midY)
                    .allowsHitTesting(false)
            }
            if let id = selected, let placed = snapshot.decorFrame(id, board: size) {
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .stroke(Color(fixed: 0x1B46FA), lineWidth: 2)
                    .frame(width: max(placed.rect.width, 24) + 8, height: max(placed.rect.height, 24) + 8)
                    .rotationEffect(.degrees(placed.rotation))
                    .position(x: placed.rect.midX, y: placed.rect.midY)
                    .allowsHitTesting(false)
            }
            ForEach(snapshot.order, id: \.self) { index in
                if let placed = snapshot.frame(at: index, board: size), selected == snapshot.itemIDs[index] {
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(Color(fixed: 0x1B46FA), lineWidth: 2)
                        .frame(width: placed.rect.width + 8, height: placed.rect.height + 8)
                        .rotationEffect(.degrees(placed.rotation))
                        .position(x: placed.rect.midX, y: placed.rect.midY)
                        .allowsHitTesting(false)
                }
            }
            ShopBoardTouchLayer(
                // Top first: things over the products, the title, the products, things behind them.
                itemAt: { point in snapshot.grab(at: point, board: size, titleID: ShopBoardModel.titleID) },
                selected: { selected },
                onTap: { id in
                    held = nil
                    selected = id
                    if let id { model.raise(id) }
                },
                onHold: { id in
                    guard id != ShopBoardModel.titleID else { return }
                    selected = id
                    held = id
                },
                onBegin: { id in
                    selected = id
                    model.raise(id)
                    return model.adjusts[id] ?? ShopAdjust()
                },
                onChange: { id, start, move, pinch, twist in
                    var a = ShopAdjust.dragged(start, by: move, board: size)
                    let base = snapshot.itemIDs.firstIndex(of: id).flatMap { snapshot.baseSize(at: $0) }
                    a = ShopAdjust.pinched(a, by: pinch, base: id == ShopBoardModel.titleID ? nil : base, pastEdge: model.pastEdge)
                    model.adjusts[id] = ShopAdjust.twisted(a, by: twist)
                },
                onDrag: { id, point in
                    guard canTrash(id) else { return }
                    if dragging != id { dragging = id; held = nil; model.trashHot = false }
                    let over = ShopTrashBin.isOver(point, board: size)
                    if over != model.trashHot {
                        model.trashHot = over
                        if over { UIImpactFeedbackGenerator(style: .rigid).impactOccurred() }
                    }
                },
                onDrop: { id, point in
                    defer { dragging = nil; model.trashHot = nil }
                    guard canTrash(id), ShopTrashBin.isOver(point, board: size) else { return }
                    UINotificationFeedbackGenerator().notificationOccurred(.success)
                    withAnimation(.easeOut(duration: 0.2)) {
                        if model.isDecor(id) { model.deleteDecor(id) } else { model.remove(id) }
                    }
                    selected = nil
                })
            .accessibilityIdentifier("shopBoardTouchLayer")

            // Figma S4x (3061:190, PO 14 Nov): a red × on the picked product's outline removes it from the board.
            // Hidden when it is the only product (a board keeps at least 1).
            if let id = held {
                let isDecor = model.isDecor(id)
                ShopHoldMenu(isDecor: isDecor, hasWords: model.decor.first { $0.id == id }?.kind.hasWords ?? false,
                             onFront: { model.bringToFront(id); held = nil },
                             onBack: { model.sendToBack(id); held = nil },
                             onDuplicate: { model.duplicateDecor(id); held = nil },
                             onDelete: { model.deleteDecor(id); selected = nil; held = nil },
                             onEditWords: {
                                 words = model.decor.first { $0.id == id }?.text ?? ""
                                 editingWords = id
                                 held = nil
                             })
                    .position(x: size.width / 2, y: holdMenuY(id, snapshot: snapshot, size: size))
            }
            if let id = selected, id != ShopBoardModel.titleID, !model.isDecor(id), model.items.count > 1,
               let index = snapshot.itemIDs.firstIndex(of: id), let placed = snapshot.frame(at: index, board: size) {
                let corner = ShopBoardRemove.corner(of: placed.rect, rotation: placed.rotation, outset: 4)
                Button {
                    selected = nil
                    model.removeKeepingPlaces(id)
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 10, weight: .heavy))
                        .foregroundStyle(.white)
                        .frame(width: 24, height: 24)
                        .background(Color(fixed: 0xF23468), in: Circle())
                        .overlay(Circle().stroke(Color.white, lineWidth: 2))
                        .frame(width: 44, height: 44)
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .position(corner)
                .accessibilityLabel(L10n.tr("Remove"))
                .accessibilityIdentifier("shopBoardRemoveItem")
            }
        }
        .frame(width: size.width, height: size.height)
        .alert(L10n.tr("Edit words"), isPresented: Binding(get: { editingWords != nil }, set: { if !$0 { editingWords = nil } })) {
            TextField("", text: $words).accessibilityIdentifier("shopEditWordsField")
            Button(L10n.tr("Cancel"), role: .cancel) { editingWords = nil }
            Button(L10n.tr("Done")) {
                if let id = editingWords { model.setText(words, for: id) }
                editingWords = nil
            }
        }
        .onChange(of: selected) { _, id in if id != held { held = nil } }
    }

    /// The title stays; a product only while another one is left (a board keeps at least 1).
    private func canTrash(_ id: UUID) -> Bool {
        if id == ShopBoardModel.titleID { return false }
        return model.isDecor(id) || model.items.count > 1
    }

    /// Just under what is held, kept on the board.
    private func holdMenuY(_ id: UUID, snapshot: ShopBoardSnapshot, size: CGSize) -> CGFloat {
        var bottom: CGFloat = size.height / 2
        if let placed = snapshot.decorFrame(id, board: size) {
            bottom = placed.rect.maxY
        } else if let index = snapshot.itemIDs.firstIndex(of: id), let placed = snapshot.frame(at: index, board: size) {
            bottom = placed.rect.maxY
        }
        return min(size.height - 34, max(34, bottom + 36))
    }
}

enum ShopBoardRemove {
    /// The top-right corner of a product's outline (`outset` pt outside its frame), turned with the product.
    static func corner(of rect: CGRect, rotation degrees: Double, outset: CGFloat) -> CGPoint {
        let dx = Double(rect.width / 2 + outset), dy = Double(-(rect.height / 2 + outset))
        let r = degrees * .pi / 180
        return CGPoint(x: rect.midX + CGFloat(dx * Darwin.cos(r) - dy * Darwin.sin(r)),
                       y: rect.midY + CGFloat(dx * Darwin.sin(r) + dy * Darwin.cos(r)))
    }
}

/// Pan + pinch + rotation recognised together over the board.
struct ShopBoardTouchLayer: UIViewRepresentable {
    let itemAt: (CGPoint) -> UUID?
    let selected: () -> UUID?
    let onTap: (UUID?) -> Void
    /// A finger held still on something (Hold › menu).
    var onHold: (UUID) -> Void = { _ in }
    /// A gesture starts on a product: returns its hand edit before the gesture.
    let onBegin: (UUID) -> ShopAdjust
    /// id, start, finger movement (points), pinch factor, twist (degrees).
    let onChange: (UUID, ShopAdjust, CGSize, CGFloat, Double) -> Void
    /// One finger dragging `id`: where the finger is now (the trash bin), and where it was let go.
    var onDrag: (UUID, CGPoint) -> Void = { _, _ in }
    var onDrop: (UUID, CGPoint) -> Void = { _, _ in }

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeUIView(context: Context) -> UIView {
        let view = UIView()
        view.backgroundColor = .clear
        let c = context.coordinator
        let pan = UIPanGestureRecognizer(target: c, action: #selector(Coordinator.pan(_:)))
        pan.maximumNumberOfTouches = 2
        let pinch = UIPinchGestureRecognizer(target: c, action: #selector(Coordinator.pinch(_:)))
        let rotate = UIRotationGestureRecognizer(target: c, action: #selector(Coordinator.rotate(_:)))
        let tap = UITapGestureRecognizer(target: c, action: #selector(Coordinator.tap(_:)))
        let hold = UILongPressGestureRecognizer(target: c, action: #selector(Coordinator.hold(_:)))
        hold.minimumPressDuration = 0.45
        hold.allowableMovement = 8
        for g in [pan, pinch, rotate] as [UIGestureRecognizer] { g.delegate = c; view.addGestureRecognizer(g) }
        view.addGestureRecognizer(tap)
        view.addGestureRecognizer(hold)
        return view
    }

    func updateUIView(_ uiView: UIView, context: Context) { context.coordinator.parent = self }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        var parent: ShopBoardTouchLayer
        private var active: UUID?
        private var start = ShopAdjust()
        private var move = CGSize.zero, scale: CGFloat = 1, turn: Double = 0
        private var live = 0

        init(_ parent: ShopBoardTouchLayer) { self.parent = parent }

        func gestureRecognizer(_ g: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool { true }

        /// Starts on the product under the fingers (or the picked one for a two-finger gesture beside it).
        func gestureRecognizerShouldBegin(_ g: UIGestureRecognizer) -> Bool {
            if active != nil { return true }
            let point = g.location(in: g.view)
            return parent.itemAt(point) != nil || (g.numberOfTouches >= 2 && parent.selected() != nil)
        }

        private func begin(_ g: UIGestureRecognizer) {
            live += 1
            guard active == nil else { return }
            let point = g.location(in: g.view)
            guard let id = parent.itemAt(point) ?? (g.numberOfTouches >= 2 ? parent.selected() : nil) else { return }
            active = id
            start = parent.onBegin(id)
            move = .zero; scale = 1; turn = 0
        }

        private func end() {
            live = max(0, live - 1)
            if live == 0 { active = nil }
        }

        private func push() { if let id = active { parent.onChange(id, start, move, scale, turn) } }

        @objc func pan(_ g: UIPanGestureRecognizer) {
            switch g.state {
            case .began: begin(g)
            case .changed:
                let t = g.translation(in: g.view)
                move = CGSize(width: t.x, height: t.y)
                push()
                if let id = active, g.numberOfTouches == 1 { parent.onDrag(id, g.location(in: g.view)) }
            case .ended:
                if let id = active { parent.onDrop(id, g.location(in: g.view)) }
                end()
            case .cancelled, .failed:
                if let id = active { parent.onDrop(id, CGPoint(x: -999, y: -999)) }
                end()
            default: break
            }
        }

        @objc func pinch(_ g: UIPinchGestureRecognizer) {
            switch g.state {
            case .began: begin(g)
            case .changed: scale = g.scale; push()
            case .ended, .cancelled, .failed: end()
            default: break
            }
        }

        @objc func rotate(_ g: UIRotationGestureRecognizer) {
            switch g.state {
            case .began: begin(g)
            case .changed: turn = Double(g.rotation) * 180 / .pi; push()
            case .ended, .cancelled, .failed: end()
            default: break
            }
        }

        @objc func tap(_ g: UITapGestureRecognizer) {
            parent.onTap(parent.itemAt(g.location(in: g.view)))
        }

        @objc func hold(_ g: UILongPressGestureRecognizer) {
            guard g.state == .began, let id = parent.itemAt(g.location(in: g.view)) else { return }
            UIImpactFeedbackGenerator(style: .medium).impactOccurred()
            parent.onHold(id)
        }
    }
}

// MARK: - 4b / 4c Background

struct ShopBackgroundSheet: View {
    @ObservedObject var model: ShopBoardModel
    let onDone: () -> Void

    enum Tab: String, CaseIterable { case colors = "Colors", textures = "Textures", photo = "My photo", cut = "Cut" }
    @State private var tab: Tab

    init(model: ShopBoardModel, onDone: @escaping () -> Void, startTab: Tab = .colors) {
        self.model = model
        self.onDone = onDone
        _tab = State(initialValue: startTab)
    }
    @State private var customColor = Color(fixed: 0xF1ECE4)
    @State private var pickingPhoto = false
    /// "Use a photo instead" (Figma W1): the picker shows photos only.
    @State private var photoOnly = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(L10n.tr("Background")).font(CS.inter(22, .heavy)).foregroundStyle(Color(fixed: 0x0B1020))
            tabs.padding(.top, 14)
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    switch tab {
                    case .colors: colors
                    case .textures: textures
                    case .photo: photo
                    case .cut: ShopCutTab(model: model)
                    }
                }
                .padding(.top, 12)
                .padding(.horizontal, 2)
            }
            ShopBigButton(title: "Done", id: "shopBackgroundDone", action: onDone)
                .padding(.horizontal, -4)
                .padding(.top, 14)
                .padding(.bottom, 16)
        }
        .padding(.horizontal, 24)
        .frame(maxHeight: 660)
        .onAppear {
            if case .texture = model.style.background { tab = .textures }
            if case .photo = model.style.background, !model.style.matchBackground { tab = .photo }
        }
        .sheet(isPresented: $pickingPhoto) {
            ShopPhotoPicker(limit: 1, videos: model.template == .wearIt && !photoOnly) { providers in
                pickingPhoto = false
                guard let provider = providers.first else { return }
                Task { await ShopWearItMedia.use(provider, in: model) }
            }
            .ignoresSafeArea()
        }
        .accessibilityIdentifier("shopBackgroundSheet")
    }

    /// Colors · Textures · My photo: #F3F5F9 pill, the chosen one blue (110 × 32).
    private var tabs: some View {
        HStack(spacing: 0) {
            ForEach(Tab.allCases, id: \.self) { item in
                let selected = item == tab
                Button { withAnimation(.easeOut(duration: 0.15)) { tab = item } } label: {
                    // Figma T4 (3084:253, PO 18 Nov): the grey tabs of Title & design, the picked one on a white pill.
                    Text(L10n.tr(item == .photo && model.template == .wearIt ? "Photo / video" : item.rawValue))
                        .font(CS.inter(13, selected ? .heavy : .semibold))
                        .foregroundStyle(Color(fixed: selected ? 0x1B46FA : 0x6B7385))
                        .lineLimit(1).minimumScaleFactor(0.8)
                        .frame(maxWidth: .infinity).frame(height: 30)
                        .background {
                            if selected {
                                RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.white)
                                    .shadow(color: Color.black.opacity(0.08), radius: 2, x: 0, y: 1)
                            }
                        }
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selected ? .isSelected : [])
                .accessibilityIdentifier("shopBgTab_\(item.rawValue)")
            }
        }
        .padding(3)
        .frame(height: 36)
        .background(Color(fixed: 0xF3F5F9), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    }

    private var matched: (top: ShopRGB, bottom: ShopRGB) { ShopPalette.softBackground(for: model.palette) }

    // 4b
    private var colors: some View {
        let on = model.style.matchBackground
        let matchTitle = ShopPalette.titleColor(for: model.palette, on: matched.top.mixed(matched.bottom, 0.5))
        return VStack(alignment: .leading, spacing: 0) {
            Button { model.style.turnOnMatch() } label: {
                HStack(spacing: 10) {
                    Circle()
                        .fill(on ? AnyShapeStyle(LinearGradient(colors: [Color(fixed: 0x2F7BFF), Color(fixed: 0x1B46FA)],
                                                                startPoint: .top, endPoint: .bottom)) : AnyShapeStyle(Color.white))
                        .overlay(Circle().strokeBorder(on ? Color.clear : Color(fixed: 0xD5DAE3), lineWidth: 1.5))
                        .frame(width: 24, height: 24)
                        .overlay { if on { Text(verbatim: "✓").font(CS.inter(13, .heavy)).foregroundStyle(.white) } }
                    VStack(alignment: .leading, spacing: 4) {
                        Text(L10n.tr("✨ Match my products")).font(CS.inter(15, .heavy)).foregroundStyle(Color(fixed: 0x0B1020))
                        Text(L10n.tr("Auto harmony from your items")).font(CS.inter(11, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                    }
                    Spacer(minLength: 0)
                    Text(verbatim: "Aa").font(CS.inter(16, .heavy)).foregroundStyle(matchTitle.color)
                        .frame(width: 56, height: 40)
                        .background(RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .fill(LinearGradient(colors: [matched.top.color, matched.bottom.color], startPoint: .top, endPoint: .bottom)))
                        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).stroke(Color(fixed: 0xE6E9EF), lineWidth: 1))
                }
                .padding(.leading, 12).padding(.trailing, 14)
                .frame(height: 66)
                .shopCard(radius: 18, selected: on)
                .overlay(alignment: .topTrailing) {
                    Text(L10n.tr("DEFAULT · ON")).font(CS.inter(8, .heavy)).foregroundStyle(.white)
                        .frame(width: 80, height: 18)
                        .background(Color(fixed: 0x1FA971), in: Capsule())
                        .offset(x: -2, y: -11)
                }
            }
            .buttonStyle(.plain)
            .padding(.top, 11)
            .accessibilityAddTraits(on ? .isSelected : [])
            .accessibilityIdentifier("shopMatch")

            Text(L10n.tr("Or pick a color yourself")).font(CS.inter(13, .bold)).foregroundStyle(Color(fixed: 0x0B1020))
                .padding(.top, 14)
            HStack(alignment: .top, spacing: 12) {
                ForEach(Array(model.palette.prefix(5).enumerated()), id: \.offset) { _, color in
                    swatch(color.color, name: ShopPalette.name(of: color), chosen: !on && model.style.background == .color(color)) {
                        model.style.pick(.color(color))
                    }
                }
                VStack(spacing: 4) {
                    ZStack {
                        Circle().fill(AngularGradient(colors: [.red, .yellow, .green, .cyan, .blue, .purple, .red], center: .center))
                            .frame(width: 46, height: 46)
                        Text(verbatim: "+").font(CS.inter(22, .heavy)).foregroundStyle(.white)
                            .allowsHitTesting(false)
                        ColorPicker("", selection: $customColor, supportsOpacity: false)
                            .labelsHidden()
                            .opacity(0.02)
                            .frame(width: 46, height: 46)
                            .scaleEffect(1.6)
                            .accessibilityIdentifier("shopCustomColor")
                    }
                    .frame(width: 46, height: 46)
                    .clipShape(Circle())
                    Text(L10n.tr("Custom")).font(CS.inter(11, .semibold)).foregroundStyle(Color(fixed: 0x6B7385))
                }
                .frame(width: 54)
            }
            .padding(.top, 10)
            .onChange(of: customColor) { _, value in model.style.pick(.color(ShopRGB(UIColor(value)))) }
            Text(L10n.tr("Colors from your products, or any color with Custom. Picking one turns off Match."))
                .font(CS.inter(11, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, 8)
            Text(L10n.tr("Classic")).font(CS.inter(13, .bold)).foregroundStyle(Color(fixed: 0x0B1020)).padding(.top, 22)
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 12), count: 4), spacing: 10) {
                ForEach(ShopClassicColor.allCases) { classic in
                    tile(name: classic.title, chosen: !on && model.style.background == .classic(classic),
                         id: "shopClassic_\(classic.rawValue)") {
                        LinearGradient(colors: [classic.top.color, classic.bottom.color], startPoint: .top, endPoint: .bottom)
                    } action: { model.style.pick(.classic(classic)) }
                }
            }
            .padding(.top, 10)
        }
    }

    // 4c
    private var textures: some View {
        let on = model.style.matchBackground
        return VStack(alignment: .leading, spacing: 0) {
            Button { model.style.turnOnMatch() } label: {
                HStack(spacing: 0) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(L10n.tr("✨ Match my products")).font(CS.inter(15, .bold)).foregroundStyle(Color(fixed: 0x0B1020))
                        Text(L10n.tr("Picks a color that makes your items pop · free")).font(CS.inter(11, .medium))
                            .foregroundStyle(Color(fixed: 0x6B7385)).lineLimit(1).minimumScaleFactor(0.8)
                    }
                    Spacer(minLength: 6)
                    HStack(spacing: 4) {
                        ForEach(Array(model.palette.prefix(3).enumerated()), id: \.offset) { _, color in
                            Circle().fill(color.color).frame(width: 18, height: 18)
                                .overlay(Circle().strokeBorder(.white, lineWidth: 2))
                        }
                    }
                }
                .padding(.horizontal, 12.5)
                .frame(height: 56)
                .shopCard(radius: 16, selected: on, border: 1.5)
            }
            .buttonStyle(.plain)
            .padding(.top, 2)
            .accessibilityAddTraits(on ? .isSelected : [])
            .accessibilityIdentifier("shopMatchTexture")
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 12), count: 4), spacing: 10) {
                ForEach(ShopTexture.allCases) { texture in
                    let chosen = model.style.background == .texture(texture)
                    tile(name: texture.title, chosen: chosen, id: "shopTexture_\(texture.rawValue)") {
                        Image(uiImage: ShopTextureRenderer.image(texture, size: CGSize(width: 148, height: 148)))
                            .resizable()
                    } action: {
                        // A texture keeps Match on when it was on (Match then tints it).
                        let keepMatch = model.style.matchBackground
                        model.style.pick(.texture(texture))
                        if keepMatch { model.style.turnOnMatch() }
                    }
                }
            }
            .padding(.top, 18)
        }
    }

    // My photo (not in Figma: the minimal picker). Wear it: Figma W1 (3065:201), photo or video.
    @ViewBuilder
    private var photo: some View {
        if model.template == .wearIt { wearItMedia } else { plainPhoto }
    }

    private var wearItMedia: some View {
        VStack(spacing: 0) {
            ZStack(alignment: .bottomLeading) {
                Group {
                    if let image = model.photoBackground {
                        Image(uiImage: image).resizable().scaledToFill()
                    } else {
                        LinearGradient(colors: [ShopTemplate.wearItPlaceholder.top.color, ShopTemplate.wearItPlaceholder.bottom.color],
                                       startPoint: .top, endPoint: .bottom)
                    }
                }
                .frame(width: 150, height: 266)
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay {
                    if model.videoBackground != nil {
                        Image(systemName: "play.fill").font(.system(size: 16, weight: .bold)).foregroundStyle(.white)
                            .frame(width: 44, height: 44).background(Color.black.opacity(0.35), in: Circle())
                    }
                }
                if model.videoBackground != nil {
                    Text(verbatim: "🔊 \(ShopVideoBackground.clock(model.videoDuration))")
                        .font(CS.inter(11, .bold)).foregroundStyle(.white)
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .background(Color.black.opacity(0.5), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                        .padding(8)
                }
            }
            .frame(maxWidth: .infinity)
            Text(L10n.tr("Your video plays behind your products, with its sound. Up to 12 s (longer videos use the first 12 s)."))
                .font(CS.inter(13, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, 14)
            VStack(spacing: 8) {
                if model.videoBackground != nil {
                    mediaButton("Choose another video", id: "shopPickVideoBackground") { photoOnly = false; pickingPhoto = true }
                    mediaButton("Use a photo instead", id: "shopUsePhotoInstead") { photoOnly = true; pickingPhoto = true }
                } else {
                    mediaButton(model.photoBackground == nil ? "Choose a photo or video" : "Choose another photo or video",
                                id: "shopPickPhotoBackground") { photoOnly = false; pickingPhoto = true }
                }
            }
            .padding(.top, 16)
        }
        .padding(.top, 10)
    }

    /// Figma W1: 342 × 48 white pill, #E6E9EF border, Bold 15.
    private func mediaButton(_ title: String, id: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(L10n.tr(title)).font(CS.inter(15, .bold)).foregroundStyle(Color(fixed: 0x0B1020))
                .frame(maxWidth: .infinity).frame(height: 48)
                .background(Color.white, in: Capsule())
                .overlay(Capsule().stroke(Color(fixed: 0xE6E9EF), lineWidth: 1))
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier(id)
    }

    private var plainPhoto: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let image = model.photoBackground {
                Image(uiImage: image).resizable().scaledToFill()
                    .frame(width: 90, height: 160).clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(model.style.background == .photo && !model.style.matchBackground ? Color(fixed: 0x1B46FA) : .clear,
                                      lineWidth: 3))
                    .onTapGesture { model.style.pick(.photo) }
            }
            ShopBigButton(title: model.photoBackground == nil ? "Choose a photo" : "Choose another photo", white: true,
                          id: "shopPickPhotoBackground") { pickingPhoto = true }
                .padding(.horizontal, -2)
        }
        .padding(.top, 6)
    }

    private func swatch(_ color: Color, name: String, chosen: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 4) {
                Circle().fill(color).frame(width: 46, height: 46)
                    .overlay(Circle().strokeBorder(chosen ? Color(fixed: 0x1B46FA) : Color(fixed: 0xE6E9EF), lineWidth: chosen ? 3 : 1))
                Text(L10n.tr(name)).font(CS.inter(11, .semibold)).foregroundStyle(Color(fixed: 0x6B7385)).lineLimit(1)
            }
            .frame(width: 46)
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(chosen ? .isSelected : [])
        .accessibilityIdentifier("shopProductColor")
    }

    /// 74 × 74 tiles, radius 18, #E6E9EF border (chosen: 3 pt #1769FF), name SemiBold 12 under it.
    private func tile<C: View>(name: String, chosen: Bool, id: String, @ViewBuilder fill: () -> C,
                               action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 4) {
                fill()
                    .aspectRatio(1, contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous)
                        .strokeBorder(chosen ? Color(fixed: 0x1B46FA) : Color(fixed: 0xE6E9EF), lineWidth: chosen ? 3 : 1))
                Text(L10n.tr(name)).font(CS.inter(12, .semibold)).foregroundStyle(Color(fixed: 0x0B1020))
            }
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(chosen ? .isSelected : [])
        .accessibilityIdentifier(id)
    }
}

// MARK: - 5 Share

struct ShopShareView: View {
    @ObservedObject var model: ShopBoardModel
    let onBack: () -> Void
    @State private var notice: String?
    @State private var working = false
    @State private var showingTikTokTip = false

    var body: some View {
        ZStack(alignment: .bottom) {
            HomeBackdrop()
            VStack(alignment: .leading, spacing: 0) {
                ShopHeader(title: "Share your board", onBack: onBack)
                ScrollView {
                    VStack(alignment: .leading, spacing: 0) {
                        HStack(alignment: .top, spacing: 14) {
                            ShopBoardCanvas(snapshot: model.snapshot(), width: 85.8)
                                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                .overlay(alignment: .bottomLeading) {
                                    // Figma W4: "▶ 0:12" on the thumbnail when the board is a video.
                                    if model.isVideoBoard {
                                        Text(verbatim: "▶ \(ShopVideoBackground.clock(model.videoDuration))")
                                            .font(CS.inter(9, .bold)).foregroundStyle(.white)
                                            .padding(.horizontal, 6).padding(.vertical, 3)
                                            .background(Color.black.opacity(0.5), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                                            .padding(5)
                                    }
                                }
                            VStack(alignment: .leading, spacing: 0) {
                                Text(L10n.tr("Amazon / affiliate link")).font(CS.inter(13, .bold)).foregroundStyle(Color(fixed: 0x6B7385))
                                TextField(L10n.tr("amazon.com/…  (optional)"), text: $model.affiliateLink)
                                    .font(CS.inter(14, .semibold)).foregroundStyle(Color(fixed: 0x0B1020))
                                    .textInputAutocapitalization(.never).autocorrectionDisabled().keyboardType(.URL)
                                    .padding(.horizontal, 12).frame(height: 44)
                                    .shopCard(radius: 14)
                                    .padding(.top, 8)
                                    .accessibilityIdentifier("shopAffiliateLink")
                                Text(L10n.tr("Caption")).font(CS.inter(13, .bold)).foregroundStyle(Color(fixed: 0x6B7385))
                                    .padding(.top, 14)
                                TextField("", text: $model.caption, axis: .vertical)
                                    .font(CS.inter(12, .medium)).foregroundStyle(Color(fixed: 0x0B1020))
                                    .lineLimit(4...8)
                                    .padding(.horizontal, 12).padding(.vertical, 10)
                                    .frame(minHeight: 90, alignment: .topLeading)
                                    .shopCard(radius: 14)
                                    .padding(.top, 8)
                                    .accessibilityIdentifier("shopCaption")
                            }
                        }
                        VStack(spacing: 12) {
                            row(model.isVideoBoard ? "Post as TikTok video" : "Post as TikTok photo",
                                "Tag your TikTok Shop product in TikTok", highlighted: true,
                                id: "shopPostTikTok") { showingTikTokTip = true }
                            row("Instagram story", "Your link goes on the link sticker", id: "shopInstagramStory") { await instagram() }
                            row("Save to Photos", model.isVideoBoard ? "9:16 video with sound · link & caption copied"
                                : "9:16 image · link & caption copied", id: "shopSaveToPhotos") { await save() }
                        }
                        .padding(.top, 22)
                        Text(L10n.tr("TikTok Shop products are tagged inside TikTok. Your Amazon / affiliate link goes in your bio, your story sticker or wherever you paste it. We add \"#ad\" so your post follows the rules for affiliate links."))
                            .font(CS.inter(12, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(.top, 24)
                    }
                    .padding(.horizontal, 24)
                    .padding(.top, 20)
                    .padding(.bottom, 20)
                }
                ShopBigButton(title: "Copy link & caption", white: true, id: "shopCopyLinkCaption") {
                    model.caption = model.finalCaption
                    UIPasteboard.general.string = ShopCaption.clipboard(caption: model.caption, title: model.bigTitle,
                                                                        link: model.affiliateLink)
                    show(L10n.tr("Link and caption copied"))
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 24)
            }
            if let notice { ShopNotice(text: notice).padding(.bottom, 96).transition(.opacity) }
        }
        .sheet(isPresented: $showingTikTokTip) {
            ShopTikTokTipSheet {
                showingTikTokTip = false
                Task {
                    try? await Task.sleep(nanoseconds: 450_000_000)   // the sheet has closed before TikTok opens
                    await postTikTok()
                }
            }
            .presentationDetents([.height(437)])
            .presentationDragIndicator(.hidden)
            .presentationCornerRadius(28)
        }
        .tiktokReturnPrompt()
        .accessibilityIdentifier("shopShare")
    }

    private func show(_ text: String) {
        withAnimation { notice = text }
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) { withAnimation { if notice == text { notice = nil } } }
    }

    private func exported() -> UIImage? {
        model.caption = model.finalCaption          // "#ad" (+ the Amazon line) is in what she posts
        return ShopBoardExport.image(model.snapshot())
    }

    /// Wear it with a video: the 9:16 MP4 (her video + the board on top), made when she shares.
    private func exportedVideo() async -> URL? {
        guard let video = model.videoBackground else { return nil }
        model.caption = model.finalCaption
        guard let overlay = ShopBoardExport.overlay(model.snapshot()) else { return nil }
        show(L10n.tr("Making your video…"))
        do { return try await ShopVideoBackground.export(video: video, overlay: overlay) } catch {
            CutSellDiagnostics.log("shop_video_failed", ["step": "export"])
            show(L10n.tr("The video couldn't be made. Try again."))
            return nil
        }
    }

    private func postTikTok() async {
        if model.isVideoBoard {
            guard let file = await exportedVideo() else { return }
            await TikTokPoster.shared.post(video: file, caption: model.caption, projectID: "shopboard-\(model.boardID.uuidString)",
                                           onNotice: { show(L10n.tr($0)) }, askWhenBack: false)
            return
        }
        guard let image = exported() else { return }
        await TikTokPoster.shared.postPhoto(image, caption: model.caption, onNotice: { show(L10n.tr($0)) })
    }

    private func instagram() async {
        if model.isVideoBoard {
            // A video story: saved to Photos, link copied, Instagram opens (she picks it there).
            guard let file = await exportedVideo() else { return }
            do {
                _ = try await TikTokPoster.saveToPhotos(file)
                if !model.affiliateLink.isEmpty { UIPasteboard.general.string = model.affiliateLink }
                show(L10n.tr("Video saved to Photos. Link copied for your Shop now sticker."))
                try? await Task.sleep(nanoseconds: 1_200_000_000)
                ShopShare.openInstagram()
            } catch {
                show(L10n.tr("Allow CutSell to add videos to Photos, then try again."))
            }
            return
        }
        guard let image = exported() else { return }
        if ShopShare.instagramStory(image, link: model.affiliateLink) { return }
        // No Facebook App ID yet: the picture goes to Photos, the link is copied, Instagram opens.
        do {
            try await ShopShare.saveToPhotos(image)
            if !model.affiliateLink.isEmpty { UIPasteboard.general.string = model.affiliateLink }
            show(L10n.tr("Saved to Photos. Link copied for your Shop now sticker."))
            try? await Task.sleep(nanoseconds: 1_200_000_000)
            ShopShare.openInstagram()
        } catch {
            show(L10n.tr("Allow CutSell to add photos to Photos, then try again."))
        }
    }

    private func save() async {
        if model.isVideoBoard {
            guard let file = await exportedVideo() else { return }
            do {
                _ = try await TikTokPoster.saveToPhotos(file)
                UIPasteboard.general.string = ShopCaption.clipboard(caption: model.caption, title: model.bigTitle,
                                                                    link: model.affiliateLink)
                show(L10n.tr("Video saved to Photos. Link and caption copied."))
            } catch {
                show(L10n.tr("Allow CutSell to add videos to Photos, then try again."))
            }
            return
        }
        guard let image = exported() else { return }
        do {
            try await ShopShare.saveToPhotos(image)
            UIPasteboard.general.string = ShopCaption.clipboard(caption: model.caption, title: model.bigTitle,
                                                                link: model.affiliateLink)
            show(L10n.tr("Saved to Photos. Link and caption copied."))
        } catch {
            show(L10n.tr("Allow CutSell to add photos to Photos, then try again."))
        }
    }

    /// 342 × 60, radius 18: Bold 15 + Medium 12, "›".
    private func row(_ title: String, _ detail: String, highlighted: Bool = false, id: String,
                     action: @escaping () async -> Void) -> some View {
        Button {
            guard !working else { return }
            working = true
            Task { await action(); working = false }
        } label: {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text(L10n.tr(title)).font(CS.inter(15, .bold)).foregroundStyle(Color(fixed: 0x0B1020))
                    Text(L10n.tr(detail)).font(CS.inter(12, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                }
                Spacer()
                Text(verbatim: "›").font(CS.inter(22, .bold)).foregroundStyle(Color(fixed: 0x6B7385))
            }
            .padding(.leading, 15).padding(.trailing, 18)
            .frame(height: 60)
            .shopCard(radius: 18, selected: highlighted)
            .contentShape(Rectangle())
        }
        .buttonStyle(BubblePress())
        .accessibilityIdentifier(id)
    }
}

// MARK: - 5b TikTok Shop tip

/// Figma S5b (3051:264): white sheet, radius 28, grabber 40 × 5 #E6E9EF, ExtraBold 22 title, Medium 13 #6B7385,
/// three #F3F5F9 steps (radius 14) with a 24 pt #1769FF number, blue 3D "Open TikTok", Medium 12 centred footer.
struct ShopTikTokTipSheet: View {
    let onOpen: () -> Void

    var body: some View {
        VStack(spacing: 14) {
            RoundedRectangle(cornerRadius: 3).fill(Color(fixed: 0xE6E9EF)).frame(width: 40, height: 5)
            Text(L10n.tr("Tag your TikTok Shop product"))
                .font(CS.inter(22, .heavy)).foregroundStyle(Color(fixed: 0x0B1020))
                .frame(maxWidth: .infinity, alignment: .leading)
            Text(L10n.tr("TikTok Shop links only work inside TikTok. We open TikTok with your board and copy the caption."))
                .font(CS.inter(13, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                .frame(maxWidth: .infinity, alignment: .leading)
                .fixedSize(horizontal: false, vertical: true)
            ForEach(Array(ShopTikTokTipSheet.steps.enumerated()), id: \.offset) { index, step in
                HStack(spacing: 12) {
                    Text(verbatim: "\(index + 1)").font(CS.inter(12, .bold)).foregroundStyle(.white)
                        .frame(width: 24, height: 24).background(Color(fixed: 0x1B46FA), in: Circle())
                    Text(L10n.tr(step)).font(CS.inter(14, .bold)).foregroundStyle(Color(fixed: 0x0B1020))
                    Spacer(minLength: 0)
                }
                .padding(.horizontal, 14).padding(.vertical, 12)
                .background(Color(fixed: 0xF3F5F9), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            }
            ShopBigButton(title: "Open TikTok", id: "shopOpenTikTok", action: onOpen)
            Text(L10n.tr("Using Amazon instead? Put your link in your bio — the caption already says \"link in bio\"."))
                .font(CS.inter(12, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.top, 14).padding(.horizontal, 24).padding(.bottom, 34)
        .frame(maxHeight: .infinity, alignment: .top)
        .background(Color.white)
        .accessibilityIdentifier("shopTikTokTip")
    }

    static let steps = ["We open TikTok with your board", "Tap \"Add link\" → \"Products\"", "Pick it from your Showcase and post"]
}

// MARK: - Font credits (Profile › Help & Support)

/// Not in Figma: the twelve Shop board letters, their authors and licence, in the app's list style.
struct ShopFontCreditsView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var shown: ShopFontCredit?

    var body: some View {
        YouScreen(title: "Font credits", subtitle: "Shop board letters, bundled free under the SIL Open Font License",
                  back: { dismiss() }) {
            YouSection(label: "FONTS") {
                ForEach(Array(ShopFontCredit.all.enumerated()), id: \.element.id) { index, credit in
                    YouRow(title: credit.family, detail: credit.designer + " · " + ShopFontCredit.license,
                           divider: index < ShopFontCredit.all.count - 1, id: "fontCredit") { shown = credit }
                }
            }
        }
        .sheet(item: $shown) { credit in
            NavigationStack {
                ScrollView {
                    Text(verbatim: Self.licenseText(credit))
                        .font(.system(size: 12, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(16)
                }
                .navigationTitle(credit.family)
                .navigationBarTitleDisplayMode(.inline)
                .toolbar { ToolbarItem(placement: .confirmationAction) { Button(L10n.tr("Done")) { shown = nil } } }
            }
        }
    }

    static func licenseText(_ credit: ShopFontCredit) -> String {
        guard let url = Bundle.main.url(forResource: credit.licenseFile, withExtension: "txt"),
              let text = try? String(contentsOf: url, encoding: .utf8) else { return ShopFontCredit.license }
        return text
    }
}
