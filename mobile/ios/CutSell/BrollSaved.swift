import Photos
import SwiftUI

/// 24 Dec (PO): a video where nobody talks is offered as B-roll (before: "Add to Sales Mix"). The video is already in
/// her Photos, so it is never copied: CutSell remembers it, shows it first when she picks B-roll, and puts it in the
/// Photos album "CutSell B-roll" when it may.
enum BrollSaved {
    static let key = "cutsell.broll.saved.v1"
    static let album = "CutSell B-roll"

    static var ids: [String] { UserDefaults.standard.stringArray(forKey: key) ?? [] }

    static func add(_ id: String) {
        UserDefaults.standard.set(Array(([id] + ids.filter { $0 != id }).prefix(500)), forKey: key)
    }

    static func contains(project: String) -> Bool {
        OriginalLinks.photosID(forProject: project).map(ids.contains) ?? false
    }

    /// Saved ones first (newest saved first), the rest in the order they came.
    static func first<T>(_ list: [T], saved: [String], id: (T) -> String) -> [T] {
        guard !saved.isEmpty else { return list }
        let rank = Dictionary(saved.enumerated().map { ($1, $0) }, uniquingKeysWith: min)
        let top = list.filter { rank[id($0)] != nil }.sorted { rank[id($0)]! < rank[id($1)]! }
        return top + list.filter { rank[id($0)] == nil }
    }

    /// False when the video is no longer in her Photos (or did not come from there).
    static func save(project: String) async -> Bool {
        guard let id = OriginalLinks.photosID(forProject: project),
              let asset = PHAsset.fetchAssets(withLocalIdentifiers: [id], options: nil).firstObject else {
            CutSellDiagnostics.log("broll_saved", ["ok": "no"])
            return false
        }
        add(id)
        let inAlbum = await putInAlbum(asset)
        CutSellDiagnostics.log("broll_saved", ["ok": "yes", "album": inAlbum ? "yes" : "no"])
        return true
    }

    /// Needs full access to Photos; with "selected photos" only, CutSell's own list is enough.
    private static func putInAlbum(_ asset: PHAsset) async -> Bool {
        guard PHPhotoLibrary.authorizationStatus(for: .readWrite) == .authorized else { return false }
        let options = PHFetchOptions()
        options.predicate = NSPredicate(format: "title = %@", album)
        let found = PHAssetCollection.fetchAssetCollections(with: .album, subtype: .albumRegular, options: options).firstObject
        do {
            try await PHPhotoLibrary.shared().performChanges {
                let change = found.flatMap { PHAssetCollectionChangeRequest(for: $0) }
                    ?? PHAssetCollectionChangeRequest.creationRequestForAssetCollection(withTitle: album)
                change.addAssets([asset] as NSArray)
            }
            return true
        } catch { return false }
    }
}

/// "Save as B-roll" → "Saved in B-roll".
struct BrollSaveButton: View {
    let projectID: String
    @State private var saved = false
    @State private var working = false
    @State private var missing = false

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button {
                guard !saved, !working else { return }
                working = true
                Task {
                    let ok = await BrollSaved.save(project: projectID)
                    working = false; saved = ok; missing = !ok
                }
            } label: {
                HStack(spacing: 5) {
                    if saved { Image(systemName: "checkmark").font(.system(size: 11, weight: .bold)) }
                    Text(L10n.tr(saved ? "Saved in B-roll" : "Save as B-roll")).font(CS.inter(12, .bold)).lineLimit(1).fixedSize()
                }
                .foregroundStyle(saved ? CS.wiSuccess : CS.accent)
                .padding(.horizontal, 12).frame(height: 32)
                .background(CS.wiPage, in: Capsule())
                .overlay(Capsule().stroke(saved ? CS.wiSuccess : CS.accent, lineWidth: 1.5))
            }
            .buttonStyle(.plain).disabled(working)
            .accessibilityIdentifier("saveAsBroll")
            if missing {
                Text(L10n.tr("This video is not in your Photos anymore.")).font(CS.inter(11, .medium)).foregroundStyle(CS.wiSecondary)
            }
        }
        .onAppear { saved = BrollSaved.contains(project: projectID) }
    }
}
