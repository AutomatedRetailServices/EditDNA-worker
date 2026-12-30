import Foundation

// MARK: - Selly Editor works on the iPhone (PO 30 Dec: "lo que sale de free no debe cargar nada")
//
// A video opened with "Edit it your way" stays here: the video, the clips, photos and voices she adds, and every
// edit. Nothing is uploaded and the engine is not used. The Export is made on this iPhone (DeviceExport).
// Only when she asks for something made on the server (Clean up, Week Plan) does that one video go up:
// `LocalFirst.goOnline`.

/// The videos being edited only on this iPhone. Kept in Application Support, so they survive closing CutSell.
enum LocalEdits {
    static let scheme = "phone://"

    struct Record: Codable {
        let projectID: String
        let userID: String
        /// The video she opened (`phone://…`) and its length.
        let uri: String
        let duration: Double
        var draft: JSONValue
    }

    private static var root: URL {
        var url = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("CutSell/LocalEdits", isDirectory: true)
        if !FileManager.default.fileExists(atPath: url.path) {
            try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            var values = URLResourceValues()
            values.isExcludedFromBackup = true      // her videos are in Photos; iCloud backup does not need them twice
            try? url.setResourceValues(values)
        }
        return url
    }

    private static func safe(_ text: String) -> String {
        String(text.unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) || "._-".unicodeScalars.contains($0) })
            .replacingOccurrences(of: "..", with: ".")
    }

    private static func folder(_ projectID: String) -> URL { root.appendingPathComponent(safe(projectID), isDirectory: true) }
    private static func recordURL(_ projectID: String) -> URL { folder(projectID).appendingPathComponent("edit.json") }

    // MARK: Addresses

    static func isPhone(_ uri: String) -> Bool { uri.hasPrefix(scheme) }

    static func uri(_ projectID: String, _ name: String) -> String { "\(scheme)\(safe(projectID))/\(safe(name))" }

    /// "clip_1.mov" of `phone://prj_1/clip_1.mov`.
    static func name(ofURI uri: String) -> String { (uri as NSString).lastPathComponent }

    /// The file behind a `phone://` address (nil when it is another address, or the file is gone).
    static func url(forURI uri: String) -> URL? {
        guard isPhone(uri) else { return nil }
        let parts = uri.dropFirst(scheme.count).split(separator: "/")
        guard parts.count == 2 else { return nil }
        let url = root.appendingPathComponent(safe(String(parts[0])), isDirectory: true).appendingPathComponent(safe(String(parts[1])))
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// Puts a file in the project's folder; returns its address. `move` when the file is only ours.
    static func keep(_ file: URL, projectID: String, name: String, move: Bool = false) -> String? {
        let target = folder(projectID).appendingPathComponent(safe(name))
        do {
            try FileManager.default.createDirectory(at: folder(projectID), withIntermediateDirectories: true)
            try? FileManager.default.removeItem(at: target)
            if move { try FileManager.default.moveItem(at: file, to: target) } else { try FileManager.default.copyItem(at: file, to: target) }
        } catch { return nil }
        let uri = uri(projectID, name)
        OriginalLinks.note(file: target, photosID: OriginalLinks.photosID(forFile: file))
        OriginalLinks.link(uri: uri, file: target)
        return uri
    }

    // MARK: Records

    static func has(_ projectID: String) -> Bool { FileManager.default.fileExists(atPath: recordURL(projectID).path) }

    static func load(_ projectID: String) -> Record? {
        guard let data = try? Data(contentsOf: recordURL(projectID)) else { return nil }
        return try? JSONDecoder().decode(Record.self, from: data)
    }

    @discardableResult
    static func save(_ record: Record) -> Bool {
        guard let data = try? JSONEncoder().encode(record) else { return false }
        do {
            try FileManager.default.createDirectory(at: folder(record.projectID), withIntermediateDirectories: true)
            try data.write(to: recordURL(record.projectID), options: .atomic)
            return true
        } catch { return false }
    }

    /// Every edit is written at once, so closing CutSell loses nothing.
    static func update(_ projectID: String, draft: JSONValue) {
        guard var record = load(projectID) else { return }
        record.draft = draft
        save(record)
    }

    static func remove(_ projectID: String) { try? FileManager.default.removeItem(at: folder(projectID)) }
    static func removeAll() { try? FileManager.default.removeItem(at: root) }

    /// What the editor opens. The file's path is made now: it changes when CutSell is updated.
    static func snapshot(_ projectID: String) -> DraftSnapshot? {
        guard let record = load(projectID), let file = url(forURI: record.uri) else { return nil }
        let fresh = LocalDraft.snapshot(projectID: projectID, userID: record.userID, uri: record.uri, file: file, duration: record.duration)
        return DraftSnapshot(projectID: projectID, userID: record.userID, revision: 0, draft: record.draft, sources: fresh.sources)
    }

    // MARK: Going online

    /// Every `phone://` address inside a draft.
    static func refs(in value: JSONValue) -> Set<String> {
        switch value {
        case .string(let text): return isPhone(text) ? [text] : []
        case .array(let items): return items.reduce(into: []) { $0.formUnion(refs(in: $1)) }
        case .object(let object): return object.values.reduce(into: []) { $0.formUnion(refs(in: $1)) }
        default: return []
        }
    }

    static func replacing(_ map: [String: String], in value: JSONValue) -> JSONValue {
        switch value {
        case .string(let text): return map[text].map(JSONValue.string) ?? value
        case .array(let items): return .array(items.map { replacing(map, in: $0) })
        case .object(let object): return .object(object.mapValues { replacing(map, in: $0) })
        default: return value
        }
    }
}

extension DraftEditorViewModel {
    /// This video lives only on this iPhone: what she adds is kept here, never uploaded.
    var onPhone: Bool { localStage && LocalEdits.has(project.projectID) }
}
