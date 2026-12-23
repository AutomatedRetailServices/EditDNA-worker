import Foundation

/// Clon in layers (PO 4 Dec 2026): the layer files made for one finished Clon video, kept until it is sent.
/// Keyed by the finished video's file, so the Record path (product sheet → submit) needs no new route.
@MainActor
final class CloneLayersStore {
    static let shared = CloneLayersStore()
    private var byVideo: [String: CloneLayers.Output] = [:]

    func put(_ output: CloneLayers.Output, for video: URL) { byVideo[video.path] = output }
    func take(for video: URL) -> CloneLayers.Output? { byVideo.removeValue(forKey: video.path) }
    func peek(for video: URL) -> CloneLayers.Output? { byVideo[video.path] }
}

extension ServerCapabilities {
    private static var cloneCached: (value: Bool, at: Date)?

    /// The server can make a Clon project with one line per clone (`POST /v1/clones/jobs`).
    static func cloneLayers() async -> Bool {
        if UserDefaults.standard.bool(forKey: "cutsell.cloneLayers.off") { return false }
        if let cloneCached, Date().timeIntervalSince(cloneCached.at) < 600 { return cloneCached.value }
        struct Answer: Decodable { let clone_layers: Bool? }
        let value: Bool
        do {
            let answer: Answer = try await APIClient.shared.request("/v1/capabilities", timeout: 6)
            value = answer.clone_layers == true
        } catch {
            value = false
        }
        cloneCached = (value, Date())
        CutSellDiagnostics.log("server_capabilities", ["clone_layers": value ? "yes" : "no"])
        return value
    }
}

extension CutSubmitter {
    struct CloneFileBody: Encodable {
        let uri: String
        let original_name: String
        let duration_sec: Double
    }

    struct CloneJobBody: Encodable {
        let project_id: String
        let user_id: String
        let background: CloneFileBody
        let clones: [CloneFileBody]
        /// Green screen v3 (8 Dec): false = no captions, nothing heard on the server (free).
        var captions = true
    }

    /// Sends a Clon video as layers: project → background + each clone uploaded → `/v1/clones/jobs`.
    /// Nothing is cut; in Edit the background is the video and each clone is its own line.
    func submitClone(_ layers: CloneLayers.Output, duration: Double, title: String?, appState: AppState,
                     captions: Bool = true, greenScreenProject: Bool = true) async throws -> String {
        guard let session = appState.session else { throw UploadFlowError.notSignedIn }
        guard await AIConsentCenter.shared.ensure() else { throw AIConsentError.declined }
        isSubmittingClone(true)
        let backgroundTime = BackgroundTime()
        backgroundTime.begin()
        defer { isSubmittingClone(false); backgroundTime.end() }
        stage("Creating your project")
        let cleanTitle = title?.trimmingCharacters(in: .whitespacesAndNewlines)
        let project = try await Retry.run("project", onRetry: { [weak self] _, error in self?.retried(Retry.short(error)) }) {
            try await appState.createProject(title: (cleanTitle?.isEmpty ?? true) ? nil : cleanTitle)
        }
        let projectID = project.projectID
        ActiveUploads.shared.insert(projectID)
        defer { ActiveUploads.shared.remove(projectID) }
        PromotingChoice.place(projectID: projectID, pick: promoting, session: session)
        GreenScreenChoice.place(projectID: projectID, pick: greenScreen)
        if !captions, greenScreenProject { GreenScreenChoice.markProject(projectID) }   // green screen v3: straight to Edit
        markCloneProject(projectID)

        let files = [layers.background] + layers.clones
        var uris: [String] = []
        for (index, file) in files.enumerated() {
            let title = index == 0 ? "Uploading your video" : "Uploading clone \(index) of \(layers.clones.count)"
            stage(title, 0)
            let base = Double(index) / Double(files.count)
            let result = try await MultipartUploadManager.shared.upload(
                fileURL: file, projectID: projectID, session: session, contentType: "video/quicktime",
                onRetry: { [weak self] error in Task { @MainActor in self?.retried(error) } },
                onPartsUploaded: {}, clipOrder: index,
                progress: { [weak self] part in
                    Task { @MainActor in
                        self?.touch()
                        self?.stage(title, part)
                        self?.setCloneProgress(base + part / Double(files.count))
                    }
                })
            // The editor plays these from the phone (no download).
            await SourceVideoCache.shared.store(fileURL: file, uri: result.sourceURI)
            uris.append(result.sourceURI)
        }
        stage("Starting your cut")
        let body = CloneJobBody(
            project_id: projectID, user_id: session.userID,
            background: CloneFileBody(uri: uris[0], original_name: captions ? "Clon video" : (greenScreenProject ? "Green screen video" : "My video"),
                                      duration_sec: duration),
            clones: uris.dropFirst().map { CloneFileBody(uri: $0, original_name: "Clone", duration_sec: duration) },
            captions: captions)
        struct Answer: Decodable { let job_id: String }
        let answer: Answer = try await Retry.run("start clone", onRetry: { [weak self] _, error in
            self?.retried(Retry.short(error))
        }) {
            try await APIClient.shared.request("/v1/clones/jobs", method: "POST", body: body, timeout: 30)
        }
        CutSellDiagnostics.log("clone_layers_submitted", ["job_id": answer.job_id, "clones": "\(layers.clones.count)"])
        for file in files { await MultipartUploadManager.shared.finished(fileURL: file, projectID: projectID) }
        setCloneProgress(1)
        try? await appState.refreshProjects()
        return projectID
    }
}
