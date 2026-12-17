import SwiftUI

/// 2 Dec (PO, Figma "Sales Mix v6 · Selly mezclando" and "Sales Mix v7 · 8 videos listos"): after "Mix N videos",
/// Selly mixes every combination; each video shows its chain (H2 + B2 + Be1 + C1) in the part colors. When all are
/// made, "Your mixes" lists them; one tap opens that video (one video at a time, with its Hook → Body → Benefit → CTA).
struct MixProgressView: View {
    let mixID: String
    /// "You can leave this screen" / "Save all N to Edits": back to Edits, where the videos are.
    let onLeave: () -> Void

    @EnvironmentObject private var appState: AppState
    @ObservedObject private var center = MixCenter.shared
    @ObservedObject private var assets = DesignAssetStore.shared
    @State private var opened: OpenRoute?
    @State private var showAll = false

    struct OpenRoute: Identifiable { let id: String }

    private var mix: MixSummary? { center.mixes.first { $0.mixID == mixID } }
    private var videos: [MixVideo] { (mix?.videos ?? []).sorted { $0.n < $1.n } }
    private var total: Int { mix?.total ?? videos.count }
    private var readyCount: Int { mix?.ready ?? videos.filter(Self.isReady).count }
    private var done: Bool { total > 0 && readyCount >= total }

    static func isReady(_ video: MixVideo) -> Bool {
        guard let state = video.state else { return false }
        return !Project.processingStates.contains(state) && state != "processing" && state != "failed" && state != "error"
    }

    /// "H2 · B2 · Be1 · C1" → ["H2", "B2", "Be1", "C1"].
    static func chain(_ code: String) -> [String] {
        code.components(separatedBy: "·").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    var body: some View {
        ZStack(alignment: .bottom) {
            Color(fixed: 0xF6F5FC).ignoresSafeArea()
            if done { results } else { mixing }
        }
        .task { await assets.ensure() }
        .fullScreenCover(item: $opened) { route in
            NavigationStack {
                CutProgressView(projectID: route.id, fileName: "", thumbnail: nil,
                                onClose: { opened = nil }, onOpenEdits: { opened = nil; onLeave() })
            }
            .environmentObject(appState)
        }
        .appColorScheme()
    }

    // MARK: Mixing

    private var mixing: some View {
        ScrollView {
            VStack(spacing: 0) {
                header(height: 104) {
                    ZStack {
                        Text(L10n.tr("Sales Mix")).font(CS.inter(18, .heavy)).foregroundStyle(.white)
                        HStack {
                            Button(action: onLeave) { Text("✕").font(CS.inter(20, .bold)).foregroundStyle(.white).frame(width: 36, height: 36) }
                                .accessibilityLabel(L10n.tr("Close"))
                                .accessibilityIdentifier("mixProgressClose")
                            Spacer()
                        }
                        .padding(.leading, 13)
                    }
                    .padding(.top, 54)
                }
                selly.padding(.top, 32)
                Text(L10n.tr("Selly is mixing your videos")).font(CS.inter(22, .heavy)).foregroundStyle(Color(fixed: 0x0A0F21))
                    .multilineTextAlignment(.center).padding(.top, 22)
                Text(L10n.tr("Cleaning each clip and joining every combination."))
                    .font(CS.inter(13, .medium)).foregroundStyle(Color(fixed: 0x6B7385)).multilineTextAlignment(.center)
                    .padding(.top, 6).padding(.horizontal, 20)
                progressBar.padding(.top, 22).padding(.horizontal, 40)
                if let now = videos.first(where: { !Self.isReady($0) }) {
                    nowMixing(now).padding(.top, 20).padding(.horizontal, 20)
                }
                VStack(alignment: .leading, spacing: 11) {
                    Text(L10n.tr("Your \(total) videos")).font(CS.inter(15, .bold)).foregroundStyle(Color(fixed: 0x0A0F21))
                    LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 12), count: 4), spacing: 12) {
                        ForEach(Array(videos.prefix(showAll ? videos.count : 8).enumerated()), id: \.element.id) { index, video in
                            mixingTile(video, isNow: video.id == videos.first(where: { !Self.isReady($0) })?.id)
                        }
                    }
                    if videos.count > 8 && !showAll {
                        Button(L10n.tr("+ \(videos.count - 8) more")) { showAll = true }
                            .font(CS.inter(12, .bold)).foregroundStyle(Color(fixed: 0x6B7385)).frame(maxWidth: .infinity)
                    }
                }
                .padding(.top, 20)
                .padding(.horizontal, 20)
                Text(L10n.tr("You can leave this screen. We’ll let you know when they’re ready."))
                    .font(CS.inter(12, .medium)).foregroundStyle(Color(fixed: 0x6B7385)).multilineTextAlignment(.center)
                    .padding(.horizontal, 30).padding(.top, 14).padding(.bottom, 30)
            }
        }
        .ignoresSafeArea(edges: .top)
        .accessibilityIdentifier("mixProgress")
    }

    private var selly: some View {
        ZStack {
            Color(fixed: 0xFDE7F3)
            // 17 Dec (PO): Selly is the cart now -- its idle loop, never the old robot's Sales Mix video.
            if let url = assets.sellyURL("selly_cart2.mp4") {
                SellyVideo(url: url, loopSeconds: nil).padding(10)
            } else if let url = assets.sellyURL(CartShow.still), let image = UIImage(contentsOfFile: url.path) {
                Image(uiImage: image).resizable().scaledToFit().padding(14)
            }
        }
        .frame(width: 160, height: 160)
        .clipShape(RoundedRectangle(cornerRadius: 40, style: .continuous))
        .accessibilityHidden(true)
    }

    private var progressBar: some View {
        let fraction = total == 0 ? 0 : Double(readyCount) / Double(total)
        let left = max(0, total - readyCount)
        return VStack(spacing: 8) {
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color(fixed: 0xDCE4FA))
                    Capsule().fill(LinearGradient(colors: [Color(fixed: 0x1B46FA), Color(fixed: 0x2E7AFF)], startPoint: .leading, endPoint: .trailing))
                        .frame(width: max(10, geo.size.width * fraction))
                }
            }
            .frame(height: 10)
            .animation(.easeOut(duration: 0.4), value: fraction)
            HStack {
                Text(L10n.tr("\(readyCount) of \(total) ready")).font(CS.inter(13, .bold)).foregroundStyle(Color(fixed: 0x1B46FA))
                    .accessibilityIdentifier("mixProgressCount")
                Spacer()
                // About 20 s per video still to make (Sales Mix videos are made a few at a time).
                Text(L10n.tr("~\(max(1, Int((Double(left) * 20 / 60).rounded(.up)))) min left"))
                    .font(CS.inter(13, .medium)).foregroundStyle(Color(fixed: 0x6B7385))
            }
        }
    }

    private func nowMixing(_ video: MixVideo) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(L10n.tr("NOW MIXING · VIDEO \(video.n)")).font(CS.inter(11, .heavy)).foregroundStyle(Color(fixed: 0x1B46FA))
            HStack(spacing: 0) {
                ForEach(Array(Self.chain(video.code).enumerated()), id: \.offset) { index, part in
                    if index > 0 {
                        Text("+").font(CS.inter(14, .bold)).foregroundStyle(Color(fixed: 0x9AA0AE)).frame(width: 22)
                    }
                    Text(part).font(CS.inter(12, .bold)).foregroundStyle(.white)
                        .frame(width: 56, height: 26)
                        .background(MixSetupView.partColor(index).main, in: Capsule())
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).stroke(Color(fixed: 0xE8E8F0), lineWidth: 1))
    }

    private func mixingTile(_ video: MixVideo, isNow: Bool) -> some View {
        let shape = RoundedRectangle(cornerRadius: 14, style: .continuous)
        return Group {
            if Self.isReady(video) {
                LinearGradient(colors: [Color(fixed: 0x2E7AFF), Color(fixed: 0x5B8DFF)], startPoint: .topLeading, endPoint: .bottomTrailing)
                    .clipShape(shape)
                    .overlay(alignment: .topTrailing) {
                        Text("✓").font(CS.inter(11, .bold)).foregroundStyle(.white)
                            .frame(width: 20, height: 20)
                            .background(Color(fixed: 0x1B46FA), in: Circle())
                            .overlay(Circle().stroke(Color.white, lineWidth: 1.5))
                            .padding(6)
                    }
            } else if isNow {
                Color(fixed: 0xEEF2FF).clipShape(shape)
                    .overlay(shape.stroke(LinearGradient(colors: [Color(fixed: 0x1B46FA), Color(fixed: 0x2E7AFF)], startPoint: .topLeading, endPoint: .bottomTrailing), lineWidth: 2))
                    .overlay { Text(L10n.tr("Mixing…")).font(CS.inter(11, .bold)).foregroundStyle(Color(fixed: 0x1B46FA)) }
            } else {
                Color(fixed: 0xF6F5FC).clipShape(shape)
                    .overlay(shape.stroke(Color(fixed: 0xC9CBD8), style: StrokeStyle(lineWidth: 1, dash: [4, 3])))
            }
        }
        .aspectRatio(78.0 / 104.0, contentMode: .fit)
        .accessibilityLabel(L10n.tr("Video \(video.n)"))
    }

    // MARK: Results

    private var results: some View {
        ZStack(alignment: .bottom) {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    header(height: 150) {
                        VStack(alignment: .leading, spacing: 0) {
                            ZStack {
                                Text(L10n.tr("Your mixes")).font(CS.inter(18, .heavy)).foregroundStyle(.white)
                                HStack {
                                    Button(action: onLeave) { Text("‹").font(CS.inter(26, .bold)).foregroundStyle(.white).frame(width: 36, height: 36) }
                                        .accessibilityLabel(L10n.tr("Back"))
                                        .accessibilityIdentifier("mixResultsBack")
                                    Spacer()
                                }
                                .padding(.leading, 10)
                            }
                            .padding(.top, 52)
                            Text(L10n.tr("\(total) videos ready")).font(CS.inter(22, .heavy)).foregroundStyle(.white)
                                .padding(.top, 6).padding(.horizontal, 20)
                            Text(L10n.tr("Each one is a different mix. Tap one to edit it."))
                                .font(CS.inter(12, .medium)).foregroundStyle(Color(fixed: 0xE3EAFF))
                                .padding(.top, 2).padding(.horizontal, 20).padding(.bottom, 12)
                        }
                    }
                    LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 11), count: 3), spacing: 18) {
                        ForEach(videos.prefix(showAll ? videos.count : 6)) { video in resultTile(video) }
                    }
                    .padding(.horizontal, 20)
                    .padding(.top, 16)
                    if videos.count > 6 && !showAll {
                        Button(L10n.tr("+ \(videos.count - 6) more")) { showAll = true }
                            .font(CS.inter(12, .bold)).foregroundStyle(Color(fixed: 0x6B7385))
                            .frame(maxWidth: .infinity).padding(.top, 20)
                            .accessibilityIdentifier("mixResultsMore")
                    }
                }
                .padding(.bottom, 130)
            }
            .ignoresSafeArea(edges: .top)
            VStack {
                Button(action: onLeave) {
                    Text(L10n.tr("Save all \(total) to Edits")).font(CS.inter(14, .heavy)).foregroundStyle(.white)
                        .frame(maxWidth: .infinity).frame(height: 50)
                        .background(Capsule().fill(LinearGradient(colors: [Color(fixed: 0x1B46FA), Color(fixed: 0x2E7AFF)], startPoint: .leading, endPoint: .trailing)))
                }
                .padding(.horizontal, 20)
                .padding(.top, 36)
                .padding(.bottom, 8)
                .accessibilityIdentifier("mixSaveAll")
            }
            .background(Color.white.ignoresSafeArea(edges: .bottom))
        }
        .accessibilityIdentifier("mixResults")
    }

    private func resultTile(_ video: MixVideo) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Button { opened = OpenRoute(id: video.projectID) } label: {
                LinearGradient(colors: [Color(fixed: 0x2E7AFF), Color(fixed: 0x5B8DFF)], startPoint: .topLeading, endPoint: .bottomTrailing)
                    .aspectRatio(106.0 / 188.0, contentMode: .fit)
                    .overlay { Image(systemName: "play.fill").font(.system(size: 22)).foregroundStyle(.white) }
                    .overlay(alignment: .topLeading) {
                        if let seconds = video.durationSec {
                            Text(ProductDetailView.length(seconds)).font(CS.inter(10, .bold)).foregroundStyle(.white).padding(10)
                        }
                    }
                    .overlay(alignment: .bottom) {
                        Capsule().fill(Color.white).frame(height: 4).padding(.horizontal, 10).padding(.bottom, 10)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            }
            .buttonStyle(BubblePress())
            .accessibilityLabel(L10n.tr("Video \(video.n)"))
            .accessibilityIdentifier("mixVideo_\(video.n)")
            HStack(spacing: 3) {
                ForEach(Array(Self.chain(video.code).enumerated()), id: \.offset) { index, part in
                    Text(part).font(CS.inter(8, .heavy)).foregroundStyle(.white).lineLimit(1).minimumScaleFactor(0.7)
                        .frame(width: 24, height: 18)
                        .background(MixSetupView.partColor(index).main, in: Capsule())
                }
            }
        }
    }

    private func header<Content: View>(height: CGFloat, @ViewBuilder content: () -> Content) -> some View {
        content()
            .frame(maxWidth: .infinity, minHeight: height, alignment: .topLeading)
            .background(LinearGradient(colors: [Color(fixed: 0x1B46FA), Color(fixed: 0x2E7AFF)], startPoint: .topLeading, endPoint: .bottomTrailing)
                .clipShape(UnevenRoundedRectangle(bottomLeadingRadius: 36, bottomTrailingRadius: 36)))
    }
}
