import SwiftUI

// The pieces Plan, Batch and Single video share (PO 27 Dec 2026): the white pop-up over the dimmed screen, two square cards
// side by side, a video's picture, chips and the back bar.

enum PlanLook {
    static let ink = Color(fixed: 0x0B1020), soft = Color(fixed: 0x5B6478), blue = Color(fixed: 0x1B46FA)
    static let sky = Color(fixed: 0xE8EEFF), page = Color(fixed: 0xF7F8FC), line = Color(fixed: 0xEBEEF5), quiet = Color(fixed: 0xF1F4FA)
    static let gradient = LinearGradient(colors: [Color(fixed: 0x2F66FF), Color(fixed: 0x1B46FA)], startPoint: .top, endPoint: .bottom)
}

extension View {
    /// A white pop-up over this screen (the bar too). `content` gets the tallest it can be.
    func planPop<Content: View>(isPresented: Bool, onClose: @escaping () -> Void,
                                @ViewBuilder content: @escaping (CGFloat) -> Content) -> some View {
        overlay {
            GeometryReader { geo in
                let height = geo.size.height + geo.safeAreaInsets.top + geo.safeAreaInsets.bottom
                PlanPopHost(isPresented: isPresented, onClose: onClose) { content(geo.size.height - 90) }
                    .frame(width: geo.size.width, height: height)
                    .ignoresSafeArea()
            }
        }
    }

    /// White card of this family.
    func planCard(_ radius: CGFloat = 24) -> some View {
        background {
            RoundedRectangle(cornerRadius: radius, style: .continuous).fill(.white)
                .shadow(color: Color(fixed: 0x0D1433, opacity: 0.06), radius: 8, y: 5)
        }
        .overlay(RoundedRectangle(cornerRadius: radius, style: .continuous).stroke(PlanLook.line, lineWidth: 1))
    }
}

struct PlanPopHost<Content: View>: View {
    let isPresented: Bool
    let onClose: () -> Void
    @ViewBuilder let content: () -> Content
    @State private var drag: CGFloat = 0

    var body: some View {
        ZStack(alignment: .bottom) {
            if isPresented {
                Color(fixed: 0x0B1020, opacity: 0.6)
                    .onTapGesture(perform: onClose)
                    .transition(.opacity)
                    .accessibilityLabel(L10n.tr("Close")).accessibilityAddTraits(.isButton)
                VStack(spacing: 0) {
                    Capsule().fill(Color(fixed: 0xD5DAE6)).frame(width: 40, height: 5)
                        .frame(maxWidth: .infinity).frame(height: 26).contentShape(Rectangle())
                        .gesture(DragGesture().onChanged { drag = max(0, $0.translation.height) }.onEnded { value in
                            if value.translation.height > 80 || value.predictedEndTranslation.height > 200 { onClose() }
                            else { withAnimation(.spring(response: 0.3)) { drag = 0 } }
                        })
                    content()
                }
                .padding(.horizontal, 16).padding(.bottom, 20)
                .background(.white, in: RoundedRectangle(cornerRadius: 38, style: .continuous))
                .padding(.horizontal, 10).padding(.bottom, 10)
                .offset(y: drag)
                .transition(.move(edge: .bottom))
                .accessibilityElement(children: .contain)
                .accessibilityAddTraits(.isModal)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
        .animation(.spring(response: 0.4, dampingFraction: 0.88), value: isPresented)
        .onChange(of: isPresented) { _, open in if open { drag = 0 } }
        .environment(\.colorScheme, .light)
    }
}

/// The title of a pop-up.
struct PlanPopTitle: View {
    let title: String
    var note: String? = nil
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(L10n.tr(title)).font(CS.jakarta(24, .heavy)).tracking(-0.4).foregroundStyle(PlanLook.ink)
                .lineLimit(1).minimumScaleFactor(0.7)
            if let note {
                Text(L10n.tr(note)).font(CS.jakarta(14, .medium)).foregroundStyle(PlanLook.soft)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 6).padding(.bottom, 14)
    }
}

/// A square choice: the 3D icon on its tile, the name and one line. Always two, side by side.
struct PlanSquare: View {
    let asset: String
    let tile: [Color]
    let title: String
    let line: String
    let id: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(spacing: 0) {
                LinearGradient(colors: tile, startPoint: .top, endPoint: .bottom)
                    .frame(maxWidth: .infinity).frame(height: 132)
                    .overlay { NewVideoIcon(asset: asset).frame(width: 118, height: 118) }
                    .clipShape(RoundedRectangle(cornerRadius: 21, style: .continuous))
                Text(L10n.tr(title)).font(CS.jakarta(17, .bold)).foregroundStyle(PlanLook.ink)
                    .lineLimit(1).minimumScaleFactor(0.7).padding(.top, 11)
                Text(L10n.tr(line)).font(CS.jakarta(13, .medium)).foregroundStyle(PlanLook.soft)
                    .multilineTextAlignment(.center).lineLimit(2).minimumScaleFactor(0.85).padding(.top, 3)
            }
            .padding(8).padding(.bottom, 8)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .planCard(28)
            .contentShape(Rectangle())
        }
        .buttonStyle(BubblePress())
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier(id)
    }
}

/// Single video · Batch.
struct PlanMakeSquares: View {
    let onPick: (NewVideoKind) -> Void
    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            ForEach(NewVideoKind.batch) { kind in
                PlanSquare(asset: kind.animation, tile: kind.tile, title: kind.batchTitle, line: kind.batchPhrase,
                           id: "plan_\(kind.rawValue)") { onPick(kind) }
            }
        }
        .fixedSize(horizontal: false, vertical: true)
    }
}

/// A video's picture in Plan.
struct PlanThumb: View {
    let projectID: String
    var radius: CGFloat = 14
    @EnvironmentObject private var appState: AppState
    @ObservedObject private var thumbnails = ThumbnailStore.shared

    var body: some View {
        Color(fixed: 0xE3E8F2)
            .overlay { if let image = thumbnails.image(for: projectID) { Image(uiImage: image).resizable().scaledToFill() } }
            .clipShape(RoundedRectangle(cornerRadius: radius, style: .continuous))
            .task(id: projectID) {
                if let project = appState.projects.first(where: { $0.projectID == projectID }) {
                    await thumbnails.load(project: project, session: appState.session)
                }
            }
    }
}

/// One of several values (a time, a network): blue when chosen.
struct PlanChoice: View {
    let title: String
    let on: Bool
    let id: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            Text(L10n.tr(title)).font(CS.jakarta(14, .bold)).lineLimit(1).minimumScaleFactor(0.7)
                .foregroundStyle(on ? .white : PlanLook.ink)
                .padding(.horizontal, 4).frame(maxWidth: .infinity).frame(height: 44)
                .background(on ? PlanLook.blue : PlanLook.quiet, in: Capsule())
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(on ? .isSelected : [])
        .accessibilityIdentifier(id)
    }
}

/// Seven days; the chosen one in blue.
struct PlanDayChoices: View {
    let days: [String]
    @Binding var day: String
    var body: some View {
        HStack(spacing: 6) {
            ForEach(days, id: \.self) { value in
                let on = value == day
                Button { day = value } label: {
                    VStack(spacing: 2) {
                        Text(verbatim: PlanDay.weekdayName(value)).font(CS.jakarta(11.5, .semibold)).opacity(0.75)
                        Text(verbatim: "\(Int(value.suffix(2)) ?? 0)").font(CS.jakarta(17, .heavy))
                    }
                    .lineLimit(1).minimumScaleFactor(0.7)
                    .foregroundStyle(on ? .white : PlanLook.ink)
                    .frame(maxWidth: .infinity).frame(height: 58)
                    .background(on ? PlanLook.blue : PlanLook.quiet, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(on ? .isSelected : [])
                .accessibilityIdentifier("popDay_\(value)")
            }
        }
    }
}

/// The usual times and "Other" (the clock).
struct PlanTimeChoices: View {
    @Binding var time: String
    @State private var picking = false
    var body: some View {
        HStack(spacing: 7) {
            ForEach(PlanRules.usual, id: \.self) { value in
                PlanChoice(title: PlanDay.clock(value), on: value == time, id: "popTime_\(value)") { time = value }
            }
            let other = !PlanRules.usual.contains(time)
            PlanChoice(title: other ? PlanDay.clock(time) : "Other", on: other, id: "popTimeOther") { picking = true }
        }
        .sheet(isPresented: $picking) {
            TimePickerSheet(time: time, title: "Other time") { time = $0 }
                .presentationDetents([.height(330)])
                .presentationBackground(CS.wiPage)
        }
    }
}

struct PlanLabel: View {
    let text: String
    var body: some View {
        Text(L10n.tr(text)).font(CS.jakarta(14, .bold)).foregroundStyle(PlanLook.ink)
            .frame(maxWidth: .infinity, alignment: .leading).padding(.leading, 6)
    }
}

/// Picture, name and when, on top of a video's pop-up.
struct PlanPopVideo: View {
    let projectID: String
    let title: String
    let line: String
    var body: some View {
        HStack(spacing: 14) {
            PlanThumb(projectID: projectID, radius: 16).frame(width: 60, height: 80)
            VStack(alignment: .leading, spacing: 4) {
                Text(verbatim: title).font(CS.jakarta(21, .heavy)).tracking(-0.3).foregroundStyle(PlanLook.ink).lineLimit(2).minimumScaleFactor(0.8)
                Text(verbatim: line).font(CS.jakarta(14, .medium)).foregroundStyle(PlanLook.soft).lineLimit(1).minimumScaleFactor(0.8)
                    .accessibilityIdentifier("popVideoWhen")
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 6)
    }
}

/// The blue button of a pop-up, with its wait.
struct PlanPopButton: View {
    let title: String
    var enabled = true
    var working = false
    let id: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            ZStack {
                if working { ProgressView().tint(.white) } else {
                    Text(L10n.tr(title)).font(CS.jakarta(17, .bold)).lineLimit(1).minimumScaleFactor(0.7)
                }
            }
            .foregroundStyle(enabled ? .white : Color(fixed: 0x8B93A5))
            .padding(.horizontal, 12).frame(maxWidth: .infinity).frame(height: 58)
            .background { if enabled { Capsule().fill(PlanLook.gradient) } else { Capsule().fill(Color(fixed: 0xDDE3F0)) } }
            .shadow(color: Color(fixed: 0x1B46FA, opacity: enabled ? 0.22 : 0), radius: 9, y: 7)
            .contentShape(Capsule())
        }
        .buttonStyle(BubblePress())
        .disabled(!enabled || working)
        .accessibilityIdentifier(id)
    }
}

struct PlanError: View {
    let text: String?
    var body: some View {
        if let text {
            Text(L10n.tr(text)).font(CS.jakarta(13, .semibold)).foregroundStyle(CS.wiError)
                .multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity).padding(.top, 10)
                .accessibilityIdentifier("popError")
        }
    }
}

/// Back in its white circle, the screen's name, and what goes on the right.
struct PlanTopBar<Trailing: View>: View {
    let title: String
    let onBack: () -> Void
    @ViewBuilder let trailing: () -> Trailing
    var body: some View {
        HStack(spacing: 14) {
            Button(action: onBack) {
                Image(systemName: "chevron.left").font(.system(size: 17, weight: .bold)).foregroundStyle(PlanLook.ink)
                    .frame(width: 44, height: 44)
                    .background(Circle().fill(.white).shadow(color: Color(fixed: 0x0D1433, opacity: 0.1), radius: 6, y: 4))
            }
            .buttonStyle(.plain)
            .accessibilityLabel(L10n.tr("Back")).accessibilityIdentifier("planBack")
            Text(L10n.tr(title)).font(CS.jakarta(24, .heavy)).tracking(-0.5).foregroundStyle(PlanLook.ink)
                .lineLimit(1).minimumScaleFactor(0.7)
                .accessibilityIdentifier("planBarTitle")
            Spacer(minLength: 8)
            trailing()
        }
        .padding(.horizontal, 20).padding(.top, 8)
    }
}
