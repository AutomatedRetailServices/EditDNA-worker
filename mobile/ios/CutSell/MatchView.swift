import SwiftUI

/// Match tab (PO 2 Dec, Figma "📱 Diseño nuevo · 2 dic" §11): paste a link to a video you like and Selly copies
/// its editing style (captions, cuts, zooms, music, pace) onto your own video. The engine part is not built
/// yet, so the tab says what it will do and that it is coming soon. No upload, no network call here.
struct MatchComingSoonView: View {
    let selectTab: (MainTab) -> Void

    var body: some View {
        ZStack {
            CS.wiPage.ignoresSafeArea()
            VStack(spacing: 18) {
                Spacer()
                ZStack {
                    Circle().fill(CS.accentSoft).frame(width: 120, height: 120)
                    Image("WITabMatch")
                        .renderingMode(.template).resizable().interpolation(.high)
                        .frame(width: 56, height: 56)
                        .foregroundStyle(CS.accent)
                }
                .accessibilityHidden(true)
                Text(verbatim: "Match")
                    .font(CS.jakarta(30, .heavy)).foregroundStyle(CS.wiInk)
                Text(L10n.tr("Paste a link to a video you love. Selly copies its editing style and makes the same edit with your video."))
                    .font(CS.inter(15, .medium)).foregroundStyle(CS.wiSecondary)
                    .multilineTextAlignment(.center).padding(.horizontal, 36)
                Text(L10n.tr("Coming soon"))
                    .font(CS.inter(13, .bold)).foregroundStyle(CS.accent)
                    .padding(.horizontal, 14).padding(.vertical, 6)
                    .background(CS.accentSoft, in: Capsule())
                    .accessibilityIdentifier("matchComingSoon")
                Spacer()
                Spacer()
            }
        }
        .safeAreaInset(edge: .bottom) { CSTabBar(current: .match, select: selectTab) }
    }
}

/// Launch screen (PO 2 Dec, option B; Figma "Arranque v2 · opción B"): the logo's cart rushes in from the left
/// with speed lines, brakes with a small bounce on top of "CutSell.ai", then three loading dots pulse in the
/// brand blues (#1B46FA, #1F5BFB, #2E7BFF). Reduce Motion: the cart is simply there.
struct SplashCartView: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var arrived = false
    @State private var braked = false
    @State private var dots = false

    var body: some View {
        ZStack {
            LinearGradient(colors: [Color(fixed: 0xE3EAFF), Color(fixed: 0xFBFBFE)], startPoint: .top, endPoint: .bottom)   // 7 Dec: blue, starts on the launch colour
                .ignoresSafeArea()
            VStack(spacing: 14) {
                ZStack {
                    if !braked && !reduceMotion {
                        VStack(alignment: .trailing, spacing: 12) {
                            ForEach([110.0, 160.0, 135.0, 90.0], id: \.self) { w in
                                Capsule().fill(Color(fixed: 0x2E7AFF, opacity: arrived ? 0 : 0.7)).frame(width: w, height: 6)
                            }
                        }
                        .offset(x: arrived ? -150 : -260)
                    }
                    Image("SplashCart")
                        .resizable().interpolation(.high).scaledToFit()
                        .frame(width: 150)   // 3 Dec: the new cart is about square (150 x 151)
                        .rotationEffect(.degrees(braked || reduceMotion ? 0 : -8), anchor: .bottom)
                        .offset(x: arrived || reduceMotion ? 0 : -420)
                }
                .frame(height: 156)
                Image("SplashWord")
                    .resizable().interpolation(.high).scaledToFit()
                    .frame(width: 236)
                HStack(spacing: 10) {
                    ForEach(Array([0x1B46FA, 0x1F5BFB, 0x2E7BFF].enumerated()), id: \.offset) { i, hex in
                        Circle().fill(Color(fixed: UInt32(hex))).frame(width: 9, height: 9)
                            .scaleEffect(dots ? 1.35 : 0.85)
                            .animation(reduceMotion ? nil : .easeInOut(duration: 0.45).repeatForever().delay(Double(i) * 0.15), value: dots)
                    }
                }
                .padding(.top, 10)
                .opacity(arrived || reduceMotion ? 1 : 0)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(L10n.tr("CutSell.ai is loading"))
        .onAppear {
            guard !reduceMotion else { dots = true; return }
            withAnimation(.easeOut(duration: 0.55)) { arrived = true }
            withAnimation(.spring(response: 0.35, dampingFraction: 0.45).delay(0.5)) { braked = true }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.7) { dots = true }
        }
    }
}
