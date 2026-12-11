import SwiftUI

/// Where the new-chat cat sits on screen, so the launch cat can sit on exactly the same spot.
/// The splash then only has to fade: the cat underneath is already there, same size, same place.
@MainActor @Observable
final class SplashAnchor {
    var catFrame: CGRect?
    var isActive = true
}

/// The launch, as Instagram does it: the mark, and who it's from at the bottom.
/// The system launch screen is just the background; the cat turns in from nothing with its
/// credit line, smiles, and the splash fades into a new chat whose cat is in the very same spot.
struct SplashView: View {
    static let catSize: CGFloat = 112

    /// Off while the app is in the background: just the plain screen, so reopening starts here
    /// and the animation plays once it's in front again.
    var playing = true

    @Environment(SplashAnchor.self) private var anchor
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var followsAnchor = false
    @State private var shown = false
    @State private var hops = 0

    var body: some View {
        GeometryReader { geometry in
            let origin = geometry.frame(in: .global).origin
            let anchored = anchor.catFrame.map { CGPoint(x: $0.midX - origin.x, y: $0.midY - origin.y) }
            // On the new chat's cat from the first frame it is laid out, so the cat never travels:
            // on the iPhone Duo that spot is beside the vertical bar, or right of the sidebar.
            let center = anchored ?? Self.launchCenter(in: geometry.size)
            ZStack {
                UzuCat(mood: .hello, size: Self.catSize)
                    // Turns in: a little small and tipped, settling on a soft spring. Never from
                    // scale 0, so it always has a shape.
                    // The Mac cat's happy hello: a small hop as it smiles, landing with a little squash.
                    .catHop(trigger: hops)
                    .scaleEffect(shown ? 1 : 0.86)
                    .rotationEffect(.degrees(shown ? 0 : -3))
                    .animation(.spring(duration: 0.7, bounce: 0.3), value: shown)
                    .opacity(shown ? 1 : 0)
                    .animation(.easeOut(duration: 0.35), value: shown)
                    .position(center)

                // Who it's from, centred under the cat rather than the screen.
                VStack(spacing: 6) {
                    Text("uzu")
                        .font(.title3.weight(.semibold))
                        .foregroundStyle(Color.textPrimary)
                    Text("by Mirai Labs")
                        .font(.body)
                        .foregroundStyle(Color.textMuted)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
                .padding(.bottom, 56)
                .safeAreaPadding(.bottom)
                .offset(x: center.x - geometry.size.width / 2)
                // Arrives with the cat, not after it.
                .opacity(shown ? 1 : 0)
                .animation(.easeOut(duration: 0.35), value: shown)
            }
            // While the new chat lays itself out the cat is still fading in: it snaps to the
            // final spot. After that, a move (a fold, a rotation) glides.
            .animation(followsAnchor ? .smooth(duration: 0.3) : nil, value: center)
        }
        .task(id: playing) {
            guard playing else { return }
            // Reduced motion: no entrance at all, the cat is simply there.
            if reduceMotion {
                var instant = Transaction()
                instant.disablesAnimations = true
                withTransaction(instant) { shown = true }
            } else {
                shown = true
            }
            // Hops as it lands, with the smile (UzuCat .hello, from 0.25 s): no pause first.
            try? await Task.sleep(for: .seconds(0.2))
            if !reduceMotion { hops += 1 }
            try? await Task.sleep(for: .seconds(0.3))
            followsAnchor = true
        }
        .background(Color.surface)
        .ignoresSafeArea()
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("uzu by Mirai Labs")
    }

    /// How far above the screen's centre the new-chat cat sits on a Face ID iPhone (measured on a
    /// 17 Pro): where the cat appears before the new chat has been laid out.
    static let launchLift: CGFloat = 41

    static func launchCenter(in size: CGSize) -> CGPoint {
        CGPoint(x: size.width / 2, y: size.height / 2 - launchLift)
    }
}

