import SwiftUI

@MainActor @Observable
final class SplashAnchor {
    var catFrame: CGRect?
    var isActive = true
}

struct SplashView: View {
    static let catSize: CGFloat = 112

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
            let center = anchored ?? Self.launchCenter(in: geometry.size)
            ZStack {
                UzuCat(mood: .hello, size: Self.catSize)
                    .catHop(trigger: hops)
                    .scaleEffect(shown ? 1 : 0.86)
                    .rotationEffect(.degrees(shown ? 0 : -3))
                    .animation(.spring(duration: 0.7, bounce: 0.3), value: shown)
                    .opacity(shown ? 1 : 0)
                    .animation(.easeOut(duration: 0.35), value: shown)
                    .position(center)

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
                .opacity(shown ? 1 : 0)
                .animation(.easeOut(duration: 0.35), value: shown)
            }
            .animation(followsAnchor ? .smooth(duration: 0.3) : nil, value: center)
        }
        .task(id: playing) {
            guard playing else { return }
            if reduceMotion {
                var instant = Transaction()
                instant.disablesAnimations = true
                withTransaction(instant) { shown = true }
            } else {
                shown = true
            }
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

    static let launchLift: CGFloat = 41

    static func launchCenter(in size: CGSize) -> CGPoint {
        CGPoint(x: size.width / 2, y: size.height / 2 - launchLift)
    }
}

