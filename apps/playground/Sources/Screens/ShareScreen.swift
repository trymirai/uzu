import SwiftUI

/// Tell a friend: the cat runs through its moods from the design system, and one button shares
/// the link. Tapping the cat moves it on to the next mood.
struct ShareScreen: View {
    /// Where the link goes. Swap in the App Store page once uzu is listed.
    static let link = URL(string: "https://trymirai.com")!

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var step = 0
    @State private var copied = false
    @State private var hops = 0

    /// Hello, the happy v-eyes, the iPhone it lives in, then a plain blink, and round again.
    private static let moods: [(mood: UzuCat.Mood, seconds: Double)] = [
        (.hello, 1.6), (.happy, 1.4), (.onDevice, 3.0), (.idle, 2.0),
    ]

    private var mood: UzuCat.Mood {
        reduceMotion ? .happy : Self.moods[step % Self.moods.count].mood
    }

    var body: some View {
        VStack(spacing: 0) {
            Spacer()
            Button { step += 1 } label: {
                UzuCat(mood: mood, size: 128)
                    .catHop(trigger: hops, height: 16)
                    .frame(width: 160, height: 150)
                    .contentShape(.rect)
            }
            .buttonStyle(.pressable)
            .sensoryFeedback(.selection, trigger: step)
            .accessibilityHidden(true)

            VStack(spacing: 8) {
                Text("Share uzu")
                    .font(.title.weight(.semibold))
                    .foregroundStyle(Color.textPrimary)
                // Two lines, broken where the sense breaks.
                Text("Private AI that runs on your iPhone.\nNothing you type leaves it.")
                    .font(.body)
                    .foregroundStyle(Color.textMuted)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(.top, 4)
            .padding(.horizontal, 24)

            Spacer()
            Spacer()

            VStack(spacing: 12) {
                ShareLink(
                    item: Self.link,
                    subject: Text("uzu"),
                    message: Text("Try uzu: private AI that runs on your iPhone.")
                ) {
                    PrimaryGlassLabel(title: "Share uzu", icon: .share, height: 52, width: 280)
                }
                .buttonStyle(.plain)

                Button { copy() } label: {
                    GlassLabel(title: copied ? "Link copied" : "Copy link", height: 52, width: 280)
                        .contentTransition(.opacity)
                }
                .buttonStyle(.plain)
                .sensoryFeedback(.success, trigger: copied) { _, new in new }
            }
            .padding(.bottom, 16)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.surface)
        .navigationTitle("")
        #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
        #endif
        .task(id: step) {
            guard !reduceMotion else { return }
            // Hops when it turns happy.
            if mood == .happy { hops += 1 }
            try? await Task.sleep(for: .seconds(Self.moods[step % Self.moods.count].seconds))
            guard !Task.isCancelled else { return }
            step += 1
        }
    }

    private func copy() {
        #if os(iOS)
            UIPasteboard.general.url = Self.link
        #endif
        withAnimation(Motion.reveal) { copied = true }
        Task {
            try? await Task.sleep(for: .seconds(2))
            withAnimation(Motion.reveal) { copied = false }
        }
    }
}
