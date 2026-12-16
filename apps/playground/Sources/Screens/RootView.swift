import SwiftUI

/// The chat list and the chat, as Notes has its list and notes. On an iPhone and the Duo's outer
/// screen the chat sits on top of the list, with Back to it; opened up (the Duo, an iPad) the two
/// stand side by side. One view tree, so unfolding mid-sentence keeps the draft and the scroll.
struct RootView: View {
    enum Destination: Hashable {
        case models
    }

    @Environment(ChatStore.self) private var chats
    /// Launch on the chat; the list is one step back.
    @State private var compactColumn = NavigationSplitViewColumn.detail
    @State private var path: [Destination] = []
    @State private var showsSettings = false
    @State private var showsAbout = false
    @State private var showsSplash = true
    @Environment(\.scenePhase) private var scenePhase
    /// Set when the app goes to the background, so coming back from the Home Screen plays the splash.
    @State private var wasBackgrounded = false
    @State private var splashPlaying = true
    /// Bumps to play the launch animation again (Settings).
    @State private var splashRun = 0
    @State private var splashAnchor = SplashAnchor()
    @State private var bird = UzuBirdHost()
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        NavigationSplitView(preferredCompactColumn: $compactColumn) {
            DrawerView(
                onSelect: { id in
                    chats.open(id)
                    showChat()
                },
                onNewChat: {
                    chats.newChat()
                    showChat()
                },
                onModels: {
                    path = [.models]
                    showChat()
                },
                onSettings: { showsSettings = true },
                onAbout: { showsAbout = true }
            )
        } detail: {
            NavigationStack(path: $path) {
                ChatScreen(openModels: { path = [.models] })
                    .navigationDestination(for: Destination.self) { destination in
                        switch destination {
                        case .models: ModelsScreen()
                        }
                    }
            }
        }
        .overlay {
            if showsSplash {
                SplashView(playing: splashPlaying)
                    .transition(.opacity)
            }
        }
        // Every open from the Home Screen gets the launch animation, not only a cold start.
        // The reader keeps their place: the splash plays over whatever they had open.
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .background:
                // Cover the app now, before the system takes its snapshot, so reopening starts on
                // the splash instead of flashing the chat first.
                guard !bird.isOpen else { return }
                wasBackgrounded = true
                var instant = Transaction()
                instant.disablesAnimations = true
                withTransaction(instant) {
                    splashAnchor.isActive = true
                    splashPlaying = false
                    showsSplash = false
                }
                // A fresh splash view (its cat hidden), and no hide timer while away.
                withTransaction(instant) { showsSplash = true }
                splashRun += 1
            case .active where wasBackgrounded:
                wasBackgrounded = false
                splashPlaying = true
                splashRun += 1
            default:
                break
            }
        }
        .task(id: splashRun) {
            // The turn-in, the smile and hop, then out of the way.
            guard splashPlaying else { return }
            try? await Task.sleep(for: .seconds(reduceMotion ? 0.8 : 1.5))
            guard !Task.isCancelled else { return }
            withAnimation(.easeOut(duration: 0.3)) { showsSplash = false }
            splashAnchor.isActive = false
        }
        .environment(splashAnchor)
        .environment(bird)
        .fullScreenCover(isPresented: Binding(get: { bird.isOpen }, set: { bird.isOpen = $0 })) {
            UzuBirdView()
                .environment(bird)
                .environment(chats)
        }
        #if os(iOS)
            .background(SystemBackground())
        #endif
        .sheet(isPresented: $showsSettings) {
            SettingsScreen(onReplayLaunch: replayLaunch)
        }
        .sheet(isPresented: $showsAbout) {
            AboutSheet()
        }
        // Back to a new chat from anywhere, the Settings sheet included: picking a model opens one.
        .environment(\.openChat) {
            chats.newChat()
            showsSettings = false
            withAnimation(Motion.settle) {
                path = []
                compactColumn = .detail
            }
        }
    }

    /// Plays the launch animation again once the Settings sheet has gone.
    private func replayLaunch() {
        Task {
            try? await Task.sleep(for: .seconds(0.45))
            splashAnchor.isActive = true
            showsSplash = true
            splashRun += 1
            // Under the splash, back to the chat itself: the replay ends on the main screen.
            var instant = Transaction()
            instant.disablesAnimations = true
            withTransaction(instant) {
                path = []
                compactColumn = .detail
            }
        }
    }

    private func showChat() {
        withAnimation(Motion.settle) { compactColumn = .detail }
    }
}

#if os(iOS)
    /// Paints the hosting controller's view with our background as soon as it joins the window,
    /// before the first frame, so launch never flashes the system's own black or white.
    private struct SystemBackground: UIViewRepresentable {
        func makeUIView(context: Context) -> UIView { Painter() }
        func updateUIView(_ view: UIView, context: Context) {}

        private final class Painter: UIView {
            override func didMoveToWindow() {
                super.didMoveToWindow()
                guard let window else { return }
                let color = UIColor(named: "Background")
                window.backgroundColor = color
                window.rootViewController?.view.backgroundColor = color
            }
        }
    }
#endif

extension EnvironmentValues {
    /// Closes whatever is open and starts a new chat with the selected model.
    @Entry var openChat: () -> Void = {}
}
