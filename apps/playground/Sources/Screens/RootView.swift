import ComposableArchitecture
import SwiftUI

struct RootView: View {
    @Bindable var store: StoreOf<AppFeature>
    @State private var showsSplash = true
    @Environment(\.scenePhase) private var scenePhase
    @State private var wasBackgrounded = false
    @State private var splashPlaying = true
    @State private var splashRun = 0
    @State private var splashAnchor = SplashAnchor()
    @State private var bird = UzuBirdHost()
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        NavigationSplitView(preferredCompactColumn: $store.compactColumn.animation(Motion.settle)) {
            DrawerView(store: store)
        } detail: {
            NavigationStack(path: $store.scope(state: \.path, action: \.path)) {
                ChatScreen(store: store.scope(state: \.chat, action: \.chat), openModels: { store.send(.modelsTapped) })
            } destination: { store in
                ModelsScreen(store: store)
            }
        }
        .task { await store.send(.task).finish() }
        .overlay {
            if showsSplash {
                SplashView(playing: splashPlaying)
                    .transition(.opacity)
            }
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .background:
                guard !bird.isOpen else { return }
                wasBackgrounded = true
                var instant = Transaction()
                instant.disablesAnimations = true
                withTransaction(instant) {
                    splashAnchor.isActive = true
                    splashPlaying = false
                    showsSplash = false
                }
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
        }
        #if os(iOS)
            .background(SystemBackground())
        #endif
        .sheet(item: $store.scope(state: \.settings, action: \.settings)) { store in
            SettingsScreen(store: store)
        }
        .sheet(isPresented: $store.showsAbout) {
            AboutSheet()
        }
        .onChange(of: store.launchReplays) { replayLaunch() }
    }

    private func replayLaunch() {
        Task {
            try? await Task.sleep(for: .seconds(0.45))
            splashAnchor.isActive = true
            showsSplash = true
            splashRun += 1
        }
    }
}

#if os(iOS)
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
