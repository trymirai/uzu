import SwiftUI

@main
struct UzuApp: App {
    @State private var store = UzuStore()
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup("Uzu") {
            UzuRootView(store: store)
                .preferredColorScheme(preferredScheme)
                .task {
                    await store.start(systemDark: colorScheme == .dark)
                }
                .onChange(of: colorScheme) { _, next in
                    store.updateSystemAppearance(systemDark: next == .dark)
                }
                .onChange(of: scenePhase) { _, next in
                    Task {
                        await store.handleScenePhase(next)
                    }
                }
        }
        #if os(macOS)
        .defaultSize(width: 1180, height: 760)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Chat") {
                    Task { await store.openNewChat() }
                }
                .keyboardShortcut("n", modifiers: .command)
            }
            CommandGroup(after: .appSettings) {
                Button("Models") {
                    store.route = .models
                }
                .keyboardShortcut("m", modifiers: [.command, .shift])
            }
        }
        #endif
    }

    private var preferredScheme: ColorScheme? {
        switch store.settings?.theme {
        case .dark: .dark
        case .light: .light
        default: nil
        }
    }
}

struct UzuRootView: View {
    @Bindable var store: UzuStore
    @State private var columnVisibility: NavigationSplitViewVisibility = .all

    var body: some View {
        let palette = store.palette
        Group {
            if let error = store.startupError {
                ContentUnavailableView("Unable to start Uzu", systemImage: "exclamationmark.triangle", description: Text(error))
            } else if !store.isInitialized {
                VStack(spacing: 12) {
                    ProgressView()
                    Text("Loading Uzu…")
                        .foregroundStyle(palette.textSecondary.swiftUIColor)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(palette.background.swiftUIColor)
            } else if store.settings?.welcomeSeen == false {
                WelcomeView(store: store)
            } else {
                NavigationSplitView(columnVisibility: $columnVisibility) {
                    SidebarView(store: store)
                        .navigationSplitViewColumnWidth(min: 200, ideal: 248, max: 360)
                } detail: {
                    detailContent
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .background(palette.background.swiftUIColor)
                }
                .navigationSplitViewStyle(.balanced)
            }
        }
        .alert("Uzu", isPresented: Binding(
            get: { store.bannerMessage != nil },
            set: { if !$0 { store.bannerMessage = nil } }
        )) {
            Button("OK", role: .cancel) { store.bannerMessage = nil }
        } message: {
            Text(store.bannerMessage ?? "")
        }
    }

    @ViewBuilder
    private var detailContent: some View {
        switch store.route {
        case .newChat:
            NewChatDetailView(store: store)
        case .chat:
            ChatDetailView(store: store)
        case .chatsList:
            ChatsListView(store: store)
        case .models:
            ModelsView(store: store)
        case .settings:
            SettingsView(store: store)
        }
    }
}
