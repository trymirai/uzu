import Firebase
import SwiftUI

@main
struct PlaygroundApp: App {
    #if os(iOS)
        @UIApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    #elseif os(macOS)
        @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    #endif

    @AppStorage(AppSettings.demoEngineKey) private var demoEngine = AppSettings.demoEngineDefault
    @State private var models: ModelStore
    @State private var chats = ChatStore()

    init() {
        _ = firebaseConfigured
        _models = State(initialValue: ModelStore(demo: AppSettings.demoEngine))
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(models)
                .environment(chats)
                .tint(Color.textPrimary)
                .task { seedDemoOnce() }
                .onChange(of: demoEngine) { _, demo in
                    chats.stop()
                    models.eject()
                    models = ModelStore(demo: demo)
                }
        }
    }
}

extension PlaygroundApp {
    /// In demo mode, once: a sample chat history to record with, and the thinking model selected
    /// so new questions show their reasoning. Settings can load the samples again.
    @MainActor
    private func seedDemoOnce() {
        let key = "demoSeeded.v3"
        guard AppSettings.demoEngine, !UserDefaults.standard.bool(forKey: key) else { return }
        UserDefaults.standard.set(true, forKey: key)
        chats.loadSamples()
        models.selectedModelID = DemoBackend.defaultModelID
        models.thinkingEnabled = true
    }
}

private let firebaseConfigured: Void = {
    FirebaseApp.configure()
}()
