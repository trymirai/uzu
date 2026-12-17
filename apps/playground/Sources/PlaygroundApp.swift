import ComposableArchitecture
import Firebase
import SwiftUI

@main
struct PlaygroundApp: App {
    #if os(iOS)
        @UIApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    #elseif os(macOS)
        @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    #endif

    @MainActor private static let store = Store(initialState: AppFeature.State()) { AppFeature() }

    init() {
        FirebaseApp.configure()
    }

    var body: some Scene {
        WindowGroup {
            RootView(store: Self.store)
                .tint(Color.textPrimary)
        }
    }
}
