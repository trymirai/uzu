import Foundation
import FirebaseCore
import FirebaseCrashlytics

#if os(iOS)
import UIKit
#elseif os(macOS)
import AppKit
#endif

private func configureCrashlyticsOptions() {
    #if os(macOS)
    UserDefaults.standard.register(defaults: ["NSApplicationCrashOnExceptions": true])
    #endif
    
    Crashlytics.crashlytics().setCrashlyticsCollectionEnabled(true)
    
    #if DEBUG
    Crashlytics.crashlytics().setUserID("debug-user")
    #endif
}

#if os(iOS)
final class AppDelegate: UIResponder, UIApplicationDelegate {
    func application(
        _ application: UIApplication,
        didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil
    ) -> Bool {
        configureCrashlyticsOptions()
        // The window behind everything: what shows for a frame at launch and behind sheets.
        // Our background, not the system's pure black (dark) or white (light).
        UIWindow.appearance().backgroundColor = UIColor(named: "Background")
        BackgroundCover.install()
        return true
    }
}

/// The system snapshots the app the moment it goes to the background, before SwiftUI draws the
/// splash, and reopening zooms in from that snapshot: the chat flashed first. A plain UIKit view
/// added right then does make the snapshot, so reopening starts on the splash's empty background.
/// It comes off once the app is in front, where the SwiftUI splash is already up underneath.
@MainActor
enum BackgroundCover {
    private static let tag = 0x757a75

    static func install() {
        // Per scene, not per app: each window scene goes to the background and comes back on
        // its own, and each covers only its own windows.
        let center = NotificationCenter.default
        center.addObserver(forName: UIScene.didEnterBackgroundNotification, object: nil, queue: .main) { note in
            let scene = note.object as? UIWindowScene
            MainActor.assumeIsolated { scene.map(cover) }
        }
        center.addObserver(forName: UIScene.didActivateNotification, object: nil, queue: .main) { note in
            let scene = note.object as? UIWindowScene
            MainActor.assumeIsolated { scene.map(uncover) }
        }
    }

    private static func cover(_ scene: UIWindowScene) {
        for window in scene.windows where window.viewWithTag(tag) == nil {
            let view = UIView(frame: window.bounds)
            view.tag = tag
            view.backgroundColor = UIColor(named: "Background")
            view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
            window.addSubview(view)
        }
    }

    private static func uncover(_ scene: UIWindowScene) {
        for window in scene.windows { window.viewWithTag(tag)?.removeFromSuperview() }
    }
}
#elseif os(macOS)
final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        configureCrashlyticsOptions()
    }
}
#endif


