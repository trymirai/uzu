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
        UIWindow.appearance().backgroundColor = UIColor(named: "Background")
        BackgroundCover.install()
        return true
    }
}

@MainActor
enum BackgroundCover {
    private static let tag = 0x757a75
    private static var observers: [NotificationCenter.ObservationToken] = []

    static func install() {
        let center = NotificationCenter.default
        observers = [
            center.addObserver(of: UIScene.self, for: .didEnterBackground) { message in
                (message.scene as? UIWindowScene).map(cover)
            },
            center.addObserver(of: UIScene.self, for: .didActivate) { message in
                (message.scene as? UIWindowScene).map(uncover)
            },
        ]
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

