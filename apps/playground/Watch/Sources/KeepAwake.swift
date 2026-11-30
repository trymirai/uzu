import Observation
import WatchKit

@Observable
final class KeepAwake: NSObject, WKExtendedRuntimeSessionDelegate {
    private let runLog: RunLog
    private var reasons: Set<String> = []
    private var session: WKExtendedRuntimeSession?

    init(runLog: RunLog) {
        self.runLog = runLog
    }

    func set(_ reason: String, active: Bool) {
        let wasIdle = reasons.isEmpty
        if active {
            reasons.insert(reason)
        } else {
            reasons.remove(reason)
        }
        if reasons.isEmpty {
            session?.invalidate()
            session = nil
        } else if wasIdle {
            let session = WKExtendedRuntimeSession()
            session.delegate = self
            session.start()
            self.session = session
        }
    }

    func extendedRuntimeSessionDidStart(_ extendedRuntimeSession: WKExtendedRuntimeSession) {
        runLog.record("keep_awake_started", reasons.sorted().joined(separator: ","))
    }

    func extendedRuntimeSessionWillExpire(_ extendedRuntimeSession: WKExtendedRuntimeSession) {
        runLog.record("keep_awake_expiring")
    }

    func extendedRuntimeSession(
        _ extendedRuntimeSession: WKExtendedRuntimeSession,
        didInvalidateWith reason: WKExtendedRuntimeSessionInvalidationReason,
        error: Error?
    ) {
        runLog.record(
            "keep_awake_ended", "reason=\(reason.rawValue) \(error?.localizedDescription ?? "")")
    }
}
