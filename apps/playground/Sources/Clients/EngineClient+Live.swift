import ComposableArchitecture
import Foundation

extension EngineClient: DependencyKey {
    static let liveValue = Self.live(demo: nil)

    /// The engine host; `demo` pins the backend (previews), otherwise each `start` picks it.
    static func live(demo: Bool?) -> Self {
        let host = EngineHost()
        return Self(
            start: { requested in await host.start(demo: demo ?? requested) },
            download: { await host.backend?.download($0) },
            pause: { await host.backend?.pause($0) },
            delete: { id in
                await host.ejectIfLoaded(id)
                await host.backend?.delete(id)
            },
            load: { _ = try await host.session(for: $0) },
            reply: { id, turns, systemPrompt, thinking in
                AsyncThrowingStream { continuation in
                    let task = Task {
                        do {
                            let session = try await host.session(for: id)
                            for try await update in session.reply(to: turns, systemPrompt: systemPrompt, thinking: thinking) {
                                continuation.yield(update)
                            }
                            continuation.finish()
                        } catch {
                            continuation.finish(throwing: error)
                        }
                    }
                    continuation.onTermination = { _ in task.cancel() }
                }
            },
            eject: { await host.eject() }
        )
    }
}

/// The running backend and the one session loaded from it.
private actor EngineHost {
    private(set) var backend: (any EngineBackend)?
    private var loaded: (id: String, session: any ChatBackendSession)?
    private var loading: (id: String, task: Task<any ChatBackendSession, Error>)?

    func start(demo: Bool) async -> AsyncStream<EngineSnapshot> {
        eject()
        let backend: any EngineBackend = demo ? DemoBackend() : UzuBackend()
        self.backend = backend
        return await backend.snapshots()
    }

    func session(for id: String) async throws -> any ChatBackendSession {
        if let loaded, loaded.id == id { return loaded.session }
        if let loading, loading.id == id { return try await loading.task.value }
        guard let backend else { throw EngineError.modelUnavailable }

        eject()
        let task = Task { try await backend.loadSession(for: id) }
        loading = (id, task)
        defer { if loading?.id == id { loading = nil } }
        let session = try await task.value
        loaded = (id, session)
        return session
    }

    func ejectIfLoaded(_ id: String) {
        if loaded?.id == id || loading?.id == id { eject() }
    }

    func eject() {
        loading?.task.cancel()
        loading = nil
        loaded = nil
    }
}
