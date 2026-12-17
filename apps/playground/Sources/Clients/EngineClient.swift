import ComposableArchitecture
import Foundation

/// The engine behind the app: its catalog and downloads, and the one model loaded to chat with.
@DependencyClient
struct EngineClient: Sendable {
    /// Starts an engine, the demo one or uzu, and streams every catalog or download change.
    /// Starting another ends the previous one.
    var start: @Sendable (_ demo: Bool) async -> AsyncStream<EngineSnapshot> = { _ in .finished }
    var download: @Sendable (_ id: String) async -> Void
    var pause: @Sendable (_ id: String) async -> Void
    var delete: @Sendable (_ id: String) async -> Void
    /// Puts the model's weights in memory, ejecting whichever model was there.
    var load: @Sendable (_ id: String) async throws -> Void
    /// Answers with the loaded model, loading it first if needed.
    var reply: @Sendable (
        _ id: String, _ turns: [ChatTurn], _ systemPrompt: String?, _ thinking: Bool
    ) -> AsyncThrowingStream<ReplyUpdate, Error> = { _, _, _, _ in .finished() }
    var eject: @Sendable () async -> Void
}

extension DependencyValues {
    var engine: EngineClient {
        get { self[EngineClient.self] }
        set { self[EngineClient.self] = newValue }
    }
}

extension EngineClient: TestDependencyKey {
    static let testValue = Self()
    static let previewValue = Self.live(demo: true)
}
