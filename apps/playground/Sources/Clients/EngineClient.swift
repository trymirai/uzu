import ComposableArchitecture
import Foundation

@DependencyClient
struct EngineClient: Sendable {
    var start: @Sendable (_ demo: Bool) async -> AsyncStream<EngineSnapshot> = { _ in .finished }
    var download: @Sendable (_ id: String) async -> Void
    var pause: @Sendable (_ id: String) async -> Void
    var delete: @Sendable (_ id: String) async -> Void
    var load: @Sendable (_ id: String) async throws -> Void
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
