import Foundation

/// A chat model the app can offer, independent of which backend serves it.
struct CatalogModel: Identifiable, Hashable, Sendable {
    let id: String
    let name: String
    let family: String
    let vendor: String
    let quantization: String?
    let sizeBytes: Int64
    let supportsThinking: Bool
    let canDisableThinking: Bool
    var supportsVision = false

    /// "LFM2.5 1.2B Instruct" reads as "1.2B Instruct" under an "LFM2.5" header.
    var shortName: String {
        let trimmed = name.replacingOccurrences(of: family, with: "").trimmingCharacters(in: .whitespaces)
        return trimmed.isEmpty ? name : trimmed
    }
}

struct DownloadInfo: Hashable, Sendable {
    enum Phase: Hashable, Sendable {
        case notDownloaded
        case downloading
        case paused
        case downloaded
        case preparing
        case failed(String)
    }

    var phase: Phase
    var downloadedBytes: Int64
    var totalBytes: Int64

    var progress: Double {
        guard totalBytes > 0 else { return 0 }
        return min(max(Double(downloadedBytes) / Double(totalBytes), 0), 1)
    }

    var isActive: Bool {
        switch phase {
        case .downloading, .preparing: true
        default: false
        }
    }
}

struct EngineSnapshot: Sendable {
    var models: [CatalogModel]
    var downloads: [String: DownloadInfo]
}

struct ChatTurn: Sendable {
    enum Role: Sendable { case user, assistant }
    let role: Role
    let text: String
    var images: [Data] = []
}

struct ReplyStats: Codable, Hashable, Sendable {
    var timeToFirstToken: Double
    var tokensPerSecond: Double
    var outputTokens: Int?
    var memoryUsedBytes: Int64?
    var energyJoules: Double?
    var totalTime: Double
}

struct ReplyUpdate: Sendable {
    var reasoning: String?
    var text: String
    var stats: ReplyStats?
}

protocol ChatBackendSession: AnyObject, Sendable {
    func reply(to turns: [ChatTurn], systemPrompt: String?, thinking: Bool) -> AsyncThrowingStream<ReplyUpdate, Error>
}

protocol EngineBackend: AnyObject, Sendable {
    /// Starts the engine and calls `onChange` with every catalog or download change.
    func start(onChange: @escaping @Sendable (EngineSnapshot) -> Void) async
    func download(_ id: String) async
    func pause(_ id: String) async
    func delete(_ id: String) async
    func loadSession(for id: String) async throws -> any ChatBackendSession
}
