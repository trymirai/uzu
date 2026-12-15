import Foundation
import Uzu

#if os(iOS)
    import os
#endif

/// The real engine: models download from the Mirai registry and run on this device with uzu.
final class UzuBackend: EngineBackend, @unchecked Sendable {
    private var engine: Engine?
    private var modelsByID: [String: Uzu.Model] = [:]
    private var capabilities: [String: ChatModelCapabilities] = [:]
    private var onChange: (@Sendable (EngineSnapshot) -> Void)?
    private let lock = NSLock()

    func start(onChange: @escaping @Sendable (EngineSnapshot) -> Void) async {
        self.onChange = onChange
        do {
            let engine = try await Engine.create(config: .create())
            try await engine.registerCallback(callback: .create { [weak self] in
                Task { await self?.publish() }
            })
            lock.withLock { self.engine = engine }
            await publish()
        } catch {
            onChange(EngineSnapshot(models: [], downloads: [:]))
        }
    }

    private func publish() async {
        guard let engine = lock.withLock({ self.engine }) else { return }
        let models = ((try? await engine.models()) ?? [])
            .filter { model in
                model.isOnDevice() && model.specializations.contains { if case .chat = $0 { true } else { false } }
            }
        let states = (try? await engine.downloadStates()) ?? [:]

        var catalog: [CatalogModel] = []
        var downloads: [String: DownloadInfo] = [:]
        for model in models {
            let caps = await capabilities(for: model, engine: engine)
            catalog.append(
                CatalogModel(
                    id: model.identifier,
                    name: model.name(),
                    family: model.family?.name() ?? model.name(),
                    vendor: model.family?.vendor.name() ?? model.registry.name(),
                    quantization: model.quantization?.name(),
                    sizeBytes: model.properties?.size ?? states[model.identifier]?.totalBytes ?? 0,
                    supportsThinking: caps?.supportsReasoning ?? false,
                    canDisableThinking: caps?.supportsDisableReasoning ?? false,
                    supportsVision: model.specializations.contains(.chat(supportsVision: true))
                ))
            if let state = states[model.identifier] {
                downloads[model.identifier] = DownloadInfo(state)
            }
        }
        lock.withLock { modelsByID = Dictionary(uniqueKeysWithValues: models.map { ($0.identifier, $0) }) }
        onChange?(EngineSnapshot(models: catalog, downloads: downloads))
    }

    private func capabilities(for model: Uzu.Model, engine: Engine) async -> ChatModelCapabilities? {
        if let cached = lock.withLock({ capabilities[model.identifier] }) { return cached }
        guard let info = try? await engine.chatModelInfo(model: model) else { return nil }
        lock.withLock { capabilities[model.identifier] = info.capabilities }
        return info.capabilities
    }

    private func downloader(for id: String) async -> Downloader? {
        let (engine, model) = lock.withLock { (self.engine, modelsByID[id]) }
        guard let engine, let model else { return nil }
        return try? engine.downloader(model: model)
    }

    func download(_ id: String) async {
        try? await downloader(for: id)?.start()
    }

    func pause(_ id: String) async {
        try? await downloader(for: id)?.stop()
    }

    func delete(_ id: String) async {
        try? await downloader(for: id)?.delete()
    }

    func loadSession(for id: String) async throws -> any ChatBackendSession {
        let (engine, model, caps) = lock.withLock { (self.engine, modelsByID[id], capabilities[id]) }
        guard let engine, let model else { throw EngineError.modelUnavailable }
        #if os(iOS)
            if let modelBytes = try await engine.downloadState(model: model).totalBytes,
                modelBytes > os_proc_available_memory()
            {
                throw EngineError.insufficientMemory
            }
        #endif
        let session = try await engine.chat(model: model, config: .create())
        return UzuChatSession(session: session, canDisableThinking: caps?.supportsDisableReasoning ?? false)
    }
}

enum EngineError: LocalizedError {
    case modelUnavailable
    case insufficientMemory

    var errorDescription: String? {
        switch self {
        case .modelUnavailable: "This model isn't on your iPhone yet."
        case .insufficientMemory: "This model exceeds available memory. Choose a smaller model."
        }
    }
}

private final class UzuChatSession: ChatBackendSession, @unchecked Sendable {
    let session: ChatSession
    let canDisableThinking: Bool

    init(session: ChatSession, canDisableThinking: Bool) {
        self.session = session
        self.canDisableThinking = canDisableThinking
    }

    func reply(to turns: [ChatTurn], systemPrompt: String?, thinking: Bool) -> AsyncThrowingStream<ReplyUpdate, Error> {
        var input: [ChatMessage] = []
        let disablesThinking = !thinking && canDisableThinking
        if systemPrompt != nil || disablesThinking {
            var system = ChatMessage.system()
            if let systemPrompt { system = system.withText(text: systemPrompt) }
            if disablesThinking { system = system.withReasoningEffort(reasoningEffort: .disabled) }
            input.append(system)
        }
        input += turns.map { turn in
            var message = ChatMessage.forRole(role: turn.role == .user ? .user : .assistant)
            for image in turn.images { message = message.withBlock(block: .image(bytes: image)) }
            if !turn.text.isEmpty { message = message.withText(text: turn.text) }
            return message
        }

        return AsyncThrowingStream { continuation in
            let task = Task { [session] in
                do {
                    try await session.reset()
                    let stream = await session.replyWithStream(
                        input: input, config: .create().withTokenLimit(tokenLimit: 2048))
                    for try await update in stream.iterator() {
                        if Task.isCancelled {
                            stream.cancelToken().cancel()
                            break
                        }
                        switch update {
                        case .replies(let replies):
                            guard let reply = replies.last else { continue }
                            continuation.yield(
                                ReplyUpdate(
                                    reasoning: reply.message.reasoning(),
                                    text: reply.message.text() ?? "",
                                    stats: ReplyStats(reply.stats)))
                        case .error(let error):
                            stream.cancelToken().cancel()
                            throw error
                        case .toolResults:
                            break
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

private extension DownloadInfo {
    init(_ state: DownloadState) {
        let phase: Phase =
            switch state.phase {
            case .notDownloaded: state.isPaused() ? .paused : .notDownloaded
            case .downloading: .downloading
            case .downloaded: .downloaded
            case .waiting: .preparing
            case .error(let message): .failed(message)
            }
        self.init(phase: phase, downloadedBytes: state.downloadedBytes, totalBytes: state.totalBytes ?? 0)
    }
}

private extension ReplyStats {
    init(_ stats: ChatReplyStats) {
        self.init(
            timeToFirstToken: stats.timeToFirstToken ?? 0,
            tokensPerSecond: stats.generateTokensPerSecond ?? 0,
            outputTokens: stats.tokensCountOutput.map(Int.init),
            memoryUsedBytes: stats.memoryUsedBytes,
            energyJoules: stats.totalJoules(),
            totalTime: stats.duration)
    }
}
