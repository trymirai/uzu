import Foundation
import Observation
import uzuFFI

@MainActor
public final class EngineObservableWrapper: ObservableObject {
    @Published public private(set) var engine: Engine?
    @Published public private(set) var models: [Model] = []
    @Published public private(set) var downloadStates: [String: DownloadState] = [:]

    public init(config: EngineConfig) {
        Task { [weak self] in
            guard let engine = try? await Engine.create(config: config) else { return }
            try? await engine.registerCallback(callback: .create { [weak self] in
                Task { await self?.updateState() }
            })
            self?.engine = engine
            await self?.updateState()
        }
    }

    func updateState() async {
        guard let engine else { return }
        models = (try? await engine.models()) ?? []
        downloadStates = (try? await engine.downloadStates()) ?? [:]
    }
}
