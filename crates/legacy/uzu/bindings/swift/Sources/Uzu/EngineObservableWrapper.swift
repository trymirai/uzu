import Observation
import Foundation
import uzuFFI

public final class EngineObservableWrapper: @unchecked Sendable, ObservableObject {
    @Published public private(set) var engine: Engine?
    @Published public private(set) var models: [Model] = []
    @Published public private(set) var downloadStates: [String: DownloadState] = [:]
    @Published public private(set) var error: Error?
    
    public init(config: EngineConfig) {
        Task { [weak self] in
            do {
                let engine = try await Engine.create(config: config)
                try await engine.registerCallback(callback: .create { [weak self] in
                    self?.updateState()
                })
                await MainActor.run { [weak self] in
                    self?.engine = engine
                    self?.updateState()
                }
            } catch {
                await MainActor.run { [weak self] in
                    self?.error = error
                }
            }
        }
    }
    
    func updateState() {
        Task.detached { [weak self] in
            do {
                let models = try await self?.engine?.models() ?? []
                let downloadStates = await self?.engine?.downloadStates() ?? [:]
                DispatchQueue.main.async { [weak self] in
                    self?.models = models
                    self?.downloadStates = downloadStates
                    self?.error = nil
                }
            } catch {
                DispatchQueue.main.async { [weak self] in
                    self?.error = error
                }
            }
        }
    }
}
