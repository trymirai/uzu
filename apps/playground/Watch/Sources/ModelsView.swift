import SwiftUI
import Uzu

private let maxModelBytes: Int64 = 1536 * 1024 * 1024

extension Model {
    var shortName: String {
        let parts = [family?.name(), properties?.name()].compactMap { $0 }
        return parts.isEmpty ? name() : parts.joined(separator: " ")
    }
}

extension EngineObservableWrapper {
    var watchChatModels: [(model: Model, state: DownloadState)] {
        models
            .compactMap { model in
                guard model.isOnDevice(), model.specializations.contains(.chat),
                    let state = downloadStates[model.identifier],
                    state.totalBytes <= maxModelBytes
                else { return nil }
                return (model, state)
            }
            .sorted { $0.state.totalBytes < $1.state.totalBytes }
    }

    func withDownloader(
        of model: Model, _ action: String, _ runLog: RunLog,
        _ body: @escaping (Downloader) async throws -> Void
    ) {
        guard let engine else { return }
        Task {
            do {
                try await body(engine.downloader(model: model))
            } catch {
                runLog.record(
                    "\(action)_error", "\(model.identifier) \(error.localizedDescription)")
            }
        }
    }
}

struct ModelsView: View {
    @Binding var selectedModel: String?
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var engineWrapper: EngineObservableWrapper
    @Environment(RunLog.self) private var runLog

    var body: some View {
        let models = engineWrapper.watchChatModels
        let downloaded = models.filter { $0.state.phase == .downloaded }
        let available = models.filter { $0.state.phase != .downloaded }
        List {
            if engineWrapper.engine == nil {
                ProgressView()
            } else if models.isEmpty {
                Text("No models available for this watch")
                    .foregroundStyle(.secondary)
            }
            if !downloaded.isEmpty {
                Section("Downloaded") {
                    ForEach(downloaded, id: \.model.identifier) { item in
                        downloadedRow(item.model, item.state)
                    }
                }
            }
            if !available.isEmpty {
                Section("Available") {
                    ForEach(available, id: \.model.identifier) { item in
                        availableRow(item.model, item.state)
                    }
                }
            }
        }
        .navigationTitle("Models")
        .onChange(of: models.count, initial: true) { _, count in
            runLog.record("models", "listed=\(engineWrapper.models.count) shown=\(count)")
        }
    }

    private func downloadedRow(_ model: Model, _ state: DownloadState) -> some View {
        Button {
            selectedModel = model.identifier
            dismiss()
        } label: {
            HStack {
                label(model, state)
                Spacer()
                if model.identifier == selectedModel {
                    Image(systemName: "checkmark")
                        .foregroundStyle(.tint)
                }
            }
        }
        .swipeActions {
            Button(role: .destructive) {
                if model.identifier == selectedModel {
                    selectedModel = nil
                }
                engineWrapper.withDownloader(of: model, "delete", runLog) { try await $0.delete() }
            } label: {
                Image(systemName: "trash")
            }
        }
    }

    private func availableRow(_ model: Model, _ state: DownloadState) -> some View {
        Button {
            switch state.phase {
            case .downloading:
                engineWrapper.withDownloader(of: model, "pause", runLog) { try await $0.pause() }
            case .notDownloaded, .paused, .error:
                engineWrapper.withDownloader(of: model, "download", runLog) {
                    try await $0.resume()
                }
            case .downloaded, .locked, .initializing:
                break
            }
        } label: {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    label(model, state)
                    Spacer()
                    Image(systemName: symbol(for: state.phase))
                        .foregroundStyle(state.phase.isError ? .red : .secondary)
                }
                if state.isInProgress() || state.phase == .paused {
                    ProgressView(value: state.progress())
                }
            }
        }
        .swipeActions {
            if state.canDelete() {
                Button(role: .destructive) {
                    engineWrapper.withDownloader(of: model, "delete", runLog) {
                        try await $0.delete()
                    }
                } label: {
                    Image(systemName: "xmark")
                }
            }
        }
    }

    private func label(_ model: Model, _ state: DownloadState) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(model.shortName)
                .font(.headline)
                .lineLimit(2)
            Text(details(model, state))
                .font(.caption2)
                .foregroundStyle(state.phase.isError ? .red : .secondary)
        }
    }

    private func details(_ model: Model, _ state: DownloadState) -> String {
        let size = state.totalBytes.formatted(.byteCount(style: .file))
        switch state.phase {
        case .downloading, .paused:
            return "\(Int(state.progress() * 100))% of \(size)"
        case .error(let message):
            return message
        case .locked, .initializing:
            return "Preparing…"
        case .downloaded, .notDownloaded:
            let quantization =
                model.quantization.map { ["\($0.method)", "\($0.bitsPerWeight)-bit"] } ?? []
            return (quantization + [size]).joined(separator: " · ")
        }
    }

    private func symbol(for phase: DownloadPhase) -> String {
        switch phase {
        case .downloading: "pause.fill"
        case .paused: "play.fill"
        case .error: "arrow.clockwise"
        case .notDownloaded: "arrow.down"
        case .downloaded, .locked, .initializing: "hourglass"
        }
    }
}

extension DownloadPhase {
    fileprivate var isError: Bool {
        if case .error = self { true } else { false }
    }
}
