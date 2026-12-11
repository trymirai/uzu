import SwiftUI

/// What's on this iPhone first; everything else one level down, a page per model family.
/// A downloaded row picks the chat model, swipe to delete.
struct ModelsScreen: View {
    @Environment(ModelStore.self) private var models
    @State private var pendingDelete: CatalogModel?

    /// Downloaded, downloading or stuck: anything that has started to live here.
    private var onDevice: [CatalogModel] {
        models.models.filter { (models.downloads[$0.id]?.phase ?? .notDownloaded) != .notDownloaded }
    }

    private var usedBytes: Int64 {
        models.installedModels.reduce(0) { $0 + $1.sizeBytes }
    }

    var body: some View {
        List {
            // The cat whose brackets close into an iPhone: models run here, on this phone.
            Section {
                UzuCat(mood: .onDevice, size: SplashView.catSize)
                    .frame(maxWidth: .infinity)
                    .listRowBackground(Color.clear)
                    .listRowInsets(EdgeInsets(top: 8, leading: 0, bottom: 0, trailing: 0))
            }
            if !onDevice.isEmpty {
                Section {
                    ForEach(onDevice) { model in
                        ModelRow(
                            model: model,
                            download: models.downloads[model.id],
                            isSelected: models.selectedModelID == model.id,
                            showsFamily: true,
                            onDelete: { pendingDelete = model })
                    }
                } header: {
                    Text("On this iPhone")
                } footer: {
                    Text("Using \(Format.bytes(usedBytes)) on this iPhone.")
                        .monospacedDigit()
                }
            }

            Section {
                ForEach(models.families, id: \.name) { family in
                    NavigationLink { ModelFamilyScreen(familyName: family.name) } label: {
                        HStack(spacing: 14) {
                            VendorIcon(vendor: family.vendor, size: 22)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(family.name)
                                    .font(.body.weight(.medium))
                                    .foregroundStyle(Color.textPrimary)
                                Text("from \(family.vendor)")
                                    .font(.footnote)
                                    .foregroundStyle(Color.textMuted)
                            }
                            Spacer(minLength: 8)
                            Text(family.models.count == 1 ? "1 model" : "\(family.models.count) models")
                                .foregroundStyle(Color.textMuted)
                        }
                        .frame(minHeight: 52)
                    }
                }
            } header: {
                // A clear break from the storage footer above.
                Text("Explore")
                    .padding(.top, 16)
            }
            .settingsRows()
        }
        .listStyle(.insetGrouped)
        // The cat sits close under the title, not after a grouped list's usual top gap.
        .contentMargins(.top, 0, for: .scrollContent)
        .settingsPage("Models")
        .overlay {
            if !models.isReady {
                UzuCat(mood: .loading, size: 64)
            }
        }
        .modelDeletion($pendingDelete)
    }
}

/// One family's sizes, each with Get, the download ring, or the pick.
struct ModelFamilyScreen: View {
    let familyName: String

    @Environment(ModelStore.self) private var models
    @State private var pendingDelete: CatalogModel?

    var body: some View {
        let family = models.families.first { $0.name == familyName }
        List {
            if let family {
                Section {
                    ForEach(family.models) { model in
                        ModelRow(
                            model: model,
                            download: models.downloads[model.id],
                            isSelected: models.selectedModelID == model.id,
                            showsFamily: true,
                            onDelete: { pendingDelete = model })
                    }
                } header: {
                    HStack(spacing: 8) {
                        VendorIcon(vendor: family.vendor, size: 16)
                        Text("from \(family.vendor)")
                    }
                    .textCase(nil)
                } footer: {
                    Text("Tap a downloaded model to chat with it.")
                }
            }
        }
        .listStyle(.insetGrouped)
        .settingsPage(familyName)
        .modelDeletion($pendingDelete)
    }
}

private extension View {
    func modelDeletion(_ model: Binding<CatalogModel?>) -> some View {
        confirmationDialog(
            "Delete this model?",
            isPresented: Binding(get: { model.wrappedValue != nil }, set: { if !$0 { model.wrappedValue = nil } }),
            titleVisibility: .visible,
            presenting: model.wrappedValue
        ) { pending in
            ModelDeleteButton(model: pending)
        } message: { pending in
            Text("Frees \(Format.bytes(pending.sizeBytes)). You can get it again later.")
        }
    }
}

private struct ModelDeleteButton: View {
    let model: CatalogModel
    @Environment(ModelStore.self) private var models

    var body: some View {
        Button("Delete \(model.name)", role: .destructive) { models.delete(model.id) }
    }
}

private struct ModelRow: View {
    let model: CatalogModel
    let download: DownloadInfo?
    let isSelected: Bool
    /// The full name ("LFM2.5 1.2B Instruct"), never just the size: on its own, "1.2B Instruct"
    /// doesn't say which model it is.
    var showsFamily = false
    let onDelete: () -> Void

    @Environment(ModelStore.self) private var models
    @Environment(\.openChat) private var openChat

    private var phase: DownloadInfo.Phase { download?.phase ?? .notDownloaded }
    private var isDownloaded: Bool { phase == .downloaded }

    var body: some View {
        Button {
            // Picking a model means chatting with it: show the check, then go straight to a chat.
            guard isDownloaded else { return }
            models.selectedModelID = model.id
            Task {
                try? await Task.sleep(for: .milliseconds(200))
                openChat()
            }
        } label: {
            HStack(spacing: 12) {
                if showsFamily {
                    VendorIcon(vendor: model.vendor, size: 22)
                        .padding(.trailing, 2)
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text(showsFamily ? model.name : model.shortName)
                        .font(.body.weight(.medium))
                        .foregroundStyle(Color.textPrimary)
                    Text(detail)
                        .font(.footnote)
                        .foregroundStyle(phase.isFailed ? Color.danger : Color.textMuted)
                        .monospacedDigit()
                        .contentTransition(.numericText())
                        .animation(Motion.reveal, value: detail)
                }
                Spacer(minLength: 8)
                control
            }
            .frame(minHeight: 52)
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .listRowBackground(Color.controlFill.opacity(0.5))
        .swipeActions(edge: .trailing) {
            if isDownloaded {
                Button(role: .destructive, action: onDelete) { Label("Delete", icon: .trash) }
            }
        }
        .sensoryFeedback(.success, trigger: isDownloaded) { old, new in !old && new }
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }

    private var detail: String {
        var parts: [String] = []
        switch phase {
        case .downloading, .paused:
            parts.append("\(Format.bytes(download?.downloadedBytes ?? 0)) of \(Format.bytes(model.sizeBytes))")
            if phase == .paused { parts.append("Paused") }
        case .preparing:
            parts.append("Preparing…")
        case .failed(let message):
            parts.append(message.isEmpty ? "Download failed" : message)
        default:
            parts.append(Format.bytes(model.sizeBytes))
            if let quantization = model.quantization { parts.append(quantization) }
            if model.supportsThinking { parts.append("Thinks") }
        }
        return parts.joined(separator: " · ")
    }

    @ViewBuilder
    private var control: some View {
        switch phase {
        case .notDownloaded:
            Button("Get") { models.download(model.id) }
                .buttonStyle(.glass)
                .fontWeight(.semibold)
                .accessibilityLabel("Download \(model.name)")
        case .failed:
            Button("Retry") { models.download(model.id) }
                .buttonStyle(.glass)
                .fontWeight(.semibold)
        case .downloading, .paused:
            Button {
                phase == .paused ? models.download(model.id) : models.pause(model.id)
            } label: {
                ProgressRing(progress: download?.progress ?? 0, paused: phase == .paused)
                    .frame(width: 44, height: 44)
            }
            .buttonStyle(.pressable)
            .accessibilityLabel(phase == .paused ? "Resume download" : "Pause download")
            .accessibilityValue("\(Int((download?.progress ?? 0) * 100)) percent")
        case .preparing:
            ProgressView()
                .frame(width: 44, height: 44)
        case .downloaded:
            ZStack {
                Circle()
                    .strokeBorder(Color.textMuted.opacity(0.5), lineWidth: 1.5)
                    .opacity(isSelected ? 0 : 1)
                Circle()
                    .fill(Color.textPrimary)
                    .overlay { Icon(.check, size: 18).foregroundStyle(Color.surface) }
                    .scaleEffect(isSelected ? 1 : 0.5)
                    .opacity(isSelected ? 1 : 0)
            }
                .frame(width: 22, height: 22)
                .animation(Motion.settle, value: isSelected)
                .frame(width: 44, height: 44)
                .accessibilityLabel(isSelected ? "Chat model" : "Use for chats")
        }
    }
}

/// The App Store's download ring: a track, the progress arc, and pause/resume in the middle.
private struct ProgressRing: View {
    let progress: Double
    let paused: Bool

    var body: some View {
        ZStack {
            Circle().stroke(Color.controlFill, lineWidth: 3)
            Circle()
                .trim(from: 0, to: max(progress, 0.02))
                .stroke(Color.textPrimary, style: StrokeStyle(lineWidth: 3, lineCap: .round))
                .rotationEffect(.degrees(-90))
                .animation(.linear(duration: 0.15), value: progress)
            Icon(paused ? .arrowDown : .pause, size: 12)
                .foregroundStyle(Color.textPrimary)
        }
        .frame(width: 26, height: 26)
    }
}

private extension DownloadInfo.Phase {
    var isFailed: Bool {
        if case .failed = self { return true }
        return false
    }
}
