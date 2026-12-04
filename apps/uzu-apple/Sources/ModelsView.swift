import SwiftUI

struct ModelsView: View {
    @Bindable var store: UzuStore
    @State private var query = ""

    var body: some View {
        let palette = store.palette
        let rows = (store.catalog?.rows ?? []).filter {
            query.isEmpty ||
                $0.name.localizedCaseInsensitiveContains(query) ||
                $0.familyName.localizedCaseInsensitiveContains(query)
        }
        let families = Dictionary(grouping: rows, by: \.familyName)
        let sortedNames = families.keys.sorted()

        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Models")
                    .font(.largeTitle.bold())
                Spacer()
                Button {
                    Task { await store.refreshModels() }
                } label: {
                    AppIconView(icon: .rotateCw, size: 16, color: palette.textPrimary.swiftUIColor)
                }
                .buttonStyle(.bordered)
                .help("Refresh catalog")
            }

            TextField("Search models…", text: $query)
                .textFieldStyle(.roundedBorder)

            List {
                ForEach(sortedNames, id: \.self) { family in
                    Section(family) {
                        ForEach(families[family] ?? [], id: \.identifier) { row in
                            HStack(spacing: 12) {
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack(spacing: 6) {
                                        Text(row.shortName)
                                            .font(.headline)
                                            .foregroundStyle(palette.textPrimary.swiftUIColor)
                                        if let badge = row.variantBadge {
                                            Text(badge)
                                                .font(.caption.weight(.medium))
                                                .padding(.horizontal, 6)
                                                .padding(.vertical, 2)
                                                .background(palette.surfaceSoft.swiftUIColor, in: Capsule())
                                        }
                                    }
                                    HStack(spacing: 8) {
                                        if let size = row.sizeLabel {
                                            Text(size)
                                        }
                                        if row.supportsTools {
                                            Text("Tools")
                                        }
                                        if row.supportsVision {
                                            Text("Vision")
                                        }
                                    }
                                    .font(.caption)
                                    .foregroundStyle(palette.textMuted.swiftUIColor)

                                    if row.downloadPhase == .downloading || row.downloadPhase == .paused {
                                        let total = max(row.totalBytes, 1)
                                        ProgressView(value: Double(row.downloadedBytes), total: Double(total))
                                    }
                                    if let err = row.downloadError {
                                        Text(err)
                                            .font(.caption2)
                                            .foregroundStyle(palette.danger.swiftUIColor)
                                    }
                                }

                                Spacer()

                                modelActions(row, palette: palette)
                            }
                            .padding(.vertical, 4)
                        }
                    }
                }
            }
        }
        .padding(20)
    }

    @ViewBuilder
    private func modelActions(_ row: FfiCatalogModelRowViewModel, palette: FfiThemePalette) -> some View {
        switch row.downloadPhase {
        case .notDownloaded, .error:
            Button {
                Task { await store.downloadAction(row.repoId, command: .resume) }
            } label: {
                Label("Download", systemImage: "arrow.down.circle")
            }
            .buttonStyle(.borderedProminent)
        case .initializing:
            ProgressView()
        case .downloading:
            HStack(spacing: 6) {
                Button {
                    Task { await store.downloadAction(row.repoId, command: .pause) }
                } label: {
                    AppIconView(icon: .pause, size: 15, color: palette.textPrimary.swiftUIColor)
                }
                .buttonStyle(.bordered)
                Button {
                    Task { await store.downloadAction(row.repoId, command: .delete) }
                } label: {
                    AppIconView(icon: .close, size: 14, color: palette.danger.swiftUIColor)
                }
                .buttonStyle(.bordered)
            }
        case .paused:
            HStack(spacing: 6) {
                Button {
                    Task { await store.downloadAction(row.repoId, command: .resume) }
                } label: {
                    AppIconView(icon: .play, size: 15, color: palette.textPrimary.swiftUIColor)
                }
                .buttonStyle(.bordered)
                Button {
                    Task { await store.downloadAction(row.repoId, command: .delete) }
                } label: {
                    AppIconView(icon: .close, size: 14, color: palette.danger.swiftUIColor)
                }
                .buttonStyle(.bordered)
            }
        case .downloaded:
            HStack(spacing: 8) {
                Button("Use") {
                    store.selectedModelRepoId = row.repoId
                    Task { await store.openNewChat() }
                }
                .buttonStyle(.bordered)
                if row.isDownloadable {
                    Button(role: .destructive) {
                        Task { await store.downloadAction(row.repoId, command: .delete) }
                    } label: {
                        AppIconView(icon: .close, size: 13, color: palette.danger.swiftUIColor)
                    }
                    .buttonStyle(.bordered)
                }
            }
        case .locked:
            Text("In use")
                .font(.caption)
                .foregroundStyle(palette.textMuted.swiftUIColor)
        }
    }
}
