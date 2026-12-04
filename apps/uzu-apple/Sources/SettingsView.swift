import SwiftUI

struct SettingsView: View {
    @Bindable var store: UzuStore
    @State private var instructionsDraft = ""
    @State private var logsText = ""
    @State private var showLogsSheet = false

    var body: some View {
        let palette = store.palette
        Form {
            Section("Appearance") {
                Picker("Theme", selection: Binding(
                    get: { store.settings?.theme ?? .system },
                    set: { mode in
                        let value = switch mode {
                        case .system: "system"
                        case .dark: "dark"
                        case .light: "light"
                        }
                        Task { await store.patchSettings(["theme": value]) }
                    }
                )) {
                    Text("System").tag(FfiThemeMode.system)
                    Text("Light").tag(FfiThemeMode.light)
                    Text("Dark").tag(FfiThemeMode.dark)
                }
                .pickerStyle(.segmented)

                Picker("Chat width", selection: Binding(
                    get: { Int(store.settings?.chatWidth ?? 1000) },
                    set: { width in Task { await store.patchSettings(["chatWidth": width]) } }
                )) {
                    Text("Small").tag(768)
                    Text("Medium").tag(1000)
                    Text("Large").tag(1200)
                }
                .pickerStyle(.segmented)
            }

            Section("Behavior") {
                Toggle("Automatic chat naming", isOn: Binding(
                    get: { store.settings?.modelChatNamingEnabled ?? true },
                    set: { val in Task { await store.patchSettings(["modelChatNamingEnabled": val]) } }
                ))

                Toggle("Auto-eject idle models", isOn: Binding(
                    get: { store.settings?.autoEjectEnabled ?? true },
                    set: { val in Task { await store.patchSettings(["autoEjectEnabled": val]) } }
                ))

                Stepper(
                    value: Binding(
                        get: { store.settings?.autoEjectMinutes ?? 15 },
                        set: { min in Task { await store.patchSettings(["autoEjectMinutes": min]) } }
                    ),
                    in: 1...240,
                    step: 1
                ) {
                    Text("Idle timeout: \(Int(store.settings?.autoEjectMinutes ?? 15)) min")
                }

                Toggle("Share speed telemetry", isOn: Binding(
                    get: { store.settings?.analyticsEnabled ?? false },
                    set: { val in Task { await store.patchSettings(["analyticsEnabled": val]) } }
                ))
            }

            Section("Global Instructions") {
                TextEditor(text: $instructionsDraft)
                    .frame(minHeight: 80)
                    .onAppear {
                        instructionsDraft = store.settings?.globalInstructions ?? ""
                    }
                Button("Save Instructions") {
                    Task { await store.patchSettings(["globalInstructions": instructionsDraft]) }
                }
            }

            #if os(macOS)
            if store.cliStatus != .unavailable {
                Section("Command Line Tool") {
                    HStack {
                        Text(cliLabel(store.cliStatus))
                        Spacer()
                        if store.cliStatus == .missing {
                            Button("Install `mirai` CLI") {
                                Task { await store.installCli() }
                            }
                        }
                    }
                }
            }
            #endif

            Section("Data & Diagnostics") {
                if let preview = store.cleanupPreview {
                    HStack {
                        Text("Conversations: \(preview.dialogs.count) (\(ByteCountFormatter.string(fromByteCount: Int64(preview.dialogs.sizeBytes), countStyle: .file)))")
                        Spacer()
                        Button("Clear Chats", role: .destructive) {
                            Task { await store.executeCleanup([.dialogs]) }
                        }
                    }
                    HStack {
                        Text("Downloaded models: \(preview.models.count) (\(ByteCountFormatter.string(fromByteCount: Int64(preview.models.sizeBytes), countStyle: .file)))")
                        Spacer()
                        Button("Remove Inactive Models", role: .destructive) {
                            Task { await store.executeCleanup([.models]) }
                        }
                    }
                    HStack {
                        Text("Logs: \(ByteCountFormatter.string(fromByteCount: Int64(preview.logsSizeBytes), countStyle: .file))")
                        Spacer()
                        Button("View Logs") {
                            logsText = (try? store.core?.readLogs()) ?? ""
                            showLogsSheet = true
                        }
                        Button("Clear Logs", role: .destructive) {
                            Task { await store.executeCleanup([.logs]) }
                        }
                    }
                } else {
                    Button("Load Storage Summary") {
                        Task { await store.loadCleanupPreview() }
                    }
                }
            }

            Section("About Uzu") {
                LabeledContent("Version", value: store.footer?.appVersion ?? "0.7.6")
                LabeledContent("Bundle ID", value: "com.mirai.tech.chat")
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
        .background(palette.background.swiftUIColor)
        .task {
            await store.loadCleanupPreview()
        }
        .sheet(isPresented: $showLogsSheet) {
            NavigationStack {
                ScrollView {
                    Text(logsText)
                        .font(.system(.caption, design: .monospaced))
                        .padding()
                        .textSelection(.enabled)
                }
                .navigationTitle("Uzu Logs")
                .toolbar {
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Done") { showLogsSheet = false }
                    }
                }
            }
            .frame(minWidth: 520, minHeight: 380)
        }
    }

    private func cliLabel(_ status: FfiCliInstallStatus) -> String {
        switch status {
        case .installed: "Installed at /usr/local/bin/mirai"
        case .missing: "Not installed"
        case .foreign: "/usr/local/bin/mirai belongs to another binary"
        case .unavailable: "Unavailable"
        }
    }
}
