import SwiftUI
import Uzu
import WatchKit
import os

struct SettingsView: View {
    let selectedModel: String?
    @Binding var autorun: String?
    @EnvironmentObject private var engineWrapper: EngineObservableWrapper

    private var model: Model? {
        engineWrapper.models.first { $0.identifier == selectedModel }
    }

    private var appVersion: String {
        let info = Bundle.main.infoDictionary
        return
            "\(info?["CFBundleShortVersionString"] as? String ?? "-") (\(info?["CFBundleVersion"] as? String ?? "-"))"
    }

    private var machine: String {
        var size = 0
        sysctlbyname("hw.machine", nil, &size, nil, 0)
        var value = [CChar](repeating: 0, count: size)
        sysctlbyname("hw.machine", &value, &size, nil, 0)
        return String(cString: value)
    }

    var body: some View {
        List {
            Section("Model") {
                NavigationLink(value: Route.models) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(model?.shortName ?? "Choose Model")
                        if let quantization = model?.quantization {
                            Text(quantization.method)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
            Section("About") {
                LabeledContent("Version", value: appVersion)
                LabeledContent("Watch", value: machine)
                LabeledContent("watchOS", value: WKInterfaceDevice.current().systemVersion)
                LabeledContent("Free memory", value: formattedMemory(os_proc_available_memory()))
                LabeledContent("Thermal", value: ProcessInfo.processInfo.thermalState.name)
            }
            Section {
                if let smallest = engineWrapper.watchChatModels.first {
                    Button("Run check") {
                        autorun = smallest.model.identifier
                    }
                }
                NavigationLink("Run log", value: Route.runLog)
            } header: {
                Text("Hardware check")
            } footer: {
                Text(
                    "Downloads the smallest model and sends one message. Every step is saved to watch-run.json."
                )
            }
        }
        .navigationTitle("Settings")
    }
}

struct RunLogView: View {
    @Environment(RunLog.self) private var runLog

    var body: some View {
        List(runLog.entries.reversed()) { entry in
            VStack(alignment: .leading, spacing: 2) {
                Text(entry.stage)
                    .font(.caption)
                Text(
                    "\(entry.seconds.formatted(.number.precision(.fractionLength(1)))) s · \(formattedMemory(entry.availableMemoryBytes)) free\(entry.detail.isEmpty ? "" : " · \(entry.detail)")"
                )
                .font(.caption2)
                .foregroundStyle(.secondary)
            }
        }
        .navigationTitle("Run Log")
    }
}

private func formattedMemory(_ bytes: Int) -> String {
    bytes == 0 ? "n/a" : Int64(bytes).formatted(.byteCount(style: .memory))
}
