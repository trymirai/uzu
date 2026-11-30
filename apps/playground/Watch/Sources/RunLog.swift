import Foundation
import Observation
import os

@Observable
final class RunLog {
    struct Entry: Codable, Identifiable {
        let id: Int
        let seconds: Double
        let stage: String
        let detail: String
        let availableMemoryBytes: Int
        let thermalState: String
    }

    private(set) var entries: [Entry] = []
    private let start = Date()
    private let fileURL = URL.documentsDirectory.appending(path: "watch-run.json")

    init() {
        let previousURL = URL.documentsDirectory.appending(path: "watch-run.previous.json")
        try? FileManager.default.removeItem(at: previousURL)
        try? FileManager.default.moveItem(at: fileURL, to: previousURL)
    }

    func record(_ stage: String, _ detail: String = "") {
        let entry = Entry(
            id: entries.count,
            seconds: Date().timeIntervalSince(start),
            stage: stage,
            detail: detail,
            availableMemoryBytes: os_proc_available_memory(),
            thermalState: ProcessInfo.processInfo.thermalState.name
        )
        entries.append(entry)
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        do {
            print("UZU_WATCH \(String(decoding: try encoder.encode(entry), as: UTF8.self))")
            try encoder.encode(entries).write(to: fileURL, options: .atomic)
        } catch {
            print("UZU_WATCH log write failed: \(error)")
        }
    }
}

extension ProcessInfo.ThermalState {
    var name: String {
        switch self {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }
}
