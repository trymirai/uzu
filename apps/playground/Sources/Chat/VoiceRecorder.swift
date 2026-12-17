import Foundation
import Observation

@MainActor
@Observable
final class VoiceRecorder {
    enum State: Equatable { case idle, recording, transcribing }

    static let sampleCount = 64
    static let tick: Duration = .milliseconds(70)

    private(set) var state = State.idle
    private(set) var levels = [CGFloat](repeating: 0, count: sampleCount)
    private(set) var startedAt: Date?

    @ObservationIgnored private var meter: Task<Void, Never>?
    @ObservationIgnored private var lastSample = -1

    var isActive: Bool { state != .idle }

    private static let samples = [
        "Plan a relaxed weekend in Porto with good coffee and a day by the sea",
        "Give me the pros and cons of working from home in three short bullet points each",
        "What can I cook tonight with eggs, spinach and a bit of feta?",
        "Help me write a friendly reminder to the team about Friday's deadline",
        "Explain how compound interest works as if I'm new to it",
        "Draft a short thank-you note to my neighbour for watering the plants",
    ]

    func start() {
        guard state == .idle else { return }
        levels = [CGFloat](repeating: 0, count: Self.sampleCount)
        startedAt = .now
        state = .recording
        meter = Task { [weak self] in await self?.runMeter() }
    }

    func cancel() {
        meter?.cancel()
        meter = nil
        state = .idle
        startedAt = nil
    }

    func finish() async -> String? {
        guard state == .recording else { return nil }
        meter?.cancel()
        meter = nil
        state = .transcribing
        try? await Task.sleep(for: .milliseconds(900))
        guard state == .transcribing else { return nil }
        state = .idle
        startedAt = nil
        var next = Int.random(in: 0..<Self.samples.count)
        if next == lastSample { next = (next + 1) % Self.samples.count }
        lastSample = next
        return Self.samples[next]
    }

    static let demoLength: TimeInterval = 5

    private func runMeter() async {
        var talking = true
        var phraseEnds = Date.now.addingTimeInterval(.random(in: 1.2...1.8))
        var phase = 0.0
        while !Task.isCancelled {
            let elapsed = startedAt.map { Date.now.timeIntervalSince($0) } ?? 0
            if elapsed > Self.demoLength - 0.5 {
                talking = false
            } else if Date.now >= phraseEnds {
                talking.toggle()
                phraseEnds = .now.addingTimeInterval(talking ? .random(in: 0.8...1.8) : .random(in: 0.25...0.6))
            }
            phase += 0.07 * .random(in: 5.5...8.5)
            let syllable = abs(sin(phase))
            let level = talking
                ? 0.18 + 0.82 * syllable * .random(in: 0.55...1)
                : .random(in: 0.03...0.1)
            levels.removeFirst()
            levels.append(CGFloat(min(1, level)))
            try? await Task.sleep(for: Self.tick)
        }
    }
}
