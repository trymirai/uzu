import Foundation
import Observation

/// Voice input as the composer shows it: recording with a live level meter, then a short
/// transcribing beat, then text. For now the demo fakes it end to end: speech-like levels while
/// "recording" and a sample request as the transcript, so the flow can be seen and recorded.
@MainActor
@Observable
final class VoiceRecorder {
    enum State: Equatable { case idle, recording, transcribing }

    /// How many level samples are kept: enough to fill the widest waveform.
    static let sampleCount = 64
    /// One new level this often, scrolling the waveform left.
    static let tick: Duration = .milliseconds(70)

    private(set) var state = State.idle
    /// Recent input levels, 0…1, oldest first.
    private(set) var levels = [CGFloat](repeating: 0, count: sampleCount)
    private(set) var startedAt: Date?

    @ObservationIgnored private var meter: Task<Void, Never>?
    @ObservationIgnored private var lastSample = -1

    var isActive: Bool { state != .idle }

    /// What the demo "hears": ordinary requests, the kind people dictate.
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

    /// Throws the recording away.
    func cancel() {
        meter?.cancel()
        meter = nil
        state = .idle
        startedAt = nil
    }

    /// Stops recording and hands back the transcript after a short transcribing beat.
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

    /// How long the demo "speaks" its request before the recording ends by itself.
    static let demoLength: TimeInterval = 5

    /// Speech-like levels: bursts of syllables with short pauses between phrases, then quiet as
    /// the sentence ends.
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
