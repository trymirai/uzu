import AVFoundation
import Observation
import Speech

/// Voice to text for the composer, recognised on the device only: nothing leaves the iPhone,
/// which is the whole point of the app. Where on-device recognition isn't available it says so
/// instead of quietly falling back to a server.
@MainActor
@Observable
final class Dictation {
    enum State { case idle, starting, listening }

    private(set) var state = State.idle
    /// Why dictation couldn't start, for an alert.
    var problem: String?

    @ObservationIgnored private let engine = AVAudioEngine()
    @ObservationIgnored private var request: SFSpeechAudioBufferRecognitionRequest?
    @ObservationIgnored private var task: SFSpeechRecognitionTask?

    var isActive: Bool { state != .idle }

    /// Starts listening and calls `onText` with the whole transcript so far, as it grows.
    func start(onText: @escaping @MainActor (String) -> Void) async {
        guard state == .idle else { return }
        state = .starting

        guard await Self.speechAuthorized() else {
            return fail("Allow Speech Recognition for uzu in Settings to dictate.")
        }
        guard await AVAudioApplication.requestRecordPermission() else {
            return fail("Allow the microphone for uzu in Settings to dictate.")
        }
        guard let recognizer = SFSpeechRecognizer(), recognizer.isAvailable, recognizer.supportsOnDeviceRecognition
        else {
            return fail("Dictation on this iPhone isn't available for your language yet.")
        }
        guard state == .starting else { return }

        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .measurement, options: .duckOthers)
            try session.setActive(true, options: .notifyOthersOnDeactivation)

            let request = SFSpeechAudioBufferRecognitionRequest()
            request.shouldReportPartialResults = true
            request.requiresOnDeviceRecognition = true
            request.addsPunctuation = true
            self.request = request

            Self.installTap(on: engine.inputNode, feeding: request)
            engine.prepare()
            try engine.start()

            task = Self.recognize(with: recognizer, request: request) { [weak self] text, isDone in
                if let text { onText(text) }
                if isDone { self?.stop() }
            }
            state = .listening
        } catch {
            fail("The microphone couldn't start. Try again.")
        }
    }

    /// Stops listening; the transcript so far stays where it was put.
    func stop() {
        guard state != .idle else { return }
        if engine.isRunning { engine.stop() }
        engine.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        // Cancel rather than finish: the partial results are already in the draft, and a late final
        // result must not refill a message that has just been sent.
        task?.cancel()
        request = nil
        task = nil
        state = .idle
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func fail(_ message: String) {
        stop()
        state = .idle
        problem = message
    }

    // The audio tap and the recogniser call back off the main thread, so they're set up
    // outside the main actor and hop back onto it.

    private nonisolated static func speechAuthorized() async -> Bool {
        await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0 == .authorized) }
        }
    }

    private nonisolated static func installTap(on input: AVAudioInputNode, feeding request: SFSpeechAudioBufferRecognitionRequest) {
        let format = input.outputFormat(forBus: 0)
        nonisolated(unsafe) let request = request
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
            request.append(buffer)
        }
    }

    private nonisolated static func recognize(
        with recognizer: SFSpeechRecognizer,
        request: SFSpeechAudioBufferRecognitionRequest,
        update: @escaping @MainActor (String?, Bool) -> Void
    ) -> SFSpeechRecognitionTask {
        recognizer.recognitionTask(with: request) { result, error in
            let text = result?.bestTranscription.formattedString
            let isDone = error != nil || result?.isFinal == true
            Task { @MainActor in update(text, isDone) }
        }
    }
}
