import AVFoundation
import Observation
import Speech

@MainActor
@Observable
final class Dictation {
    enum State { case idle, starting, listening }

    private(set) var state = State.idle
    var problem: String?

    @ObservationIgnored private let engine = AVAudioEngine()
    @ObservationIgnored private var request: SFSpeechAudioBufferRecognitionRequest?
    @ObservationIgnored private var task: SFSpeechRecognitionTask?
    @ObservationIgnored private var feeding: Task<Void, Never>?
    @ObservationIgnored private var listening: Task<Void, Never>?

    var isActive: Bool { state != .idle }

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

            let buffers = try Self.tap(engine.inputNode)
            feeding = Task {
                for await buffer in buffers { request.append(AVAudioPCMBuffer(copying: buffer)) }
            }
            engine.prepare()
            try engine.start()

            let (task, transcripts) = Self.recognize(with: recognizer, request: request)
            self.task = task
            listening = Task { [weak self] in
                for await transcript in transcripts {
                    if let text = transcript.text { onText(text) }
                    if transcript.isDone { self?.stop() }
                }
            }
            state = .listening
        } catch {
            fail("The microphone couldn't start. Try again.")
        }
    }

    func stop() {
        guard state != .idle else { return }
        if engine.isRunning { engine.stop() }
        engine.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        task?.cancel()
        feeding?.cancel()
        listening?.cancel()
        request = nil
        task = nil
        feeding = nil
        listening = nil
        state = .idle
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func fail(_ message: String) {
        stop()
        state = .idle
        problem = message
    }

    private nonisolated static func speechAuthorized() async -> Bool {
        await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0 == .authorized) }
        }
    }

    private nonisolated static func tap(_ input: AVAudioInputNode) throws -> AsyncStream<AVReadOnlyAudioPCMBuffer> {
        let (buffers, feed) = AsyncStream.makeStream(of: AVReadOnlyAudioPCMBuffer.self)
        try input.installAudioTap(onBus: 0, bufferSize: 1024, format: input.outputFormat(forBus: 0)) { buffer, _ in
            feed.yield(buffer)
        }
        return buffers
    }

    private nonisolated static func recognize(
        with recognizer: SFSpeechRecognizer, request: SFSpeechAudioBufferRecognitionRequest
    ) -> (SFSpeechRecognitionTask, AsyncStream<(text: String?, isDone: Bool)>) {
        let (transcripts, report) = AsyncStream.makeStream(of: (text: String?, isDone: Bool).self)
        let task = recognizer.recognitionTask(with: request) { result, error in
            report.yield((result?.bestTranscription.formattedString, error != nil || result?.isFinal == true))
        }
        return (task, transcripts)
    }
}
