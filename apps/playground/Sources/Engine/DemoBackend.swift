import Foundation

/// A stand-in engine with the same shape as uzu, for the simulator and for showing the app.
/// Models download in about eight seconds, and every answer runs through the real stages:
/// a model load, reading the prompt, thinking, then the answer word by word.
actor DemoBackend: EngineBackend {
    /// The model the demo opens on: it thinks, so new questions show their reasoning.
    static let defaultModelID = "Qwen/Qwen3.5-9B"

    private static let gb: Int64 = 1_073_741_824

    private let catalog: [CatalogModel] = [
        CatalogModel(
            id: "Qwen/Qwen3.5-9B", name: "Qwen3.5 9B", family: "Qwen3.5", vendor: "Alibaba",
            quantization: "MIRAI-M", sizeBytes: Int64(5.4 * Double(gb)),
            supportsThinking: true, canDisableThinking: true),
        CatalogModel(
            id: "LiquidAI/LFM2.5-1.2B-Instruct", name: "LFM2.5 1.2B Instruct", family: "LFM2.5", vendor: "LiquidAI",
            quantization: nil, sizeBytes: Int64(1.3 * Double(gb)),
            supportsThinking: false, canDisableThinking: false),
        CatalogModel(
            id: "LiquidAI/LFM2.5-2.6B-Instruct", name: "LFM2.5 2.6B Instruct", family: "LFM2.5", vendor: "LiquidAI",
            quantization: nil, sizeBytes: Int64(2.8 * Double(gb)),
            supportsThinking: false, canDisableThinking: false),
        CatalogModel(
            id: "meta-llama/Llama-3.2-3B-Instruct", name: "Llama 3.2 3B Instruct", family: "Llama 3.2", vendor: "Meta",
            quantization: nil, sizeBytes: Int64(2.1 * Double(gb)),
            supportsThinking: false, canDisableThinking: false),
        CatalogModel(
            id: "google/gemma-3-4b-it", name: "Gemma 3 4B", family: "Gemma 3", vendor: "Google",
            quantization: nil, sizeBytes: Int64(2.6 * Double(gb)),
            supportsThinking: false, canDisableThinking: false),
    ]

    private var downloads: [String: DownloadInfo] = [:]
    private var tasks: [String: Task<Void, Never>] = [:]
    private var continuation: AsyncStream<EngineSnapshot>.Continuation?

    init() {
        for model in catalog {
            let done = ["Qwen/Qwen3.5-9B", "LiquidAI/LFM2.5-1.2B-Instruct"].contains(model.id)
            downloads[model.id] = DownloadInfo(
                phase: done ? .downloaded : .notDownloaded,
                downloadedBytes: done ? model.sizeBytes : 0,
                totalBytes: model.sizeBytes)
        }
    }

    func snapshots() -> AsyncStream<EngineSnapshot> {
        let (stream, continuation) = AsyncStream.makeStream(of: EngineSnapshot.self, bufferingPolicy: .bufferingNewest(1))
        self.continuation = continuation
        let task = Task {
            try? await Task.sleep(for: .milliseconds(250))
            publish()
        }
        continuation.onTermination = { _ in task.cancel() }
        return stream
    }

    private func publish() {
        continuation?.yield(EngineSnapshot(models: catalog, downloads: downloads))
    }

    func download(_ id: String) async {
        guard var info = downloads[id], info.phase != .downloaded else { return }
        info.phase = .downloading
        downloads[id] = info
        publish()
        tasks[id] = Task { await self.run(id) }
    }

    private func run(_ id: String) async {
        while let info = downloads[id], info.phase == .downloading, info.downloadedBytes < info.totalBytes {
            try? await Task.sleep(for: .milliseconds(120))
            guard !Task.isCancelled, var current = downloads[id], current.phase == .downloading else { return }
            // Uneven steps, like a real connection.
            let step = Double(current.totalBytes) / 66 * Double.random(in: 0.6...1.4)
            current.downloadedBytes = min(current.totalBytes, current.downloadedBytes + Int64(step))
            downloads[id] = current
            publish()
        }
        guard var info = downloads[id], info.downloadedBytes >= info.totalBytes else { return }
        info.phase = .preparing
        downloads[id] = info
        publish()
        try? await Task.sleep(for: .milliseconds(700))
        info.phase = .downloaded
        downloads[id] = info
        publish()
    }

    func pause(_ id: String) async {
        tasks[id]?.cancel()
        guard var info = downloads[id], info.phase == .downloading else { return }
        info.phase = .paused
        downloads[id] = info
        publish()
    }

    func delete(_ id: String) async {
        tasks[id]?.cancel()
        guard var info = downloads[id] else { return }
        info.phase = .notDownloaded
        info.downloadedBytes = 0
        downloads[id] = info
        publish()
    }

    func loadSession(for id: String) async throws -> any ChatBackendSession {
        guard downloads[id]?.phase == .downloaded, let model = catalog.first(where: { $0.id == id }) else {
            throw EngineError.modelUnavailable
        }
        // Loading weights into memory.
        try await Task.sleep(for: .milliseconds(900))
        return DemoChatSession(model: model)
    }
}

private final class DemoChatSession: ChatBackendSession {
    let model: CatalogModel

    init(model: CatalogModel) {
        self.model = model
    }

    func reply(to turns: [ChatTurn], systemPrompt: String?, thinking: Bool) -> AsyncThrowingStream<ReplyUpdate, Error> {
        let prompt = turns.last(where: { $0.role == .user })?.text ?? ""
        let script = DemoScript.match(prompt)
        let thinks = thinking && model.supportsThinking

        return AsyncThrowingStream { continuation in
            let task = Task {
                let started = Date()
                // Reading the prompt.
                try? await Task.sleep(for: .milliseconds(600 + min(900, prompt.count * 6)))
                var reasoning: String? = nil
                if thinks {
                    reasoning = ""
                    for word in script.thinking.words {
                        guard !Task.isCancelled else { return continuation.finish() }
                        reasoning! += word
                        continuation.yield(ReplyUpdate(reasoning: reasoning, text: ""))
                        try? await Task.sleep(for: .milliseconds(Int.random(in: 30...70)))
                    }
                }
                let firstToken = Date().timeIntervalSince(started)
                let writing = Date()
                var text = ""
                let words = script.answer.words
                for word in words {
                    guard !Task.isCancelled else { return continuation.finish() }
                    text += word
                    continuation.yield(ReplyUpdate(reasoning: reasoning, text: text))
                    try? await Task.sleep(for: .milliseconds(Int.random(in: 14...34)))
                }
                let generation = Date().timeIntervalSince(writing)
                let tokens = Int(Double(words.count) * 1.3)
                continuation.yield(
                    ReplyUpdate(
                        reasoning: reasoning, text: text,
                        stats: ReplyStats(
                            timeToFirstToken: firstToken,
                            tokensPerSecond: Double(tokens) / max(generation, 0.1),
                            outputTokens: tokens,
                            memoryUsedBytes: model.sizeBytes + 420_000_000,
                            energyJoules: Double(tokens) * 0.21,
                            totalTime: Date().timeIntervalSince(started))))
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

private struct DemoScript {
    let thinking: String
    let answer: String

    static func match(_ prompt: String) -> DemoScript {
        let lower = prompt.lowercased()
        if let voice = voiceScript(lower) { return voice }
        if lower.contains("lisbon") || lower.contains("weekend") {
            return DemoScript(
                thinking: "Two days, so one neighbourhood per half day keeps it walkable. Lisbon is hilly: put the climbs in the morning, the river in the evening.",
                answer: """
                    A weekend that stays on foot and leaves room to wander:

                    **Saturday**
                    - Morning: Alfama, up to the Miradouro de Santa Luzia before the crowds
                    - Lunch: grilled sardines in a tasca near the cathedral
                    - Evening: tram 28 down to Baixa, then dinner in Chiado

                    **Sunday**
                    - Morning: Belém, pastéis at the source, then the Jerónimos cloister
                    - Afternoon: LX Factory for books and coffee
                    - Sunset: the river walk back to Cais do Sodré

                    Pack shoes with grip: the pavements are polished limestone.
                    """)
        }
        if lower.contains("london") {
            return DemoScript(
                thinking: """
                    They want an overview of London, not a list of every sight. Useful shape: what the city is like, then the areas that give it character, the few places worth the queue, food, and how to get around. Keep it practical for a first visit. London is spread out, so grouping by area matters more than ranking sights. The Tube and buses take contactless, which saves buying tickets. Many big museums are free, worth saying. Weather: changeable, so a layer and an umbrella. Keep it to a readable length with headings.
                    """,
                answer: """
                    London is a city of villages: thirty-odd boroughs stitched together along the Thames, each with its own high street, market and pace. It's old and new side by side, with Roman walls a short walk from glass towers.

                    **Areas worth wandering**
                    - **South Bank:** the river walk from Westminster to Tower Bridge, past the Tate Modern and the Globe
                    - **Covent Garden and Soho:** theatres, small restaurants and late evenings
                    - **Shoreditch:** street art, vintage shops, Sunday markets on Brick Lane
                    - **Hampstead:** the Heath and the view over the city from Parliament Hill

                    **Worth the queue**
                    - The British Museum and the National Gallery, both free
                    - The Tower of London, for the history and the Crown Jewels
                    - Borough Market, best before noon on a weekday

                    **Food:** everything from Sunday roast in a pub to some of Europe's best Indian food in Brick Lane and Southall.

                    **Getting around:** tap a contactless card or phone on the Tube and buses; daily fares cap automatically. Walking between nearby stations is often faster than changing lines.

                    Bring a layer and an umbrella: the weather can change three times before lunch.
                    """)
        }
        if lower.contains("think hard") || lower.contains("take your time") {
            return DemoScript(
                thinking: (1...12).map {
                    "Step \($0): weighing another way to approach this, checking it against what came before, and keeping only what holds up."
                }.joined(separator: " "),
                answer: "That took a while. On a real model a long think like this is uzu working through the problem on your iPhone, one token at a time.")
        }
        if lower.contains("date") || lower.contains("today") || lower.contains("time") {
            let now = Date.now.formatted(.dateTime.weekday(.wide).day().month(.wide).hour().minute())
            return DemoScript(
                thinking: "They want the current date. I can read it from the device clock.",
                answer: "It's \(now) on this iPhone.")
        }
        return DemoScript(
            thinking: "Let me read that carefully and answer plainly. Nothing here needs to leave the device, so I can work from what I know.",
            answer: """
                This is the demo engine, so the answer is a stand-in, but everything around it is real: the model loaded on this iPhone, read your prompt, thought it through, and is now writing word by word.

                In the app the same steps come from **uzu**, running the model on Apple silicon. Nothing you type is sent anywhere.

                - Reading: the cat looks at your words
                - Thinking: it looks up and drifts
                - Writing: its eyes follow the text
                """)
    }
}

extension DemoScript {
    /// Answers for the requests the demo's voice input "hears" (VoiceRecorder.samples), so a
    /// dictated question gets a real-looking think and answer. Checked before the general scripts.
    fileprivate static func voiceScript(_ lower: String) -> DemoScript? {
        if lower.contains("porto") {
            return DemoScript(
                thinking: """
                    A relaxed weekend in Porto, with coffee and a day by the sea. Relaxed means one area per half day and no early starts. Porto is steep, so do the Ribeira climb once and take the funicular back up. The sea day fits best on Sunday: Foz do Douro is a tram or a short ride away, with a long seafront walk. For coffee, the specialty places sit around Bolhão and Cedofeita. Keep it short and practical.
                    """,
                answer: """
                    A slow weekend with good coffee and a day on the coast:

                    **Saturday: the old town**
                    - Coffee near Bolhão market, then wander down through Ribeira to the river
                    - Lunch: grilled fish on the quay, or a francesinha if you're hungry
                    - Afternoon: cross the Dom Luís I bridge to Gaia for a port cellar tour
                    - Evening: the funicular back up, dinner in Cedofeita

                    **Sunday: by the sea**
                    - Tram 1 along the river to Foz do Douro
                    - Walk the seafront to Matosinhos and its lighthouse
                    - Lunch: fresh seafood in Matosinhos, cooked on outdoor grills
                    - Sunset with a coffee at a beach café before heading back

                    Bring comfortable shoes: Porto is all hills and cobbles.
                    """)
        }
        if lower.contains("working from home") {
            return DemoScript(
                thinking: """
                    Pros and cons of working from home, three short bullets each. Pros: no commute, more control over focus time, flexibility around life. Cons: weaker connection with the team, work and home blur together, and fewer chances to learn by overhearing. Keep each bullet to one line so it scans.
                    """,
                answer: """
                    **Pros**
                    - No commute: time and money back every day
                    - Deep work is easier without office interruptions
                    - Flexible hours fit around errands, family and energy

                    **Cons**
                    - Harder to build relationships and stay in the loop
                    - Work and home blur, so switching off takes effort
                    - Less learning by osmosis from people around you
                    """)
        }
        if lower.contains("feta") || lower.contains("cook tonight") {
            return DemoScript(
                thinking: """
                    Eggs, spinach and feta. That's a classic combination. Quickest options: a frittata, shakshuka-style eggs if they have tomatoes, or scrambled eggs with wilted spinach. A frittata is the most complete dinner and uses all three. Give one recipe properly, then two quick alternatives.
                    """,
                answer: """
                    A **spinach and feta frittata** uses all three and takes about 20 minutes.

                    1. Heat the grill. Wilt two big handfuls of spinach in an ovenproof pan with a little oil, then squeeze out the water.
                    2. Beat 6 eggs with salt and pepper, pour them over the spinach and crumble the feta on top.
                    3. Cook on a low heat for 6–8 minutes until the edges set.
                    4. Finish under the grill for 3–4 minutes until puffed and golden.

                    Serve warm with bread or a salad.

                    **Quicker ideas**
                    - Scrambled eggs folded with spinach and feta on toast
                    - Baked eggs: spinach and feta in a dish, crack eggs on top, 12 minutes in the oven
                    """)
        }
        if lower.contains("reminder") || lower.contains("deadline") {
            return DemoScript(
                thinking: """
                    A friendly reminder about Friday's deadline. Warm, short, no pressure, but clear on what's due and when. Offer help for anyone who's stuck. End positively.
                    """,
                answer: """
                    Here's a reminder you can send as is:

                    > Hi team,
                    >
                    > Quick reminder that our deadline is this **Friday**. If you can, please have your part ready by Thursday evening so there's time for a final review.
                    >
                    > If anything's blocking you or you need a hand, just shout: happy to help.
                    >
                    > Thanks, everyone. Nearly there!
                    """)
        }
        if lower.contains("compound interest") {
            return DemoScript(
                thinking: """
                    Explain compound interest to a beginner. Start with the idea, interest earning interest, then a small concrete example with round numbers. 1,000 at 5% a year: 1,050 after year one, 1,102.50 after year two. Compare with simple interest. Mention time is the big lever. Avoid formulas until the end, and keep the one formula optional.
                    """,
                answer: """
                    Compound interest is **interest earning interest**.

                    Say you save **1,000** at **5% a year**:
                    - After year 1 you earn 50, so you have **1,050**
                    - In year 2 you earn 5% of 1,050, which is 52.50, so you have **1,102.50**
                    - Each year the interest is a little bigger, because it's worked out on a bigger amount

                    With simple interest you'd earn the same 50 every year. With compounding, after 30 years that 1,000 grows to about **4,300**, without adding anything.

                    The big lever is **time**: starting early matters more than the rate.

                    If you like formulas: amount = start × (1 + rate)^years.
                    """)
        }
        if lower.contains("thank-you") || lower.contains("neighbour") {
            return DemoScript(
                thinking: """
                    A short thank-you note to a neighbour for watering the plants. Warm and personal, two or three sentences. Mention the plants survived thanks to them and offer something in return.
                    """,
                answer: """
                    > Hi! Thank you so much for watering my plants while I was away. They're all alive and looking happier than when I left, which is entirely down to you. Let me know whenever I can return the favour, and there's a coffee on me next time you're free.
                    """)
        }
        return nil
    }
}

private extension String {
    /// Words with their trailing whitespace, so streaming keeps line breaks.
    var words: [String] {
        var result: [String] = []
        var current = ""
        for character in self {
            if character.isWhitespace {
                current.append(character)
            } else {
                if let last = current.last, last.isWhitespace {
                    result.append(current)
                    current = ""
                }
                current.append(character)
            }
        }
        if !current.isEmpty { result.append(current) }
        return result
    }
}
