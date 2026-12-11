import Foundation

/// A believable chat history for demos and screen recordings: everyday uses, a file attachment,
/// a long think, code, and a few models. Loaded from Settings; it replaces what's there.
enum SampleChats {
    /// Every sample answer comes from the thinking model, so each shows its "Thought for".
    private static let qwen = "Qwen/Qwen3.5-9B"

    static func make(now: Date = .now) -> [Conversation] {
        var chats: [Conversation] = []
        func add(_ title: String, hoursAgo: Double, systemPrompt: String? = nil, _ messages: [StoredMessage]) {
            chats.append(
                Conversation(
                    title: title, messages: messages, updatedAt: now.addingTimeInterval(-hoursAgo * 3600),
                    systemPrompt: systemPrompt))
        }

        add("Three days in Lisbon", hoursAgo: 0.3, [
            user("Plan three relaxed days in Lisbon for two. We like food, views and walking, not museums."),
            reply(
                """
                Here's an easy pace with a view every day:

                **Day 1: Alfama and the castle**
                - Morning coffee at a *miradouro*: Santa Luzia, then Portas do Sol
                - Wander down through Alfama's lanes; lunch on grilled sardines
                - Sunset from the castle walls

                **Day 2: Belém and the river**
                - Tram 15 to Belém; pastéis de nata at the original bakery
                - Walk the waterfront to the MAAT roof
                - Dinner back in Cais do Sodré, Time Out Market for variety

                **Day 3: Príncipe Real and Bairro Alto**
                - Brunch, the Saturday market, the garden with the giant cedar
                - Viewpoint at São Pedro de Alcântara
                - Fado in a small *tasca*: book ahead

                Wear proper shoes: the hills and the cobbles are real.
                """, model: qwen, speed: 14, thinking: ("Relaxed pace, food and views, no museums. One area per day so it stays walkable; climbs in the morning, river at sunset.", 2.6)),
            user("Where should we stay?"),
            reply(
                """
                For this plan, **Chiado** or **Príncipe Real**: central, flat-ish by Lisbon standards and close to trams. Alfama is charming but steep and noisy at night in summer.
                """, model: qwen, speed: 15, thinking: ("They follow the plan, so stay central and near trams. Alfama is lovely but steep and loud at night.", 1.4)),
        ])

        add("Notes from Monday's planning", hoursAgo: 3, [
            StoredMessage(
                role: .user, text: "Summarise this and pull out the action items with owners.",
                attachments: [
                    Attachment(
                        name: "planning-notes.md",
                        text: """
                        Planning, Monday
                        - Launch moved to the 18th; Sam checks the store listing
                        - Onboarding copy still too long, Priya to cut to three screens
                        - Crash on older phones when the model loads; Lee to repro on an iPhone 13
                        - Pricing page: decide between two tiers or three by Friday (Alex)
                        """)
                ]),
            reply(
                """
                **Summary:** the launch moves to the 18th. Before then the team is tightening onboarding, fixing a crash on older phones and settling pricing.

                **Action items**
                1. **Sam:** check the store listing for the new date
                2. **Priya:** cut onboarding to three screens
                3. **Lee:** reproduce the model-load crash on an iPhone 13
                4. **Alex:** choose two or three pricing tiers by Friday
                """, model: qwen, speed: 33, thinking: ("Four notes. Summarise in one sentence, then list each action with its owner and any deadline.", 1.9)),
        ])

        add("Is six hours of sleep enough?", hoursAgo: 7, [
            user("Is six hours of sleep enough if I nap during the day?"),
            reply(
                """
                For most adults, six hours is a little short: the usual range is seven to nine. A nap helps, but it doesn't fully replace night sleep.

                - **Short naps (10–20 min)** sharpen focus without grogginess.
                - **Long naps (60–90 min)** can make up some lost sleep, but late in the day they make falling asleep harder.
                - **Consistency matters more than totals:** the same wake time every day does a lot.

                If you feel fine, stay alert through the afternoon and don't need caffeine to function, you may be one of the people who do well on less. If not, try moving bedtime 20 minutes earlier for a week.
                """, model: qwen, speed: 13,
                thinking: (
                    """
                    The question is about total sleep with naps. Recommendations for adults are 7–9 hours. Naps can partly offset a deficit but night sleep has more deep and REM cycles. I should give a practical answer: short vs long naps, timing, consistency, and a simple self-check rather than a medical claim.
                    """, 3.4)),
        ])

        add("Reply to my landlord about the heater", hoursAgo: 26, [
            user("Help me write a polite but firm message to my landlord. The heater has been broken for a week and I already reported it twice."),
            reply(
                """
                Here's a version you can send as it is:

                > Hi Mark,
                >
                > I'm following up on the broken heater I reported on the 2nd and the 5th. It has now been a week without heating, and the flat is getting quite cold at night.
                >
                > Could you let me know by Thursday when a repair is booked? If it helps, I'm home on weekday mornings to let someone in.
                >
                > Thanks,
                > Jamie

                It's specific about the dates, asks for one clear thing and makes saying yes easy.
                """, model: qwen, speed: 31, thinking: ("Polite but firm: dates of the earlier reports, one clear ask with a deadline, and make access easy.", 2.2)),
            user("Make it a bit warmer."),
            reply(
                """
                > Hi Mark, hope you're well!
                >
                > Just checking in on the heater: it's been out for about a week now (I mentioned it on the 2nd and 5th), and the evenings are getting chilly.
                >
                > Would you be able to let me know by Thursday when someone can come by? I'm around most weekday mornings if that's easiest.
                >
                > Thanks so much,
                > Jamie
                """, model: qwen, speed: 32, thinking: ("Same content, friendlier tone: a greeting, softer phrasing, keep the dates and the Thursday ask.", 1.1)),
        ])

        add("Debounce a search field in SwiftUI", hoursAgo: 30, [
            user("How do I debounce a search field in SwiftUI so I don't search on every keystroke?"),
            reply(
                """
                Use `.task(id:)`: it cancels the previous task each time the text changes, so a short sleep becomes a debounce.

                ```swift
                struct SearchView: View {
                    @State private var query = ""
                    @State private var results: [Item] = []

                    var body: some View {
                        List(results) { Text($0.title) }
                            .searchable(text: $query)
                            .task(id: query) {
                                try? await Task.sleep(for: .milliseconds(300))
                                guard !Task.isCancelled else { return }
                                results = await search(query)
                            }
                    }
                }
                ```

                No Combine, no timers, and it cleans itself up when the view goes away.
                """, model: qwen, speed: 14, thinking: ("SwiftUI debounce: .task(id:) cancels on every change, so a short sleep does it without Combine.", 2.4)),
            user("And how do I show a spinner while it searches?"),
            reply(
                """
                Keep a flag next to the results and flip it around the search:

                ```swift
                @State private var isSearching = false

                .task(id: query) {
                    try? await Task.sleep(for: .milliseconds(300))
                    guard !Task.isCancelled else { return }
                    isSearching = true
                    results = await search(query)
                    isSearching = false
                }
                .overlay { if isSearching { ProgressView() } }
                ```
                """, model: qwen, speed: 14, thinking: ("Add a loading flag set around the awaited search and an overlay that shows while it's true.", 1.3)),
        ])

        add("Dinner from what's in the fridge", hoursAgo: 50, [
            user("I have eggs, spinach, half an onion, feta and some old bread. Dinner for one in 20 minutes?"),
            reply(
                """
                **Spinach and feta strata, skillet-style** (about 20 min)

                1. Cube the bread and toast it in a pan with a little oil until crisp.
                2. Add the sliced onion; cook 3–4 minutes.
                3. Stir in the spinach until it wilts.
                4. Beat 3 eggs with salt and pepper, pour over, crumble the feta on top.
                5. Lid on, low heat, 6–8 minutes until just set.

                A squeeze of lemon or a pinch of chilli at the end lifts it.
                """, model: qwen, speed: 35, thinking: ("Eggs, spinach, onion, feta, bread, 20 minutes, one pan: a skillet strata fits.", 1.7)),
        ])

        add("What does APR actually mean?", hoursAgo: 170, systemPrompt: "Explain things simply, like to a friend.", [
            user("What does APR actually mean on my credit card?"),
            reply(
                """
                APR is the yearly price of borrowing on the card, as a percentage.

                Say your APR is 24% and you leave £500 unpaid: roughly 2% a month gets added, about £10 in the first month, and it compounds if you keep carrying it.

                The key bit: **if you pay the full balance every month, APR usually doesn't matter**, because you're not borrowing.
                """, model: qwen, speed: 32, thinking: ("Simple, like to a friend: what APR is, a small worked example, and the point about paying in full.", 1.8)),
        ])

        return chats
    }

    private static func user(_ text: String) -> StoredMessage {
        StoredMessage(role: .user, text: text)
    }

    private static func reply(
        _ text: String, model: String, speed: Double, thinking: (text: String, seconds: Double)?
    ) -> StoredMessage {
        let tokens = Int(Double(text.count) / 4.2)
        let writing = Double(tokens) / speed
        return StoredMessage(
            role: .assistant,
            text: text,
            reasoning: thinking?.text,
            thinkingSeconds: thinking?.seconds,
            stats: ReplyStats(
                timeToFirstToken: 0.18 + (thinking?.seconds ?? 0),
                tokensPerSecond: speed,
                outputTokens: tokens,
                memoryUsedBytes: 9_800_000_000,
                energyJoules: writing * 5.2,
                totalTime: 0.18 + (thinking?.seconds ?? 0) + writing),
            modelID: model)
    }
}
