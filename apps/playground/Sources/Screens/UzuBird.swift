import ComposableArchitecture
import SwiftUI

/*
 * Uzu bird: the Mac app's tiny flappy game, for passing a long think, adapted to the phone.
 * The cat is the bird and the pipes are drawn like its brackets. The way in is hidden: a double
 * tap on a cat. Full screen; a touch anywhere flaps, on touch-down, so it never feels late.
 */

/// Whether the game is open, held above the chat so it survives the reply finishing underneath.
@MainActor
@Observable
final class UzuBirdHost {
    var isOpen = false
    /// Opened while a reply was being written: offer the way back once it lands.
    var waitingForAnswer = false

    func open(whileGenerating: Bool) {
        waitingForAnswer = whileGenerating
        isOpen = true
    }
}

/// A cat that opens the game on a double tap.
struct BirdTrigger: ViewModifier {
    @Environment(UzuBirdHost.self) private var bird
    @SharedReader(.generation) private var generation

    func body(content: Content) -> some View {
        content
            // Small avatars get a finger-sized target.
            .contentShape(Rectangle().inset(by: -11))
            .onTapGesture(count: 2) { bird.open(whileGenerating: generation != nil) }
    }
}

extension View {
    func opensUzuBird() -> some View { modifier(BirdTrigger()) }
}

// MARK: - The game

@MainActor
@Observable
final class BirdGame {
    /// `ready` only covers the full-screen cover sliding up: pipes are already in place, and the
    /// run starts by itself, already on its way up, as on the Mac.
    enum Phase { case ready, playing, over }

    struct Pipe {
        var x: CGFloat
        var gapY: CGFloat
        var passed = false
    }

    static let cat: CGFloat = 56
    static let hit: CGFloat = 30  // forgiving hitbox inside the drawing
    static let line: CGFloat = 4  // pipe stroke, close to the cat's own weight at this size
    static let gravity: CGFloat = 1500  // pt/s²
    static let flapSpeed: CGFloat = -440  // pt/s
    static let speed: CGFloat = 150  // pt/s
    static let pipeWidth: CGFloat = 60
    static let gap: CGFloat = 190
    static let spacing: CGFloat = 240

    private(set) var phase = Phase.ready
    private(set) var score = 0
    private(set) var y: CGFloat = 0
    private(set) var vy: CGFloat = 0
    private(set) var pipes: [Pipe] = []
    private(set) var flappedAt: CFTimeInterval = 0
    /// Bumps per flap, for haptics.
    private(set) var flaps = 0

    @ObservationIgnored var field = CGSize(width: 400, height: 800)
    /// Keeps pipe gaps clear of the close button above and the score below.
    @ObservationIgnored var insets = EdgeInsets()
    @ObservationIgnored private var link: CADisplayLink?
    @ObservationIgnored private var lastTime: CFTimeInterval?

    var catX: CGFloat { field.width * 0.22 }
    var justFlapped: Bool { CACurrentMediaTime() - flappedAt < 0.22 }
    var tilt: Double { phase == .playing ? Double(max(-25, min(60, vy / 9))) : 0 }

    func prepare(in size: CGSize, insets: EdgeInsets) {
        stop()
        field = size
        self.insets = insets
        y = size.height * 0.45 - Self.cat / 2
        vy = 0
        score = 0
        // The first pipe is already on screen, about two seconds away.
        pipes = [newPipe(at: size.width * 0.95), newPipe(at: size.width * 0.95 + Self.spacing)]
        phase = .ready
    }

    func start() {
        guard phase == .ready else { return }
        phase = .playing
        startLoop()
        flap()
    }

    /// A touch: flaps (and starts the run if it hasn't yet).
    func flap() {
        switch phase {
        case .ready:
            start()
        case .playing:
            vy = Self.flapSpeed
            flappedAt = CACurrentMediaTime()
            flaps += 1
        case .over:
            break
        }
    }

    func playAgain() {
        prepare(in: field, insets: insets)
        start()
    }

    func stop() {
        link?.invalidate()
        link = nil
        lastTime = nil
    }

    private func newPipe(at x: CGFloat) -> Pipe {
        let top = insets.top + 40
        let bottom = field.height - insets.bottom - 40
        let range = max(bottom - top - Self.gap, 1)
        return Pipe(x: x, gapY: top + .random(in: 0...range))
    }

    private func startLoop() {
        stop()
        let link = CADisplayLink(target: Ticker(game: self), selector: #selector(Ticker.tick(_:)))
        link.add(to: .main, forMode: .common)
        self.link = link
    }

    fileprivate func step(_ time: CFTimeInterval) {
        let dt = CGFloat(min(0.05, time - (lastTime ?? time)))
        lastTime = time
        guard phase == .playing else { return }

        vy += Self.gravity * dt
        y += vy * dt
        for index in pipes.indices { pipes[index].x -= Self.speed * dt }
        if let first = pipes.first, first.x < -Self.pipeWidth - Self.line {
            pipes.removeFirst()
            pipes.append(newPipe(at: (pipes.last?.x ?? field.width) + Self.spacing))
        }

        let cx = catX + Self.cat / 2
        let cy = y + Self.cat / 2
        let half = Self.hit / 2
        var crashed = cy - half < 0 || cy + half > field.height
        for index in pipes.indices {
            let pipe = pipes[index]
            let overlapsX = cx + half > pipe.x && cx - half < pipe.x + Self.pipeWidth
            if overlapsX && (cy - half < pipe.gapY || cy + half > pipe.gapY + Self.gap) { crashed = true }
            if !pipe.passed && pipe.x + Self.pipeWidth < cx {
                pipes[index].passed = true
                score += 1
            }
        }
        if crashed {
            phase = .over
            stop()
        }
    }
}

/// CADisplayLink holds its target strongly; this keeps it from holding the game.
private final class Ticker: NSObject {
    weak var game: BirdGame?

    init(game: BirdGame) { self.game = game }

    @MainActor @objc func tick(_ link: CADisplayLink) {
        guard let game else { return link.invalidate() }
        game.step(link.targetTimestamp)
    }
}

struct UzuBirdView: View {
    @Environment(UzuBirdHost.self) private var host
    @SharedReader(.generation) private var generation
    @Environment(\.dismiss) private var dismiss
    @AppStorage("uzuBird.best") private var best = 0
    @State private var game = BirdGame()
    @State private var touching = false

    private var answerReady: Bool { host.waitingForAnswer && generation == nil }

    var body: some View {
        GeometryReader { screen in
            ZStack {
                Color.surface
                    .ignoresSafeArea()

                field
                    .contentShape(.rect)
                    // Flap on touch-down, not on release.
                    .gesture(
                        DragGesture(minimumDistance: 0)
                            .onChanged { _ in
                                guard !touching else { return }
                                touching = true
                                game.flap()
                            }
                            .onEnded { _ in touching = false }
                    )
                    .ignoresSafeArea()

                // The score and close button sit inside the safe area on every edge; the system
                // places them, so a bar on a side or the Dynamic Island never covers them.
                chrome
                    .padding(.horizontal, 16)

                if game.phase == .over {
                    gameOver
                        .transition(.opacity.combined(with: .scale(scale: 0.96)))
                }
            }
            // The run is laid out for the field it starts in. When the screen changes under it
            // (the Duo folding or unfolding), it starts over on the new field rather than flying
            // through pipes placed for the old one.
            .onChange(of: Playfield(screen), initial: true) { _, playfield in
                game.prepare(in: playfield.size, insets: playfield.insets)
            }
        }
        .task {
            // Starts once the cover has finished sliding up.
            try? await Task.sleep(for: .seconds(0.45))
            game.start()
        }
        .animation(Motion.settle, value: game.phase)
        .animation(Motion.settle, value: answerReady)
        .sensoryFeedback(.impact(weight: .light, intensity: 0.7), trigger: game.flaps)
        .sensoryFeedback(.selection, trigger: game.score)
        .sensoryFeedback(.error, trigger: game.phase) { _, new in new == .over }
        .onChange(of: game.phase) { _, phase in
            if phase == .over, game.score > best { best = game.score }
        }
        .onDisappear { game.stop() }
    }

    /// The whole screen the field covers, and how far its top and bottom reach under bars.
    private struct Playfield: Equatable {
        let size: CGSize
        let insets: EdgeInsets

        init(_ screen: GeometryProxy) {
            let safe = screen.safeAreaInsets
            size = CGSize(
                width: screen.size.width + safe.leading + safe.trailing,
                height: screen.size.height + safe.top + safe.bottom)
            insets = EdgeInsets(top: safe.top + 44, leading: 0, bottom: safe.bottom + 72, trailing: 0)
        }
    }

    // MARK: - Field

    private var field: some View {
        ZStack(alignment: .topLeading) {
            Canvas { context, _ in
                let ink = GraphicsContext.Shading.color(.textPrimary)
                let style = StrokeStyle(lineWidth: BirdGame.line, lineCap: .round, lineJoin: .round)
                for pipe in game.pipes {
                    context.stroke(bracket(x: pipe.x, from: -8, to: pipe.gapY, opensUp: false), with: ink, style: style)
                    context.stroke(
                        bracket(x: pipe.x, from: pipe.gapY + BirdGame.gap, to: game.field.height + 8, opensUp: true),
                        with: ink, style: style)
                }
            }

            UzuCat(mood: catMood, size: BirdGame.cat, animated: game.phase == .over)
                .rotationEffect(.degrees(game.tilt))
                .offset(x: game.catX, y: game.y)
        }
        .accessibilityElement()
        .accessibilityLabel("Uzu bird. Tap anywhere to fly.")
        .accessibilityAddTraits(.allowsDirectInteraction)
    }

    /// Flying, the cat holds still and is pleased on each flap; a crash brings the dazed face.
    private var catMood: UzuCat.Mood {
        switch game.phase {
        case .ready: .idle
        case .playing: game.justFlapped ? .happy : .idle
        case .over: .loading
        }
    }

    /// A pipe drawn like the cat's bracket: three sides, the open side off screen.
    private func bracket(x: CGFloat, from top: CGFloat, to bottom: CGFloat, opensUp: Bool) -> Path {
        let w = BirdGame.pipeWidth
        let r: CGFloat = 16
        var path = Path()
        if opensUp {
            path.move(to: CGPoint(x: x, y: bottom))
            path.addLine(to: CGPoint(x: x, y: top + r))
            path.addArc(tangent1End: CGPoint(x: x, y: top), tangent2End: CGPoint(x: x + w, y: top), radius: r)
            path.addArc(tangent1End: CGPoint(x: x + w, y: top), tangent2End: CGPoint(x: x + w, y: bottom), radius: r)
            path.addLine(to: CGPoint(x: x + w, y: bottom))
        } else {
            path.move(to: CGPoint(x: x, y: top))
            path.addLine(to: CGPoint(x: x, y: bottom - r))
            path.addArc(tangent1End: CGPoint(x: x, y: bottom), tangent2End: CGPoint(x: x + w, y: bottom), radius: r)
            path.addArc(tangent1End: CGPoint(x: x + w, y: bottom), tangent2End: CGPoint(x: x + w, y: top), radius: r)
            path.addLine(to: CGPoint(x: x + w, y: top))
        }
        return path
    }

    // MARK: - Chrome

    /// Close (and the way back to an answer) up top, beside the Dynamic Island; the score at the
    /// bottom, where nothing covers it.
    private var chrome: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Button { dismiss() } label: { GlassLabel(icon: .close) }
                    .buttonStyle(.pressable)
                    .accessibilityLabel("Close game")
                Spacer(minLength: 0)
                if answerReady && game.phase != .over {
                    Button { dismiss() } label: { PrimaryGlassLabel(title: "Answer ready") }
                        .buttonStyle(.pressable)
                        .accessibilityHint("Back to chat")
                        .transition(.opacity.combined(with: .scale(scale: 0.9)))
                }
            }
            Spacer()
            if game.phase != .over {
                VStack(spacing: 2) {
                    Text("\(game.score)")
                        .font(.system(size: 44, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(Color.textPrimary)
                        .contentTransition(.numericText(value: Double(game.score)))
                        .animation(Motion.press, value: game.score)
                    Text(best > 0 ? "Best \(best)" : "Tap anywhere to fly")
                        .font(.footnote.weight(.medium))
                        .monospacedDigit()
                        .foregroundStyle(Color.textMuted)
                }
                .padding(.bottom, 8)
                .allowsHitTesting(false)
                .accessibilityElement(children: .combine)
            }
        }
    }

    private var gameOver: some View {
        VStack(spacing: 4) {
            Text("Score \(game.score)")
                .font(.title2.weight(.semibold))
                .foregroundStyle(Color.textPrimary)
                .monospacedDigit()
            Text(game.score > 0 && game.score >= best ? "New best" : "Best \(max(best, game.score))")
                .font(.subheadline)
                .foregroundStyle(Color.textMuted)
                .monospacedDigit()
            VStack(spacing: 8) {
                Button { game.playAgain() } label: { PrimaryGlassLabel(title: "Play again", height: 48, width: 200) }
                    .buttonStyle(.pressable)
                Button { dismiss() } label: {
                    GlassLabel(title: answerReady ? "Back to answer" : "Back to chat", height: 48, width: 200)
                }
                .buttonStyle(.pressable)
            }
            .padding(.top, 20)
        }
        .padding(.horizontal, 32)
        .padding(.vertical, 28)
        .glassEffect(.regular, in: .rect(cornerRadius: 32))
    }
}
