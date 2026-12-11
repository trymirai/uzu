import SwiftUI

/*
 * Petting uzu on the new-chat screen, as on the Mac: tap the cat or stroke across its head and it
 * goes happy (^ ^ eyes), leans after your finger, a heart floats up from each
 * stroke, and the line under the title purrs instead. It settles back shortly after you stop.
 */

/// The petting state the new-chat screen reads: whether uzu is being petted, and what it says.
@MainActor
@Observable
final class CatPetting {
    /// What uzu says while petted, in place of the second line.
    static let lines = [
        "Prrr… that's the spot",
        "Mrrp. Right behind the ears",
        "Purring at full power",
        "Okay, five more minutes",
        "Best part of my day",
        "Don't stop now",
        "You've done this before",
        "Prrr… I could get used to this",
    ]

    /// Where the pettable cat is on screen, so the drawer's sideways drag leaves strokes that start
    /// on it alone. Decided from where the drag began, so it never depends on which gesture fires first.
    static var frame: CGRect = .null

    static func covers(_ point: CGPoint) -> Bool { frame.contains(point) }

    /// Petting lasts this long after the last stroke; a heart lives this long.
    static let hold: Duration = .milliseconds(750)
    static let heartLife: Duration = .milliseconds(1100)

    struct Heart: Identifiable {
        let id: Int
        let x: CGFloat
        let drift: CGFloat
        let size: CGFloat
    }

    private(set) var isPetting = false
    private(set) var hearts: [Heart] = []
    /// Where the finger is across the cat, -1…1, while it strokes.
    private(set) var lean: CGFloat = 0
    /// Where the finger is across the cat, -1…1, while it's down (a tap holds it a moment), for the ears.
    private(set) var touch: CGFloat?
    /// Bumps once per stroke, for the haptic.
    private(set) var strokes = 0

    private var lineIndex = -1
    private var nextHeart = 0
    private var holdTask: Task<Void, Never>?
    private var touchTask: Task<Void, Never>?
    private var stroking = false

    var line: String? { isPetting && lineIndex >= 0 ? Self.lines[lineIndex] : nil }

    /// One stroke or tap at `x` along a cat `width` wide.
    func pet(at x: CGFloat, width: CGFloat) {
        if !isPetting {
            // A new line each round, never the same as the last.
            var next = Int.random(in: 0..<Self.lines.count)
            if next == lineIndex { next = (next + 1) % Self.lines.count }
            lineIndex = next
        }
        isPetting = true
        strokes += 1
        if width > 0 { touch = max(-1, min(1, (x - width / 2) / (width / 2))) }
        if !stroking {
            touchTask?.cancel()
            touchTask = Task {
                try? await Task.sleep(for: .milliseconds(300))
                guard !Task.isCancelled, !stroking else { return }
                touch = nil
            }
        }

        nextHeart += 1
        let id = nextHeart
        // Varied drift and size without randomness, so neighbours never match.
        let heart = Heart(
            id: id,
            x: min(width - 16, max(16, x)),
            drift: CGFloat((id * 37) % 21 - 10),
            size: CGFloat(14 + (id * 13) % 7)
        )
        hearts = Array(hearts.suffix(11)) + [heart]
        Task {
            try? await Task.sleep(for: Self.heartLife)
            hearts.removeAll { $0.id == id }
        }

        holdTask?.cancel()
        holdTask = Task {
            try? await Task.sleep(for: Self.hold)
            guard !Task.isCancelled else { return }
            isPetting = false
        }
    }

    func follow(_ position: CGFloat?) {
        lean = position ?? 0
        stroking = position != nil
        touch = position
    }
}

extension View {
    /// Makes a cat pettable: taps and strokes feed `petting`, hearts rise over it, and it leans and
    /// purrs while petted. A double tap still reaches anything underneath (the bird game).
    func pettable(_ petting: CatPetting) -> some View {
        modifier(Pettable(petting: petting))
    }
}

private struct Pettable: ViewModifier {
    let petting: CatPetting

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var width: CGFloat = 0
    /// The current stroke: which way it's going and where that started.
    @State private var stroke: (x: CGFloat, direction: CGFloat, from: CGFloat)?

    /// A stroke counts each time the finger has travelled this far in one direction.
    private static let reach: CGFloat = 24

    func body(content: Content) -> some View {
        let lean = reduceMotion ? 0 : petting.lean
        content
        // Leans after the finger from the bottom of the face, like a head on a neck.
        .rotationEffect(.degrees(lean * 5), anchor: UnitPoint(x: 0.5, y: 0.9))
        .offset(x: lean * 2)
        .animation(.spring(duration: 0.3, bounce: 0.3), value: lean)
        .overlay(alignment: .topLeading) {
            ZStack(alignment: .topLeading) {
                ForEach(petting.hearts) { heart in
                    FloatingHeart(heart: heart, reduceMotion: reduceMotion)
                }
            }
            .allowsHitTesting(false)
        }
        .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { frame in
            width = frame.width
            CatPetting.frame = frame
        }
        .onDisappear { CatPetting.frame = .null }
        .simultaneousGesture(
            SpatialTapGesture().onEnded { value in petting.pet(at: value.location.x, width: width) }
        )
        .simultaneousGesture(
            DragGesture(minimumDistance: 6)
                .onChanged { value in strokeMoved(to: value.location.x) }
                .onEnded { _ in
                    stroke = nil
                    petting.follow(nil)
                }
        )
        .sensoryFeedback(.impact(flexibility: .soft, intensity: 0.6), trigger: petting.strokes)
        .accessibilityAction(named: "Pet uzu") { petting.pet(at: width / 2, width: width) }
    }

    private func strokeMoved(to x: CGFloat) {
        if width > 0 { petting.follow(max(-1, min(1, (x - width / 2) / (width / 2)))) }
        guard let previous = stroke else {
            stroke = (x, 0, x)
            return
        }
        let direction: CGFloat = x > previous.x ? 1 : x < previous.x ? -1 : previous.direction
        var from = direction == previous.direction ? previous.from : previous.x
        if abs(x - from) >= Self.reach {
            petting.pet(at: x, width: width)
            from = x
        }
        stroke = (x, direction, from)
    }
}

/// One heart: rises from the cat's head with a soft pop, drifts a little, blurs away.
private struct FloatingHeart: View {
    let heart: CatPetting.Heart
    let reduceMotion: Bool
    /// Flips on appear: the keyframes play once from the first frame.
    @State private var launched = false

    private struct Frame {
        var x: CGFloat = 0
        var y: CGFloat = 0
        var scale: CGFloat = 0.6
        var opacity: Double = 0
        var blur: CGFloat = 2
    }

    var body: some View {
        HeartShape()
            .fill(Color(red: 1, green: 0.478, blue: 0.612))
            .frame(width: heart.size, height: heart.size)
            .keyframeAnimator(initialValue: Frame(), trigger: launched) { view, frame in
                view
                    .scaleEffect(frame.scale)
                    .blur(radius: frame.blur)
                    .opacity(frame.opacity)
                    .offset(x: frame.x, y: frame.y)
            } keyframes: { _ in
                // Reduce Motion: no travel, just a soft fade.
                let pop = reduceMotion ? 0.0 : 0.24
                let rest = reduceMotion ? 0.7 : 0.86
                KeyframeTrack(\.y) {
                    LinearKeyframe(reduceMotion ? 0 : -14, duration: pop, timingCurve: .circularEaseOut)
                    CubicKeyframe(reduceMotion ? 0 : -54, duration: rest)
                }
                KeyframeTrack(\.x) {
                    LinearKeyframe(reduceMotion ? 0 : heart.drift * 0.3, duration: pop)
                    CubicKeyframe(reduceMotion ? 0 : heart.drift, duration: rest)
                }
                KeyframeTrack(\.scale) {
                    CubicKeyframe(reduceMotion ? 1 : 1.05, duration: pop)
                    CubicKeyframe(reduceMotion ? 1 : 0.9, duration: rest)
                }
                KeyframeTrack(\.opacity) {
                    CubicKeyframe(reduceMotion ? 0.9 : 1, duration: pop)
                    CubicKeyframe(0, duration: rest)
                }
                KeyframeTrack(\.blur) {
                    CubicKeyframe(0, duration: pop)
                    CubicKeyframe(reduceMotion ? 0 : 3, duration: rest)
                }
            }
            .offset(x: heart.x - heart.size / 2, y: 12)
            .onAppear { launched = true }
    }
}

/// The Mac heart, from its 24 pt drawing.
private struct HeartShape: Shape {
    func path(in rect: CGRect) -> Path {
        let s = min(rect.width, rect.height) / 24
        func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: rect.minX + x * s, y: rect.minY + y * s) }
        var path = Path()
        path.move(to: p(12, 21))
        path.addCurve(to: p(2.4, 11.8), control1: p(12, 21), control2: p(4.5, 16.4))
        path.addCurve(to: p(6.7, 4.5), control1: p(0.9, 8.5), control2: p(3, 4.5))
        path.addCurve(to: p(11, 6.9), control1: p(8.8, 4.5), control2: p(10.3, 5.7))
        path.addLine(to: p(13, 6.9))
        path.addCurve(to: p(17.3, 4.5), control1: p(13.7, 5.7), control2: p(15.2, 4.5))
        path.addCurve(to: p(21.6, 11.8), control1: p(21, 4.5), control2: p(23.1, 8.5))
        path.addCurve(to: p(12, 21), control1: p(19.5, 16.4), control2: p(12, 21))
        path.closeSubpath()
        return path
    }
}
