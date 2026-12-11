import SwiftUI

/// The uzu cat from the Mac app: rounded brackets with set-in ears and two pill eyes,
/// drawn on the same 160-unit grid (apps/mirai-gui/client/src/components/uzu-cat).
/// Its eyes say what the engine is doing.
struct UzuCat: View {
    enum Mood: Equatable {
        case idle
        /// Looking down at the composer; 0 is the start of the line, 1 the end.
        case watching(Double)
        case loading
        case reading
        case thinking
        case writing
        case sleeping
        /// "Stays on device": the brackets close into an iPhone, it blinks at you, then opens back up.
        case onDevice
        /// The launch: a beat, then the Mac cat's happy smile (eyes to soft v's), then back.
        case hello
        /// The happy v-eyes, held: the bird game's pleased flap.
        case happy
        /// The eyes turned into a page of text (the Mac's writing look), held still: reasoning, opened.
        case lines
    }

    var mood: Mood = .idle
    var size: CGFloat = 112
    /// Off for avatars on finished answers: a still cat costs nothing to draw.
    var animated = true
    var color: Color = .textPrimary
    /// Being petted: both ears fold back, the one nearer the finger further. `touch` is where the
    /// finger is across the head, -1…1, while it's down.
    var petted = false
    var touch: CGFloat? = nil

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var tracker = FaceTracker()

    var body: some View {
        let moving = animated && !reduceMotion
        TimelineView(.animation(minimumInterval: 1 / 60, paused: !moving)) { timeline in
            let face = tracker.face(for: mood, at: timeline.date, animated: moving, petted: petted, touch: touch)
            Canvas { context, canvasSize in
                Self.draw(face, in: &context, size: canvasSize.width)
            }
        }
        .frame(width: size, height: size)
        .foregroundStyle(color)
        .accessibilityHidden(true)
    }

    // MARK: - Drawing

    /// The Mac face's FAVOURITE settings, in viewBox units.
    private enum Rest {
        static let spread: CGFloat = 50  // spine to centre
        static let height: CGFloat = 64  // bracket height, stroke included
        static let eyeHeight: CGFloat = 38
        static let eyeWidth: CGFloat = 20.5
        static let eyeOffset: CGFloat = 15  // eye centre to face centre
        static let earInset: CGFloat = 10.97
        static let earBase: CGFloat = 21.56
        static let earRise: CGFloat = 21.4
        static let earTip: CGFloat = 0.3
        static let corner: CGFloat = 10
        static let earCorner: CGFloat = 2
    }

    /// The iPhone the face closes into (face.tsx PHONE): narrower, taller, eyes at 60%.
    private enum Phone {
        static let spread: CGFloat = 30
        static let height: CGFloat = 100
        static let eyes: CGFloat = 0.6
    }

    private static func draw(_ face: Face, in context: inout GraphicsContext, size: CGFloat) {
        let unit = 160 / size
        // Small sizes keep every line at least ~1.4 pt, as the Mac's forSize() does.
        let weight = size >= 96 ? 5 : max(5, 1.4 * unit)
        let ink = GraphicsContext.Shading.foreground

        // Device morph (face.tsx withDevice), eased with smoothstep.
        let s = face.phone * face.phone * (3 - 2 * face.phone)
        let spread = lerp(Rest.spread, Phone.spread, s)
        let height = lerp(Rest.height, Phone.height, s)
        let eyeScale = lerp(1, Phone.eyes, s)
        // Ears keep their size; on a phone narrower than their span they move in together.
        let span = Rest.earInset + Rest.earBase
        let room = min(1, (Phone.spread - max(weight * 1.2, 4)) / span)
        let fit = lerp(1, room, s)
        let inset = Rest.earInset * fit
        let base = Rest.earBase * fit
        let arm = lerp(max(weight * 1.6, height * 0.2), spread, s)
        let reach = s > 0.001 ? spread : .infinity

        context.scaleBy(x: size / 160, y: size / 160)
        context.translateBy(x: 80, y: 89)
        context.scaleBy(x: face.breathe, y: face.breathe)
        context.translateBy(x: -80, y: -80)

        let stroke = StrokeStyle(lineWidth: weight, lineCap: .round, lineJoin: .miter, miterLimit: 12)
        for side: CGFloat in [-1, 1] {
            let x = 80 + side * spread
            let inward = -side
            let top = 80 - height / 2 + weight / 2
            let bottom = 80 + height / 2 - weight / 2
            let foot = x + inward * inset
            let inner = foot + inward * base
            // Ear flicks lean the tip outward about the middle of the ear's base.
            let rest = CGPoint(x: foot + inward * Rest.earTip * base, y: top - Rest.earRise)
            let pivot = CGPoint(x: (foot + inner) / 2, y: top)
            let lean = side * (side < 0 ? face.earLeft : face.earRight) * .pi / 180
            let tip = CGPoint(
                x: pivot.x + (rest.x - pivot.x) * cos(lean) - (rest.y - pivot.y) * sin(lean),
                y: pivot.y + (rest.x - pivot.x) * sin(lean) + (rest.y - pivot.y) * cos(lean))
            let topEnd = x + inward * min(reach, inset + base + max(weight * 1.2, arm - inset - base))
            let points = [
                CGPoint(x: x + inward * arm, y: bottom),
                CGPoint(x: x, y: bottom),
                CGPoint(x: x, y: top),
                CGPoint(x: foot, y: top),
                tip,
                CGPoint(x: inner, y: top),
                CGPoint(x: topEnd, y: top),
            ]
            let radii = [0, Rest.corner, min(Rest.corner, inset / 2), Rest.earCorner, Rest.earCorner, Rest.earCorner, 0]
            context.stroke(roundedPolyline(points, radii: radii), with: ink, style: stroke)
        }

        if face.text {
            drawLines(spread: spread, eye: Rest.eyeHeight * eyeScale, weight: weight, openness: face.openness,
                      small: size < 48, in: &context, ink: ink)
            return
        }

        let eyeWidth = Rest.eyeWidth * eyeScale
        let eyeHeight = max(Rest.eyeHeight * eyeScale * face.openness, weight)
        for (index, side) in [CGFloat(-1), 1].enumerated() {
            let squash = index == 0 ? face.leftSquash : face.rightSquash
            let height = max(eyeHeight * squash, weight)
            let rect = CGRect(
                x: 80 + side * Rest.eyeOffset * eyeScale - eyeWidth / 2 + face.gaze.x * eyeScale,
                y: 80 - height / 2 + face.gaze.y * eyeScale,
                width: eyeWidth, height: height)
            if face.happy > 0.001 {
                drawHappyEye(rect, happy: face.happy, eyeHeight: Rest.eyeHeight * eyeScale, weight: weight, in: &context, ink: ink)
            } else {
                context.fill(Path(roundedRect: rect, cornerRadius: min(eyeWidth, height) / 2), with: ink)
            }
        }
    }

    /// The Mac's writing look, as one still page: lines of words spanning bracket to bracket, the
    /// last line of the paragraph running short. Small sizes get two thick lines instead of three.
    private static func drawLines(
        spread: CGFloat, eye: CGFloat, weight: CGFloat, openness: CGFloat, small: Bool,
        in context: inout GraphicsContext, ink: GraphicsContext.Shading
    ) {
        // Clear of the brackets on every side: the block sits in the middle, its lines as heavy as
        // the bracket strokes so the icon reads as one drawing.
        let x0 = 80 - spread + weight * 2.6
        let width = (80 + spread - weight * 2.6) - x0
        let gap = max(2, eye * (small ? 0.14 : 0.08))
        let thickness = small ? weight : max(weight * 0.9, eye * 0.15)
        let pitch = small ? eye * 0.5 : eye * 0.32
        let rowCount: CGFloat = small ? 2 : 3
        let top = 80 - pitch * (rowCount - 1) / 2 - thickness / 2
        // Each word as a share of the line; a short line's shares add up to about half.
        let rows: [[CGFloat]] = small ? [[0.58, 0.42], [0.5]] : [[0.3, 0.45, 0.25], [0.4, 0.6], [0.3, 0.2]]
        // A blink squeezes the lines like lids.
        let height = max(thickness * openness, 1)
        for (row, words) in rows.enumerated() {
            let total = words.reduce(0, +)
            let room = width * total - gap * CGFloat(words.count - 1)
            let midY = top + CGFloat(row) * pitch + thickness / 2
            var x = x0
            for share in words {
                let w = share / total * room
                let rect = CGRect(x: x, y: midY - height / 2, width: w, height: height)
                context.fill(Path(roundedRect: rect, cornerRadius: height / 2), with: ink)
                x += w + gap
            }
        }
    }

    /// The Mac face's happy eye (face.tsx, happyShape "vee"): the pill's six outline points slide
    /// to a v of the same width. The shape is drawn inset by half a round stroke `k` and stroked
    /// with round joins, so it stays rounded all the way: a pill at 0, a soft v at 1.
    private static func drawHappyEye(
        _ e: CGRect, happy: CGFloat, eyeHeight: CGFloat, weight: CGFloat,
        in context: inout GraphicsContext, ink: GraphicsContext.Shading
    ) {
        let rise = eyeHeight * 0.5
        let thick = max(weight * 1.6, eyeHeight * 0.17)
        let cosA = cos(atan2(rise, e.width / 2))
        let rRect = min(e.width, e.height) / 2
        let k = lerp(2 * rRect, min(thick, 2 * rRect + thick * 0.5), happy)
        let t = max(0, thick / cosA - k / cosA)
        let armsY = e.midY - rise / 2
        let apexY = e.midY + rise / 2
        let x0 = e.minX + k / 2, x1 = e.maxX - k / 2
        let y0 = e.minY + k / 2, y1 = e.maxY - k / 2
        let from = [
            CGPoint(x: x0, y: y0), CGPoint(x: e.midX, y: y0), CGPoint(x: x1, y: y0),
            CGPoint(x: x1, y: y1), CGPoint(x: e.midX, y: y1), CGPoint(x: x0, y: y1),
        ]
        let to = [
            CGPoint(x: x0, y: armsY - t / 2), CGPoint(x: e.midX, y: apexY - t / 2), CGPoint(x: x1, y: armsY - t / 2),
            CGPoint(x: x1, y: armsY + t / 2), CGPoint(x: e.midX, y: apexY + t / 2), CGPoint(x: x0, y: armsY + t / 2),
        ]
        var path = Path()
        for (i, a) in from.enumerated() {
            let p = CGPoint(x: lerp(a.x, to[i].x, happy), y: lerp(a.y, to[i].y, happy))
            if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
        }
        path.closeSubpath()
        context.fill(path, with: ink)
        context.stroke(path, with: ink, style: StrokeStyle(lineWidth: k, lineCap: .round, lineJoin: .round))
    }

    /// A polyline with each inner corner rounded, the radius held back so it never overruns a segment.
    private static func roundedPolyline(_ points: [CGPoint], radii: [CGFloat]) -> Path {
        var path = Path()
        guard let first = points.first else { return path }
        path.move(to: first)
        for i in 1..<points.count - 1 {
            let a = points[i - 1], p = points[i], b = points[i + 1]
            let la = hypot(a.x - p.x, a.y - p.y)
            let lb = hypot(b.x - p.x, b.y - p.y)
            guard radii[i] > 0.05, la > 0.01, lb > 0.01 else {
                path.addLine(to: p)
                continue
            }
            let dot = ((a.x - p.x) * (b.x - p.x) + (a.y - p.y) * (b.y - p.y)) / (la * lb)
            let angle = acos(min(1, max(-1, dot)))
            guard angle < .pi - 0.01 else {
                path.addLine(to: p)
                continue
            }
            let limit = min(la, lb) / 2 * tan(angle / 2)
            path.addArc(tangent1End: p, tangent2End: b, radius: min(radii[i], limit))
        }
        path.addLine(to: points[points.count - 1])
        return path
    }
}

private func lerp(_ a: CGFloat, _ b: CGFloat, _ t: CGFloat) -> CGFloat { a + (b - a) * t }

struct Face {
    var gaze: CGPoint = .zero
    var openness: CGFloat = 1
    var leftSquash: CGFloat = 1
    var rightSquash: CGFloat = 1
    var breathe: CGFloat = 1
    /// 0 is the face, 1 a closed iPhone outline.
    var phone: CGFloat = 0
    /// 0 pill eyes, 1 the happy v's.
    var happy: CGFloat = 0
    /// Lines of text in place of the eyes.
    var text = false
    /// Each ear's outward lean in degrees, for flicks.
    var earLeft: CGFloat = 0
    var earRight: CGFloat = 0
}

/// Eases the face toward what the mood wants, so changing state never snaps.
private final class FaceTracker {
    private var gaze = CGPoint.zero
    private var openness: CGFloat = 1
    private var phone: CGFloat = 0
    private var happy: CGFloat = 0
    private var last: Date?
    private var started: Date?
    private var startedMood: UzuCat.Mood?
    private let seed = Double.random(in: 0...10)
    // Eyes swap to lines (and back) behind a blink, as on the Mac.
    private var lookText = false
    private var swapAt: Date?
    private var lidAt: Date?
    // Idle: now and then a quick look to one side, held a moment, then back.
    private var glance: CGFloat = 0
    private var glanceUntil: Date?
    private var nextGlance: Date?
    // Ear flicks: one ear at a time, every few seconds; sometimes the other answers.
    private var flickLeft: Date?
    private var flickRight: Date?
    private var nextFlick: Date?
    // Petting: how far each ear is folded back, in degrees, eased toward its target.
    private var foldLeft: CGFloat = 0
    private var foldRight: CGFloat = 0

    func face(for mood: UzuCat.Mood, at date: Date, animated: Bool, petted: Bool = false, touch: CGFloat? = nil) -> Face {
        let t = date.timeIntervalSinceReferenceDate + seed
        if startedMood != mood {
            startedMood = mood
            started = date
        }
        let since = date.timeIntervalSince(started ?? date)
        let target = Self.target(for: mood, t: animated ? t : 0, since: since)
        let range: CGFloat = 7

        guard animated else {
            return Face(
                gaze: CGPoint(x: target.gaze.x * range, y: target.gaze.y * range),
                openness: mood == .sleeping ? 0.13 : 1,
                phone: target.phone,
                happy: mood == .happy ? 1 : 0,
                text: mood == .lines)
        }

        let dt = min(last.map { date.timeIntervalSince($0) } ?? 0, 0.1)
        last = date
        var want = target.gaze
        if mood == .idle {
            // Mostly looking at you; every few seconds a glance left or right.
            if nextGlance == nil { nextGlance = date + .random(in: 2...4) }
            if let at = nextGlance, date >= at {
                glance = Bool.random() ? 0.75 : -0.75
                glanceUntil = date + .random(in: 0.8...1.4)
                nextGlance = date + .random(in: 3.5...6.5)
            }
            if let until = glanceUntil, date >= until {
                glance = 0
                glanceUntil = nil
            }
            want = CGPoint(x: glance, y: 0)
        }
        // Glances are quick, like a real look; everything else eases.
        let follow = 1 - exp(-dt * (mood == .idle ? 18 : 9))
        gaze.x += (want.x - gaze.x) * follow
        gaze.y += (want.y - gaze.y) * follow
        phone += (target.phone - phone) * (1 - exp(-dt * 6))

        let wantOpen: CGFloat = mood == .sleeping ? 0.13 : 1
        openness += (wantOpen - openness) * (1 - exp(-dt * 5))

        // Smiles from 0.25 s to 1.0 s of the hello; each morph takes about 0.2 s.
        let wantHappy: CGFloat = mood == .happy || (mood == .hello && since > 0.25 && since < 1.0) ? 1 : 0
        happy += (wantHappy - happy) * (1 - exp(-dt * 16))

        var face = Face(gaze: CGPoint(x: gaze.x * range, y: gaze.y * range), openness: openness, phone: phone, happy: happy)

        switch mood {
        case .sleeping:
            face.breathe = 1 + 0.018 * sin(t * 1.3)
        case .hello, .happy:
            break
        case .onDevice:
            // One trusting blink once it's a phone, one when it's back to the face.
            let k = since.truncatingRemainder(dividingBy: Self.deviceLoop)
            for at in [1.9, 4.9] where k >= at && k < at + 0.16 {
                face.openness *= 1 - 0.9 * sin(.pi * (k - at) / 0.16)
            }
        default:
            let cycle = t.truncatingRemainder(dividingBy: 4.3)
            if cycle < 0.16 {
                face.openness *= 1 - 0.9 * sin(.pi * cycle / 0.16)
            }
        }
        if mood == .loading {
            face.leftSquash = 0.6 + 0.4 * abs(sin(t * 3.2))
            face.rightSquash = 0.6 + 0.4 * abs(sin(t * 3.2 + 1.2))
        }

        let wantText = mood == .lines
        if wantText != lookText, swapAt == nil {
            lidAt = date
            swapAt = date + 0.1
        }
        if let at = swapAt, date >= at {
            lookText = wantText
            swapAt = nil
        }
        if let at = lidAt {
            face.openness *= 1 - 0.95 * Self.lid(date.timeIntervalSince(at))
        }
        face.text = lookText

        switch mood {
        case .idle, .watching, .reading, .thinking, .writing, .lines:
            if nextFlick == nil { nextFlick = date + .random(in: 1.5...3.5) }
            if let at = nextFlick, date >= at {
                let left = Bool.random()
                if left { flickLeft = date } else { flickRight = date }
                if Double.random(in: 0..<1) < 0.2 {
                    if left { flickRight = date + 0.18 } else { flickLeft = date + 0.18 }
                }
                nextFlick = date + 3.5 + .random(in: 0...5)
            }
        default:
            break
        }
        // Petted, both ears fold back, pleased; the one under the finger folds further. They
        // settle back on a softer rate than they fold, like a cat easing up.
        let wantLeft: CGFloat = petted ? 30 + 18 * max(0, -(touch ?? 0)) : 0
        let wantRight: CGFloat = petted ? 30 + 18 * max(0, touch ?? 0) : 0
        foldLeft += (wantLeft - foldLeft) * (1 - exp(-dt * (wantLeft > foldLeft ? 18 : 8)))
        foldRight += (wantRight - foldRight) * (1 - exp(-dt * (wantRight > foldRight ? 18 : 8)))
        face.earLeft = foldLeft + 26 * Self.flick(flickLeft.map { date.timeIntervalSince($0) })
        face.earRight = foldRight + 26 * Self.flick(flickRight.map { date.timeIntervalSince($0) })
        return face
    }

    static let deviceLoop = 5.6

    /// A lid: 100 ms closing, 50 ms shut, 220 ms opening; 0 open, 1 shut.
    private static func lid(_ since: Double) -> CGFloat {
        switch since {
        case ..<0: 0
        case ..<0.1: CGFloat(since / 0.1) * CGFloat(since / 0.1)
        case ..<0.15: 1
        case ..<0.37: 1 - CGFloat((since - 0.15) / 0.22)
        default: 0
        }
    }

    /// An ear flick: 60 ms out, 140 ms back; 0 at rest, 1 fully out.
    private static func flick(_ since: Double?) -> CGFloat {
        guard let since, since >= 0, since <= 0.2 else { return 0 }
        if since < 0.06 { return CGFloat(since / 0.06) }
        let back = (since - 0.06) / 0.14
        return CGFloat(1 - (back * back).squareRoot())
    }

    private static func target(for mood: UzuCat.Mood, t: Double, since: Double) -> (gaze: CGPoint, phone: CGFloat) {
        switch mood {
        case .idle, .lines:
            // Idle looks straight at you; its glances are scheduled in face(for:).
            (.zero, 0)
        case .watching(let progress):
            (CGPoint(x: -0.6 + 1.2 * min(max(progress, 0), 1), y: 0.6), 0)
        case .loading:
            (.zero, 0)
        case .reading:
            // Left to right along a line, then back to the start of the next.
            (CGPoint(x: (t * 0.9).truncatingRemainder(dividingBy: 1) * 1.4 - 0.7, y: 0.45), 0)
        case .thinking:
            (CGPoint(x: 0.5 * sin(t * 0.8), y: -0.75), 0)
        case .writing:
            (CGPoint(x: 0.55 * sin(t * 2.4), y: 0.5), 0)
        case .sleeping:
            (CGPoint(x: 0, y: 0.3), 0)
        case .happy:
            (.zero, 0)
        case .hello:
            // Glances up as it smiles, as if saying hi.
            (CGPoint(x: 0, y: since > 0.25 && since < 1.0 ? -0.25 : 0), 0)
        case .onDevice:
            // Face for a beat, an iPhone for about three seconds, then the face again.
            {
                let k = since.truncatingRemainder(dividingBy: deviceLoop)
                let isPhone = k > 0.6 && k < 3.6
                return (CGPoint(x: 0, y: isPhone ? 0.15 : 0), isPhone ? 1 : 0)
            }()
        }
    }
}

extension View {
    /// The Mac cat's happy hop: up a little as it smiles, landing with a small squash. Plays once
    /// each time `trigger` changes; callers skip it under Reduce Motion.
    func catHop(trigger: Int, height: CGFloat = 14) -> some View {
        keyframeAnimator(initialValue: CatHop(), trigger: trigger) { cat, hop in
            cat
                .scaleEffect(x: hop.squash, y: 2 - hop.squash, anchor: .bottom)
                .offset(y: hop.lift)
        } keyframes: { _ in
            KeyframeTrack(\.lift) {
                CubicKeyframe(0, duration: 0.06)
                CubicKeyframe(-height, duration: 0.2)
                CubicKeyframe(0, duration: 0.2)
                SpringKeyframe(0, duration: 0.2, spring: .bouncy)
            }
            KeyframeTrack(\.squash) {
                CubicKeyframe(1.06, duration: 0.06)
                CubicKeyframe(0.97, duration: 0.2)
                CubicKeyframe(1.0, duration: 0.14)
                CubicKeyframe(1.05, duration: 0.06)
                SpringKeyframe(1.0, duration: 0.2, spring: .bouncy)
            }
        }
    }
}

/// One frame of the cat's hop.
private struct CatHop {
    var lift: CGFloat = 0
    var squash: CGFloat = 1
}

extension UzuCat.Mood {
    init(_ phase: ChatStore.Phase) {
        self =
            switch phase {
            case .idle: .idle
            case .loadingModel: .loading
            case .reading: .reading
            case .thinking: .thinking
            case .writing: .writing
            }
    }
}

#Preview {
    VStack(spacing: 24) {
        UzuCat(mood: .onDevice)
        HStack(spacing: 16) {
            UzuCat(mood: .thinking, size: 48)
            UzuCat(mood: .writing, size: 32)
            UzuCat(mood: .sleeping, size: 22)
        }
    }
    .padding()
}
