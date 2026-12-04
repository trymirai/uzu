import SwiftUI

struct UzuCatView: View {
    let state: FfiCatState
    var size: CGFloat = 120
    var palette: FfiThemePalette
    var interactive: Bool = true
    var showLabel: Bool = false

    @State private var controller: CatController
    @State private var lastTick: Date = .now
    @State private var currentFrame: FfiCatRenderFrame?

    init(
        state: FfiCatState,
        size: CGFloat = 120,
        palette: FfiThemePalette,
        interactive: Bool = true,
        showLabel: Bool = false
    ) {
        self.state = state
        self.size = size
        self.palette = palette
        self.interactive = interactive
        self.showLabel = showLabel
        self._controller = State(initialValue: CatController(sizePx: Float(size)))
    }

    var body: some View {
        VStack(spacing: 8) {
            TimelineView(.animation(minimumInterval: 1.0 / 120.0)) { context in
                let frame = currentFrame ?? controller.stepFrame(dtSecs: 0, sizePx: Float(size))
                Canvas { graphics, canvasSize in
                    drawCatFrame(frame, in: &graphics, canvasSize: canvasSize)
                }
                .frame(width: size, height: size)
                .onChange(of: context.date) { _, newDate in
                    let dt = Float(min(0.064, max(0.0, newDate.timeIntervalSince(lastTick))))
                    lastTick = newDate
                    controller.setState(state: state)
                    currentFrame = controller.stepFrame(dtSecs: dt, sizePx: Float(size))
                }
            }
            .contentShape(Rectangle())
            .onContinuousHover { phase in
                guard interactive else { return }
                switch phase {
                case let .active(loc):
                    let nx = Float((loc.x / max(size, 1)) * 2 - 1)
                    let ny = Float((loc.y / max(size, 1)) * 2 - 1)
                    controller.setPointer(normX: nx, normY: ny, localPx: Float(loc.x), widthPx: Float(size))
                case .ended:
                    controller.clearPointer()
                }
            }
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        guard interactive else { return }
                        let nx = Float((value.location.x / max(size, 1)) * 2 - 1)
                        let ny = Float((value.location.y / max(size, 1)) * 2 - 1)
                        controller.setPointer(normX: nx, normY: ny, localPx: Float(value.location.x), widthPx: Float(size))
                    }
                    .onEnded { _ in
                        guard interactive else { return }
                        controller.clearPointer()
                    }
            )
            .onTapGesture {
                guard interactive else { return }
                controller.triggerPetReaction(normX: 0.5)
            }
            .accessibilityLabel(Text(currentFrame?.stateLabel ?? "Uzu cat"))

            if let line = currentFrame?.petLine, currentFrame?.petActive == true {
                Text(line)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(palette.textSecondary.swiftUIColor)
                    .transition(.opacity)
            } else if showLabel, let label = currentFrame?.stateLabel {
                Text(label)
                    .font(.caption2)
                    .foregroundStyle(palette.textMuted.swiftUIColor)
            }
        }
        .onChange(of: state) { _, newState in
            controller.setState(state: newState)
        }
    }

    private func toneColor(_ tone: FfiCatPaintTone) -> Color {
        switch tone {
        case .ink: palette.textPrimary.swiftUIColor
        case .paper: palette.background.swiftUIColor
        }
    }

    private func drawCatFrame(_ frame: FfiCatRenderFrame, in graphics: inout GraphicsContext, canvasSize: CGSize) {
        let scale = min(canvasSize.width, canvasSize.height) / CGFloat(frame.viewBoxSize)
        let half = CGFloat(frame.viewBoxSize) / 2.0
        let ink = palette.textPrimary.swiftUIColor

        graphics.drawLayer { ctx in
            ctx.scaleBy(x: scale, y: scale)
            ctx.translateBy(
                x: CGFloat(frame.translateX + frame.petShiftX),
                y: CGFloat(frame.translateY + frame.petBuzzY)
            )
            ctx.translateBy(x: half, y: half)
            ctx.scaleBy(x: CGFloat(frame.petScale), y: CGFloat(frame.petScale))
            ctx.rotate(by: .degrees(Double(frame.tiltDeg + frame.petAngleDeg)))
            ctx.translateBy(x: -half, y: -half)

            for op in frame.ops {
                drawOp(op, in: &ctx)
            }
        }

        for z in frame.zParticles {
            let progress = CGFloat(z.age / 3.0)
            let alpha = max(0.0, 1.0 - progress) * 0.75
            let x = canvasSize.width * (0.72 + progress * 0.14)
            let y = canvasSize.height * (0.30 - progress * 0.25)
            var text = Text("z")
                .font(.system(size: max(9, canvasSize.width * (0.09 + 0.05 * progress)), weight: .bold, design: .rounded))
                .foregroundColor(ink.opacity(alpha))
            ctxDraw(&graphics, resolved: graphics.resolve(text), at: CGPoint(x: x, y: y))
            _ = text
        }

        for heart in frame.hearts {
            let progress = CGFloat(heart.age / 1.10)
            let alpha = max(0.0, 1.0 - progress)
            let x = CGFloat(heart.xNorm) * canvasSize.width + CGFloat(heart.drift) * progress
            let y = canvasSize.height * 0.28 - progress * canvasSize.height * 0.42
            let s = CGFloat(heart.size)
            var heartPath = Path()
            let rect = CGRect(x: x - s / 2, y: y - s / 2, width: s, height: s)
            heartPath.move(to: CGPoint(x: rect.midX, y: rect.maxY))
            heartPath.addCurve(
                to: CGPoint(x: rect.minX, y: rect.minY + rect.height * 0.32),
                control1: CGPoint(x: rect.midX - rect.width * 0.45, y: rect.maxY - rect.height * 0.25),
                control2: CGPoint(x: rect.minX, y: rect.midY)
            )
            heartPath.addArc(
                center: CGPoint(x: rect.minX + rect.width * 0.25, y: rect.minY + rect.height * 0.3),
                radius: rect.width * 0.25,
                startAngle: .degrees(180),
                endAngle: .degrees(0),
                clockwise: false
            )
            heartPath.addArc(
                center: CGPoint(x: rect.minX + rect.width * 0.75, y: rect.minY + rect.height * 0.3),
                radius: rect.width * 0.25,
                startAngle: .degrees(180),
                endAngle: .degrees(0),
                clockwise: false
            )
            heartPath.addCurve(
                to: CGPoint(x: rect.midX, y: rect.maxY),
                control1: CGPoint(x: rect.maxX, y: rect.midY),
                control2: CGPoint(x: rect.midX + rect.width * 0.45, y: rect.maxY - rect.height * 0.25)
            )
            graphics.fill(heartPath, with: .color(palette.heartPink.swiftUIColor.opacity(alpha)))
        }
    }

    private func ctxDraw(_ ctx: inout GraphicsContext, resolved: GraphicsContext.ResolvedText, at pt: CGPoint) {
        ctx.draw(resolved, at: pt, anchor: .center)
    }

    private func drawOp(_ op: FfiCatDrawOp, in ctx: inout GraphicsContext) {
        ctx.drawLayer { layer in
            switch op {
            case let .roundedRect(x, y, w, h, rx, fill, stroke, strokeWidth, transform):
                if let tr = transform {
                    layer.translateBy(x: CGFloat(tr.pivotX), y: CGFloat(tr.pivotY))
                    layer.rotate(by: .degrees(Double(tr.rotateDeg)))
                    layer.scaleBy(x: CGFloat(tr.scale), y: CGFloat(tr.scale))
                    layer.translateBy(x: -CGFloat(tr.pivotX), y: -CGFloat(tr.pivotY))
                }
                let path = Path(
                    roundedRect: CGRect(x: CGFloat(x), y: CGFloat(y), width: CGFloat(w), height: CGFloat(h)),
                    cornerRadius: CGFloat(rx)
                )
                if let fill {
                    layer.fill(path, with: .color(toneColor(fill)))
                }
                if let stroke, strokeWidth > 0 {
                    layer.stroke(
                        path,
                        with: .color(toneColor(stroke)),
                        style: StrokeStyle(lineWidth: CGFloat(strokeWidth), lineCap: .round, lineJoin: .round)
                    )
                }

            case let .path(_, svgPath, fill, stroke, strokeWidth, roundJoinsAndCaps, transform, clipRect):
                if let clip = clipRect {
                    layer.clip(to: Path(CGRect(
                        x: CGFloat(clip.x),
                        y: CGFloat(clip.y),
                        width: CGFloat(clip.width),
                        height: CGFloat(clip.height)
                    )))
                }
                if let tr = transform {
                    layer.translateBy(x: CGFloat(tr.pivotX), y: CGFloat(tr.pivotY))
                    layer.rotate(by: .degrees(Double(tr.rotateDeg)))
                    layer.scaleBy(x: CGFloat(tr.scale), y: CGFloat(tr.scale))
                    layer.translateBy(x: -CGFloat(tr.pivotX), y: -CGFloat(tr.pivotY))
                }
                let path = SvgPathParser.parse(svgPath)
                if let fill {
                    layer.fill(path, with: .color(toneColor(fill)))
                }
                if let stroke, strokeWidth > 0 {
                    layer.stroke(
                        path,
                        with: .color(toneColor(stroke)),
                        style: StrokeStyle(
                            lineWidth: CGFloat(strokeWidth),
                            lineCap: roundJoinsAndCaps ? .round : .butt,
                            lineJoin: roundJoinsAndCaps ? .round : .miter
                        )
                    )
                }
            }
        }
    }
}
