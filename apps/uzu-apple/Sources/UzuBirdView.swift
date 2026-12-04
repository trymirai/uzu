import SwiftUI

struct UzuBirdView: View {
    let bestScore: UInt32
    let palette: FfiThemePalette
    let onNewBestScore: (UInt32) -> Void
    let onClose: () -> Void

    @State private var controller: BirdController
    @State private var snapshot: FfiBirdSnapshot
    @State private var lastTick: Date = .now

    private let arenaSize: CGFloat = 360

    init(
        bestScore: UInt32,
        palette: FfiThemePalette,
        onNewBestScore: @escaping (UInt32) -> Void,
        onClose: @escaping () -> Void
    ) {
        self.bestScore = bestScore
        self.palette = palette
        self.onNewBestScore = onNewBestScore
        self.onClose = onClose
        let c = BirdController(bestScore: bestScore)
        self._controller = State(initialValue: c)
        self._snapshot = State(initialValue: c.snapshot())
    }

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                Text("Uzu Bird")
                    .font(.headline)
                    .foregroundStyle(palette.textPrimary.swiftUIColor)
                Spacer()
                Text("Score \(snapshot.score) · Best \(snapshot.bestScore)")
                    .font(.subheadline.monospacedDigit())
                    .foregroundStyle(palette.textSecondary.swiftUIColor)
                Button("Done", action: onClose)
                    .buttonStyle(.bordered)
            }

            TimelineView(.animation(minimumInterval: 1.0 / 120.0)) { context in
                ZStack {
                    RoundedRectangle(cornerRadius: 16)
                        .fill(palette.surfaceSecondary.swiftUIColor)
                    Canvas { graphics, size in
                        let sx = size.width / arenaSize
                        let sy = size.height / arenaSize
                        graphics.scaleBy(x: sx, y: sy)

                        let pipeColor = palette.textPrimary.swiftUIColor.opacity(0.22)
                        let pipeBorder = palette.borderStrong.swiftUIColor
                        for pipe in snapshot.pipes {
                            let top = CGRect(x: CGFloat(pipe.x), y: 0, width: 52, height: CGFloat(pipe.gapY))
                            let bottomY = CGFloat(pipe.gapY) + 138
                            let bottom = CGRect(x: CGFloat(pipe.x), y: bottomY, width: 52, height: max(0, arenaSize - bottomY))
                            graphics.fill(Path(top), with: .color(pipeColor))
                            graphics.stroke(Path(top), with: .color(pipeBorder), lineWidth: 1.5)
                            graphics.fill(Path(bottom), with: .color(pipeColor))
                            graphics.stroke(Path(bottom), with: .color(pipeBorder), lineWidth: 1.5)
                        }

                        let catRect = CGRect(x: 72, y: CGFloat(snapshot.catY), width: 40, height: 40)
                        graphics.fill(
                            Path(roundedRect: catRect, cornerRadius: 10),
                            with: .color(palette.textPrimary.swiftUIColor)
                        )
                        // Subtle cat ears on the flyer badge.
                        var ears = Path()
                        ears.move(to: CGPoint(x: catRect.minX + 6, y: catRect.minY + 4))
                        ears.addLine(to: CGPoint(x: catRect.minX + 12, y: catRect.minY - 6))
                        ears.addLine(to: CGPoint(x: catRect.minX + 17, y: catRect.minY + 4))
                        ears.move(to: CGPoint(x: catRect.maxX - 17, y: catRect.minY + 4))
                        ears.addLine(to: CGPoint(x: catRect.maxX - 12, y: catRect.minY - 6))
                        ears.addLine(to: CGPoint(x: catRect.maxX - 6, y: catRect.minY + 4))
                        graphics.fill(ears, with: .color(palette.textPrimary.swiftUIColor))
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 16))

                    if snapshot.phase == .gameOver {
                        VStack(spacing: 10) {
                            Text("Game Over")
                                .font(.title2.bold())
                                .foregroundStyle(palette.textPrimary.swiftUIColor)
                            Text("Tap or press Space to fly again")
                                .font(.caption)
                                .foregroundStyle(palette.textSecondary.swiftUIColor)
                            Button("Restart") {
                                snapshot = controller.reset()
                            }
                            .buttonStyle(.borderedProminent)
                        }
                        .padding(20)
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
                    }
                }
                .frame(width: arenaSize, height: arenaSize)
                .contentShape(Rectangle())
                .onTapGesture {
                    controller.flap()
                    snapshot = controller.snapshot()
                }
                .onChange(of: context.date) { _, now in
                    let dt = Float(min(0.05, max(0.0, now.timeIntervalSince(lastTick))))
                    lastTick = now
                    let next = controller.step(dtSecs: dt)
                    snapshot = next
                    if next.bestIncreased {
                        onNewBestScore(next.bestScore)
                    }
                }
            }
        }
        .padding(16)
        .background(palette.background.swiftUIColor)
    }
}
