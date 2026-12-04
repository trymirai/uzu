import SwiftUI

extension FfiRgbaColor {
    var swiftUIColor: Color {
        Color(.sRGB, red: Double(r) / 255.0, green: Double(g) / 255.0, blue: Double(b) / 255.0, opacity: Double(a) / 255.0)
    }
}

struct AppIconView: View {
    let icon: FfiIconId
    var size: CGFloat = 16
    var color: Color = .primary

    var body: some View {
        let spec = ffiIconVectorSpec(icon: icon)
        Canvas { context, canvasSize in
            let scale = min(canvasSize.width, canvasSize.height) / CGFloat(spec.viewBoxSize)
            context.scaleBy(x: scale, y: scale)
            for item in spec.paths {
                let path = SvgPathParser.parse(item.d)
                if item.filled {
                    context.fill(path, with: .color(color))
                }
                if item.stroked {
                    context.stroke(
                        path,
                        with: .color(color),
                        style: StrokeStyle(lineWidth: CGFloat(item.strokeWidth), lineCap: .round, lineJoin: .round)
                    )
                }
            }
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}
