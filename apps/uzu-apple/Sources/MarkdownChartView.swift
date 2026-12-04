import SwiftUI

struct DecodedMarkdownDocument: Decodable {
    let blocks: [DecodedMarkdownBlock]
}

enum DecodedMarkdownBlock: Decodable, Identifiable {
    case heading(id: Int, level: Int, spans: [DecodedInlineSpan])
    case paragraph(id: Int, spans: [DecodedInlineSpan])
    case codeBlock(id: Int, language: String?, code: String, closed: Bool)
    case mathBlock(id: Int, readable: String, latex: String)
    case blockQuote(id: Int, spans: [DecodedInlineSpan])
    case list(id: Int, ordered: Bool, items: [DecodedListItem])
    case table(id: Int, headers: [[DecodedInlineSpan]], rows: [[[DecodedInlineSpan]]])
    case thematicBreak(id: Int)

    var id: Int {
        switch self {
        case let .heading(id, _, _),
             let .paragraph(id, _),
             let .codeBlock(id, _, _, _),
             let .mathBlock(id, _, _),
             let .blockQuote(id, _),
             let .list(id, _, _),
             let .table(id, _, _),
             let .thematicBreak(id):
            id
        }
    }

    private enum CodingKeys: String, CodingKey {
        case kind, level, spans, language, code, closed, expression, ordered, items, headers, rows
    }

    private struct ExpressionPayload: Decodable {
        let rawLatex: String
        let readableText: String
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decode(String.self, forKey: .kind)
        let stableId = UUID().hashValue
        switch kind {
        case "heading":
            self = .heading(
                id: stableId,
                level: try c.decode(Int.self, forKey: .level),
                spans: try c.decode([DecodedInlineSpan].self, forKey: .spans)
            )
        case "paragraph":
            self = .paragraph(id: stableId, spans: try c.decode([DecodedInlineSpan].self, forKey: .spans))
        case "codeBlock":
            self = .codeBlock(
                id: stableId,
                language: try c.decodeIfPresent(String.self, forKey: .language),
                code: try c.decode(String.self, forKey: .code),
                closed: try c.decode(Bool.self, forKey: .closed)
            )
        case "mathBlock":
            let expr = try c.decode(ExpressionPayload.self, forKey: .expression)
            self = .mathBlock(id: stableId, readable: expr.readableText, latex: expr.rawLatex)
        case "blockQuote":
            self = .blockQuote(id: stableId, spans: try c.decode([DecodedInlineSpan].self, forKey: .spans))
        case "list":
            self = .list(
                id: stableId,
                ordered: try c.decode(Bool.self, forKey: .ordered),
                items: try c.decode([DecodedListItem].self, forKey: .items)
            )
        case "table":
            self = .table(
                id: stableId,
                headers: try c.decode([[DecodedInlineSpan]].self, forKey: .headers),
                rows: try c.decode([[[DecodedInlineSpan]]].self, forKey: .rows)
            )
        default:
            self = .thematicBreak(id: stableId)
        }
    }
}

struct DecodedListItem: Decodable, Identifiable {
    let id = UUID()
    let marker: String
    let spans: [DecodedInlineSpan]

    private enum CodingKeys: String, CodingKey {
        case marker, spans
    }
}

enum DecodedInlineSpan: Decodable {
    case text(String)
    case strong([DecodedInlineSpan])
    case emphasis([DecodedInlineSpan])
    case strikethrough([DecodedInlineSpan])
    case code(String)
    case link(label: String, url: String)
    case math(readable: String)

    private enum CodingKeys: String, CodingKey {
        case kind, value, spans, label, url, expression
    }

    private struct Expr: Decodable {
        let readableText: String
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decode(String.self, forKey: .kind)
        switch kind {
        case "strong": self = .strong(try c.decode([DecodedInlineSpan].self, forKey: .spans))
        case "emphasis": self = .emphasis(try c.decode([DecodedInlineSpan].self, forKey: .spans))
        case "strikethrough": self = .strikethrough(try c.decode([DecodedInlineSpan].self, forKey: .spans))
        case "code": self = .code(try c.decode(String.self, forKey: .value))
        case "link":
            self = .link(
                label: try c.decode(String.self, forKey: .label),
                url: try c.decode(String.self, forKey: .url)
            )
        case "math":
            let expr = try c.decode(Expr.self, forKey: .expression)
            self = .math(readable: expr.readableText)
        default:
            self = .text(try c.decode(String.self, forKey: .value))
        }
    }
}

struct MarkdownTextView: View {
    let text: String
    let palette: FfiThemePalette

    var body: some View {
        let json = ffiParseMarkdownJson(text: text)
        let blocks = (try? JSONDecoder().decode(DecodedMarkdownDocument.self, from: Data(json.utf8)))?.blocks ?? []
        if blocks.isEmpty {
            Text(text)
                .foregroundStyle(palette.textPrimary.swiftUIColor)
                .textSelection(.enabled)
        } else {
            VStack(alignment: .leading, spacing: 10) {
                ForEach(blocks) { block in
                    renderBlock(block)
                }
            }
        }
    }

    @ViewBuilder
    private func renderBlock(_ block: DecodedMarkdownBlock) -> some View {
        switch block {
        case let .heading(_, level, spans):
            inlineText(spans)
                .font(level <= 1 ? .title2.bold() : level == 2 ? .title3.bold() : .headline)
                .foregroundStyle(palette.textPrimary.swiftUIColor)
                .textSelection(.enabled)

        case let .paragraph(_, spans):
            inlineText(spans)
                .foregroundStyle(palette.textPrimary.swiftUIColor)
                .textSelection(.enabled)

        case let .codeBlock(_, language, code, _):
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(language ?? "code")
                        .font(.caption.monospaced())
                        .foregroundStyle(palette.textMuted.swiftUIColor)
                    Spacer()
                    CopySnippetButton(text: code, palette: palette)
                }
                ScrollView(.horizontal, showsIndicators: false) {
                    Text(code)
                        .font(.system(.callout, design: .monospaced))
                        .foregroundStyle(palette.textPrimary.swiftUIColor)
                        .textSelection(.enabled)
                }
            }
            .padding(12)
            .background(palette.surfaceSoft.swiftUIColor, in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(palette.borderDefault.swiftUIColor))

        case let .mathBlock(_, readable, _):
            Text(readable)
                .font(.system(.body, design: .serif))
                .foregroundStyle(palette.textPrimary.swiftUIColor)
                .padding(.vertical, 6)
                .padding(.horizontal, 12)
                .frame(maxWidth: .infinity, alignment: .center)
                .background(palette.surfaceSoft.swiftUIColor, in: RoundedRectangle(cornerRadius: 10))
                .textSelection(.enabled)

        case let .blockQuote(_, spans):
            HStack(spacing: 10) {
                RoundedRectangle(cornerRadius: 1.5)
                    .fill(palette.borderStrong.swiftUIColor)
                    .frame(width: 3)
                inlineText(spans)
                    .foregroundStyle(palette.textSecondary.swiftUIColor)
            }

        case let .list(_, _, items):
            VStack(alignment: .leading, spacing: 4) {
                ForEach(items) { item in
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(item.marker)
                            .foregroundStyle(palette.textSecondary.swiftUIColor)
                        inlineText(item.spans)
                            .foregroundStyle(palette.textPrimary.swiftUIColor)
                    }
                }
            }

        case let .table(_, headers, rows):
            ScrollView(.horizontal, showsIndicators: false) {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                    GridRow {
                        ForEach(headers.indices, id: \.self) { col in
                            inlineText(headers[col]).font(.subheadline.bold())
                        }
                    }
                    Divider()
                    ForEach(rows.indices, id: \.self) { rowIdx in
                        GridRow {
                            ForEach(rows[rowIdx].indices, id: \.self) { colIdx in
                                inlineText(rows[rowIdx][colIdx]).font(.subheadline)
                            }
                        }
                    }
                }
                .padding(10)
            }
            .background(palette.surfaceSoft.swiftUIColor, in: RoundedRectangle(cornerRadius: 10))

        case .thematicBreak:
            Divider()
        }
    }

    private func inlineText(_ spans: [DecodedInlineSpan]) -> Text {
        spans.reduce(Text("")) { acc, span in
            switch span {
            case let .text(v): acc + Text(v)
            case let .strong(children): acc + inlineText(children).bold()
            case let .emphasis(children): acc + inlineText(children).italic()
            case let .strikethrough(children): acc + inlineText(children).strikethrough()
            case let .code(v): acc + Text(" \(v) ").font(.system(.callout, design: .monospaced))
            case let .link(label, url):
                if let parsed = URL(string: url) {
                    var attr = AttributedString(label)
                    attr.link = parsed
                    acc + Text(attr)
                } else {
                    acc + Text(label)
                }
            case let .math(readable): acc + Text(readable).font(.system(.body, design: .serif))
            }
        }
    }
}

struct CopySnippetButton: View {
    let text: String
    let palette: FfiThemePalette
    @State private var copied = false

    var body: some View {
        Button {
            #if os(macOS)
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
            #else
            UIPasteboard.general.string = text
            #endif
            copied = true
            Task {
                try? await Task.sleep(for: .seconds(1.5))
                copied = false
            }
        } label: {
            AppIconView(icon: copied ? .circleCheck : .copy, size: 14, color: palette.textSecondary.swiftUIColor)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(copied ? "Copied" : "Copy")
    }
}

struct ChartMessageView: View {
    let chart: FfiChartSpec
    let palette: FfiThemePalette

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(chart.title)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(palette.textPrimary.swiftUIColor)

            Canvas { graphics, size in
                let colors = palette.chartSeries.map(\.swiftUIColor)
                let pad: CGFloat = 18
                let plot = CGRect(x: pad, y: 10, width: max(1, size.width - pad * 2), height: max(1, size.height - 28))

                switch chart.kind {
                case .pie, .doughnut, .polarArea:
                    let vals = chart.datasets.first?.data.compactMap { datum -> Double? in
                        if case let .number(v) = datum { max(0, v) } else { nil }
                    } ?? []
                    let sum = max(vals.reduce(0, +), 1e-9)
                    let center = CGPoint(x: size.width / 2, y: size.height / 2)
                    let radius = min(plot.width, plot.height) * 0.45
                    var startAngle = -Double.pi / 2
                    for (idx, val) in vals.enumerated() {
                        let sweep = (val / sum) * Double.pi * 2
                        var p = Path()
                        p.move(to: center)
                        p.addArc(center: center, radius: radius, startAngle: .radians(startAngle), endAngle: .radians(startAngle + sweep), clockwise: false)
                        p.closeSubpath()
                        graphics.fill(p, with: .color(colors[idx % max(colors.count, 1)]))
                        startAngle += sweep
                    }
                    if chart.kind == .doughnut {
                        let innerR = radius * 0.52
                        let hole = Path(ellipseIn: CGRect(x: center.x - innerR, y: center.y - innerR, width: innerR * 2, height: innerR * 2))
                        graphics.fill(hole, with: .color(palette.surfaceElevated.swiftUIColor))
                    }

                case .scatter, .bubble:
                    let pts = chart.datasets.flatMap { ds in
                        ds.data.compactMap { d -> FfiChartPoint? in
                            if case let .point(p) = d { p } else { nil }
                        }
                    }
                    let xs = pts.map(\.x), ys = pts.map(\.y)
                    let minX = xs.min() ?? 0, maxX = max((xs.max() ?? 1), minX + 1e-6)
                    let minY = ys.min() ?? 0, maxY = max((ys.max() ?? 1), minY + 1e-6)
                    for (dsIdx, ds) in chart.datasets.enumerated() {
                        let c = colors[dsIdx % max(colors.count, 1)]
                        for datum in ds.data {
                            if case let .point(pt) = datum {
                                let px = plot.minX + CGFloat((pt.x - minX) / (maxX - minX)) * plot.width
                                let py = plot.maxY - CGFloat((pt.y - minY) / (maxY - minY)) * plot.height
                                let r = CGFloat(max(3.5, min(18.0, pt.r ?? 5.0)))
                                graphics.fill(
                                    Path(ellipseIn: CGRect(x: px - r, y: py - r, width: r * 2, height: r * 2)),
                                    with: .color(c.opacity(0.85))
                                )
                            }
                        }
                    }

                default:
                    let allNumbers = chart.datasets.flatMap { ds in
                        ds.data.compactMap { d -> Double? in
                            if case let .number(v) = d { v } else { nil }
                        }
                    }
                    let maxVal = max(allNumbers.max() ?? 1.0, 1e-6)
                    let count = max(chart.labels?.count ?? chart.datasets.map(\.data.count).max() ?? 1, 1)
                    let dsCount = max(chart.datasets.count, 1)

                    // Grid baseline
                    var axis = Path()
                    axis.move(to: CGPoint(x: plot.minX, y: plot.maxY))
                    axis.addLine(to: CGPoint(x: plot.maxX, y: plot.maxY))
                    graphics.stroke(axis, with: .color(palette.borderStrong.swiftUIColor), lineWidth: 1)

                    if chart.kind == .line || chart.kind == .radar {
                        for (dsIdx, ds) in chart.datasets.enumerated() {
                            let c = colors[dsIdx % max(colors.count, 1)]
                            var line = Path()
                            for (i, datum) in ds.data.enumerated() {
                                guard case let .number(v) = datum else { continue }
                                let x = plot.minX + (CGFloat(i) + 0.5) / CGFloat(count) * plot.width
                                let y = plot.maxY - CGFloat(max(0, v) / maxVal) * plot.height
                                if line.isEmpty { line.move(to: CGPoint(x: x, y: y)) } else { line.addLine(to: CGPoint(x: x, y: y)) }
                                graphics.fill(Path(ellipseIn: CGRect(x: x - 3, y: y - 3, width: 6, height: 6)), with: .color(c))
                            }
                            graphics.stroke(line, with: .color(c), style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
                        }
                    } else {
                        let slotW = plot.width / CGFloat(count)
                        let barW = max(4, (slotW * 0.72) / CGFloat(dsCount))
                        for (dsIdx, ds) in chart.datasets.enumerated() {
                            let c = colors[dsIdx % max(colors.count, 1)]
                            for (i, datum) in ds.data.enumerated() {
                                guard case let .number(v) = datum else { continue }
                                let h = CGFloat(max(0, v) / maxVal) * plot.height
                                let x = plot.minX + CGFloat(i) * slotW + slotW * 0.14 + CGFloat(dsIdx) * barW
                                let rect = CGRect(x: x, y: plot.maxY - h, width: barW - 1, height: h)
                                graphics.fill(Path(roundedRect: rect, cornerRadius: 3), with: .color(c))
                            }
                        }
                    }
                }
            }
            .frame(height: 220)

            if let labels = chart.labels, !labels.isEmpty {
                HStack(spacing: 8) {
                    ForEach(labels.indices, id: \.self) { idx in
                        Text(labels[idx])
                            .font(.caption2)
                            .foregroundStyle(palette.textMuted.swiftUIColor)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity)
                    }
                }
            }
        }
        .padding(12)
        .background(palette.surfaceElevated.swiftUIColor, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(palette.borderDefault.swiftUIColor))
    }
}
