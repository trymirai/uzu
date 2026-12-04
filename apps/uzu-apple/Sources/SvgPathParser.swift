import SwiftUI

/// Parses SVG path `d` commands (`M/m/L/l/H/h/V/v/C/c/S/s/Q/q/A/a/Z/z`) into a SwiftUI `Path`.
enum SvgPathParser {
    static func parse(_ d: String) -> Path {
        var path = Path()
        let tokens = tokenize(d)
        var idx = 0
        var cmd: Character = "M"
        var current = CGPoint.zero
        var subpathStart = CGPoint.zero
        var lastCubicControl: CGPoint?
        var lastQuadControl: CGPoint?

        func nextFloat() -> CGFloat? {
            guard idx < tokens.count else { return nil }
            let raw = tokens[idx]
            if let value = Double(raw) {
                idx += 1
                return CGFloat(value)
            }
            return nil
        }

        func nextFlag() -> Bool? {
            guard let f = nextFloat() else { return nil }
            return f != 0
        }

        func hasNumberNext() -> Bool {
            guard idx < tokens.count else { return false }
            return Double(tokens[idx]) != nil
        }

        while idx < tokens.count {
            let token = tokens[idx]
            if token.count == 1, let ch = token.first, ch.isLetter {
                cmd = ch
                idx += 1
                if cmd == "Z" || cmd == "z" {
                    path.closeSubpath()
                    current = subpathStart
                    lastCubicControl = nil
                    lastQuadControl = nil
                    continue
                }
            }

            switch cmd {
            case "M", "m":
                guard let x = nextFloat(), let y = nextFloat() else { return path }
                let rel = cmd == "m"
                let pt = CGPoint(x: rel ? current.x + x : x, y: rel ? current.y + y : y)
                path.move(to: pt)
                current = pt
                subpathStart = pt
                cmd = rel ? "l" : "L"
                lastCubicControl = nil
                lastQuadControl = nil

            case "L", "l":
                while hasNumberNext(), let x = nextFloat(), let y = nextFloat() {
                    let rel = cmd == "l"
                    let pt = CGPoint(x: rel ? current.x + x : x, y: rel ? current.y + y : y)
                    path.addLine(to: pt)
                    current = pt
                    lastCubicControl = nil
                    lastQuadControl = nil
                }

            case "H", "h":
                while hasNumberNext(), let x = nextFloat() {
                    let pt = CGPoint(x: cmd == "h" ? current.x + x : x, y: current.y)
                    path.addLine(to: pt)
                    current = pt
                    lastCubicControl = nil
                    lastQuadControl = nil
                }

            case "V", "v":
                while hasNumberNext(), let y = nextFloat() {
                    let pt = CGPoint(x: current.x, y: cmd == "v" ? current.y + y : y)
                    path.addLine(to: pt)
                    current = pt
                    lastCubicControl = nil
                    lastQuadControl = nil
                }

            case "C", "c":
                while hasNumberNext(),
                      let x1 = nextFloat(), let y1 = nextFloat(),
                      let x2 = nextFloat(), let y2 = nextFloat(),
                      let x = nextFloat(), let y = nextFloat()
                {
                    let rel = cmd == "c"
                    let c1 = CGPoint(x: rel ? current.x + x1 : x1, y: rel ? current.y + y1 : y1)
                    let c2 = CGPoint(x: rel ? current.x + x2 : x2, y: rel ? current.y + y2 : y2)
                    let end = CGPoint(x: rel ? current.x + x : x, y: rel ? current.y + y : y)
                    path.addCurve(to: end, control1: c1, control2: c2)
                    lastCubicControl = c2
                    lastQuadControl = nil
                    current = end
                }

            case "S", "s":
                while hasNumberNext(),
                      let x2 = nextFloat(), let y2 = nextFloat(),
                      let x = nextFloat(), let y = nextFloat()
                {
                    let rel = cmd == "s"
                    let c1: CGPoint = if let prev = lastCubicControl {
                        CGPoint(x: 2 * current.x - prev.x, y: 2 * current.y - prev.y)
                    } else {
                        current
                    }
                    let c2 = CGPoint(x: rel ? current.x + x2 : x2, y: rel ? current.y + y2 : y2)
                    let end = CGPoint(x: rel ? current.x + x : x, y: rel ? current.y + y : y)
                    path.addCurve(to: end, control1: c1, control2: c2)
                    lastCubicControl = c2
                    lastQuadControl = nil
                    current = end
                }

            case "Q", "q":
                while hasNumberNext(),
                      let x1 = nextFloat(), let y1 = nextFloat(),
                      let x = nextFloat(), let y = nextFloat()
                {
                    let rel = cmd == "q"
                    let c = CGPoint(x: rel ? current.x + x1 : x1, y: rel ? current.y + y1 : y1)
                    let end = CGPoint(x: rel ? current.x + x : x, y: rel ? current.y + y : y)
                    path.addQuadCurve(to: end, control: c)
                    lastQuadControl = c
                    lastCubicControl = nil
                    current = end
                }

            case "A", "a":
                while hasNumberNext(),
                      let rx = nextFloat(), let ry = nextFloat(),
                      let rot = nextFloat(),
                      let largeArc = nextFlag(), let sweep = nextFlag(),
                      let x = nextFloat(), let y = nextFloat()
                {
                    let rel = cmd == "a"
                    let end = CGPoint(x: rel ? current.x + x : x, y: rel ? current.y + y : y)
                    addSvgArc(to: &path, from: current, to: end, rx: rx, ry: ry, angleDeg: rot, largeArc: largeArc, sweep: sweep)
                    current = end
                    lastCubicControl = nil
                    lastQuadControl = nil
                }

            default:
                idx += 1
            }
        }
        return path
    }

    static func addSvgArc(
        to path: inout Path,
        from p0: CGPoint,
        to p1: CGPoint,
        rx rawRx: CGFloat,
        ry rawRy: CGFloat,
        angleDeg: CGFloat,
        largeArc: Bool,
        sweep: Bool
    ) {
        if p0 == p1 { return }
        var rx = abs(rawRx)
        var ry = abs(rawRy)
        if rx < 1e-5 || ry < 1e-5 {
            path.addLine(to: p1)
            return
        }

        let phi = angleDeg * .pi / 180.0
        let cosPhi = cos(phi)
        let sinPhi = sin(phi)
        let dx2 = (p0.x - p1.x) / 2.0
        let dy2 = (p0.y - p1.y) / 2.0
        let x1p = cosPhi * dx2 + sinPhi * dy2
        let y1p = -sinPhi * dx2 + cosPhi * dy2

        let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
        if lambda > 1.0 {
            let s = sqrt(lambda)
            rx *= s
            ry *= s
        }

        let rxSq = rx * rx
        let rySq = ry * ry
        let x1pSq = x1p * x1p
        let y1pSq = y1p * y1p
        let denom = rxSq * y1pSq + rySq * x1pSq
        let num = max(0, rxSq * rySq - denom)
        let factor = sqrt(num / max(denom, 1e-12)) * (largeArc == sweep ? -1.0 : 1.0)
        let cxp = factor * (rx * y1p) / ry
        let cyp = factor * -(ry * x1p) / rx

        let cx = cosPhi * cxp - sinPhi * cyp + (p0.x + p1.x) / 2.0
        let cy = sinPhi * cxp + cosPhi * cyp + (p0.y + p1.y) / 2.0

        func vectorAngle(_ u: CGPoint, _ v: CGPoint) -> CGFloat {
            let dot = u.x * v.x + u.y * v.y
            let len = max(hypot(u.x, u.y) * hypot(v.x, v.y), 1e-12)
            let clamped = max(-1.0, min(1.0, dot / len))
            let angle = acos(clamped)
            return (u.x * v.y - u.y * v.x) < 0 ? -angle : angle
        }

        let u = CGPoint(x: (x1p - cxp) / rx, y: (y1p - cyp) / ry)
        let v = CGPoint(x: (-x1p - cxp) / rx, y: (-y1p - cyp) / ry)
        let theta1 = vectorAngle(CGPoint(x: 1, y: 0), u)
        var dTheta = vectorAngle(u, v)
        if !sweep && dTheta > 0 { dTheta -= 2 * .pi }
        if sweep && dTheta < 0 { dTheta += 2 * .pi }

        let segments = max(1, Int(ceil(abs(dTheta) / (.pi / 2.0))))
        let delta = dTheta / CGFloat(segments)
        let t = (4.0 / 3.0) * tan(delta / 4.0)

        var a0 = theta1
        for _ in 0..<segments {
            let a1 = a0 + delta
            let x0 = cos(a0), y0 = sin(a0)
            let x1 = cos(a1), y1 = sin(a1)
            let c1p = CGPoint(x: rx * (x0 - t * y0), y: ry * (y0 + t * x0))
            let c2p = CGPoint(x: rx * (x1 + t * y1), y: ry * (y1 - t * x1))
            let ep = CGPoint(x: rx * x1, y: ry * y1)

            let mapPt: (CGPoint) -> CGPoint = { pt in
                CGPoint(
                    x: cosPhi * pt.x - sinPhi * pt.y + cx,
                    y: sinPhi * pt.x + cosPhi * pt.y + cy
                )
            }
            path.addCurve(to: mapPt(ep), control1: mapPt(c1p), control2: mapPt(c2p))
            a0 = a1
        }
    }

    private static func tokenize(_ d: String) -> [String] {
        var out: [String] = []
        var current = ""
        let flush = {
            if !current.isEmpty {
                out.append(current)
                current.removeAll(keepingCapacity: true)
            }
        }
        for ch in d {
            if ch.isLetter && ch != "e" && ch != "E" {
                flush()
                out.append(String(ch))
            } else if ch == "," || ch.isWhitespace {
                flush()
            } else if ch == "-" && !current.isEmpty && current.last != "e" && current.last != "E" {
                flush()
                current.append(ch)
            } else if ch == "." && current.contains(".") {
                flush()
                current.append("0.")
            } else {
                current.append(ch)
            }
        }
        flush()
        return out
    }
}
