package com.mirai.tech.chat

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

object SvgPathParser {
    fun parse(d: String): Path {
        val path = Path()
        val tokens = tokenize(d)
        var idx = 0
        var cmd = 'M'
        var current = Offset.Zero
        var subpathStart = Offset.Zero
        var lastCubicControl: Offset? = null

        fun nextFloat(): Float? {
            if (idx >= tokens.size) return null
            val parsed = tokens[idx].toFloatOrNull() ?: return null
            idx += 1
            return parsed
        }

        fun hasNumberNext(): Boolean {
            if (idx >= tokens.size) return false
            return tokens[idx].toFloatOrNull() != null
        }

        while (idx < tokens.size) {
            val token = tokens[idx]
            if (token.length == 1 && token[0].isLetter()) {
                cmd = token[0]
                idx += 1
                if (cmd == 'Z' || cmd == 'z') {
                    path.close()
                    current = subpathStart
                    lastCubicControl = null
                    continue
                }
            }

            when (cmd) {
                'M', 'm' -> {
                    val x = nextFloat() ?: return path
                    val y = nextFloat() ?: return path
                    val rel = cmd == 'm'
                    val pt = Offset(if (rel) current.x + x else x, if (rel) current.y + y else y)
                    path.moveTo(pt.x, pt.y)
                    current = pt
                    subpathStart = pt
                    cmd = if (rel) 'l' else 'L'
                    lastCubicControl = null
                }

                'L', 'l' -> {
                    while (hasNumberNext()) {
                        val x = nextFloat() ?: break
                        val y = nextFloat() ?: break
                        val rel = cmd == 'l'
                        val pt = Offset(if (rel) current.x + x else x, if (rel) current.y + y else y)
                        path.lineTo(pt.x, pt.y)
                        current = pt
                        lastCubicControl = null
                    }
                }

                'H', 'h' -> {
                    while (hasNumberNext()) {
                        val x = nextFloat() ?: break
                        val pt = Offset(if (cmd == 'h') current.x + x else x, current.y)
                        path.lineTo(pt.x, pt.y)
                        current = pt
                        lastCubicControl = null
                    }
                }

                'V', 'v' -> {
                    while (hasNumberNext()) {
                        val y = nextFloat() ?: break
                        val pt = Offset(current.x, if (cmd == 'v') current.y + y else y)
                        path.lineTo(pt.x, pt.y)
                        current = pt
                        lastCubicControl = null
                    }
                }

                'C', 'c' -> {
                    while (hasNumberNext()) {
                        val x1 = nextFloat() ?: break
                        val y1 = nextFloat() ?: break
                        val x2 = nextFloat() ?: break
                        val y2 = nextFloat() ?: break
                        val x = nextFloat() ?: break
                        val y = nextFloat() ?: break
                        val rel = cmd == 'c'
                        val c1 = Offset(if (rel) current.x + x1 else x1, if (rel) current.y + y1 else y1)
                        val c2 = Offset(if (rel) current.x + x2 else x2, if (rel) current.y + y2 else y2)
                        val end = Offset(if (rel) current.x + x else x, if (rel) current.y + y else y)
                        path.cubicTo(c1.x, c1.y, c2.x, c2.y, end.x, end.y)
                        lastCubicControl = c2
                        current = end
                    }
                }

                'S', 's' -> {
                    while (hasNumberNext()) {
                        val x2 = nextFloat() ?: break
                        val y2 = nextFloat() ?: break
                        val x = nextFloat() ?: break
                        val y = nextFloat() ?: break
                        val rel = cmd == 's'
                        val c1 = lastCubicControl?.let { Offset(2f * current.x - it.x, 2f * current.y - it.y) } ?: current
                        val c2 = Offset(if (rel) current.x + x2 else x2, if (rel) current.y + y2 else y2)
                        val end = Offset(if (rel) current.x + x else x, if (rel) current.y + y else y)
                        path.cubicTo(c1.x, c1.y, c2.x, c2.y, end.x, end.y)
                        lastCubicControl = c2
                        current = end
                    }
                }

                'Q', 'q' -> {
                    while (hasNumberNext()) {
                        val x1 = nextFloat() ?: break
                        val y1 = nextFloat() ?: break
                        val x = nextFloat() ?: break
                        val y = nextFloat() ?: break
                        val rel = cmd == 'q'
                        val c = Offset(if (rel) current.x + x1 else x1, if (rel) current.y + y1 else y1)
                        val end = Offset(if (rel) current.x + x else x, if (rel) current.y + y else y)
                        path.quadraticTo(c.x, c.y, end.x, end.y)
                        lastCubicControl = null
                        current = end
                    }
                }

                'A', 'a' -> {
                    while (hasNumberNext()) {
                        val rx = nextFloat() ?: break
                        val ry = nextFloat() ?: break
                        val rot = nextFloat() ?: break
                        val largeArc = (nextFloat() ?: break) != 0f
                        val sweep = (nextFloat() ?: break) != 0f
                        val x = nextFloat() ?: break
                        val y = nextFloat() ?: break
                        val rel = cmd == 'a'
                        val end = Offset(if (rel) current.x + x else x, if (rel) current.y + y else y)
                        addSvgArc(path, current, end, rx, ry, rot, largeArc, sweep)
                        current = end
                        lastCubicControl = null
                    }
                }

                else -> idx += 1
            }
        }
        return path
    }

    private fun addSvgArc(
        path: Path,
        p0: Offset,
        p1: Offset,
        rawRx: Float,
        rawRy: Float,
        angleDeg: Float,
        largeArc: Boolean,
        sweep: Boolean
    ) {
        if (p0 == p1) return
        var rx = abs(rawRx).toDouble()
        var ry = abs(rawRy).toDouble()
        if (rx < 1e-5 || ry < 1e-5) {
            path.lineTo(p1.x, p1.y)
            return
        }

        val phi = angleDeg * PI / 180.0
        val cosPhi = cos(phi)
        val sinPhi = sin(phi)
        val dx2 = (p0.x - p1.x) / 2.0
        val dy2 = (p0.y - p1.y) / 2.0
        val x1p = cosPhi * dx2 + sinPhi * dy2
        val y1p = -sinPhi * dx2 + cosPhi * dy2

        val lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
        if (lambda > 1.0) {
            val s = sqrt(lambda)
            rx *= s
            ry *= s
        }

        val rxSq = rx * rx
        val rySq = ry * ry
        val x1pSq = x1p * x1p
        val y1pSq = y1p * y1p
        val denom = rxSq * y1pSq + rySq * x1pSq
        val num = max(0.0, rxSq * rySq - denom)
        val factor = sqrt(num / max(denom, 1e-12)) * if (largeArc == sweep) -1.0 else 1.0
        val cxp = factor * (rx * y1p) / ry
        val cyp = factor * -(ry * x1p) / rx
        val cx = cosPhi * cxp - sinPhi * cyp + (p0.x + p1.x) / 2.0
        val cy = sinPhi * cxp + cosPhi * cyp + (p0.y + p1.y) / 2.0

        fun vectorAngle(ux: Double, uy: Double, vx: Double, vy: Double): Double {
            val dot = ux * vx + uy * vy
            val len = max(hypot(ux, uy) * hypot(vx, vy), 1e-12)
            val angle = acos(min(1.0, max(-1.0, dot / len)))
            return if (ux * vy - uy * vx < 0.0) -angle else angle
        }

        val ux = (x1p - cxp) / rx
        val uy = (y1p - cyp) / ry
        val vx = (-x1p - cxp) / rx
        val vy = (-y1p - cyp) / ry
        val theta1 = vectorAngle(1.0, 0.0, ux, uy)
        var dTheta = vectorAngle(ux, uy, vx, vy)
        if (!sweep && dTheta > 0.0) dTheta -= 2.0 * PI
        if (sweep && dTheta < 0.0) dTheta += 2.0 * PI

        val segments = max(1, ceil(abs(dTheta) / (PI / 2.0)).toInt())
        val delta = dTheta / segments
        val t = (4.0 / 3.0) * tan(delta / 4.0)

        var a0 = theta1
        for (step in 0 until segments) {
            val a1 = a0 + delta
            val x0 = cos(a0)
            val y0 = sin(a0)
            val x1 = cos(a1)
            val y1 = sin(a1)
            val c1px = rx * (x0 - t * y0)
            val c1py = ry * (y0 + t * x0)
            val c2px = rx * (x1 + t * y1)
            val c2py = ry * (y1 - t * x1)
            val epx = rx * x1
            val epy = ry * y1

            fun mapX(px: Double, py: Double) = (cosPhi * px - sinPhi * py + cx).toFloat()
            fun mapY(px: Double, py: Double) = (sinPhi * px + cosPhi * py + cy).toFloat()

            path.cubicTo(
                mapX(c1px, c1py), mapY(c1px, c1py),
                mapX(c2px, c2py), mapY(c2px, c2py),
                mapX(epx, epy), mapY(epx, epy)
            )
            a0 = a1
        }
    }

    private fun tokenize(d: String): List<String> {
        val out = mutableListOf<String>()
        val current = StringBuilder()
        fun flush() {
            if (current.isNotEmpty()) {
                out.add(current.toString())
                current.setLength(0)
            }
        }
        for (ch in d) {
            when {
                ch.isLetter() && ch != 'e' && ch != 'E' -> {
                    flush()
                    out.add(ch.toString())
                }
                ch == ',' || ch.isWhitespace() -> flush()
                ch == '-' && current.isNotEmpty() && current.last() != 'e' && current.last() != 'E' -> {
                    flush()
                    current.append(ch)
                }
                ch == '.' && current.contains('.') -> {
                    flush()
                    current.append("0.")
                }
                else -> current.append(ch)
            }
        }
        flush()
        return out
    }
}
