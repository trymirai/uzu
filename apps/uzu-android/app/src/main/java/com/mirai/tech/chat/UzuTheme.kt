package com.mirai.tech.chat

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.size
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.MaterialExpressiveTheme
import androidx.compose.material3.MotionScheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import uniffi.uzu_app_ffi.FfiIconId
import uniffi.uzu_app_ffi.FfiRgbaColor
import uniffi.uzu_app_ffi.FfiThemePalette
import uniffi.uzu_app_ffi.ffiIconVectorSpec

fun FfiRgbaColor.toComposeColor(alphaScale: Float = 1f): Color {
    return Color(
        red = r.toInt() / 255f,
        green = g.toInt() / 255f,
        blue = b.toInt() / 255f,
        alpha = (a.toInt() / 255f) * alphaScale
    )
}

fun FfiThemePalette.toMaterialColorScheme(): ColorScheme {
    return if (isDark) {
        darkColorScheme(
            primary = primary.toComposeColor(),
            onPrimary = primaryContrast.toComposeColor(),
            background = background.toComposeColor(),
            onBackground = textPrimary.toComposeColor(),
            surface = background.toComposeColor(),
            onSurface = textPrimary.toComposeColor(),
            surfaceVariant = surfaceSecondary.toComposeColor(),
            onSurfaceVariant = textSecondary.toComposeColor(),
            surfaceContainerLowest = sidebarBackground.toComposeColor(),
            surfaceContainerLow = surfaceSecondary.toComposeColor(),
            surfaceContainer = surfaceElevated.toComposeColor(),
            surfaceContainerHigh = surfaceTertiary.toComposeColor(),
            surfaceContainerHighest = surfacePopover.toComposeColor(),
            outline = borderStrong.toComposeColor(),
            outlineVariant = borderDefault.toComposeColor(),
            error = danger.toComposeColor(),
            tertiary = blue.toComposeColor(),
        )
    } else {
        lightColorScheme(
            primary = primary.toComposeColor(),
            onPrimary = primaryContrast.toComposeColor(),
            background = background.toComposeColor(),
            onBackground = textPrimary.toComposeColor(),
            surface = background.toComposeColor(),
            onSurface = textPrimary.toComposeColor(),
            surfaceVariant = surfaceSecondary.toComposeColor(),
            onSurfaceVariant = textSecondary.toComposeColor(),
            surfaceContainerLowest = sidebarBackground.toComposeColor(),
            surfaceContainerLow = surfaceSoft.toComposeColor(),
            surfaceContainer = surfaceElevated.toComposeColor(),
            surfaceContainerHigh = surfaceTertiary.toComposeColor(),
            surfaceContainerHighest = surfacePopover.toComposeColor(),
            outline = borderStrong.toComposeColor(),
            outlineVariant = borderDefault.toComposeColor(),
            error = danger.toComposeColor(),
            tertiary = blue.toComposeColor(),
        )
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun UzuTheme(
    palette: FfiThemePalette,
    content: @Composable () -> Unit
) {
    MaterialExpressiveTheme(
        colorScheme = palette.toMaterialColorScheme(),
        motionScheme = MotionScheme.expressive(),
        content = content
    )
}

@Composable
fun UzuCoreIcon(
    icon: FfiIconId,
    tint: Color,
    modifier: Modifier = Modifier,
    size: Dp = 18.dp
) {
    val spec = remember(icon) { ffiIconVectorSpec(icon) }
    val parsedPaths = remember(spec) {
        spec.paths.map { vector -> vector to SvgPathParser.parse(vector.d) }
    }
    Canvas(modifier = modifier.size(size)) {
        val scale = minOf(this.size.width, this.size.height) / spec.viewBoxSize
        withTransform({
            scale(scaleX = scale, scaleY = scale, pivot = androidx.compose.ui.geometry.Offset.Zero)
        }) {
            for ((vector, path) in parsedPaths) {
                if (vector.filled) {
                    drawPath(path = path, color = tint)
                }
                if (vector.stroked && vector.strokeWidth > 0f) {
                    drawPath(
                        path = path,
                        color = tint,
                        style = Stroke(
                            width = vector.strokeWidth,
                            cap = StrokeCap.Round,
                            join = StrokeJoin.Round
                        )
                    )
                }
            }
        }
    }
}
