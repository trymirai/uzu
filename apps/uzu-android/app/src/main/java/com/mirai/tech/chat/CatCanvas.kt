package com.mirai.tech.chat

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import uniffi.uzu_app_ffi.BirdController
import uniffi.uzu_app_ffi.CatController
import uniffi.uzu_app_ffi.FfiBirdGamePhase
import uniffi.uzu_app_ffi.FfiBirdSnapshot
import uniffi.uzu_app_ffi.FfiCatDrawOp
import uniffi.uzu_app_ffi.FfiCatPaintTone
import uniffi.uzu_app_ffi.FfiCatRenderFrame
import uniffi.uzu_app_ffi.FfiCatState
import uniffi.uzu_app_ffi.FfiThemePalette

@Composable
fun UzuCatCanvas(
    catState: FfiCatState,
    palette: FfiThemePalette,
    modifier: Modifier = Modifier,
    size: Dp = 120.dp,
    interactive: Boolean = true,
    showLabel: Boolean = false
) {
    val sizePx = with(LocalDensity.current) { size.toPx() }
    val controller = remember(sizePx) { CatController(sizePx = sizePx) }
    var frame by remember { mutableStateOf<FfiCatRenderFrame?>(null) }

    LaunchedEffect(catState, controller) {
        controller.setState(catState)
    }

    LaunchedEffect(controller, sizePx) {
        var lastNanos = 0L
        while (true) {
            withFrameNanos { now ->
                val dt = if (lastNanos == 0L) 0f else ((now - lastNanos) / 1_000_000_000.0).toFloat().coerceIn(0f, 0.064f)
                lastNanos = now
                frame = controller.stepFrame(dtSecs = dt, sizePx = sizePx)
            }
        }
    }

    val activeFrame = frame ?: remember(controller, sizePx) {
        controller.stepFrame(dtSecs = 0f, sizePx = sizePx)
    }

    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(6.dp),
        modifier = modifier
    ) {
        Canvas(
            modifier = Modifier
                .size(size)
                .pointerInput(interactive, sizePx) {
                    if (!interactive) return@pointerInput
                    detectTapGestures(
                        onTap = { offset ->
                            val nx = ((offset.x / sizePx.coerceAtLeast(1f)) * 2f - 1f)
                            controller.triggerPetReaction(normX = nx)
                        }
                    )
                }
                .pointerInput(interactive, sizePx) {
                    if (!interactive) return@pointerInput
                    detectDragGestures(
                        onDragStart = { pos ->
                            val nx = (pos.x / sizePx.coerceAtLeast(1f)) * 2f - 1f
                            val ny = (pos.y / sizePx.coerceAtLeast(1f)) * 2f - 1f
                            controller.setPointer(normX = nx, normY = ny, localPx = pos.x, widthPx = sizePx)
                        },
                        onDrag = { change, _ ->
                            change.consume()
                            val pos = change.position
                            val nx = (pos.x / sizePx.coerceAtLeast(1f)) * 2f - 1f
                            val ny = (pos.y / sizePx.coerceAtLeast(1f)) * 2f - 1f
                            controller.setPointer(normX = nx, normY = ny, localPx = pos.x, widthPx = sizePx)
                        },
                        onDragEnd = { controller.clearPointer() },
                        onDragCancel = { controller.clearPointer() }
                    )
                }
        ) {
            drawCatFrame(activeFrame, palette)
        }

        val petLine = activeFrame.petLine
        if (activeFrame.petActive && petLine != null) {
            Text(
                text = petLine,
                style = MaterialTheme.typography.labelMedium,
                color = palette.textSecondary.toComposeColor()
            )
        } else if (showLabel) {
            Text(
                text = activeFrame.stateLabel,
                style = MaterialTheme.typography.labelSmall,
                color = palette.textMuted.toComposeColor()
            )
        }
    }
}

private fun DrawScope.drawCatFrame(frame: FfiCatRenderFrame, palette: FfiThemePalette) {
    val scaleFactor = minOf(size.width, size.height) / frame.viewBoxSize
    val half = frame.viewBoxSize / 2f
    val inkColor = palette.textPrimary.toComposeColor()
    val paperColor = palette.background.toComposeColor()

    fun toneColor(tone: FfiCatPaintTone): Color = when (tone) {
        FfiCatPaintTone.INK -> inkColor
        FfiCatPaintTone.PAPER -> paperColor
    }

    withTransform({
        scale(scaleX = scaleFactor, scaleY = scaleFactor, pivot = Offset.Zero)
        translate(
            left = frame.translateX + frame.petShiftX,
            top = frame.translateY + frame.petBuzzY
        )
        translate(left = half, top = half)
        scale(scaleX = frame.petScale, scaleY = frame.petScale, pivot = Offset.Zero)
        rotate(degrees = frame.tiltDeg + frame.petAngleDeg, pivot = Offset.Zero)
        translate(left = -half, top = -half)
    }) {
        for (op in frame.ops) {
            when (op) {
                is FfiCatDrawOp.RoundedRect -> {
                    withTransform({
                        op.transform?.let { tr ->
                            translate(left = tr.pivotX, top = tr.pivotY)
                            rotate(degrees = tr.rotateDeg, pivot = Offset.Zero)
                            scale(scaleX = tr.scale, scaleY = tr.scale, pivot = Offset.Zero)
                            translate(left = -tr.pivotX, top = -tr.pivotY)
                        }
                    }) {
                        op.fill?.let { tone ->
                            drawRoundRect(
                                color = toneColor(tone),
                                topLeft = Offset(op.x, op.y),
                                size = Size(op.w, op.h),
                                cornerRadius = CornerRadius(op.rx, op.rx)
                            )
                        }
                        if (op.stroke != null && op.strokeWidth > 0f) {
                            drawRoundRect(
                                color = toneColor(op.stroke!!),
                                topLeft = Offset(op.x, op.y),
                                size = Size(op.w, op.h),
                                cornerRadius = CornerRadius(op.rx, op.rx),
                                style = Stroke(
                                    width = op.strokeWidth,
                                    cap = StrokeCap.Round,
                                    join = StrokeJoin.Round
                                )
                            )
                        }
                    }
                }

                is FfiCatDrawOp.Path -> {
                    val path = SvgPathParser.parse(op.svgPath)
                    val drawBody: DrawScope.() -> Unit = {
                        withTransform({
                            op.transform?.let { tr ->
                                translate(left = tr.pivotX, top = tr.pivotY)
                                rotate(degrees = tr.rotateDeg, pivot = Offset.Zero)
                                scale(scaleX = tr.scale, scaleY = tr.scale, pivot = Offset.Zero)
                                translate(left = -tr.pivotX, top = -tr.pivotY)
                            }
                        }) {
                            op.fill?.let { tone ->
                                drawPath(path = path, color = toneColor(tone))
                            }
                            if (op.stroke != null && op.strokeWidth > 0f) {
                                drawPath(
                                    path = path,
                                    color = toneColor(op.stroke!!),
                                    style = Stroke(
                                        width = op.strokeWidth,
                                        cap = if (op.roundJoinsAndCaps) StrokeCap.Round else StrokeCap.Butt,
                                        join = if (op.roundJoinsAndCaps) StrokeJoin.Round else StrokeJoin.Miter
                                    )
                                )
                            }
                        }
                    }
                    val clip = op.clipRect
                    if (clip != null) {
                        clipRect(
                            left = clip.x,
                            top = clip.y,
                            right = clip.x + clip.width,
                            bottom = clip.y + clip.height
                        ) {
                            drawBody()
                        }
                    } else {
                        drawBody()
                    }
                }
            }
        }
    }

    val heartColor = palette.heartPink.toComposeColor()
    for (heart in frame.hearts) {
        val progress = (heart.age / 1.10f).coerceIn(0f, 1f)
        val alpha = (1f - progress).coerceAtLeast(0f)
        val x = heart.xNorm * size.width + heart.drift * progress
        val y = size.height * 0.28f - progress * size.height * 0.42f
        val r = Rect(x - heart.size / 2f, y - heart.size / 2f, x + heart.size / 2f, y + heart.size / 2f)
        val heartPath = Path().apply {
            moveTo(r.center.x, r.bottom)
            cubicTo(r.center.x - r.width * 0.45f, r.bottom - r.height * 0.25f, r.left, r.center.y, r.left, r.top + r.height * 0.32f)
            cubicTo(r.left, r.top, r.center.x, r.top, r.center.x, r.top + r.height * 0.32f)
            cubicTo(r.center.x, r.top, r.right, r.top, r.right, r.top + r.height * 0.32f)
            cubicTo(r.right, r.center.y, r.center.x + r.width * 0.45f, r.bottom - r.height * 0.25f, r.center.x, r.bottom)
            close()
        }
        drawPath(heartPath, color = heartColor.copy(alpha = alpha))
    }
}

@Composable
fun UzuBirdGameSheet(
    palette: FfiThemePalette,
    initialBestScore: UInt,
    onBestScoreChanged: (UInt) -> Unit,
    onDismiss: () -> Unit
) {
    val birdController = remember(initialBestScore) { BirdController(bestScore = initialBestScore) }
    val catController = remember { CatController(sizePx = 42f) }
    var snapshot by remember { mutableStateOf(birdController.snapshot()) }
    var catFrame by remember { mutableStateOf(catController.stepFrame(dtSecs = 0f, sizePx = 42f)) }

    LaunchedEffect(Unit) {
        catController.setState(FfiCatState.WATCH)
    }

    LaunchedEffect(birdController) {
        var lastNanos = 0L
        while (true) {
            withFrameNanos { now ->
                val dt = if (lastNanos == 0L) 0f else ((now - lastNanos) / 1_000_000_000.0).toFloat().coerceIn(0f, 0.05f)
                lastNanos = now
                val next = birdController.step(dtSecs = dt)
                snapshot = next
                if (next.bestIncreased) {
                    onBestScoreChanged(next.bestScore)
                }
                catController.setState(
                    if (next.phase == FfiBirdGamePhase.GAME_OVER) FfiCatState.GRUMPY else FfiCatState.WATCH
                )
                catFrame = catController.stepFrame(dtSecs = dt, sizePx = 42f)
            }
        }
    }

    Surface(
        color = palette.surfaceElevated.toComposeColor(),
        shape = RoundedCornerShape(20.dp),
        tonalElevation = 4.dp,
        modifier = Modifier
            .fillMaxWidth()
            .padding(16.dp)
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Uzu Bird",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold,
                    color = palette.textPrimary.toComposeColor()
                )
                Text(
                    text = "Score ${snapshot.score}  •  Best ${snapshot.bestScore}",
                    style = MaterialTheme.typography.labelLarge,
                    color = palette.textSecondary.toComposeColor()
                )
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(220.dp)
                    .background(palette.surfaceSecondary.toComposeColor(), RoundedCornerShape(14.dp))
                    .pointerInput(birdController, snapshot.phase) {
                        detectTapGestures(
                            onTap = {
                                if (snapshot.phase == FfiBirdGamePhase.GAME_OVER) {
                                    snapshot = birdController.reset()
                                } else {
                                    birdController.flap()
                                }
                            }
                        )
                    }
            ) {
                Canvas(modifier = Modifier.fillMaxSize()) {
                    drawBirdArena(snapshot, catFrame, palette)
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                if (snapshot.phase == FfiBirdGamePhase.GAME_OVER) {
                    Button(onClick = { snapshot = birdController.reset() }) {
                        Text("Play again")
                    }
                } else {
                    OutlinedButton(onClick = { birdController.flap() }) {
                        Text("Tap to flap")
                    }
                }
                OutlinedButton(onClick = onDismiss) {
                    Text("Close")
                }
            }
        }
    }
}

private fun DrawScope.drawBirdArena(
    snapshot: FfiBirdSnapshot,
    catFrame: FfiCatRenderFrame,
    palette: FfiThemePalette
) {
    val pipeColor = palette.textPrimary.toComposeColor(0.28f)
    val pipeWidth = size.width * 0.08f
    val gapHalf = size.height * 0.22f
    for (pipe in snapshot.pipes) {
        val px = pipe.x * size.width
        val gy = pipe.gapY * size.height
        drawRect(
            color = pipeColor,
            topLeft = Offset(px - pipeWidth / 2f, 0f),
            size = Size(pipeWidth, (gy - gapHalf).coerceAtLeast(0f))
        )
        drawRect(
            color = pipeColor,
            topLeft = Offset(px - pipeWidth / 2f, (gy + gapHalf).coerceAtMost(size.height)),
            size = Size(pipeWidth, (size.height - (gy + gapHalf)).coerceAtLeast(0f))
        )
    }

    val catSize = 42f
    val catX = size.width * 0.24f - catSize / 2f
    val catY = snapshot.catY * size.height - catSize / 2f
    withTransform({
        translate(left = catX, top = catY)
    }) {
        val localScale = catSize / catFrame.viewBoxSize
        withTransform({
            scale(scaleX = localScale, scaleY = localScale, pivot = Offset.Zero)
        }) {
            val ink = palette.textPrimary.toComposeColor()
            for (op in catFrame.ops) {
                when (op) {
                    is FfiCatDrawOp.RoundedRect -> drawRoundRect(
                        color = ink,
                        topLeft = Offset(op.x, op.y),
                        size = Size(op.w, op.h),
                        cornerRadius = CornerRadius(op.rx, op.rx)
                    )
                    is FfiCatDrawOp.Path -> {
                        val path = SvgPathParser.parse(op.svgPath)
                        if (op.fill != null) drawPath(path, ink)
                        if (op.stroke != null && op.strokeWidth > 0f) {
                            drawPath(path, ink, style = Stroke(width = op.strokeWidth, cap = StrokeCap.Round))
                        }
                    }
                }
            }
        }
    }
}
