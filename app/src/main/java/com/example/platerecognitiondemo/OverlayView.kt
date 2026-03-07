package com.example.platerecognitiondemo

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PorterDuff
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private data class RenderDet(
        var left: Float,
        var top: Float,
        var right: Float,
        var bottom: Float,
        var score: Float,
        var classId: Int,
        var text: String?
    ) {
        fun copyFrom(src: Detection) {
            left = src.left
            top = src.top
            right = src.right
            bottom = src.bottom
            score = src.score
            classId = src.classId
            text = src.text
        }

        fun toDetection(): Detection {
            return Detection(
                left = left,
                top = top,
                right = right,
                bottom = bottom,
                score = score,
                classId = classId,
                text = text
            )
        }
    }

    private val textBgPaint = Paint().apply {
        color = Color.parseColor("#2196F3")
        style = Paint.Style.FILL
        isAntiAlias = true
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 32f
        isAntiAlias = true
        typeface = Typeface.DEFAULT_BOLD
    }

    private val paint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
        isAntiAlias = true
        color = Color.RED
    }

    @Volatile
    private var targetDets: List<Detection> = emptyList()

    private var renderDets: MutableList<RenderDet> = mutableListOf()

    // 顯示層跟隨速度：
    // 越大越跟手，越小越平滑
    private val followPos = 0.42f
    private val followSize = 0.34f

    // 小抖動死區：避免框停住時還細碎晃動
    private val deadZone = 0.0025f

    fun setDetections(list: List<Detection>) {
        targetDets = list

        // 無框時立即清空，維持「無車牌不出框」
        if (list.isEmpty()) {
            renderDets.clear()
            postInvalidateOnAnimation()
            return
        }

        // 初次建立 render 狀態
        if (renderDets.isEmpty()) {
            renderDets = list.map {
                RenderDet(
                    left = it.left,
                    top = it.top,
                    right = it.right,
                    bottom = it.bottom,
                    score = it.score,
                    classId = it.classId,
                    text = it.text
                )
            }.toMutableList()
            postInvalidateOnAnimation()
            return
        }

        // 如果數量不同，直接以 target 重建，避免多框配對錯亂
        if (renderDets.size != list.size) {
            renderDets = list.map {
                RenderDet(
                    left = it.left,
                    top = it.top,
                    right = it.right,
                    bottom = it.bottom,
                    score = it.score,
                    classId = it.classId,
                    text = it.text
                )
            }.toMutableList()
            postInvalidateOnAnimation()
            return
        }

        // 數量相同時，依最近中心點做穩定配對
        val matched = matchByCenter(renderDets, list)
        renderDets = matched.map { (cur, _) -> cur }.toMutableList()

        postInvalidateOnAnimation()
    }

    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR)
        super.onDraw(canvas)

        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return
        if (targetDets.isEmpty() || renderDets.isEmpty()) return

        val matched = matchByCenter(renderDets, targetDets)

        var needsNextFrame = false

        for ((render, target) in matched) {
            val targetCx = (target.left + target.right) * 0.5f
            val targetCy = (target.top + target.bottom) * 0.5f
            val targetW = (target.right - target.left).coerceAtLeast(0.0001f)
            val targetH = (target.bottom - target.top).coerceAtLeast(0.0001f)

            val curCx = (render.left + render.right) * 0.5f
            val curCy = (render.top + render.bottom) * 0.5f
            val curW = (render.right - render.left).coerceAtLeast(0.0001f)
            val curH = (render.bottom - render.top).coerceAtLeast(0.0001f)

            val dx = targetCx - curCx
            val dy = targetCy - curCy
            val dw = targetW - curW
            val dh = targetH - curH

            val nextCx = if (abs(dx) < deadZone) targetCx else curCx + dx * followPos
            val nextCy = if (abs(dy) < deadZone) targetCy else curCy + dy * followPos
            val nextW = if (abs(dw) < deadZone) targetW else curW + dw * followSize
            val nextH = if (abs(dh) < deadZone) targetH else curH + dh * followSize

            render.left = (nextCx - nextW * 0.5f).coerceIn(0f, 1f)
            render.top = (nextCy - nextH * 0.5f).coerceIn(0f, 1f)
            render.right = (nextCx + nextW * 0.5f).coerceIn(0f, 1f)
            render.bottom = (nextCy + nextH * 0.5f).coerceIn(0f, 1f)
            render.score = target.score
            render.classId = target.classId
            render.text = target.text

            val leftPx = render.left * w
            val topPx = render.top * h
            val rightPx = render.right * w
            val bottomPx = render.bottom * h

            val l = max(0f, min(leftPx, rightPx))
            val r = min(w, max(leftPx, rightPx))
            val t = max(0f, min(topPx, bottomPx))
            val b = min(h, max(topPx, bottomPx))

            canvas.drawRect(l, t, r, b, paint)

            val label = render.text ?: "PLATE"

            val textPadding = 8f
            val textHeight = textPaint.textSize + textPadding * 2
            val textWidth = textPaint.measureText(label) + textPadding * 2

            val bgLeft = l
            val bgTop = max(0f, t - textHeight)
            val bgRight = (l + textWidth).coerceAtMost(w)
            val bgBottom = (bgTop + textHeight).coerceAtMost(h)

            canvas.drawRect(bgLeft, bgTop, bgRight, bgBottom, textBgPaint)
            canvas.drawText(
                label,
                bgLeft + textPadding,
                bgBottom - textPadding,
                textPaint
            )

            val stillMoving =
                abs(dx) >= deadZone ||
                        abs(dy) >= deadZone ||
                        abs(dw) >= deadZone ||
                        abs(dh) >= deadZone

            if (stillMoving) {
                needsNextFrame = true
            }
        }

        if (needsNextFrame) {
            postInvalidateOnAnimation()
        }
    }

    private fun matchByCenter(
        current: List<RenderDet>,
        target: List<Detection>
    ): List<Pair<RenderDet, Detection>> {
        if (current.isEmpty() || target.isEmpty()) return emptyList()

        val used = BooleanArray(target.size)
        val out = ArrayList<Pair<RenderDet, Detection>>(min(current.size, target.size))

        for (cur in current) {
            val ccx = (cur.left + cur.right) * 0.5f
            val ccy = (cur.top + cur.bottom) * 0.5f

            var bestIdx = -1
            var bestDist = Float.MAX_VALUE

            for (i in target.indices) {
                if (used[i]) continue

                val t = target[i]
                val tcx = (t.left + t.right) * 0.5f
                val tcy = (t.top + t.bottom) * 0.5f

                val dist = abs(tcx - ccx) + abs(tcy - ccy)
                if (dist < bestDist) {
                    bestDist = dist
                    bestIdx = i
                }
            }

            if (bestIdx >= 0) {
                used[bestIdx] = true
                out.add(cur to target[bestIdx])
            }
        }

        // 若 current 與 target 大小相同，上面應已完整配對
        // 若有漏配，補上剩餘 target，直接以 target 建新 render
        for (i in target.indices) {
            if (!used[i]) {
                val t = target[i]
                out.add(
                    RenderDet(
                        left = t.left,
                        top = t.top,
                        right = t.right,
                        bottom = t.bottom,
                        score = t.score,
                        classId = t.classId,
                        text = t.text
                    ) to t
                )
            }
        }

        return out
    }
}