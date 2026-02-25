package com.example.platerecognitiondemo

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import kotlin.math.max
import kotlin.math.min

import android.graphics.Color
import android.graphics.Typeface


class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private val textBgPaint = Paint().apply {
        color = Color.parseColor("#2196F3") // 藍底
        style = Paint.Style.FILL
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
    private var dets: List<Detection> = emptyList()

    fun setDetections(list: List<Detection>) {
        dets = list
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        // 1) 強制清掉上一幀殘留（透明 overlay 有時會出現視覺殘影）
        canvas.drawColor(Color.TRANSPARENT, android.graphics.PorterDuff.Mode.CLEAR)

        super.onDraw(canvas)

        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        // d.left/top/right/bottom 假設已經是 0~1 的比例座標
        for (d in dets) {
            val leftPx = (d.left * w)
            val topPx = (d.top * h)
            val rightPx = (d.right * w)
            val bottomPx = (d.bottom * h)

            // 防呆：避免左右/上下顛倒或超界
            val l = max(0f, min(leftPx, rightPx))
            val r = min(w, max(leftPx, rightPx))
            val t = max(0f, min(topPx, bottomPx))
            val b = min(h, max(topPx, bottomPx))

            canvas.drawRect(l, t, r, b, paint)

            // ===== 車牌文字標籤（藍底白字）=====
            val label = d.text ?: "PLATE"

            val textPadding = 8f
            val textHeight = textPaint.textSize + textPadding * 2
            val textWidth = textPaint.measureText(label) + textPadding * 2

            val bgLeft = l
            val bgTop = max(0f, t - textHeight)
            val bgRight = (l + textWidth).coerceAtMost(w)
            val bgBottom = (bgTop + textHeight).coerceAtMost(h)

            // 背景
            canvas.drawRect(bgLeft, bgTop, bgRight, bgBottom, textBgPaint)

            // 文字
            canvas.drawText(
                label,
                bgLeft + textPadding,
                bgBottom - textPadding,
                textPaint
            )
        }
    }
}
