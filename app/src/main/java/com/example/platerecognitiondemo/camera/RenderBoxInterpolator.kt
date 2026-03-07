package com.example.platerecognitiondemo.camera

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class RenderBox(
    var left: Float,
    var top: Float,
    var right: Float,
    var bottom: Float
)

class RenderBoxInterpolator {

    private var current: RenderBox? = null
    private var target: RenderBox? = null

    private var lastUpdateMs: Long = 0

    fun setTarget(
        l: Float,
        t: Float,
        r: Float,
        b: Float,
        now: Long
    ) {
        if (target == null) {
            target = RenderBox(l, t, r, b)
            current = RenderBox(l, t, r, b)
            lastUpdateMs = now
            return
        }

        target!!.left = l
        target!!.top = t
        target!!.right = r
        target!!.bottom = b
    }

    fun update(now: Long): RenderBox? {

        val cur = current ?: return null
        val tgt = target ?: return cur

        val dt = (now - lastUpdateMs).coerceAtMost(33)
        lastUpdateMs = now

        val follow = 0.25f

        cur.left += (tgt.left - cur.left) * follow
        cur.top += (tgt.top - cur.top) * follow
        cur.right += (tgt.right - cur.right) * follow
        cur.bottom += (tgt.bottom - cur.bottom) * follow

        return cur
    }

    fun reset() {
        current = null
        target = null
    }
}