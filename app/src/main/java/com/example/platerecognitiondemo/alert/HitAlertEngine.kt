package com.example.platerecognitiondemo.alert

import kotlin.math.max

/**
 * Hit debounce engine.
 *
 * - Accumulates hits for same plate within [windowMs]
 * - Fires when count >= [requiredCount]
 * - After fire, suppresses new fires for same plate for [cooldownMs]
 */
class HitAlertEngine(
    private val requiredCount: Int = 1,
    private val windowMs: Long = 2500L,
    private val cooldownMs: Long = 15000L
) {
    private data class State(
        var firstAt: Long,
        var lastAt: Long,
        var count: Int,
        var lastFireAt: Long
    )

    private val map = HashMap<String, State>(256)

    /**
     * @return true if should fire alert now.
     */
    fun record(plate: String, nowMs: Long): Boolean {
        val key = plate.trim().uppercase()
        if (key.isEmpty()) return false

        val st = map[key]
        if (st == null) {
            map[key] = State(
                firstAt = nowMs,
                lastAt = nowMs,
                count = 1,
                lastFireAt = 0L // 避免 Long.MIN_VALUE 造成 nowMs - lastFireAt 溢位
            )
            return false
        }

        // cooldown (避免溢位：先確認 lastFireAt > 0)
        if (st.lastFireAt > 0L && nowMs - st.lastFireAt < cooldownMs) {
            st.lastAt = nowMs
            return false
        }

        // window reset
        if (nowMs - st.firstAt > windowMs) {
            st.firstAt = nowMs
            st.lastAt = nowMs
            st.count = 1
            return false
        }

        st.lastAt = nowMs
        st.count = max(1, st.count + 1)

        return if (st.count >= requiredCount) {
            st.lastFireAt = nowMs
            // reset accumulation after fire (prevents double fire inside same window)
            st.firstAt = nowMs
            st.count = 0
            true
        } else {
            false
        }
    }

    fun clear() {
        map.clear()
    }
}