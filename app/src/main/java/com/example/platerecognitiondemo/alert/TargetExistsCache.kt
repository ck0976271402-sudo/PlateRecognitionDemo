package com.example.platerecognitiondemo.alert

/**
 * Small LRU-ish cache for TargetDao.exists(plate).
 * Avoids hitting Room repeatedly when OCR is stable.
 */
class TargetExistsCache(
    private val maxSize: Int = 512,
    private val ttlMs: Long = 60_000L
) {
    private data class Entry(val exists: Boolean, val atMs: Long)

    private val map = object : LinkedHashMap<String, Entry>(maxSize, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Entry>?): Boolean {
            return size > maxSize
        }
    }

    fun getIfFresh(plate: String, nowMs: Long): Boolean? {
        val e = map[plate] ?: return null
        return if (nowMs - e.atMs <= ttlMs) e.exists else null
    }

    fun put(plate: String, exists: Boolean, nowMs: Long) {
        map[plate] = Entry(exists, nowMs)
    }

    fun clear() {
        map.clear()
    }
}