package com.example.platerecognitiondemo

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer

/**
 * PP-OCRv4 English Rec (CTC) ONNX runtime wrapper.
 *
 * Model: en_PP-OCRv4_rec_sim.onnx
 * Input : NCHW, RGB, H=48, W=320, float32
 * Output: probs/logits with class axis = 97 (blank + 96 dict tokens)
 *
 * This class auto-detects output axis order:
 *  - [1][T][C] or [T][1][C]
 *  - [1][C][T] or [C][1][T]
 */
class OcrPpOcrV4RecOnnx(
    context: Context,
    assetModelName: String = "en_PP-OCRv4_rec_sim.onnx",
    private val inputH: Int = 48,
    private val inputW: Int = 320,
    private val charset: String = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    private val appContext: Context = context.applicationContext

    // ROI dump throttling (1 file per 1000ms)
    @Volatile private var lastRoiDumpMs: Long = 0L
    private val roiDumpIntervalMs: Long = 1000L

    private fun dumpRoiToCacheIfDue(bmp: Bitmap) {
        val now = SystemClock.elapsedRealtime()
        if (now - lastRoiDumpMs < roiDumpIntervalMs) return
        lastRoiDumpMs = now

        try {
            val dir = File(appContext.cacheDir, "ocr_roi")
            if (!dir.exists()) dir.mkdirs()

            val file = File(dir, "roi_${System.currentTimeMillis()}.png")
            FileOutputStream(file).use { fos ->
                bmp.compress(Bitmap.CompressFormat.PNG, 100, fos)
                fos.flush()
            }
            Log.d("OCRROI", "saved roi ${bmp.width}x${bmp.height} -> ${file.absolutePath}")
        } catch (t: Throwable) {
            Log.e("OCRROI", "save failed: ${t.message}")
        }
    }
    // ===== INSERT PATCH START (anchor: private fun dumpRoiToCacheIfDue(bmp: Bitmap) {) =====
    private fun dumpBmpToCache(tag: String, bmp: Bitmap) {
        try {
            val dir = File(appContext.cacheDir, "ocr_roi")
            if (!dir.exists()) dir.mkdirs()
            val file = File(dir, "${tag}_${System.currentTimeMillis()}.png")
            FileOutputStream(file).use { fos ->
                bmp.compress(Bitmap.CompressFormat.PNG, 100, fos)
                fos.flush()
            }
            Log.d("OCRROI", "saved $tag ${bmp.width}x${bmp.height} -> ${file.absolutePath}")
        } catch (t: Throwable) {
            Log.e("OCRROI", "save $tag failed: ${t.message}")
        }
    }
// ===== INSERT PATCH END =====

    /**
     * PaddleOCR dict tokens (expected 96 lines for this model).
     * IMPORTANT:
     * - Do NOT trim lines, otherwise SPACE token may be lost.
     * - Ensure final size == 96, so classCount == 97 (blank + 96).
     */
    private val charsetList: List<String> = run {
        val expected = 96

        val rawLines = context.assets.open("ppocr_keys_v1.txt")
            .bufferedReader()
            .readLines()

        // Keep lines AS-IS; only remove BOM and CR.
        val lines0 = rawLines.map { line ->
            line.removePrefix("\uFEFF").replace("\r", "")
        }

        var lines = lines0.toMutableList()
        val hadSpaceLine = lines.any { it == " " }

        if (lines.isEmpty()) {
            Log.e("OCRDICT_FIX", "ppocr_keys_v1.txt is empty -> fallback A-Z0-9 (will mismatch model)")
            return@run ("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ").map { it.toString() }
        }

        if (lines.size < expected) {
            // Most common mismatch: SPACE line missing, model still outputs C=97
            if (!hadSpaceLine) {
                lines.add(0, " ")
            }
            while (lines.size < expected) {
                lines.add("?")
            }
            Log.e(
                "OCRDICT_FIX",
                "ppocr_keys_v1.txt lines=${lines0.size} < $expected; fixed=${lines.size}; insertedSpace=${!hadSpaceLine}"
            )
        } else if (lines.size > expected) {
            lines = lines.take(expected).toMutableList()
            Log.e(
                "OCRDICT_FIX",
                "ppocr_keys_v1.txt lines=${lines0.size} > $expected; truncated to ${lines.size}"
            )
        } else {
            Log.d("OCRDICT", "ppocr_keys_v1.txt loaded lines=96 (ok); hasSpace=$hadSpaceLine")
        }

        lines
    }

    // Prefer your printed names, but also support fallback to first names in session.
    private val preferredInputName = "x"
    private val preferredOutputName = "softmax_2.tmp_0"

    init {
        val modelBytes = context.assets.open(assetModelName).readBytes()
        session = env.createSession(modelBytes)
    }

    /**
     * Recognize text from ROI bitmap.
     * Returns "" when decoding fails.
     *
     * Performance note:
     * - Create this class ONCE and reuse (do NOT create per-frame).
     */
    fun recognize(roi: Bitmap): String {
        // B: ROI visual verification (save to cacheDir/ocr_roi), throttled
        dumpRoiToCacheIfDue(roi)

        val chw = bitmapToRgbCHWNormalize(roi, inputW, inputH)

        val inputTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(chw),
            longArrayOf(1, 3, inputH.toLong(), inputW.toLong())
        )

        val inputName = if (session.inputNames.contains(preferredInputName)) preferredInputName else session.inputNames.first()

        val out = session.run(mapOf(inputName to inputTensor))
        inputTensor.close()

        val outputAny = out[0].value
        out.close()

        // ---- DEBUG: print output type + shape ----
        try {
            val cls = outputAny.javaClass.name
            var shape = "unknown"

            @Suppress("UNCHECKED_CAST")
            val a3 = outputAny as? Array<Array<FloatArray>>
            if (a3 != null && a3.isNotEmpty() && a3[0].isNotEmpty() && a3[0][0].isNotEmpty()) {
                shape = "3D A=${a3.size}, B=${a3[0].size}, C=${a3[0][0].size}"
            } else {
                @Suppress("UNCHECKED_CAST")
                val a2 = outputAny as? Array<FloatArray>
                if (a2 != null && a2.isNotEmpty() && a2[0].isNotEmpty()) {
                    shape = "2D T=${a2.size}, C=${a2[0].size}"
                }
            }

            Log.d("OCRSHAPE", "outputAny.class=$cls")
            Log.d("OCRSHAPE", "outputAny.shape=$shape")
        } catch (e: Throwable) {
            Log.e("OCRSHAPE", "shape dump failed: ${e.message}")
        }
        // ----------------------------------------

        return ctcGreedyDecodeAutoAxis(outputAny)
    }

    /**
     * Preprocess:
     * - Crop vertical margins
     * - Resize by height=48 keeping aspect ratio, cap width to 320
     * - Left-align pad to width=320 with WHITE background
     * - Grayscale + contrast stretch -> normalize to [-1, 1], replicate to 3 channels
     * - Output CHW float array size = 3*H*W
     */
    private fun bitmapToRgbCHWNormalize(src: Bitmap, dstW: Int, dstH: Int): FloatArray {
        // 1) Crop vertical margins
        val sw0 = src.width
        val sh0 = src.height
        val cropTop = (sh0 * 0.12f).toInt().coerceIn(0, sh0 - 1)
        val cropBot = (sh0 * 0.88f).toInt().coerceIn(cropTop + 1, sh0)
        val cropH = (cropBot - cropTop).coerceAtLeast(1)

        val cropped = try {
            Bitmap.createBitmap(src, 0, cropTop, sw0, cropH)
        } catch (_: Throwable) {
            src
        }

        // 2) Resize by height
        val scale = dstH.toFloat() / cropped.height.toFloat()
        val newW = (cropped.width * scale).toInt().coerceIn(1, dstW)
        val resized = Bitmap.createScaledBitmap(cropped, newW, dstH, true)

        // 3) Pad left on white
        val outBmp = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(outBmp)
        canvas.drawRGB(255, 255, 255)
        canvas.drawBitmap(resized, 0f, 0f, null)

        val pixels = IntArray(dstW * dstH)
        outBmp.getPixels(pixels, 0, dstW, 0, 0, dstW, dstH)

        val hw = dstW * dstH

        // ---- Pass 1: compute grayscale + min/max ----
        val gray = FloatArray(hw)
        var gMin = 1f
        var gMax = 0f

        for (i in 0 until hw) {
            val p = pixels[i]
            val r = ((p shr 16) and 0xFF) / 255f
            val g = ((p shr 8) and 0xFF) / 255f
            val b = (p and 0xFF) / 255f
            val y = 0.299f * r + 0.587f * g + 0.114f * b // [0..1]
            gray[i] = y
            if (y < gMin) gMin = y
            if (y > gMax) gMax = y
        }

        // ---- Pass 2: contrast stretch + optional invert + normalize to [-1, +1] ----
        val out = FloatArray(3 * hw)
        var c0 = 0
        var c1 = hw
        var c2 = 2 * hw

        val denom = (gMax - gMin).coerceAtLeast(1e-6f)

        // 先用 invert=true 試一次；如果 blank% 沒改善，再改成 false
        val invert = false

        // ===== REPLACE PATCH START (anchor: for (i in 0 until hw) {) =====
        for (i in 0 until hw) {
            var yN = (gray[i] - gMin) / denom          // -> [0..1] (stretch)
            yN = yN.coerceIn(0f, 1f)

            // mild contrast stretch (OCR-friendly)
            // 把有效筆劃的灰階拉開、壓掉背景高亮區，CTC 會更容易連續出字
            yN = ((yN - 0.15f) / 0.70f).coerceIn(0f, 1f)

            if (invert) yN = 1f - yN                  // optional invert

            val n = yN * 2f - 1f                       // -> [-1..+1]
            out[c0++] = n
            out[c1++] = n
            out[c2++] = n
        }
// ===== REPLACE PATCH END =====


        Log.d(
            "OCRBIN",
            "NO_BIN_STRETCH invert=$invert grayMin=$gMin grayMax=$gMax denom=$denom"
        )

        return out
    }

    /**
     * Output auto-axis CTC greedy decode.
     * classCount must match model output C.
     */
    private fun ctcGreedyDecodeAutoAxis(outputAny: Any): String {
        val classCount = charsetList.size + 1 // + blank(0)
        Log.d("OCRDBG_T", "enter ctcGreedyDecodeAutoAxis classCount=$classCount outputClass=${outputAny.javaClass.name}")

        // 3D: Array<Array<FloatArray>>
        @Suppress("UNCHECKED_CAST")
        val a3 = outputAny as? Array<Array<FloatArray>>
        if (a3 != null && a3.isNotEmpty() && a3[0].isNotEmpty() && a3[0][0].isNotEmpty()) {
            val A = a3.size
            val B = a3[0].size
            val C = a3[0][0].size
            Log.d("OCRDBG_T", "a3 shape A=$A B=$B C=$C")

            return when {
                C == classCount -> {
                    Log.d("OCRDBG_T", "branch: classesLast (C==classCount)")
                    val tc: Array<FloatArray> = when {
                        A == 1 -> a3[0]                 // [T][C]
                        B == 1 -> Array(A) { t -> a3[t][0] } // [T][C]
                        else -> a3[0]
                    }
                    decodeTCAndMap(tc, classCount)
                }
                B == classCount -> {
                    Log.d("OCRDBG_T", "branch: classesMiddle (B==classCount)")
                    val batch = 0
                    val T = C
                    val raw = IntArray(T)
                    for (t in 0 until T) {
                        var bestIdx = 0
                        var bestVal = a3[batch][0][t]
                        for (c in 1 until classCount) {
                            val v = a3[batch][c][t]
                            if (v > bestVal) { bestVal = v; bestIdx = c }
                        }
                        raw[t] = bestIdx
                    }
                    ctcCollapseAndMapLenient(raw)
                }
                A == classCount -> {
                    Log.d("OCRDBG_T", "branch: classesFirst (A==classCount)")
                    val b0 = 0
                    val T = C
                    val raw = IntArray(T)
                    for (t in 0 until T) {
                        var bestIdx = 0
                        var bestVal = a3[0][b0][t]
                        for (c in 1 until classCount) {
                            val v = a3[c][b0][t]
                            if (v > bestVal) { bestVal = v; bestIdx = c }
                        }
                        raw[t] = bestIdx
                    }
                    ctcCollapseAndMapLenient(raw)
                }
                else -> {
                    Log.e("OCRDBG_T", "class axis not found: A=$A B=$B C=$C classCount=$classCount -> return ''")
                    ""
                }
            }
        }

        // 2D: Array<FloatArray> assume [T][C]
        @Suppress("UNCHECKED_CAST")
        val a2 = outputAny as? Array<FloatArray>
        if (a2 != null && a2.isNotEmpty() && a2[0].isNotEmpty()) {
            val T = a2.size
            val C = a2[0].size
            Log.d("OCRDBG_T", "a2 shape T=$T C=$C")
            if (C != classCount) {
                Log.e("OCRDBG_T", "a2 C($C) != classCount($classCount) -> return ''")
                return ""
            }
            Log.d("OCRDBG_T", "branch: a2 [T][C]")
            return decodeTCAndMap(a2, classCount)
        }

        Log.e("OCRDBG_T", "unsupported output type -> return ''")
        return ""
    }

    private fun decodeTCAndMap(tc: Array<FloatArray>, classCount: Int): String {
        val T = tc.size
        val raw = IntArray(T)

        // debug stats
        val blank = 0
        var blankCount = 0
        val hist = IntArray(classCount.coerceAtLeast(1))
        val sbFirst = StringBuilder()

        for (t in 0 until T) {
            val row = tc[t]
            if (row.size != classCount) return ""

            var bestIdx = 0
            var bestVal = row[0]
            for (c in 1 until classCount) {
                val v = row[c]
                if (v > bestVal) {
                    bestVal = v
                    bestIdx = c
                }
            }
            raw[t] = bestIdx

            if (bestIdx == blank) blankCount++
            if (bestIdx in 0 until classCount) hist[bestIdx]++

            // Print first 12 timesteps details
            if (t < 12) {
                val ch = if (bestIdx == blank) "_" else {
                    val ci = bestIdx - 1
                    if (ci in charsetList.indices) charsetList[ci] else "?"
                }
                sbFirst.append("t=").append(t)
                    .append(" idx=").append(bestIdx)
                    .append(" v=").append(String.format(java.util.Locale.US, "%.4f", bestVal))
                    .append(" ch=").append(ch)
                    .append(" | ")
            }
        }

        // Top-5 histogram (by count)
        val pairs = mutableListOf<Pair<Int, Int>>() // (idx, count)
        for (i in 0 until classCount) pairs.add(i to hist[i])
        pairs.sortByDescending { it.second }
        val top5 = pairs.take(5).joinToString(separator = ", ") { (idx, cnt) ->
            val ch = if (idx == blank) "_" else {
                val ci = idx - 1
                if (ci in charsetList.indices) charsetList[ci] else "?"
            }
            "idx=$idx('$ch'):$cnt"
        }

        val blankPct = if (T > 0) (blankCount * 100f / T.toFloat()) else 0f
        Log.d("OCRDBG_T", "T=$T classCount=$classCount blank%=${String.format(java.util.Locale.US, "%.1f", blankPct)} top5=[$top5]")
        Log.d("OCRDBG_T", "first12: $sbFirst")

        return ctcCollapseAndMapLenient(raw)
    }

    private fun ctcCollapseAndMapLenient(raw: IntArray): String {
        val sb = StringBuilder()
        val blank = 0
        var prev = -1

        var nonBlank = 0
        var known = 0
        var unknown = 0

        for (id in raw) {
            if (id == prev) continue
            prev = id
            if (id == blank) continue

            nonBlank++

            val ci = id - 1
            if (ci in charsetList.indices) {
                sb.append(charsetList[ci])
                known++
            } else {
                sb.append('?')
                unknown++
            }
        }

        Log.d("OCRDBG2", "ctc nonBlank=$nonBlank known=$known unknown=$unknown result='${sb}'")
        return sb.toString()
    }

    // ---- Legacy decode path (kept, but not used by auto-axis path above) ----

    private fun decodeWhenClassIsLast(
        a3: Array<Array<FloatArray>>,
        A: Int,
        B: Int,
        classCount: Int
    ): String {
        if (A == 1) {
            val tc = a3[0]
            return decodeTC(tc, classCount)
        }
        if (B == 1) {
            val T = A
            val tc = Array(T) { t -> a3[t][0] }
            return decodeTC(tc, classCount)
        }
        return decodeTC(a3[0], classCount)
    }

    private fun decodeWhenClassIsMiddle(
        a3: Array<Array<FloatArray>>,
        A: Int,
        B: Int,
        Cprime: Int,
        classCount: Int
    ): String {
        val batch = 0
        val T = Cprime
        val raw = IntArray(T)
        for (t in 0 until T) {
            var bestIdx = 0
            var bestVal = a3[batch][0][t]
            for (c in 1 until classCount) {
                val v = a3[batch][c][t]
                if (v > bestVal) {
                    bestVal = v
                    bestIdx = c
                }
            }
            raw[t] = bestIdx
        }
        return ctcCollapseAndMap(raw)
    }

    private fun decodeWhenClassIsFirst(
        a3: Array<Array<FloatArray>>,
        A: Int,
        B: Int,
        Cprime: Int,
        classCount: Int
    ): String {
        val b0 = 0
        val T = Cprime
        val raw = IntArray(T)
        for (t in 0 until T) {
            var bestIdx = 0
            var bestVal = a3[0][b0][t]
            for (c in 1 until classCount) {
                val v = a3[c][b0][t]
                if (v > bestVal) {
                    bestVal = v
                    bestIdx = c
                }
            }
            raw[t] = bestIdx
        }
        return ctcCollapseAndMap(raw)
    }

    private fun decodeTC(tc: Array<FloatArray>, classCount: Int): String {
        val T = tc.size
        val raw = IntArray(T)
        for (t in 0 until T) {
            val row = tc[t]
            if (row.size != classCount) return ""
            var bestIdx = 0
            var bestVal = row[0]
            for (c in 1 until classCount) {
                val v = row[c]
                if (v > bestVal) {
                    bestVal = v
                    bestIdx = c
                }
            }
            raw[t] = bestIdx
        }
        return ctcCollapseAndMap(raw)
    }

    private fun ctcCollapseAndMap(raw: IntArray): String {
        val sb = StringBuilder()
        val blank = 0
        var prev = -1
        for (id in raw) {
            if (id == prev) continue
            prev = id
            if (id == blank) continue
            val ci = id - 1
            if (ci in charset.indices) sb.append(charset[ci])
        }
        return sb.toString()
    }

    override fun close() {
        try { session.close() } catch (_: Exception) {}
        try { env.close() } catch (_: Exception) {}
    }
}
