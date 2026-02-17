package com.example.platerecognitiondemo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.abs

class OcrCrnnOnnx(
    private val context: Context,
    private val assetModelName: String = "crnn_ocr.onnx",
    private val charset: String = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    private val inputH: Int = 48,
    private val inputW: Int = 192
) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        val modelBytes = context.assets.open(assetModelName).readBytes()
        session = env.createSession(modelBytes)
    }

    /**
     * @return recognized text by CTC greedy decode. Empty string if fails.
     *
     * Input:
     *  - Bitmap -> grayscale -> auto invert (ensure black text on white bg) -> keep ratio resize to H=48
     *  - if width < 192 => pad white
     *  - if width > 192 => center crop
     *  - float32 0..1
     *  - Tensor shape: [1,1,48,192]
     *
     * Output:
     *  - logits shape: [1,T,C] or [1,C,T], where C = charset.length + 1 (blank=0)
     */
    fun recognize(roi: Bitmap): String {
        val chw = bitmapToGrayCHW(roi, inputW, inputH) // size = H*W
        val inputTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(chw),
            longArrayOf(1, 1, inputH.toLong(), inputW.toLong())
        )

        val out = session.run(mapOf(session.inputNames.first() to inputTensor))
        inputTensor.close()

        val outputAny = out[0].value
        out.close()

        val ids = ctcGreedyIds(outputAny) ?: return ""
        return decodeIds(ids)
    }

    private fun decodeIds(ids: IntArray): String {
        if (ids.isEmpty()) return ""
        val sb = StringBuilder(ids.size)
        for (id in ids) {
            // id: 1..charsetLen
            val idx = id - 1
            if (idx in 0 until charset.length) sb.append(charset[idx])
        }
        return sb.toString()
    }

    /**
     * Support ORT outputs:
     *  - [1][T][C]
     *  - [1][C][T]
     * Performs CTC greedy decode (argmax, collapse repeats, remove blank=0)
     */
    private fun ctcGreedyIds(outputAny: Any): IntArray? {
        val logits: Array<Array<FloatArray>> = try {
            @Suppress("UNCHECKED_CAST")
            outputAny as Array<Array<FloatArray>>
        } catch (_: Throwable) {
            return null
        }

        if (logits.isEmpty()) return null
        val a = logits[0]
        if (a.isEmpty()) return null
        if (a[0].isEmpty()) return null

        val d1 = a.size
        val d2 = a[0].size

        val cExpected = charset.length + 1 // blank + chars
        val blankId = 0

        // Decide layout
        val isTxC = (d2 == cExpected)                  // [T][C]
        val isCxT = (d1 == cExpected)                  // [C][T]
        if (!isTxC && !isCxT) {
            Log.w("OCR", "Unexpected logits dims: [1,$d1,$d2], expected C=$cExpected")
            return null
        }

        val tSteps = if (isTxC) d1 else d2
        val cSize = cExpected

        fun argmaxAtTime(t: Int): Int {
            var bestIdx = 0
            var bestVal = Float.NEGATIVE_INFINITY

            if (isTxC) {
                val row = a[t]
                if (row.size != cSize) return 0
                bestVal = row[0]
                bestIdx = 0
                for (c in 1 until cSize) {
                    val v = row[c]
                    if (v > bestVal) {
                        bestVal = v
                        bestIdx = c
                    }
                }
            } else {
                // [C][T]
                // a[c][t]
                if (a.size != cSize) return 0
                bestVal = a[0][t]
                bestIdx = 0
                for (c in 1 until cSize) {
                    val v = a[c][t]
                    if (v > bestVal) {
                        bestVal = v
                        bestIdx = c
                    }
                }
            }
            return bestIdx
        }

        // 1) raw ids length = T
        val raw = IntArray(tSteps)
        for (t in 0 until tSteps) {
            raw[t] = argmaxAtTime(t)
        }

        // 2) CTC collapse: remove repeats + remove blank(0)
        val out = ArrayList<Int>(tSteps)
        var prev = -1
        for (t in 0 until tSteps) {
            val id = raw[t]
            if (id == prev) continue
            prev = id
            if (id == blankId) continue
            out.add(id)
        }

        return out.toIntArray()
    }

    /**
     * OCR preprocess:
     * - grayscale 0..1
     * - auto invert if background is dark (force black text on white bg)
     * - keep ratio resize by height to 48
     * - if width < 192 => pad white
     * - if width > 192 => center crop
     *
     * Output layout: H*W float array (for [1,1,H,W])
     */
    private fun bitmapToGrayCHW(src: Bitmap, dstW: Int, dstH: Int): FloatArray {
        val sw = src.width
        val sh = src.height
        if (sw <= 0 || sh <= 0) return FloatArray(dstW * dstH)

        // 1) resize by height (keep aspect)
        val scale = dstH.toFloat() / sh.toFloat()
        val scaledW = maxOf(1, (sw * scale).toInt())
        val scaled = Bitmap.createScaledBitmap(src, scaledW, dstH, true)

        // 2) fit to dstW: pad or crop (white background)
        val fitted: Bitmap = if (scaledW == dstW) {
            scaled
        } else if (scaledW < dstW) {
            val outBmp = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(outBmp)
            canvas.drawRGB(255, 255, 255) // white
            val padX = ((dstW - scaledW) / 2f)
            canvas.drawBitmap(scaled, padX, 0f, null)
            outBmp
        } else {
            // center crop
            val x0 = ((scaledW - dstW) / 2).coerceAtLeast(0)
            Bitmap.createBitmap(scaled, x0, 0, dstW, dstH)
        }

        // 3) to grayscale float 0..1
        val pixels = IntArray(dstW * dstH)
        fitted.getPixels(pixels, 0, dstW, 0, 0, dstW, dstH)

        val gray = FloatArray(dstW * dstH)
        var sum = 0f
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            val y = (0.299f * r + 0.587f * g + 0.114f * b) / 255f
            gray[i] = y
            sum += y
        }

        // 4) DO NOT invert for clear plate images
// Assumption: clear daylight plates, black text on white background

        // 5) contrast stretch (critical for CRNN)
// stretch gray values to [0,1] using min-max
        var minV = 1f
        var maxV = 0f
        for (v in gray) {
            if (v < minV) minV = v
            if (v > maxV) maxV = v
        }

        val range = maxV - minV
        if (range > 1e-3f) {
            for (i in gray.indices) {
                gray[i] = ((gray[i] - minV) / range).coerceIn(0f, 1f)
            }
        }


        for (i in gray.indices) {
            gray[i] = gray[i].coerceIn(0f, 1f)
        }

        val mean = sum / gray.size.toFloat()
        val needInvert = mean < 0.5f

        if (needInvert) {
            for (i in gray.indices) {
                gray[i] = (1f - gray[i]).coerceIn(0f, 1f)
            }
        } else {
            for (i in gray.indices) {
                gray[i] = gray[i].coerceIn(0f, 1f)
            }
        }

        // Optional: log mean to verify distribution quickly
        // Use abs to avoid lint unused; keep log lightweight
        if (abs(mean - 0.5f) > 10f) {
            Log.d("OCR", "mean=$mean invert=$needInvert")
        }

        return gray
    }

    override fun close() {
        try { session.close() } catch (_: Exception) {}
        try { env.close() } catch (_: Exception) {}
    }
}
