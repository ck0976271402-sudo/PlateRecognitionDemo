package com.example.platerecognitiondemo

import android.content.Context
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

class YoloOnnx(
    private val context: Context,
    private val assetModelName: String = "best.",
    private val inputSize: Int = 640
) : AutoCloseable {

    // ====== 閾值（先沿用你專案習慣，後面再校準）======
    private val confTh = 0.10f
    private val iouTh = 0.45f
    private val topK = 50

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        // ✅ 確認載入模型
        Log.d("MODEL", "loading model: $assetModelName")

        val modelBytes = context.assets.open(assetModelName).readBytes()

        // ✅ 最保守相容：不使用 SessionOptions
        session = env.createSession(modelBytes)
    }

    /**
     * 與你原本 MainActivity 呼叫相容：yolo.detect(inputCHW)
     * inputCHW: FloatArray，shape=1x3xinputSizexinputSize 的 CHW flatten
     */
    fun detect(inputCHW: FloatArray): List<Detection> {
        Log.d("YOLO", "detect() called")
        val inputTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(inputCHW),
            longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        )

        val out = session.run(mapOf(session.inputNames.first() to inputTensor))
        inputTensor.close()

        val outputAny = out[0].value
        out.close()

        val dets = decodeOutput(outputAny)
        return nmsTopK(dets)
    }

    private fun decodeOutput(output: Any): MutableList<Detection> {
        val results = mutableListOf<Detection>()

        try {
            @Suppress("UNCHECKED_CAST")
            val o = output as Array<Array<FloatArray>> // [[[F

            val a0 = o[0]

            // ✅ Case 0: NMS ONNX output = [1,300,6] => [x1,y1,x2,y2,score,cls]
            if (a0.isNotEmpty() && a0[0].size == 6) {
                for (i in a0.indices) {
                    val row = a0[i]
                    val x1 = row[0]
                    val y1 = row[1]
                    val x2 = row[2]
                    val y2 = row[3]
                    val score = row[4]
                    val cls = row[5].toInt()

                    // Many NMS exports pad unused rows with score=0
                    if (score < confTh) continue

                    // Clamp to image space (0..inputSize)
                    val l = x1.coerceIn(0f, inputSize.toFloat())
                    val t = y1.coerceIn(0f, inputSize.toFloat())
                    val r = x2.coerceIn(0f, inputSize.toFloat())
                    val b = y2.coerceIn(0f, inputSize.toFloat())

                    if (r <= l || b <= t) continue

                    results.add(
                        Detection(
                            left = l,
                            top = t,
                            right = r,
                            bottom = b,
                            score = score,
                            classId = cls
                        )
                    )
                }
                return results
            }

            // ✅ Case A: raw head [1,5,N]
            if (a0.size == 5) {
                val xs = a0[0]
                val ys = a0[1]
                val ws = a0[2]
                val hs = a0[3]
                val cs = a0[4]

                for (i in xs.indices) {
                    val conf = sigmoid(cs[i])
                    if (conf < confTh) continue

                    val cx = xs[i]
                    val cy = ys[i]
                    val w = ws[i]
                    val h = hs[i]

                    results.add(
                        Detection(
                            left = cx - w / 2f,
                            top = cy - h / 2f,
                            right = cx + w / 2f,
                            bottom = cy + h / 2f,
                            score = conf,
                            classId = 0
                        )
                    )
                }
                return results
            }

            // ✅ Case B: raw head [1,N,5]
            if (a0.isNotEmpty() && a0[0].size == 5) {
                for (i in a0.indices) {
                    val row = a0[i]
                    val cx = row[0]
                    val cy = row[1]
                    val w = row[2]
                    val h = row[3]
                    val conf = sigmoid(row[4])
                    if (conf < confTh) continue

                    results.add(
                        Detection(
                            left = cx - w / 2f,
                            top = cy - h / 2f,
                            right = cx + w / 2f,
                            bottom = cy + h / 2f,
                            score = conf,
                            classId = 0
                        )
                    )
                }
                return results
            }

        } catch (e: Exception) {
            Log.e("YOLO", "decodeOutput cast/shape failed: ${output.javaClass}", e)
        }

        Log.e("YOLO", "Unsupported output type/shape: ${output.javaClass}")
        return results
    }


    // ===== NMS + TopK =====
    private fun nmsTopK(list: MutableList<Detection>): List<Detection> {
        if (list.isEmpty()) return emptyList()

        list.sortByDescending { it.score }
        val topList = if (list.size > topK) list.subList(0, topK) else list

        val picked = ArrayList<Detection>()
        val used = BooleanArray(topList.size)

        for (i in topList.indices) {
            if (used[i]) continue
            val a = topList[i]
            picked.add(a)

            for (j in i + 1 until topList.size) {
                if (used[j]) continue
                if (iou(a, topList[j]) > iouTh) used[j] = true
            }
        }
        return picked
    }

    private fun sigmoid(x: Float): Float = (1f / (1f + exp(-x)))

    private fun iou(a: Detection, b: Detection): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)

        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val inter = interW * interH

        val areaA = max(0f, a.right - a.left) * max(0f, a.bottom - a.top)
        val areaB = max(0f, b.right - b.left) * max(0f, b.bottom - b.top)
        val union = areaA + areaB - inter

        return if (union <= 0f) 0f else inter / union
    }

    override fun close() {
        try { session.close() } catch (_: Exception) {}
        try { env.close() } catch (_: Exception) {}
    }
}
