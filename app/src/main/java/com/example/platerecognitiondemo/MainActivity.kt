package com.example.platerecognitiondemo

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.util.Log
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import androidx.activity.ComponentActivity
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import org.opencv.core.Mat


class MainActivity : ComponentActivity() {

    private lateinit var ocrRec: OcrPpOcrV4RecOnnx


    // ---------- OCR ----------
    private val textRecognizer by lazy {
        TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    }
    // ---------- ONNX OCR (CRNN) ----------
    private lateinit var ocrOnnx: OcrCrnnOnnx
    private val ocrExecutor = Executors.newSingleThreadExecutor()

    private val ocrBusy = AtomicBoolean(false)
    private var lastOcrMs = 0L
    private val OCR_INTERVAL_MS = 220L

    private var stableText: String? = null
    private var stableCount = 0
    private val STABLE_TEXT_FRAMES = 3

    private var lastGoodText: String? = null
    private var lastGoodTextMs: Long = 0L

    // OCR target binding (prevents async overwrite)
    private var currentTargetKey: Long = 0L
    private var ocrRunningKey: Long = 0L

    // ---------- UI ----------
    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView

    // ---------- Camera Control (NEW) ----------
    private var boundCamera: Camera? = null
    private var scaleGestureDetector: ScaleGestureDetector? = null
    private var tapGestureDetector: GestureDetector? = null

    // ---------- Core ----------
    private lateinit var yolo: YoloOnnx
    private lateinit var yuvToRgb: YuvToRgbConverter
    private val cameraExecutor = Executors.newSingleThreadExecutor()

    // ---------- Letterbox ----------
    private data class LetterboxResult(
        val bmp640: Bitmap,
        val scale: Float,
        val padX: Float,
        val padY: Float,
        val srcW: Int,
        val srcH: Int
    )

    private fun letterboxTo640(src: Bitmap, dst: Int = 640): LetterboxResult {
        val srcW = src.width
        val srcH = src.height
        val scale = minOf(dst.toFloat() / srcW, dst.toFloat() / srcH)
        val newW = (srcW * scale).toInt()
        val newH = (srcH * scale).toInt()

        val resized = Bitmap.createScaledBitmap(src, newW, newH, true)

        val out = Bitmap.createBitmap(dst, dst, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(out)

        // ✅ Ultralytics 預設 letterbox padding = 114 灰（不是黑底）
        canvas.drawColor(android.graphics.Color.rgb(114, 114, 114))

        val padX = (dst - newW) / 2f
        val padY = (dst - newH) / 2f
        canvas.drawBitmap(resized, padX, padY, null)

        return LetterboxResult(out, scale, padX, padY, srcW, srcH)
    }


    private fun toPx640(d: Detection): Detection {
        val looksNormalized =
            (d.right <= 1.5f && d.bottom <= 1.5f && d.left >= -0.5f && d.top >= -0.5f)

        return if (!looksNormalized) d else d.copy(
            left = d.left * 640f,
            top = d.top * 640f,
            right = d.right * 640f,
            bottom = d.bottom * 640f
        )
    }

    private fun det640ToSrcPx(d640: Detection, lb: LetterboxResult): Detection {
        // d640: in 0..640 letterbox canvas space (px)
        val l = (d640.left - lb.padX) / lb.scale
        val t = (d640.top - lb.padY) / lb.scale
        val r = (d640.right - lb.padX) / lb.scale
        val b = (d640.bottom - lb.padY) / lb.scale

        val l2 = l.coerceIn(0f, lb.srcW.toFloat())
        val t2 = t.coerceIn(0f, lb.srcH.toFloat())
        val r2 = r.coerceIn(0f, lb.srcW.toFloat())
        val b2 = b.coerceIn(0f, lb.srcH.toFloat())

        return d640.copy(left = l2, top = t2, right = r2, bottom = b2)
    }

    /**
     * Map srcPx -> viewPx using PreviewView fillCenter geometry
     * (same math as CENTER_CROP)
     */
    private fun srcPxToViewNorm(srcPx: Detection, srcW: Int, srcH: Int, viewW: Int, viewH: Int): Detection {
        val vw = viewW.toFloat()
        val vh = viewH.toFloat()
        val sw = srcW.toFloat()
        val sh = srcH.toFloat()

        // fillCenter(centerCrop): scale by max, then center
        val scale = max(vw / sw, vh / sh)
        val dx = (vw - sw * scale) * 0.5f
        val dy = (vh - sh * scale) * 0.5f

        fun mapX(x: Float) = x * scale + dx
        fun mapY(y: Float) = y * scale + dy

        val l = mapX(srcPx.left)
        val t = mapY(srcPx.top)
        val r = mapX(srcPx.right)
        val b = mapY(srcPx.bottom)

        // convert to view norm for OverlayView
        val ln = (l / vw).coerceIn(0f, 1f)
        val tn = (t / vh).coerceIn(0f, 1f)
        val rn = (r / vw).coerceIn(0f, 1f)
        val bn = (b / vh).coerceIn(0f, 1f)

        return srcPx.copy(left = ln, top = tn, right = rn, bottom = bn)
    }

    private fun iou(a: Detection, b: Detection): Float {
        val interL = max(a.left, b.left)
        val interT = max(a.top, b.top)
        val interR = min(a.right, b.right)
        val interB = min(a.bottom, b.bottom)

        val interW = (interR - interL).coerceAtLeast(0f)
        val interH = (interB - interT).coerceAtLeast(0f)
        val interArea = interW * interH

        val areaA = (a.right - a.left).coerceAtLeast(0f) * (a.bottom - a.top).coerceAtLeast(0f)
        val areaB = (b.right - b.left).coerceAtLeast(0f) * (b.bottom - b.top).coerceAtLeast(0f)
        val union = areaA + areaB - interArea
        if (union <= 1e-6f) return 0f
        return interArea / union
    }

    private fun centerDistanceNorm640(a: Detection, b: Detection): Float {
        val acx = (a.left + a.right) * 0.5f
        val acy = (a.top + a.bottom) * 0.5f
        val bcx = (b.left + b.right) * 0.5f
        val bcy = (b.top + b.bottom) * 0.5f
        val dx = abs(acx - bcx)
        val dy = abs(acy - bcy)
        // Normalize by 640 px (Manhattan distance is stable & cheap)
        return (dx + dy) / 640f
    }

    private fun targetKeyFromDet640(d: Detection): Long {
        // Quantize center to reduce jitter; key changes only when target truly moves
        val cx = ((d.left + d.right) * 0.5f) / 640f
        val cy = ((d.top + d.bottom) * 0.5f) / 640f
        val qx = (cx / 0.05f).toInt().coerceIn(0, 999)
        val qy = (cy / 0.05f).toInt().coerceIn(0, 999)
        return (qx.toLong() shl 32) or (qy.toLong() and 0xFFFFFFFFL)
    }

    private fun isTargetChanged(prev: Detection?, now: Detection?): Boolean {
        if (prev == null || now == null) return false
        val i = iou(prev, now)
        val c = centerDistanceNorm640(prev, now)
        return (i < IOU_SWITCH_TH) || (c > CENTER_SWITCH_TH)
    }

    private fun resetOcrState(reason: String) {
        stableText = null
        stableCount = 0
        lastGoodText = null
        lastGoodTextMs = 0L

        // allow OCR immediately after target change
        lastOcrMs = 0L
        ocrBusy.set(false)

        Log.d("OCRRST", "resetOcrState: $reason")
    }

    private fun plateScorePx(d: Detection): Float {
        val w = (d.right - d.left).coerceAtLeast(1f)
        val h = (d.bottom - d.top).coerceAtLeast(1f)
        val ar = w / h
        val hNorm = h / 640f
        val cyNorm = ((d.top + d.bottom) * 0.5f) / 640f
        val areaNorm = (w * h) / (640f * 640f)

        val arScore = when {
            ar < 1.15f -> 0.0f
            ar < 1.35f -> 0.25f
            ar < 1.60f -> 0.55f
            ar < 2.00f -> 0.80f
            ar < 2.40f -> 0.90f
            ar < 6.80f -> 1.00f
            else -> 0.60f
        }


        val hScore = when {
            hNorm < 0.015f -> 0.3f
            hNorm < 0.060f -> 1.0f
            hNorm < 0.140f -> 0.8f
            else -> 0.75f
        }

        // ✅ 改這裡：上半部不再直接 0 分，避免真車牌在高角度/偏上位置被判死
        val yScore = when {
            cyNorm < 0.20f -> 0.10f
            cyNorm < 0.35f -> 0.60f
            cyNorm < 0.55f -> 0.85f
            cyNorm < 0.92f -> 1.00f
            else -> 0.50f
        }

        val aScore = when {
            areaNorm < 0.0004f -> 0.3f
            areaNorm < 0.010f -> 1.0f
            areaNorm < 0.050f -> 0.7f
            else -> 0.3f
        }

        return 0.40f * arScore + 0.25f * hScore + 0.20f * yScore + 0.15f * aScore
    }


    private fun pickBest(candidates: List<Detection>, prev: Detection?): Detection? {
        if (candidates.isEmpty()) return null
        if (prev == null) return candidates.maxByOrNull { it.score }

        val best = candidates.maxByOrNull { d -> iou(d, prev) * 10f + d.score }
        val bestIou = if (best != null) iou(best, prev) else 0f
        return if (best != null && bestIou >= 0.25f) best else candidates.maxByOrNull { it.score }
    }

    private fun forcePlateAspect(d: Detection, aspect: Float = 2.6f): Detection {
        val cx = (d.left + d.right) / 2f
        val cy = (d.top + d.bottom) / 2f
        val w = (d.right - d.left).coerceAtLeast(1f)
        val h = (d.bottom - d.top).coerceAtLeast(1f)

        val newW = max(w, h * aspect)
        val newH = newW / aspect

        val l = cx - newW / 2f
        val r = cx + newW / 2f
        val t = cy - newH / 2f
        val b = cy + newH / 2f

        return d.copy(left = l, top = t, right = r, bottom = b)
    }

    // OCR crop from ORIGINAL bmp using srcPx
    private fun cropFromSrcBitmap(src: Bitmap, srcPx: Detection): Bitmap? {
        val cx = (srcPx.left + srcPx.right) * 0.5f
        val cy = (srcPx.top + srcPx.bottom) * 0.5f

        val w0 = (srcPx.right - srcPx.left).coerceAtLeast(1f)
        val h0 = (srcPx.bottom - srcPx.top).coerceAtLeast(1f)

        // ===== OCR-friendly target =====
        val targetAr = 2.8f                 // 台灣車牌實測最穩
        val targetH = max(h0 * 2.2f, SRC_OCR_MIN_H_PX.toFloat())
        val targetW = targetH * targetAr

        val l = (cx - targetW * 0.5f).toInt().coerceIn(0, src.width - 1)
        val r = (cx + targetW * 0.5f).toInt().coerceIn(l + 1, src.width)

        val t = (cy - targetH * 0.5f).toInt().coerceIn(0, src.height - 1)
        val b = (cy + targetH * 0.5f).toInt().coerceIn(t + 1, src.height)

        val ww = r - l
        val hh = b - t

        if (ww < SRC_OCR_MIN_W_PX || hh < SRC_OCR_MIN_H_PX) return null

        return Bitmap.createBitmap(src, l, t, ww, hh)
    }


    // Ensure OCR input has enough pixels (key for mid-distance)
    private fun ensureMinOcrHeight(roi: Bitmap): Bitmap {
        if (roi.height >= OCR_MIN_HEIGHT_PX) return roi
        val scale = OCR_MIN_HEIGHT_PX.toFloat() / roi.height.toFloat()
        val newW = (roi.width * scale).toInt().coerceAtMost(OCR_MAX_WIDTH_PX)
        val newH = (roi.height * scale).toInt().coerceAtMost(OCR_MAX_HEIGHT_PX)
        return Bitmap.createScaledBitmap(roi, newW, newH, true)
    }

    // ===== OpenCV ROI rectify (minAreaRect + perspective warp) =====
    private fun rectifyPlateRoiForOcr(srcRoi: Bitmap): Bitmap? {
        try {
            if (srcRoi.width < 80 || srcRoi.height < 40) return null

            // Convert Bitmap -> Mat (RGBA)
            val rgba = org.opencv.core.Mat()
            org.opencv.android.Utils.bitmapToMat(srcRoi, rgba)
            if (rgba.empty()) return null

            // Gray + blur + edges
            val gray = org.opencv.core.Mat()
            org.opencv.imgproc.Imgproc.cvtColor(rgba, gray, org.opencv.imgproc.Imgproc.COLOR_RGBA2GRAY)

            val blur = org.opencv.core.Mat()
            org.opencv.imgproc.Imgproc.GaussianBlur(gray, blur, org.opencv.core.Size(5.0, 5.0), 0.0)

            val edges = org.opencv.core.Mat()
            org.opencv.imgproc.Imgproc.Canny(blur, edges, 60.0, 160.0)

            // Find contours
            val contours = ArrayList<org.opencv.core.MatOfPoint>()
            val hierarchy = org.opencv.core.Mat()
            org.opencv.imgproc.Imgproc.findContours(
                edges,
                contours,
                hierarchy,
                org.opencv.imgproc.Imgproc.RETR_EXTERNAL,
                org.opencv.imgproc.Imgproc.CHAIN_APPROX_SIMPLE
            )
            if (contours.isEmpty()) return null

            // Pick best contour by area + plausible aspect
            val imgArea = (srcRoi.width.toDouble() * srcRoi.height.toDouble()).coerceAtLeast(1.0)
            var bestRect: org.opencv.core.RotatedRect? = null
            var bestScore = 0.0

            for (c in contours) {
                val area = org.opencv.imgproc.Imgproc.contourArea(c)
                if (area < imgArea * 0.02) continue // too small -> noise

                val c2f = org.opencv.core.MatOfPoint2f(*c.toArray())
                val rr = org.opencv.imgproc.Imgproc.minAreaRect(c2f)

                val w = rr.size.width.coerceAtLeast(1.0)
                val h = rr.size.height.coerceAtLeast(1.0)
                val ar = maxOf(w, h) / minOf(w, h)

                // plate-like constraints (in ROI space)
                if (ar < 1.2 || ar > 8.0) continue

                // score: prefer larger + more plate-like
                val score = area * (1.0 + (ar - 1.2) * 0.08)
                if (score > bestScore) {
                    bestScore = score
                    bestRect = rr
                }
            }

            val rr = bestRect ?: return null

            // Get 4 corner points
            val pts = arrayOf(
                org.opencv.core.Point(),
                org.opencv.core.Point(),
                org.opencv.core.Point(),
                org.opencv.core.Point()
            )
            rr.points(pts)

            val ordered = orderQuadPoints(pts)

            // Compute target size
            val wA = dist(ordered[2], ordered[3])
            val wB = dist(ordered[1], ordered[0])
            val hA = dist(ordered[1], ordered[2])
            val hB = dist(ordered[0], ordered[3])

            var dstW = maxOf(wA, wB)
            var dstH = maxOf(hA, hB)

            // Ensure width is the long side for plate
            if (dstH > dstW) {
                val tmp = dstW
                dstW = dstH
                dstH = tmp
            }

            val outW = dstW.toInt().coerceIn(120, 1024)
            val outH = dstH.toInt().coerceIn(40, 512)

            val srcMat = org.opencv.core.MatOfPoint2f(
                ordered[0], ordered[1], ordered[2], ordered[3]
            )
            val dstMat = org.opencv.core.MatOfPoint2f(
                org.opencv.core.Point(0.0, 0.0),
                org.opencv.core.Point(outW - 1.0, 0.0),
                org.opencv.core.Point(outW - 1.0, outH - 1.0),
                org.opencv.core.Point(0.0, outH - 1.0)
            )

            val M = org.opencv.imgproc.Imgproc.getPerspectiveTransform(srcMat, dstMat)
            val warped = org.opencv.core.Mat()
            org.opencv.imgproc.Imgproc.warpPerspective(
                rgba, warped, M, org.opencv.core.Size(outW.toDouble(), outH.toDouble()),
                org.opencv.imgproc.Imgproc.INTER_LINEAR,
                org.opencv.core.Core.BORDER_REPLICATE
            )
            if (warped.empty()) return null

            // Convert back to Bitmap
            val outBmp = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            org.opencv.android.Utils.matToBitmap(warped, outBmp)

            // Light tighten: remove top/bottom margins (OCR wants strokes to occupy height)
            val cutTop = (outBmp.height * 0.10f).toInt().coerceAtMost(outBmp.height / 3)
            val cutBot = (outBmp.height * 0.10f).toInt().coerceAtMost(outBmp.height / 3)
            val y = cutTop
            val h2 = (outBmp.height - cutTop - cutBot).coerceAtLeast(1)

            val tightened = Bitmap.createBitmap(outBmp, 0, y, outBmp.width, h2)

            // Optional: ensure height not too tiny before OCR (reuse your scaler)
            return ensureMinOcrHeight(tightened)
        } catch (t: Throwable) {
            Log.e("OCRRECT", "rectifyPlateRoiForOcr failed", t)
            return null
        }
    }

    private fun orderQuadPoints(pts: Array<org.opencv.core.Point>): Array<org.opencv.core.Point> {
        // Order: [top-left, top-right, bottom-right, bottom-left]
        val list = pts.toList()

        val sumSorted = list.sortedBy { it.x + it.y }
        val diffSorted = list.sortedBy { it.y - it.x }

        val tl = sumSorted.first()
        val br = sumSorted.last()
        val tr = diffSorted.first()
        val bl = diffSorted.last()

        return arrayOf(tl, tr, br, bl)
    }

    private fun dist(a: org.opencv.core.Point, b: org.opencv.core.Point): Double {
        val dx = a.x - b.x
        val dy = a.y - b.y
        return kotlin.math.sqrt(dx * dx + dy * dy)
    }

    private fun maybeDumpOcrRoiPair(before: Bitmap, after: Bitmap, targetKey: Long) {
        if (!OCR_DUMP_ENABLED) return
        try {
            val ts = System.currentTimeMillis()
            saveJpegToAppExternal(before, "ocr_dump", "ocr_before_${ts}_k${targetKey}_${before.width}x${before.height}.jpg", 90)
            saveJpegToAppExternal(after,  "ocr_dump", "ocr_after_${ts}_k${targetKey}_${after.width}x${after.height}.jpg", 90)
            Log.d("OCRDUMP", "saved before/after pair ts=$ts key=$targetKey")
        } catch (t: Throwable) {
            Log.e("OCRDUMP", "pair dump failed", t)
        }
    }


    private fun normalizePlateText(raw: String): String {
        return raw.uppercase()
            .replace(" ", "")
            .replace("-", "")
            .replace("\n", "")
            .trim()
            .filter { it in 'A'..'Z' || it in '0'..'9' }
    }

    private fun isLikelyPlateText(raw: String): Boolean {
        val t = normalizePlateText(raw)

        if (t.length !in 5..8) return false

        val hasLetter = t.any { it in 'A'..'Z' }
        val hasDigit = t.any { it in '0'..'9' }
        if (!hasLetter || !hasDigit) return false

        val re1 = Regex("^[A-Z]{2,3}[0-9]{3,4}$")
        if (re1.matches(t)) return true

        val re2 = Regex("^[A-Z0-9]+$")
        return re2.matches(t)
    }

    // Pick best candidate from MLKit result (avoid garbage like 8889ANE"E)
    private fun pickBestPlateCandidate(result: Text): String? {
        val candidates = ArrayList<String>(16)

        // Add line-level candidates first (usually best)
        for (block in result.textBlocks) {
            for (line in block.lines) {
                val s = line.text
                if (s.isNotBlank()) candidates.add(s)
            }
        }

        // Also add whole text as fallback
        if (result.text.isNotBlank()) candidates.add(result.text)

        var best: String? = null
        var bestScore = Int.MIN_VALUE

        val strict = Regex("^[A-Z]{2,3}[0-9]{3,4}$")

        for (c in candidates) {
            val n = normalizePlateText(c)
            if (n.isBlank()) continue

            var score = 0
            if (strict.matches(n)) score += 100
            if (n.length in 5..8) score += 20

            val letters = n.count { it in 'A'..'Z' }
            val digits = n.count { it in '0'..'9' }
            if (letters >= 2) score += 5
            if (digits >= 3) score += 5

            // penalize too-long (already filtered by normalize but keep safe)
            if (n.length > 8) score -= 50

            if (score > bestScore) {
                bestScore = score
                best = n
            }
        }
        return best
    }

    // ---------- Params / State ----------
    companion object {
        private const val INPUT_SIZE = 640
        private const val EDGE_MARGIN_NORM = 0.02f
        private const val EDGE_MARGIN_HARD_NORM = 0.015f
        private const val STABLE_FRAMES_REQUIRED = 2
        private const val EMA_ALPHA = 0.35f

        private const val KEEP_TEXT_MS = 1000L

        // Target-change thresholds (640 space)
        private const val IOU_SWITCH_TH = 0.20f
        private const val CENTER_SWITCH_TH = 0.25f

        // OCR src-space min size
        private const val SRC_OCR_MIN_W_PX = 120
        private const val SRC_OCR_MIN_H_PX = 40

        // OCR upscale constraints
        private const val OCR_MIN_HEIGHT_PX = 128
        private const val OCR_MAX_HEIGHT_PX = 320
        private const val OCR_MAX_WIDTH_PX = 640

        // ===== OCR ROI dump (for hardcase dataset) =====
        private const val OCR_DUMP_ENABLED = true
        private const val OCR_DUMP_EVERY_N = 3          // 每 N 次存 1 張，避免爆量
        private const val OCR_DUMP_MIN_W_PX = 140       // ROI 太小就不存
        private const val OCR_DUMP_MIN_H_PX = 50


        private var stableDet640: Detection? = null
        private var stableFrames = 0
        private var emaDet640: Detection? = null

        private var isLocked = false
        private var lostFrames = 0
        private const val LOST_FRAMES_TOLERANCE = 8

        private var plateEvidence = -6
        private const val PLATE_EVIDENCE_MAX = 10
        private const val PLATE_EVIDENCE_UNLOCK_TH = -50

        private const val REQ_CODE = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }

    // ---------- Lifecycle ----------
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // ===== OpenCV init (required for minAreaRect + warp) =====
        run {
            val ok = org.opencv.android.OpenCVLoader.initDebug()
            Log.d("OPENCV", "initDebug=$ok")
        }

        ocrRec = OcrPpOcrV4RecOnnx(this, assetModelName = "en_PP-OCRv4_rec_sim.onnx")

        setContentView(R.layout.activity_main)
        previewView = findViewById(R.id.previewView)
        overlayView = findViewById(R.id.overlayView)
        overlayView.bringToFront()

        // NEW: enable gestures (Zoom + Tap-to-Focus)
        setupCameraGestures()

        yolo = YoloOnnx(this, "best.onnx", INPUT_SIZE)
        yuvToRgb = YuvToRgbConverter(this)


        if (allPermissionsGranted()) startCamera()
        else ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQ_CODE)
    }

    override fun onDestroy() {
        super.onDestroy()
        try { yolo.close() } catch (_: Exception) {}
        try { ocrOnnx.close() } catch (_: Exception) {}
        try { ocrRec.close() } catch (_: Exception) {}
        ocrExecutor.shutdown()
        cameraExecutor.shutdown()

    }

    /**
     * NEW: PreviewView gestures
     * - Pinch-to-zoom via camera.cameraControl.setZoomRatio()
     * - Tap-to-focus via FocusMeteringAction
     */
    private fun setupCameraGestures() {
        scaleGestureDetector = ScaleGestureDetector(this,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    val cam = boundCamera ?: return false
                    val zoomState = cam.cameraInfo.zoomState.value ?: return false

                    val current = zoomState.zoomRatio
                    val minR = zoomState.minZoomRatio
                    val maxR = zoomState.maxZoomRatio

                    // scaleFactor > 1 => zoom in, < 1 => zoom out
                    val target = (current * detector.scaleFactor).coerceIn(minR, maxR)
                    cam.cameraControl.setZoomRatio(target)
                    return true
                }
            }
        )

        tapGestureDetector = GestureDetector(this,
            object : GestureDetector.SimpleOnGestureListener() {
                override fun onSingleTapConfirmed(e: MotionEvent): Boolean {
                    val cam = boundCamera ?: return false

                    val factory = previewView.meteringPointFactory
                    val point = factory.createPoint(e.x, e.y)

                    val action = FocusMeteringAction.Builder(
                        point,
                        FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE
                    )
                        .setAutoCancelDuration(3, TimeUnit.SECONDS)
                        .build()

                    cam.cameraControl.startFocusAndMetering(action)
                    return true
                }
            }
        )

        previewView.setOnTouchListener { _, event ->
            var handled = false
            val sg = scaleGestureDetector
            val tg = tapGestureDetector
            if (sg != null) handled = sg.onTouchEvent(event) || handled
            if (tg != null) handled = tg.onTouchEvent(event) || handled
            handled
        }
    }

    // ---------- Camera ----------
    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val rotation = previewView.display.rotation

            val preview = Preview.Builder()
                .setTargetAspectRatio(AspectRatio.RATIO_16_9)
                .setTargetRotation(rotation)
                .build()
                .also { it.setSurfaceProvider(previewView.surfaceProvider) }

            val analysis = ImageAnalysis.Builder()
                .setTargetAspectRatio(AspectRatio.RATIO_16_9)
                .setTargetRotation(rotation)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()

            analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                try {
                    val bmp = imageProxyToBitmap(imageProxy)

                    val lb = letterboxTo640(bmp, INPUT_SIZE)
                    val bmp640 = lb.bmp640

                    val inputCHW = bitmapToFloatCHW(bmp640, INPUT_SIZE)
                    val dets = yolo.detect(inputCHW)

                    runOnUiThread {
                        val vw = previewView.width
                        val vh = previewView.height
                        if (vw <= 0 || vh <= 0) {
                            overlayView.setDetections(emptyList())
                            return@runOnUiThread
                        }

                        // --- 1) normalize model output to px640 ---
                        val detsPx = dets.map { toPx640(it) }

                        // --- 1.5) edge-margin filter (kills border FPs on black/no-plate scenes) ---
                        fun isNearEdge640(d: Detection, marginNorm: Float): Boolean {
                            val m = (marginNorm * 640f).coerceAtLeast(0f)
                            return (d.left <= m) || (d.top <= m) ||
                                    (d.right >= 640f - m) || (d.bottom >= 640f - m)
                        }

                        // filter first (DO NOT put debug inside lambda)
                        val detsNoEdge = detsPx.filter { d ->
                            val margin = if (d.score >= 0.70f) EDGE_MARGIN_HARD_NORM else EDGE_MARGIN_NORM
                            !isNearEdge640(d, marginNorm = margin)
                        }

                        // --- 2) score gate (first stage) ---
                        val strong = detsNoEdge.filter { it.score >= 0.15f }
                        if (strong.isEmpty()) {
                            resetTrack()
                            resetOcrState("no strong dets")
                            overlayView.setDetections(emptyList())
                            return@runOnUiThread
                        }

                        // ---------- DEBUG: inspect top candidates BEFORE gates ----------
                        run {
                            val top = detsNoEdge
                                .sortedByDescending { it.score }
                                .take(5)

                            val sb = StringBuilder()
                            sb.append("TOP5 detsNoEdge: n=").append(detsNoEdge.size).append('\n')

                            for ((idx, d0) in top.withIndex()) {
                                val w = (d0.right - d0.left).coerceAtLeast(1f)
                                val h = (d0.bottom - d0.top).coerceAtLeast(1f)
                                val ar = w / h
                                val hNorm = h / 640f
                                val cyNorm = ((d0.top + d0.bottom) * 0.5f) / 640f
                                val areaNorm = (w * h) / (640f * 640f)
                                val ps = plateScorePx(d0)

                                sb.append("#").append(idx)
                                    .append(" score=").append(String.format("%.3f", d0.score))
                                    .append(" ar=").append(String.format("%.2f", ar))
                                    .append(" hN=").append(String.format("%.3f", hNorm))
                                    .append(" aN=").append(String.format("%.5f", areaNorm))
                                    .append(" cy=").append(String.format("%.3f", cyNorm))
                                    .append(" pS=").append(String.format("%.3f", ps))
                                    .append(" box=(")
                                    .append(String.format("%.0f", d0.left)).append(',')
                                    .append(String.format("%.0f", d0.top)).append(',')
                                    .append(String.format("%.0f", d0.right)).append(',')
                                    .append(String.format("%.0f", d0.bottom)).append(')')
                                    .append('\n')
                            }

                            Log.d("GATEDBG", sb.toString())
                        }
// ---------- DEBUG end ----------


                        // --- 3) plate-like gate ---
// 分段：Tiny(最遠) / Normal(中距) / Huge(最近)
// 目標：兩端也能過 gate，但不放掉無牌假框

                        val plateLike = ArrayList<Detection>(strong.size)

                        var failAr = 0
                        var failSizeLow = 0
                        var failSizeHigh = 0
                        var failScoreMin = 0
                        var failThr = 0
                        var failHuge = 0

                        for (d in strong) {
                            val w = (d.right - d.left).coerceAtLeast(1f)
                            val h = (d.bottom - d.top).coerceAtLeast(1f)
                            val ar = w / h
                            val hNorm = h / 640f
                            val areaNorm = (w * h) / (640f * 640f)

                            // ---- Bucket classify ----
                            val isTiny = areaNorm < 0.0012f || hNorm < 0.020f
                            val isSmall = areaNorm < 0.0040f
                            val isHuge = areaNorm > 0.025f || hNorm > 0.120f

                            // ---- Hard constraints (形狀) : bucket-aware ----
                            val arMin = when {
                                isHuge -> 1.15f
                                isTiny -> 1.35f
                                else -> 1.50f
                            }
                            if (ar < arMin || ar > 7.2f) {
                                failAr++
                                continue
                            }

                            // ---- Size constraints ----
                            if (hNorm < 0.012f || areaNorm < 0.00018f) {
                                failSizeLow++
                                continue
                            }
                            if (hNorm > 0.55f || areaNorm > 0.60f) {
                                failSizeHigh++
                                continue
                            }

                            // ---- Dynamic confidence gate ----
                            val scoreMin = when {
                                isHuge -> 0.30f
                                isTiny -> 0.26f
                                isSmall -> 0.34f
                                else -> 0.42f
                            }
                            if (d.score < scoreMin) {
                                failScoreMin++
                                continue
                            }

                            // ---- Soft plate score gate ----
                            val ps = plateScorePx(d)
                            val thr = when {
                                isHuge -> 0.50f
                                isTiny -> 0.42f
                                isSmall -> 0.52f
                                else -> 0.55f
                            }
                            if (ps < thr) {
                                failThr++
                                continue
                            }

                            // ---- Huge guard ----
                            if (isHuge) {
                                if (d.score < 0.38f || ps < 0.55f) {
                                    failHuge++
                                    continue
                                }
                            }

                            plateLike.add(d)
                        }

                        Log.d(
                            "GATECNT",
                            "strong=${strong.size} pass=${plateLike.size} " +
                                    "failAr=$failAr failSizeLow=$failSizeLow failSizeHigh=$failSizeHigh " +
                                    "failScoreMin=$failScoreMin failThr=$failThr failHuge=$failHuge"
                        )

                        if (plateLike.isEmpty()) {
                            resetTrack()
                            resetOcrState("no plate-like dets")
                            overlayView.setDetections(emptyList())
                            return@runOnUiThread
                        }



                        // --- 4) select best (tracking) in 640 space ---
                        val bestRaw640: Detection? = if (!isLocked) {
                            pickBest(plateLike, stableDet640)
                        } else {
                            val prev = stableDet640
                            if (prev == null) {
                                isLocked = false
                                lostFrames = 0
                                pickBest(plateLike, null)
                            } else {
                                val tracked = plateLike.maxByOrNull { d -> iou(d, prev) }
                                val iouVal = if (tracked != null) iou(tracked, prev) else 0f

                                val wPrev = (prev.right - prev.left).coerceAtLeast(1f)
                                val hPrev = (prev.bottom - prev.top).coerceAtLeast(1f)
                                val areaNormPrev = (wPrev * hPrev) / (640f * 640f)

                                val iouMin = when {
                                    areaNormPrev < 0.003f -> 0.18f
                                    areaNormPrev < 0.010f -> 0.25f
                                    else -> 0.32f
                                }

                                val trackedOk = (tracked != null &&
                                        iouVal >= iouMin &&
                                        plateScorePx(tracked) >= 0.55f)

                                if (trackedOk) {
                                    lostFrames = 0
                                    tracked
                                } else {
                                    lostFrames++
                                    if (lostFrames > LOST_FRAMES_TOLERANCE) {
                                        resetTrack()
                                        resetOcrState("lostFrames overflow")
                                        overlayView.setDetections(emptyList())
                                        return@runOnUiThread
                                    }
                                    // tolerate: keep previous for stability
                                    prev
                                }
                            }
                        }

                        if (bestRaw640 == null) {
                            resetTrack()
                            resetOcrState("bestRaw640 null")
                            overlayView.setDetections(emptyList())
                            return@runOnUiThread
                        }

                        // --- stable frames in 640 space ---
                        val prevStable = stableDet640
                        val closeEnough = if (prevStable == null) false else (iou(bestRaw640, prevStable) >= 0.20f)
                        stableFrames = if (closeEnough) stableFrames + 1 else 1
                        stableDet640 = bestRaw640

                        // --- EMA in 640 space ---
                        val prevEma = emaDet640
                        emaDet640 = if (emaDet640 == null) {
                            bestRaw640
                        } else {
                            val e = emaDet640!!
                            fun lerp(a: Float, b: Float) = a + (b - a) * EMA_ALPHA
                            e.copy(
                                left = lerp(e.left, bestRaw640.left),
                                top = lerp(e.top, bestRaw640.top),
                                right = lerp(e.right, bestRaw640.right),
                                bottom = lerp(e.bottom, bestRaw640.bottom),
                                score = bestRaw640.score
                            )
                        }
                        val final640 = emaDet640!!

                        // --- Target change -> OCR reset ---
                        val changed = isTargetChanged(prevEma, final640)
                        val newKey = targetKeyFromDet640(final640)
                        if (changed || (currentTargetKey != 0L && newKey != currentTargetKey)) {
                            val i = if (prevEma != null) iou(prevEma, final640) else -1f
                            val c = if (prevEma != null) centerDistanceNorm640(prevEma, final640) else -1f
                            resetOcrState("targetChanged iou=$i centerNorm=$c key=$currentTargetKey->$newKey")
                        }
                        currentTargetKey = newKey

                        // lock decision (after stable frames)
                        // lock decision (after stable frames)
                        // ✅ 改成「純視覺鎖定」：避免 OCR 失敗造成跳框/掉框
                        if (stableFrames >= STABLE_FRAMES_REQUIRED) {
                            isLocked = true
                        }

                        // ✅ 移除 evidence 強制解鎖（掉框改由 lostFrames/IoU 追蹤處理）
                        // OCR 只負責文字，不再影響框的 lock/unlock


                        if (isLocked && plateEvidence <= PLATE_EVIDENCE_UNLOCK_TH) {
                            Log.d("LOCK", "FORCE UNLOCK (evidence=$plateEvidence)")
                            resetTrack()
                            resetOcrState("force unlock evidence=$plateEvidence")
                            overlayView.setDetections(emptyList())
                            return@runOnUiThread
                        }

                        // --- map 640 -> srcPx -> viewNorm (THIS FIXES misalignment) ---
                        val srcPx = det640ToSrcPx(final640, lb)
                        val viewNorm = srcPxToViewNorm(srcPx, lb.srcW, lb.srcH, vw, vh)

                        val now = System.currentTimeMillis()
                        val label = when {
                            !stableText.isNullOrBlank() -> stableText
                            lastGoodText != null && (now - lastGoodTextMs) <= KEEP_TEXT_MS -> lastGoodText
                            else -> null
                        }

// ✅ 顯示策略：有字就先顯示；沒字才顯示 tracking / plate
                        val outText = when {
                            !label.isNullOrBlank() -> label
                            stableFrames < STABLE_FRAMES_REQUIRED -> "tracking"
                            else -> "plate"
                        }


                        // Debug (keep)
                        Log.d("COORD", "lb.src = ${lb.srcW} x ${lb.srcH}, scale=${lb.scale}, padX=${lb.padX}, padY=${lb.padY}")
                        Log.d("COORD", "overlayDet(viewNorm) = l=${viewNorm.left}, t=${viewNorm.top}, r=${viewNorm.right}, b=${viewNorm.bottom}")
                        Log.d("COORD", "previewView = $vw x $vh")

                        // --- Multi-box output (max 5) ---
                        // 主框：final640（追蹤/鎖定/文字）
                        // 其餘框：同一幀 plateLike 的 Top 分數候選（只畫框，不做 OCR/追蹤）
                        val outList = ArrayList<Detection>(5)

                        // 1) 主框（最穩）
                        outList.add(
                            Detection(
                                left = viewNorm.left,
                                top = viewNorm.top,
                                right = viewNorm.right,
                                bottom = viewNorm.bottom,
                                score = final640.score,
                                classId = 0,
                                text = outText
                            )
                        )

                        // 2) 其他 4 個框（去重：和主框 IoU 太高就略過）
                        val topMore = plateLike
                            .sortedByDescending { it.score }
                            .take(10) // 先多取一些，用來去重後保留到 4 個
                        for (d0 in topMore) {
                            if (outList.size >= 5) break

                            // 避免同一個框重複出現（和主框幾乎重疊就不再畫）
                            val i = iou(d0, final640)
                            if (i >= 0.70f) continue

                            val srcPx0 = det640ToSrcPx(d0, lb)
                            val viewNorm0 = srcPxToViewNorm(srcPx0, lb.srcW, lb.srcH, vw, vh)

                            outList.add(
                                Detection(
                                    left = viewNorm0.left,
                                    top = viewNorm0.top,
                                    right = viewNorm0.right,
                                    bottom = viewNorm0.bottom,
                                    score = d0.score,
                                    classId = 0,
                                    text = null // 其他框不顯示字（避免畫面太亂）
                                )
                            )
                        }

                        overlayView.setDetections(outList)

// ---------- OCR ----------
// Use ORIGINAL bmp (high-res) + srcPx crop to fix mid-distance OCR

// Gate on ORIGINAL final640 (BEFORE forcePlateAspect), to avoid feeding non-plate / too-small ROIs to OCR
                        val wO = (final640.right - final640.left).coerceAtLeast(1f)
                        val hO = (final640.bottom - final640.top).coerceAtLeast(1f)
                        val arO = wO / hO
                        val hNO = hO / 640f
                        val areaNO = (wO * hO) / (640f * 640f)

// OCR gate (does NOT affect box drawing / tracking; only skips OCR compute)
                        val OCR_AR_MIN = 1.75f
                        val OCR_HN_MIN = 0.055f
                        val OCR_AREA_MIN = 0.0020f


                        val passOcrGate = (arO >= OCR_AR_MIN) && (hNO >= OCR_HN_MIN) && (areaNO >= OCR_AREA_MIN)

                        if (!passOcrGate) {
                            Log.d(
                                "OCRSKIP",
                                "skip OCR: ar=${String.format("%.2f", arO)} hN=${String.format("%.3f", hNO)} aN=${String.format("%.5f", areaNO)} " +
                                        "score=${String.format("%.3f", final640.score)} box=(" +
                                        "${final640.left.toInt()},${final640.top.toInt()},${final640.right.toInt()},${final640.bottom.toInt()})"
                            )
                        } else {
                            // If passed gate, then expand to expected aspect for cropping (safe)
                            val ocrDet640 = forcePlateAspect(final640, 2.6f)
                            val ocrSrcPx = det640ToSrcPx(ocrDet640, lb)
                            val roiSrc = cropFromSrcBitmap(bmp, ocrSrcPx)
                            if (roiSrc != null) {
                                // 1) Ensure enough pixels
                                val roiForOcr = ensureMinOcrHeight(roiSrc)
                                Log.d("OCRRECT", "try rectify: roiForOcr=${roiForOcr.width}x${roiForOcr.height} key=$currentTargetKey")

                                // 2) Rectify geometry for PP-OCRv4 (minAreaRect + warp + tighten)
                                val rectified = rectifyPlateRoiForOcr(roiForOcr)
                                Log.d("OCRRECT", "rectified=${rectified != null} final=${(rectified ?: roiForOcr).width}x${(rectified ?: roiForOcr).height} key=$currentTargetKey")

                                val finalRoi = rectified ?: roiForOcr

                                // 3) Dump for verification (before/after). Keep original dump too if you want.
                                //    This directly answers: "deskew+tighten lowers blank%?"
                                if (rectified != null) {
                                    maybeDumpOcrRoiPair(roiForOcr, finalRoi, currentTargetKey)
                                } else {
                                    // fallback: keep your original single dump behavior
                                    maybeDumpOcrRoi(roiForOcr, currentTargetKey)
                                }

                                // 4) Run OCR
                                runOcrIfNeeded(finalRoi, currentTargetKey)
                            }
                        }


                    }
                } catch (t: Throwable) {
                    Log.e("CAM", "analyze error", t)
                } finally {
                    imageProxy.close()
                }
            }

            val selector = CameraSelector.DEFAULT_BACK_CAMERA
            cameraProvider.unbindAll()

            // NEW: keep the bound Camera for zoom/focus control
            boundCamera = cameraProvider.bindToLifecycle(this, selector, preview, analysis)

        }, ContextCompat.getMainExecutor(this))
    }

    private fun resetTrack() {
        stableDet640 = null
        stableFrames = 0
        emaDet640 = null
        isLocked = false
        lostFrames = 0

        // ✅ 與初始值一致：避免 reset 後「立刻鎖到異物」
        plateEvidence = -6
    }


    // ---------- Utils ----------
    private fun imageProxyToBitmap(image: androidx.camera.core.ImageProxy): Bitmap {
        val out = Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
        yuvToRgb.yuvToRgb(image, out)

        val rot = image.imageInfo.rotationDegrees
        if (rot == 0) return out
        val m = Matrix().apply { postRotate(rot.toFloat()) }
        return Bitmap.createBitmap(out, 0, 0, out.width, out.height, m, true)
    }

    private fun bitmapToFloatCHW(bmp: Bitmap, inputSize: Int): FloatArray {
        val resized = Bitmap.createScaledBitmap(bmp, inputSize, inputSize, true)
        val pixels = IntArray(inputSize * inputSize)
        resized.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        val out = FloatArray(3 * inputSize * inputSize)
        val gBase = inputSize * inputSize
        val bBase = 2 * inputSize * inputSize

        for (i in pixels.indices) {
            val p = pixels[i]
            val r = ((p shr 16) and 0xFF) / 255f
            val g = ((p shr 8) and 0xFF) / 255f
            val b = (p and 0xFF) / 255f
            out[i] = r
            out[gBase + i] = g
            out[bBase + i] = b
        }
        return out
    }

    private fun runOcrIfNeeded(roi: Bitmap, targetKey: Long) {
        val now = System.currentTimeMillis()
        if (now - lastOcrMs < OCR_INTERVAL_MS) return
        if (!ocrBusy.compareAndSet(false, true)) return
        lastOcrMs = now

        ocrRunningKey = targetKey

        // IMPORTANT: ONNX inference must NOT run on UI thread.
        ocrExecutor.execute {
            try {
                val raw = ocrRec.recognize(roi)
                val text = normalizePlateText(raw)

                // --------- Two-stage gate (weak -> strong) ----------
                // weak: any alnum signal >= 2 chars (lets evidence/stable accumulate)
                val alnumCount = text.count { it.isLetterOrDigit() }
                val okWeak = alnumCount >= 2

                // strong: your original strict rule + length guard
                val okStrong = okWeak && text.length >= 4 && isLikelyPlateText(text)
                // ----------------------------------------------------

                runOnUiThread {
                    // Drop async result if target already changed
                    if (ocrRunningKey != currentTargetKey) {
                        Log.d("OCRDBG", "DROP OCR (key=$ocrRunningKey current=$currentTargetKey)")
                        ocrBusy.set(false)
                        return@runOnUiThread
                    }

                    // Evidence: only reward strong; do NOT punish weak signals
                    val hasAnyText = text.isNotBlank()
                    val delta = when {
                        okStrong -> +1
                        !hasAnyText -> 0
                        else -> 0   // was -1, this made OCR "never converge"
                    }

                    plateEvidence = (plateEvidence + delta)
                        .coerceIn(-PLATE_EVIDENCE_MAX, PLATE_EVIDENCE_MAX)

                    // Stable: accumulate on weak gate; only "lock in" on strong later
                    if (okWeak) {
                        if (stableText == text) {
                            stableCount++
                        } else {
                            stableText = text
                            stableCount = 1
                        }
                    } else {
                        // do NOT hard reset immediately; just decay
                        stableCount = 0
                    }

                    // Final text: require fewer frames for weak stage, but only promote lastGood on strong
                    val finalText = if (stableCount >= 2) stableText else null
                    val now2 = System.currentTimeMillis()
                    if (okStrong && finalText != null && finalText.isNotBlank()) {
                        lastGoodText = finalText
                        lastGoodTextMs = now2
                    }

                    Log.d(
                        "OCRDBG",
                        "ONNX OCR raw='$raw' norm='$text' okWeak=$okWeak okStrong=$okStrong evidence=$plateEvidence key=$ocrRunningKey roi=${roi.width}x${roi.height}"
                    )

                    ocrBusy.set(false)
                }
            } catch (e: Exception) {
                Log.e("OCR", "ONNX OCR fail", e)
                runOnUiThread { ocrBusy.set(false) }
            }
        }
    }

    // ===== OCR ROI dump state =====
    @Volatile private var ocrDumpCounter = 0

    private fun maybeDumpOcrRoi(roi: Bitmap, targetKey: Long) {
        try {
            // ✅ 改存到 App-specific external files（不需要任何存取權限）
            // 實際路徑：
            // /storage/emulated/0/Android/data/com.example.platerecognitiondemo/files/ocr_dump/
            val baseDir = getExternalFilesDir(null)
            if (baseDir == null) {
                Log.e("OCRDUMP", "getExternalFilesDir(null) == null")
                return
            }

            val dumpDir = java.io.File(baseDir, "ocr_dump")
            if (!dumpDir.exists()) dumpDir.mkdirs()

            val ts = System.currentTimeMillis()
            val fileName = "ocr_roi_${ts}_k${targetKey}_${roi.width}x${roi.height}.jpg"
            val outFile = java.io.File(dumpDir, fileName)

            java.io.FileOutputStream(outFile).use { fos ->
                // quality 90：夠清楚也不會太大
                roi.compress(Bitmap.CompressFormat.JPEG, 90, fos)
                fos.flush()
            }

            Log.d("OCRDUMP", "saved ${outFile.absolutePath}")

            // ✅ 通知媒體掃描（非必要，但有時方便用檔案管理器/連線看到）
            android.media.MediaScannerConnection.scanFile(
                this,
                arrayOf(outFile.absolutePath),
                arrayOf("image/jpeg"),
                null
            )
        } catch (t: Throwable) {
            Log.e("OCRDUMP", "dump failed", t)
        }
    }


    /**
     * Save to app-specific external files:
     * /Android/data/<package>/files/<subDir>/<fileName>
     * Android 10+ 不需要額外權限。
     */
    private fun saveJpegToAppExternal(
        bmp: Bitmap,
        subDir: String,
        fileName: String,
        jpegQuality: Int
    ) {
        val base = getExternalFilesDir(null) ?: filesDir
        val dir = java.io.File(base, subDir)
        if (!dir.exists()) dir.mkdirs()

        val outFile = java.io.File(dir, fileName)
        java.io.FileOutputStream(outFile).use { fos ->
            bmp.compress(Bitmap.CompressFormat.JPEG, jpegQuality.coerceIn(60, 100), fos)
            fos.flush()
        }
    }



    private fun allPermissionsGranted(): Boolean =
        REQUIRED_PERMISSIONS.all {
            ContextCompat.checkSelfPermission(this, it) == PackageManager.PERMISSION_GRANTED
        }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_CODE && allPermissionsGranted()) startCamera()
    }
}
