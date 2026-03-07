package com.example.platerecognitiondemo.camera

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.util.Log
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera as CameraXCamera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.example.platerecognitiondemo.Detection
import com.example.platerecognitiondemo.OcrPpOcrV4RecOnnx
import com.example.platerecognitiondemo.OverlayView
import com.example.platerecognitiondemo.PlateFormatValidator
import com.example.platerecognitiondemo.YoloOnnx
import com.example.platerecognitiondemo.YuvToRgbConverter
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point as CvPoint
import org.opencv.core.RotatedRect
import org.opencv.core.Size as CvSize
import org.opencv.imgproc.Imgproc
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class CameraPipelineController(
    private val appContext: Context
) {
    data class StablePlateCandidate(
        val plate: String,
        val preview: Bitmap?,           // cropped preview with green box (detail)
        val fullFrameJpegPath: String?, // full frame snapshot path with green box (dialog)

        // NEW: normalized plate box aligned to fullFrame image (RectF in [0..1])
        val plateBoxNorm: RectF?
    )

    private var started = false

    // ---------- UI ----------
    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView

    // ---------- Camera Control ----------
    private var boundCamera: CameraXCamera? = null
    private var scaleGestureDetector: ScaleGestureDetector? = null
    private var tapGestureDetector: GestureDetector? = null
    private var cameraProvider: ProcessCameraProvider? = null

    // ---------- Core ----------
    private lateinit var yolo: YoloOnnx
    private lateinit var yuvToRgb: YuvToRgbConverter
    private val cameraExecutor = Executors.newSingleThreadExecutor()

    private lateinit var ocrRec: OcrPpOcrV4RecOnnx

    /**
     * 單執行緒：避免 ORT/PP-OCR 同時跑造成抖動與資源競爭
     */
    private val ocrExecutor = Executors.newSingleThreadExecutor()

    /**
     * Emits stable, validated plate candidate (plate + optional preview bitmap).
     *
     * NOTE: invoked on main thread via previewView.post {}
     */
    @Volatile
    private var onStablePlateCandidate: ((StablePlateCandidate) -> Unit)? = null

    fun setOnStablePlateCandidateListener(listener: ((StablePlateCandidate) -> Unit)?) {
        onStablePlateCandidate = listener
    }

    // ---------- Multi-box OCR state (per box) ----------
// ===== Anchor START: OcrTrackState =====
    private data class OcrTrackState(
        val busy: AtomicBoolean = AtomicBoolean(false),
        var lastOcrMs: Long = 0L,

        var stableText: String? = null,
        var stableCount: Int = 0,

        var lastGoodText: String? = null,
        var lastGoodTextMs: Long = 0L,

        var lastSeenMs: Long = 0L,

        // pending snapshot for dialog: small jpeg bytes + normalized box
        var pendingFullJpeg: ByteArray? = null,
        var pendingBoxNorm: RectF? = null,

        // NEW: per-track emit cooldown (avoid repeated fire / repeated log spam)
        var lastEmittedPlate: String? = null,
        var lastEmittedMs: Long = 0L
    )
    // ===== Anchor END: OcrTrackState =====
    private val ocrTracks = ConcurrentHashMap<Long, OcrTrackState>()

    // ---------- Stable IoU tracker (for per-box OCR identity) ----------
    private data class TrackBox(
        val id: Long,
        var det640: Detection,
        var lastSeenMs: Long
    )

    // NOTE: accessed only inside previewView.post analyzer block
    private val boxTracks = LinkedHashMap<Long, TrackBox>()
    private var nextBoxTrackId: Long = 1L
    private var primaryTrackId: Long = -1L

    private fun assignStableTrackIds(
        dets640: List<Detection>,
        nowMs: Long
    ): List<Pair<Long, Detection>> {
        if (dets640.isEmpty()) return emptyList()

        // 1) expire old tracks
        val expireMs = TRACK_EXPIRE_MS
        val it = boxTracks.entries.iterator()
        while (it.hasNext()) {
            val e = it.next()
            if (nowMs - e.value.lastSeenMs > expireMs) it.remove()
        }

        // 2) greedy match by IoU first, then by center distance
        val unmatchedDetIdx = dets640.indices.toMutableSet()
        val unmatchedTrackIds = boxTracks.keys.toMutableSet()

        data class Match(val trackId: Long, val detIdx: Int, val iou: Float, val dist: Float)

        val matches = ArrayList<Match>(dets640.size * max(1, boxTracks.size))
        for (trackId in boxTracks.keys) {
            val tr = boxTracks[trackId] ?: continue
            for (i in dets640.indices) {
                val d = dets640[i]
                val iouVal = iou(tr.det640, d)
                val distVal = centerDistanceNorm640(tr.det640, d)
                matches.add(Match(trackId, i, iouVal, distVal))
            }
        }

        // Sort: prefer high IoU, then closer center, then higher score
        matches.sortWith { a, b ->
            when {
                a.iou != b.iou -> (b.iou.compareTo(a.iou))
                a.dist != b.dist -> (a.dist.compareTo(b.dist))
                else -> (dets640[b.detIdx].score.compareTo(dets640[a.detIdx].score))
            }
        }

        // Thresholds (do not loosen too much, avoid identity swap)
        val IOU_MATCH_TH = 0.35f
        val CENTER_MATCH_TH = 0.10f // normalized over 640 (dx+dy)/640

        val assigned = HashMap<Long, Int>() // trackId -> detIdx
        val usedDet = BooleanArray(dets640.size)

        for (m in matches) {
            if (!unmatchedTrackIds.contains(m.trackId)) continue
            if (!unmatchedDetIdx.contains(m.detIdx)) continue
            if (usedDet[m.detIdx]) continue

            val ok = (m.iou >= IOU_MATCH_TH) || (m.dist <= CENTER_MATCH_TH && m.iou >= 0.15f)
            if (!ok) continue

            assigned[m.trackId] = m.detIdx
            usedDet[m.detIdx] = true
            unmatchedTrackIds.remove(m.trackId)
            unmatchedDetIdx.remove(m.detIdx)
        }

        // 3) update matched tracks
        for ((trackId, detIdx) in assigned) {
            val tr = boxTracks[trackId] ?: continue
            tr.det640 = dets640[detIdx]
            tr.lastSeenMs = nowMs
        }

        // 4) create new tracks for unmatched detections
        for (detIdx in unmatchedDetIdx) {
            val id = nextBoxTrackId++
            boxTracks[id] = TrackBox(id = id, det640 = dets640[detIdx], lastSeenMs = nowMs)
        }

        // 5) produce output list aligned to input order: det -> trackId
        val detToTrack = LongArray(dets640.size) { -1L }
        for ((trackId, detIdx) in assigned) detToTrack[detIdx] = trackId

        // For newly created tracks: match by object equality on det640 reference/value
        for ((trackId, tr) in boxTracks) {
            val idx = dets640.indexOfFirst { it === tr.det640 || it == tr.det640 }
            if (idx >= 0 && detToTrack[idx] == -1L) detToTrack[idx] = trackId
        }

        val out = ArrayList<Pair<Long, Detection>>(dets640.size)
        for (i in dets640.indices) {
            val tid = detToTrack[i]
            val finalId = if (tid != -1L) tid else nextBoxTrackId++
            if (tid == -1L) {
                boxTracks[finalId] = TrackBox(finalId, dets640[i], nowMs)
            }
            out.add(finalId to dets640[i])
        }
        return out
    }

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
        val canvas = Canvas(out)
        canvas.drawColor(Color.rgb(114, 114, 114))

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

    private fun srcPxToViewNorm(srcPx: Detection, srcW: Int, srcH: Int, viewW: Int, viewH: Int): Detection {
        val vw = viewW.toFloat()
        val vh = viewH.toFloat()
        val sw = srcW.toFloat()
        val sh = srcH.toFloat()

        val scale = max(vw / sw, vh / sh)
        val dx = (vw - sw * scale) * 0.5f
        val dy = (vh - sh * scale) * 0.5f

        fun mapX(x: Float) = x * scale + dx
        fun mapY(y: Float) = y * scale + dy

        val l = mapX(srcPx.left)
        val t = mapY(srcPx.top)
        val r = mapX(srcPx.right)
        val b = mapY(srcPx.bottom)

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
        return (dx + dy) / 640f
    }

    // ===== Anchor START: AlphaBetaSmoother =====
    private data class AlphaBetaState(
        var cx: Float,
        var cy: Float,
        var w: Float,
        var h: Float,

        var vx: Float = 0f,
        var vy: Float = 0f,
        var vw: Float = 0f,
        var vh: Float = 0f,

        var lastMs: Long = 0L
    )

    /**
     * Center/Size based Alpha-Beta smoother for plate box.
     *
     * Why this version is smoother than edge-by-edge smoothing:
     * - smooths center(cx, cy) and size(w, h) separately
     * - reduces left/right independent jitter
     * - adds dead-zone for tiny detector noise
     * - follows faster when target really moves
     *
     * Goal:
     * - still: stable and non-shaky
     * - moving: smooth but not laggy
     */
    private fun smoothBox640(meas: Detection, nowMs: Long): Detection {
        fun toCx(d: Detection): Float = (d.left + d.right) * 0.5f
        fun toCy(d: Detection): Float = (d.top + d.bottom) * 0.5f
        fun toW(d: Detection): Float = (d.right - d.left).coerceAtLeast(1f)
        fun toH(d: Detection): Float = (d.bottom - d.top).coerceAtLeast(1f)
        fun lerp(a: Float, b: Float, t: Float): Float = a + (b - a) * t

        val st = alphaBetaState
        if (st == null) {
            alphaBetaState = AlphaBetaState(
                cx = toCx(meas),
                cy = toCy(meas),
                w = toW(meas),
                h = toH(meas),
                lastMs = nowMs
            )
            return meas
        }

        // Clamp dt to avoid instability when frame interval spikes.
        val dt = ((nowMs - st.lastMs).coerceIn(8L, 80L)).toFloat() / 1000f
        st.lastMs = nowMs

        // Measurement in center-size space.
        val mx = toCx(meas)
        val my = toCy(meas)
        val mw = toW(meas)
        val mh = toH(meas)

        // Predict by constant velocity.
        val px = st.cx + st.vx * dt
        val py = st.cy + st.vy * dt
        val pw = (st.w + st.vw * dt).coerceAtLeast(1f)
        val ph = (st.h + st.vh * dt).coerceAtLeast(1f)

        // Residual.
        val rx = mx - px
        val ry = my - py
        val rw = mw - pw
        val rh = mh - ph

        // Error proxies.
        val posErr = sqrt(rx * rx + ry * ry)
        val sizeErr = (abs(rw) + abs(rh)) * 0.5f

        // Dead-zone: suppress tiny jitter when detector is already stable.
        val JITTER_POS_PX = 0.8f
        val JITTER_SIZE_PX = 0.8f

        val moving = posErr > JITTER_POS_PX || sizeErr > JITTER_SIZE_PX

        // Adaptive gains.
        // Still => smaller alpha/beta for stronger smoothing.
        // Moving => larger alpha/beta for faster following.
        val posK = ((posErr - JITTER_POS_PX) / 14f).coerceIn(0f, 1f)
        val sizeK = ((sizeErr - JITTER_SIZE_PX) / 12f).coerceIn(0f, 1f)

        val alphaPos = if (moving) lerp(0.26f, 0.92f, posK) else 0.14f
        val alphaSize = if (moving) lerp(0.20f, 0.72f, sizeK) else 0.11f

        val betaPos = if (moving) lerp(0.055f, 0.30f, posK) else 0.028f
        val betaSize = if (moving) lerp(0.040f, 0.18f, sizeK) else 0.020f

        // Corrected state.
        val nx = px + alphaPos * rx
        val ny = py + alphaPos * ry
        val nw = (pw + alphaSize * rw).coerceAtLeast(1f)
        val nh = (ph + alphaSize * rh).coerceAtLeast(1f)

        // Velocity update.
        val invDt = (1f / dt).coerceIn(5f, 200f)
        st.vx += betaPos * rx * invDt
        st.vy += betaPos * ry * invDt
        st.vw += betaSize * rw * invDt
        st.vh += betaSize * rh * invDt

        // Save state.
        st.cx = nx
        st.cy = ny
        st.w = nw
        st.h = nh

        // Back to ltrb.
        val l = nx - nw * 0.5f
        val t = ny - nh * 0.5f
        val r = nx + nw * 0.5f
        val b = ny + nh * 0.5f

        return meas.copy(
            left = l,
            top = t,
            right = r,
            bottom = b,
            score = meas.score
        )
    }

    @Volatile
    private var alphaBetaState: AlphaBetaState? = null
    // ===== Anchor END: AlphaBetaSmoother =====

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

    private fun cropFromSrcBitmap(src: Bitmap, srcPx: Detection): Bitmap? {
        val cx = (srcPx.left + srcPx.right) * 0.5f
        val cy = (srcPx.top + srcPx.bottom) * 0.5f

        val w0 = (srcPx.right - srcPx.left).coerceAtLeast(1f)
        val h0 = (srcPx.bottom - srcPx.top).coerceAtLeast(1f)

        val targetAr = 2.6f
        val targetH = max(h0 * 1.25f, SRC_OCR_MIN_H_PX.toFloat())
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

    /**
     * Build a preview bitmap around plate area and draw a green rectangle to indicate the hit box.
     */
    private fun buildHitPreviewWithBox(src: Bitmap, plateSrcPx: Detection): Bitmap? {
        val cx = (plateSrcPx.left + plateSrcPx.right) * 0.5f
        val cy = (plateSrcPx.top + plateSrcPx.bottom) * 0.5f

        val w0 = (plateSrcPx.right - plateSrcPx.left).coerceAtLeast(1f)
        val h0 = (plateSrcPx.bottom - plateSrcPx.top).coerceAtLeast(1f)

        val targetAr = 2.6f
        val targetH = max(h0 * 1.25f, SRC_OCR_MIN_H_PX.toFloat())
        val targetW = targetH * targetAr

        val l = (cx - targetW * 0.5f).toInt().coerceIn(0, src.width - 1)
        val r = (cx + targetW * 0.5f).toInt().coerceIn(l + 1, src.width)
        val t = (cy - targetH * 0.5f).toInt().coerceIn(0, src.height - 1)
        val b = (cy + targetH * 0.5f).toInt().coerceIn(t + 1, src.height)

        val ww = r - l
        val hh = b - t
        if (ww < SRC_OCR_MIN_W_PX || hh < SRC_OCR_MIN_H_PX) return null

        val crop = Bitmap.createBitmap(src, l, t, ww, hh).copy(Bitmap.Config.ARGB_8888, true)

        val boxL = (plateSrcPx.left - l).coerceIn(0f, (ww - 1).toFloat())
        val boxT = (plateSrcPx.top - t).coerceIn(0f, (hh - 1).toFloat())
        val boxR = (plateSrcPx.right - l).coerceIn(0f, (ww - 1).toFloat())
        val boxB = (plateSrcPx.bottom - t).coerceIn(0f, (hh - 1).toFloat())

        val canvas = Canvas(crop)
        val paint = Paint().apply {
            style = Paint.Style.STROKE
            strokeWidth = max(3f, (min(ww, hh) * 0.012f))
            color = Color.rgb(0, 255, 0)
            isAntiAlias = true
        }
        canvas.drawRect(boxL, boxT, boxR, boxB, paint)

        return crop
    }

    // ---- full-frame snapshot helpers ----
    private fun clamp01(v: Float): Float = v.coerceIn(0f, 1f)

    private fun boxToNormRectF(srcW: Int, srcH: Int, boxSrcPx: Detection): RectF {
        val l = clamp01(boxSrcPx.left / srcW.toFloat())
        val t = clamp01(boxSrcPx.top / srcH.toFloat())
        val r = clamp01(boxSrcPx.right / srcW.toFloat())
        val b = clamp01(boxSrcPx.bottom / srcH.toFloat())
        return RectF(l, t, r, b)
    }

    private fun compressFullFrameJpegSmall(src: Bitmap, maxW: Int = 1280, quality: Int = 78): ByteArray? {
        return try {
            val w = src.width
            val h = src.height
            val outBmp = if (w > maxW) {
                val scale = maxW.toFloat() / w.toFloat()
                val nh = (h * scale).toInt().coerceAtLeast(1)
                Bitmap.createScaledBitmap(src, maxW, nh, true)
            } else {
                src
            }

            val bos = ByteArrayOutputStream()
            outBmp.compress(Bitmap.CompressFormat.JPEG, quality, bos)
            bos.toByteArray()
        } catch (_: Throwable) {
            null
        }
    }

    private fun saveHitFullFrameJpegWithBox(
        jpegBytes: ByteArray,
        boxNorm: RectF
    ): String? {
        return try {
            val bmp = BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size) ?: return null
            val mutable = bmp.copy(Bitmap.Config.ARGB_8888, true)

            val l = (boxNorm.left * mutable.width).coerceIn(0f, (mutable.width - 1).toFloat())
            val t = (boxNorm.top * mutable.height).coerceIn(0f, (mutable.height - 1).toFloat())
            val r = (boxNorm.right * mutable.width).coerceIn(l + 1f, mutable.width.toFloat())
            val b = (boxNorm.bottom * mutable.height).coerceIn(t + 1f, mutable.height.toFloat())

            val canvas = Canvas(mutable)
            val paint = Paint().apply {
                style = Paint.Style.STROKE
                strokeWidth = max(3f, min(mutable.width, mutable.height) * 0.008f)
                color = Color.rgb(0, 255, 0)
                isAntiAlias = true
            }
            canvas.drawRect(l, t, r, b, paint)

            val dir = File(appContext.cacheDir, "hits")
            if (!dir.exists()) dir.mkdirs()

            val name = "hit_full_${System.currentTimeMillis()}.jpg"
            val outFile = File(dir, name)
            FileOutputStream(outFile).use { fos ->
                mutable.compress(Bitmap.CompressFormat.JPEG, 85, fos)
            }
            outFile.absolutePath
        } catch (_: Throwable) {
            null
        }
    }
    // ---- END full-frame snapshot helpers ----

    private fun ensureMinOcrHeight(roi: Bitmap): Bitmap {
        if (roi.height >= OCR_MIN_HEIGHT_PX) return roi
        val scale = OCR_MIN_HEIGHT_PX.toFloat() / roi.height.toFloat()
        val newW = (roi.width * scale).toInt().coerceAtMost(OCR_MAX_WIDTH_PX)
        val newH = (roi.height * scale).toInt().coerceAtMost(OCR_MAX_HEIGHT_PX)
        return Bitmap.createScaledBitmap(roi, newW, newH, true)
    }

    // ===== OCR ROI tighten: auto find text band (vertical crop) =====
    private fun tightenTextBandVerticalForOcr(bmp: Bitmap): Bitmap? {
        try {
            if (bmp.width < 80 || bmp.height < 40) return null

            val rgba = Mat()
            Utils.bitmapToMat(bmp, rgba)
            if (rgba.empty()) return null

            val gray = Mat()
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)

            val blur = Mat()
            Imgproc.GaussianBlur(gray, blur, CvSize(3.0, 3.0), 0.0)

            val gradX = Mat()
            Imgproc.Sobel(
                blur,
                gradX,
                CvType.CV_16S,
                1,
                0,
                3
            )
            val absGradX = Mat()
            Core.convertScaleAbs(gradX, absGradX)

            val h = absGradX.rows()
            val w = absGradX.cols()
            if (h <= 1 || w <= 1) return null

            val rowSum = Mat()
            Core.reduce(absGradX, rowSum, 1, Core.REDUCE_SUM, CvType.CV_32F)

            val energies = FloatArray(h)
            rowSum.get(0, 0, energies)

            var win = (h * 0.05f).toInt().coerceIn(5, 31)
            if (win % 2 == 0) win += 1
            val half = win / 2
            val sm = FloatArray(h)
            for (y in 0 until h) {
                var s = 0.0
                var c = 0
                val y0 = (y - half).coerceAtLeast(0)
                val y1 = (y + half).coerceAtMost(h - 1)
                for (yy in y0..y1) {
                    s += energies[yy].toDouble()
                    c++
                }
                sm[y] = (s / c).toFloat()
            }

            var mean = 0.0
            for (v in sm) mean += v.toDouble()
            mean /= h.toDouble()

            var varSum = 0.0
            for (v in sm) {
                val dv = v.toDouble() - mean
                varSum += dv * dv
            }
            val std = sqrt(varSum / h.toDouble()).coerceAtLeast(1e-6)

            val thr = (mean + 0.7 * std).toFloat()

            var bestStart = -1
            var bestEnd = -1
            var bestLen = 0

            var curStart = -1
            for (y in 0 until h) {
                val on = sm[y] >= thr
                if (on) {
                    if (curStart < 0) curStart = y
                } else {
                    if (curStart >= 0) {
                        val curEnd = y - 1
                        val len = curEnd - curStart + 1
                        if (len > bestLen) {
                            bestLen = len
                            bestStart = curStart
                            bestEnd = curEnd
                        }
                        curStart = -1
                    }
                }
            }
            if (curStart >= 0) {
                val curEnd = h - 1
                val len = curEnd - curStart + 1
                if (len > bestLen) {
                    bestLen = len
                    bestStart = curStart
                    bestEnd = curEnd
                }
            }

            if (bestStart < 0 || bestEnd < 0) return null
            val bandH = bestEnd - bestStart + 1
            if (bandH < (h * 0.25f).toInt()) return null
            if (bandH > (h * 0.95f).toInt()) return null

            val pad = (h * 0.08f).toInt().coerceIn(6, h / 4)
            val y0 = (bestStart - pad).coerceAtLeast(0)
            val y1 = (bestEnd + pad).coerceAtMost(h - 1)
            val outH = (y1 - y0 + 1).coerceAtLeast(1)

            return Bitmap.createBitmap(bmp, 0, y0, bmp.width, outH)
        } catch (_: Throwable) {
            return null
        }
    }

    private fun rectifyPlateRoiForOcr(srcRoi: Bitmap): Bitmap? {
        try {
            if (srcRoi.width < 80 || srcRoi.height < 40) return null

            val rgba = Mat()
            Utils.bitmapToMat(srcRoi, rgba)
            if (rgba.empty()) return null

            val gray = Mat()
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)

            val blur = Mat()
            Imgproc.GaussianBlur(gray, blur, CvSize(5.0, 5.0), 0.0)

            val edges = Mat()
            Imgproc.Canny(blur, edges, 60.0, 160.0)

            val contours = ArrayList<MatOfPoint>()
            val hierarchy = Mat()
            Imgproc.findContours(
                edges,
                contours,
                hierarchy,
                Imgproc.RETR_EXTERNAL,
                Imgproc.CHAIN_APPROX_SIMPLE
            )
            if (contours.isEmpty()) return null

            val imgArea = (srcRoi.width.toDouble() * srcRoi.height.toDouble()).coerceAtLeast(1.0)
            var bestRect: RotatedRect? = null
            var bestScore = 0.0

            for (c in contours) {
                val area = Imgproc.contourArea(c)
                if (area < imgArea * 0.02) continue

                val c2f = MatOfPoint2f(*c.toArray())
                val rr = Imgproc.minAreaRect(c2f)

                val w = rr.size.width.coerceAtLeast(1.0)
                val h = rr.size.height.coerceAtLeast(1.0)
                val ar = maxOf(w, h) / minOf(w, h)
                if (ar < 1.2 || ar > 8.0) continue

                val score = area * (1.0 + (ar - 1.2) * 0.08)
                if (score > bestScore) {
                    bestScore = score
                    bestRect = rr
                }
            }

            val rr = bestRect ?: return null

            val pts = arrayOf(CvPoint(), CvPoint(), CvPoint(), CvPoint())
            rr.points(pts)

            val ordered = orderQuadPoints(pts)

            val wA = dist(ordered[2], ordered[3])
            val wB = dist(ordered[1], ordered[0])
            val hA = dist(ordered[1], ordered[2])
            val hB = dist(ordered[0], ordered[3])

            var dstW = maxOf(wA, wB)
            var dstH = maxOf(hA, hB)

            if (dstH > dstW) {
                val tmp = dstW
                dstW = dstH
                dstH = tmp
            }

            val outW = dstW.toInt().coerceIn(120, 1024)
            val outH = dstH.toInt().coerceIn(40, 512)

            val srcMat = MatOfPoint2f(
                ordered[0], ordered[1], ordered[2], ordered[3]
            )
            val dstMat = MatOfPoint2f(
                CvPoint(0.0, 0.0),
                CvPoint(outW - 1.0, 0.0),
                CvPoint(outW - 1.0, outH - 1.0),
                CvPoint(0.0, outH - 1.0)
            )

            val m = Imgproc.getPerspectiveTransform(srcMat, dstMat)
            val warped = Mat()
            Imgproc.warpPerspective(
                rgba,
                warped,
                m,
                CvSize(outW.toDouble(), outH.toDouble()),
                Imgproc.INTER_LINEAR,
                Core.BORDER_REPLICATE
            )
            if (warped.empty()) return null

            val outBmp = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(warped, outBmp)

            val tightenedAdaptive = tightenTextBandVerticalForOcr(outBmp)
            val tightened1 = tightenedAdaptive ?: run {
                val cutTop = (outBmp.height * 0.10f).toInt().coerceAtMost(outBmp.height / 3)
                val cutBot = (outBmp.height * 0.10f).toInt().coerceAtMost(outBmp.height / 3)
                val y = cutTop
                val h2 = (outBmp.height - cutTop - cutBot).coerceAtLeast(1)
                Bitmap.createBitmap(outBmp, 0, y, outBmp.width, h2)
            }

            return ensureMinOcrHeight(tightened1)
        } catch (t: Throwable) {
            Log.e("OCRRECT", "rectifyPlateRoiForOcr failed", t)
            return null
        }
    }

    private fun orderQuadPoints(pts: Array<CvPoint>): Array<CvPoint> {
        val list = pts.toList()
        val sumSorted = list.sortedBy { it.x + it.y }
        val diffSorted = list.sortedBy { it.y - it.x }

        val tl = sumSorted.first()
        val br = sumSorted.last()
        val tr = diffSorted.first()
        val bl = diffSorted.last()

        return arrayOf(tl, tr, br, bl)
    }

    private fun dist(a: CvPoint, b: CvPoint): Double {
        val dx = a.x - b.x
        val dy = a.y - b.y
        return sqrt(dx * dx + dy * dy)
    }

    private fun normalizePlateText(raw: String): String {
        val t0 = raw.uppercase()
            .replace(" ", "")
            .replace("\n", "")
            .replace("\r", "")
            .replace("-", "")
            .trim()
            .filter { it in 'A'..'Z' || it in '0'..'9' }

        if (t0.isBlank()) return t0

        val t = if (
            t0.length == 7 &&
            t0[0] in 'A'..'Z' &&
            t0.substring(1, 4).all { it.isDigit() } &&
            t0.substring(4, 7).all { it in 'A'..'Z' }
        ) {
            t0.substring(1)
        } else {
            t0
        }

        if (t.length == 6 && t.substring(0, 3).all { it.isDigit() } && t.substring(3, 6).all { it in 'A'..'Z' }) {
            return t.substring(0, 3) + "-" + t.substring(3, 6)
        }
        if (t.length == 6 && t.substring(0, 3).all { it in 'A'..'Z' } && t.substring(3, 6).all { it.isDigit() }) {
            return t.substring(0, 3) + "-" + t.substring(3, 6)
        }
        if (t.length == 7 && t.substring(0, 3).all { it in 'A'..'Z' } && t.substring(3, 7).all { it.isDigit() }) {
            return t.substring(0, 3) + "-" + t.substring(3, 7)
        }
        if (t.length == 6 && t.substring(0, 2).all { it in 'A'..'Z' } && t.substring(2, 6).all { it.isDigit() }) {
            return t.substring(0, 2) + "-" + t.substring(2, 6)
        }
        return t
    }

    private fun isLikelyPlateText(raw: String): Boolean {
        val tNorm = normalizePlateText(raw)
        val t = tNorm.replace("-", "")

        if (t.length !in 5..8) return false

        val hasLetter = t.any { it in 'A'..'Z' }
        val hasDigit = t.any { it in '0'..'9' }
        if (!hasLetter || !hasDigit) return false

        val reA = Regex("^[A-Z]{2,3}[0-9]{3,4}$")
        val reB = Regex("^[0-9]{3}[A-Z]{3}$")
        val reC = Regex("^[A-Z0-9]+$")

        return reA.matches(t) || reB.matches(t) || reC.matches(t)
    }

    private fun buildOverlayDetectionForTrack(
        trackId: Long,
        det640: Detection,
        lb: LetterboxResult,
        viewW: Int,
        viewH: Int,
        nowMs: Long
    ): Detection {
        val srcPx0 = det640ToSrcPx(det640, lb)
        val viewNorm0 = srcPxToViewNorm(srcPx0, lb.srcW, lb.srcH, viewW, viewH)

        val st = ocrTracks.getOrPut(trackId) { OcrTrackState() }
        st.lastSeenMs = nowMs

        val stableNeedForOverlay = if (trackId == primaryTrackId) 2 else 3

        val candidateLabel: String? = when {
            (st.stableCount >= stableNeedForOverlay && !st.stableText.isNullOrBlank()) -> st.stableText
            (!st.lastGoodText.isNullOrBlank() && (nowMs - st.lastGoodTextMs) <= KEEP_TEXT_MS) -> st.lastGoodText
            else -> null
        }

        val gatedLabel: String? = candidateLabel?.let { s ->
            val t = s.trim().uppercase()
            if (PlateFormatValidator.isValid(t)) t else null
        }

        val outText = gatedLabel ?: "plate"

        return Detection(
            left = viewNorm0.left,
            top = viewNorm0.top,
            right = viewNorm0.right,
            bottom = viewNorm0.bottom,
            score = det640.score,
            classId = 0,
            text = outText
        )
    }

    private fun renderLockedHoldFrame(
        lb: LetterboxResult,
        viewW: Int,
        viewH: Int
    ) {
        val holdBase = stableDet640 ?: emaDet640
        if (holdBase == null) {
            overlayView.setDetections(emptyList())
            return
        }

        val holdTrackId = when {
            primaryTrackId >= 0L -> primaryTrackId
            else -> -1L
        }
        if (holdTrackId < 0L) {
            overlayView.setDetections(emptyList())
            return
        }

        val nowMs = System.currentTimeMillis()
        val hold640 = smoothBox640(holdBase, nowMs)
        emaDet640 = hold640

        val det = buildOverlayDetectionForTrack(
            trackId = holdTrackId,
            det640 = hold640,
            lb = lb,
            viewW = viewW,
            viewH = viewH,
            nowMs = nowMs
        )
        overlayView.setDetections(listOf(det))
    }

    // ===== Anchor START: companion object =====
    companion object {
        private const val INPUT_SIZE = 640
        private const val EDGE_MARGIN_NORM = 0.02f
        private const val EDGE_MARGIN_HARD_NORM = 0.015f

        /**
         * Lock trigger: require stable frames before "isLocked=true".
         * 維持 2，避免單幀誤鎖，但後面改 primary hard-lock + OCR fast lane。
         */
        private const val STABLE_FRAMES_REQUIRED = 2
        private const val EMA_ALPHA = 0.20f

        private const val KEEP_TEXT_MS = 4000L

        private const val SRC_OCR_MIN_W_PX = 72
        private const val SRC_OCR_MIN_H_PX = 22

        private const val OCR_MIN_HEIGHT_PX = 160
        private const val OCR_MAX_HEIGHT_PX = 448
        private const val OCR_MAX_WIDTH_PX = 768

        /**
         * Base OCR interval.
         * primary track 會在 runOcrForTrackIfNeeded() 內走更快通道。
         */
        private const val OCR_INTERVAL_MS = 90L
        private const val MAX_OCR_PER_FRAME = 3
        private const val TRACK_EXPIRE_MS = 3500L

        /**
         * Base OCR stability requirement.
         * primary track 會在 runOcrForTrackIfNeeded() 內降成 2。
         */
        private const val OCR_STABLE_REQUIRED = 3

        /**
         * Emit cooldown per track+plate:
         * - 同一 track 同一 plate 在冷卻內不重複 emit
         */
        private const val EMIT_COOLDOWN_MS = 6000L

        private var stableDet640: Detection? = null
        private var stableFrames = 0
        private var emaDet640: Detection? = null

        private var isLocked = false
        private var lostFrames = 0

        /**
         * primary missing tolerance:
         * - 已鎖定後若 primaryTrackId 暫失，不立刻讓其他 track 接管
         * - 先 hold 原框幾幀，超過才 reset
         */
        private const val LOST_FRAMES_TOLERANCE = 10

        /**
         * Empty-frame hold:
         * - 只有已鎖定且 primary 已建立時才會生效
         * - 用來抵抗 detector 單幀 miss，避免框閃一下就消失
         * - 故意設很小，避免無車牌仍持續出框太久
         */
        private const val EMPTY_HOLD_FRAMES = 3

        private var plateEvidence = -6
        private const val PLATE_EVIDENCE_UNLOCK_TH = -50
    }
    // ===== Anchor END: companion object =====

    fun start(
        lifecycleOwner: LifecycleOwner,
        previewView: PreviewView,
        overlayView: OverlayView
    ) {
        if (started) return
        started = true

        this.previewView = previewView
        this.overlayView = overlayView
        this.overlayView.bringToFront()

        try {
            cameraProvider?.unbindAll()
        } catch (_: Throwable) {
        }

        val ok = OpenCVLoader.initDebug()
        Log.d("OPENCV", "initDebug=$ok")

        ocrRec = OcrPpOcrV4RecOnnx(appContext, assetModelName = "en_PP-OCRv4_rec_sim.onnx")
        yolo = YoloOnnx(appContext, "best.onnx", INPUT_SIZE)
        yuvToRgb = YuvToRgbConverter(appContext)

        setupCameraGestures()
        startCamera(lifecycleOwner)
    }

    fun stop() {
        if (!started) return
        started = false

        try {
            cameraProvider?.unbindAll()
        } catch (_: Throwable) {
        }
        boundCamera = null
        cameraProvider = null

        try {
            yolo.close()
        } catch (_: Throwable) {
        }
        try {
            ocrRec.close()
        } catch (_: Throwable) {
        }
    }

    private fun setupCameraGestures() {
        scaleGestureDetector = ScaleGestureDetector(
            appContext,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    val cam = boundCamera ?: return false
                    val zoomState = cam.cameraInfo.zoomState.value ?: return false

                    val current = zoomState.zoomRatio
                    val minR = zoomState.minZoomRatio
                    val maxR = zoomState.maxZoomRatio

                    val target = (current * detector.scaleFactor).coerceIn(minR, maxR)
                    cam.cameraControl.setZoomRatio(target)
                    return true
                }
            }
        )

        tapGestureDetector = GestureDetector(
            appContext,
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

    private fun startCamera(lifecycleOwner: LifecycleOwner) {
        val granted = ContextCompat.checkSelfPermission(appContext, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        if (!granted) {
            Log.e("CAM", "Camera permission not granted.")
            return
        }

        val cameraProviderFuture = ProcessCameraProvider.getInstance(appContext)
        cameraProviderFuture.addListener({
            val cp = cameraProviderFuture.get()
            cameraProvider = cp

            val rotation = previewView.display.rotation

            val resolutionSelector =
                ResolutionSelector.Builder()
                    .setAspectRatioStrategy(
                        AspectRatioStrategy(
                            AspectRatio.RATIO_16_9,
                            AspectRatioStrategy.FALLBACK_RULE_AUTO
                        )
                    )
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            android.util.Size(2560, 1440),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                        )
                    )
                    .build()

            val preview = Preview.Builder()
                .setResolutionSelector(resolutionSelector)
                .setTargetRotation(rotation)
                .build()
                .also { it.setSurfaceProvider(previewView.surfaceProvider) }

            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(resolutionSelector)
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

                    previewView.post {
                        val vw = previewView.width
                        val vh = previewView.height
                        if (vw <= 0 || vh <= 0) {
                            overlayView.setDetections(emptyList())
                            return@post
                        }

                        val detsPx = dets.map { toPx640(it) }

                        fun isNearEdge640(d: Detection, marginNorm: Float): Boolean {
                            val m = (marginNorm * 640f).coerceAtLeast(0f)
                            return (d.left <= m) || (d.top <= m) ||
                                    (d.right >= 640f - m) || (d.bottom >= 640f - m)
                        }

                        val detsNoEdge = detsPx.filter { d ->
                            val margin = if (d.score >= 0.70f) EDGE_MARGIN_HARD_NORM else EDGE_MARGIN_NORM
                            !isNearEdge640(d, marginNorm = margin)
                        }

                        val strong = detsNoEdge.filter { it.score >= 0.15f }
                        if (strong.isEmpty()) {
                            if (isLocked && primaryTrackId >= 0L && (stableDet640 != null || emaDet640 != null)) {
                                lostFrames += 1
                                if (lostFrames <= EMPTY_HOLD_FRAMES) {
                                    renderLockedHoldFrame(lb, vw, vh)
                                    cleanupOcrTracks(System.currentTimeMillis())
                                    return@post
                                }
                            }
                            resetTrack()
                            cleanupOcrTracks(System.currentTimeMillis())
                            overlayView.setDetections(emptyList())
                            return@post
                        }

                        val plateLike = ArrayList<Detection>(strong.size)
                        for (d in strong) {
                            val w = (d.right - d.left).coerceAtLeast(1f)
                            val h = (d.bottom - d.top).coerceAtLeast(1f)
                            val ar = w / h
                            val hNorm = h / 640f
                            val areaNorm = (w * h) / (640f * 640f)

                            val isTiny = areaNorm < 0.0012f || hNorm < 0.020f
                            val isSmall = areaNorm < 0.0040f
                            val isHuge = areaNorm > 0.025f || hNorm > 0.120f

                            val arMin = when {
                                isHuge -> 1.15f
                                isTiny -> 1.35f
                                else -> 1.50f
                            }
                            if (ar < arMin || ar > 7.2f) continue

                            if (hNorm < 0.012f || areaNorm < 0.00018f) continue
                            if (hNorm > 0.55f || areaNorm > 0.60f) continue

                            val scoreMin = when {
                                isHuge -> 0.30f
                                isTiny -> 0.26f
                                isSmall -> 0.34f
                                else -> 0.42f
                            }
                            if (d.score < scoreMin) continue

                            val ps = plateScorePx(d)
                            val thr = when {
                                isHuge -> 0.50f
                                isTiny -> 0.42f
                                isSmall -> 0.52f
                                else -> 0.55f
                            }
                            if (ps < thr) continue

                            if (isHuge) {
                                if (d.score < 0.38f || ps < 0.55f) continue
                            }

                            plateLike.add(d)
                        }

                        if (plateLike.isEmpty()) {
                            if (isLocked && primaryTrackId >= 0L && (stableDet640 != null || emaDet640 != null)) {
                                lostFrames += 1
                                if (lostFrames <= EMPTY_HOLD_FRAMES) {
                                    renderLockedHoldFrame(lb, vw, vh)
                                    cleanupOcrTracks(System.currentTimeMillis())
                                    return@post
                                }
                            }
                            resetTrack()
                            cleanupOcrTracks(System.currentTimeMillis())
                            overlayView.setDetections(emptyList())
                            return@post
                        }

// ===== Anchor START: bestRaw640_soft_follow =====
                        val preTrackNowMs = System.currentTimeMillis()
                        val preTrackedPlateLike: List<Pair<Long, Detection>> =
                            assignStableTrackIds(plateLike, preTrackNowMs)

                        val bestRaw640: Detection? = if (!isLocked) {
                            pickBest(plateLike, stableDet640)
                        } else {
                            val prev = stableDet640
                            if (prev == null) {
                                isLocked = false
                                primaryTrackId = -1L
                                lostFrames = 0
                                pickBest(plateLike, null)
                            } else {
                                val trackedPrimary: Detection? =
                                    if (primaryTrackId >= 0L) {
                                        preTrackedPlateLike.firstOrNull { pair ->
                                            pair.first == primaryTrackId
                                        }?.second
                                    } else {
                                        null
                                    }

                                val wPrev = (prev.right - prev.left).coerceAtLeast(1f)
                                val hPrev = (prev.bottom - prev.top).coerceAtLeast(1f)
                                val areaNormPrev = (wPrev * hPrev) / (640f * 640f)

                                val iouMin = when {
                                    areaNormPrev < 0.003f -> 0.18f
                                    areaNormPrev < 0.010f -> 0.25f
                                    else -> 0.32f
                                }

                                if (trackedPrimary != null) {
                                    val iouVal = iou(trackedPrimary, prev)
                                    val distVal = centerDistanceNorm640(trackedPrimary, prev)

                                    val strongOk = (
                                            iouVal >= iouMin &&
                                                    plateScorePx(trackedPrimary) >= 0.52f
                                            )

                                    val weakOk = (
                                            (iouVal >= (iouMin * 0.45f) || distVal <= 0.15f) &&
                                                    plateScorePx(trackedPrimary) >= 0.38f
                                            )

                                    when {
                                        strongOk -> {
                                            lostFrames = 0
                                            trackedPrimary
                                        }

                                        weakOk -> {
                                            lostFrames += 1
                                            trackedPrimary
                                        }

                                        else -> {
                                            lostFrames += 1
                                            if (lostFrames > LOST_FRAMES_TOLERANCE) {
                                                resetTrack()
                                                cleanupOcrTracks(System.currentTimeMillis())
                                                overlayView.setDetections(emptyList())
                                                return@post
                                            }

                                            trackedPrimary ?: prev
                                        }
                                    }
                                } else {
                                    // primary track temporarily missing:
                                    // hold previous box instead of letting another track steal ownership.
                                    lostFrames += 1
                                    if (lostFrames > LOST_FRAMES_TOLERANCE) {
                                        resetTrack()
                                        cleanupOcrTracks(System.currentTimeMillis())
                                        overlayView.setDetections(emptyList())
                                        return@post
                                    }
                                    prev
                                }
                            }
                        }
// ===== Anchor END: bestRaw640_soft_follow =====

                        if (bestRaw640 == null) {
                            resetTrack()
                            cleanupOcrTracks(System.currentTimeMillis())
                            overlayView.setDetections(emptyList())
                            return@post
                        }

                        val bestRawTrackId: Long =
                            when {
                                isLocked && primaryTrackId >= 0L -> primaryTrackId
                                else -> preTrackedPlateLike.firstOrNull { pair ->
                                    pair.second == bestRaw640
                                }?.first ?: -1L
                            }

                        val prevStable = stableDet640
                        val closeEnough = if (prevStable == null) {
                            false
                        } else {
                            iou(bestRaw640, prevStable) >= 0.20f
                        }

                        stableFrames = if (closeEnough) stableFrames + 1 else 1
                        stableDet640 = bestRaw640

                        if (!isLocked && stableFrames >= STABLE_FRAMES_REQUIRED) {
                            isLocked = true
                            if (bestRawTrackId >= 0L) {
                                primaryTrackId = bestRawTrackId
                            }
                            lostFrames = 0
                        } else if (isLocked && primaryTrackId < 0L && bestRawTrackId >= 0L) {
                            primaryTrackId = bestRawTrackId
                            lostFrames = 0
                        }

// ===== Anchor START: ema_update_alpha_beta =====
                        val nowMsForSmooth = System.currentTimeMillis()
                        emaDet640 = smoothBox640(bestRaw640, nowMsForSmooth)
                        val final640 = emaDet640!!

                        if (isLocked && plateEvidence <= PLATE_EVIDENCE_UNLOCK_TH) {
                            resetTrack()
                            cleanupOcrTracks(System.currentTimeMillis())
                            overlayView.setDetections(emptyList())
                            return@post
                        }

                        val primaryDisplayTrackId: Long = when {
                            isLocked && primaryTrackId >= 0L -> primaryTrackId
                            bestRawTrackId >= 0L -> bestRawTrackId
                            else -> -1L
                        }

                        if (primaryDisplayTrackId < 0L) {
                            resetTrack()
                            cleanupOcrTracks(System.currentTimeMillis())
                            overlayView.setDetections(emptyList())
                            return@post
                        }

                        val displayTracked: List<Pair<Long, Detection>> =
                            if (isLocked && primaryDisplayTrackId >= 0L) {
                                listOf(primaryDisplayTrackId to final640)
                            } else {
                                val temp = ArrayList<Pair<Long, Detection>>(5)
                                temp.add(primaryDisplayTrackId to final640)

                                val others = preTrackedPlateLike
                                    .asSequence()
                                    .filter { it.first != primaryDisplayTrackId }
                                    .sortedByDescending { it.second.score }
                                    .take(4)
                                    .toList()

                                temp.addAll(others)
                                temp
                            }

                        val nowMs = System.currentTimeMillis()
                        val outList = ArrayList<Detection>(displayTracked.size)
                        for ((trackId, d0) in displayTracked) {
                            outList.add(
                                buildOverlayDetectionForTrack(
                                    trackId = trackId,
                                    det640 = d0,
                                    lb = lb,
                                    viewW = vw,
                                    viewH = vh,
                                    nowMs = nowMs
                                )
                            )
                        }

                        overlayView.setDetections(outList)

                        val sortedForOcr = displayTracked
                            .sortedWith(
                                compareByDescending<Pair<Long, Detection>> { pair ->
                                    pair.first == primaryTrackId
                                }.thenByDescending { pair ->
                                    pair.second.score
                                }
                            )
                            .take(MAX_OCR_PER_FRAME)

                        var ocrStarted = 0
                        for ((trackId, d0) in sortedForOcr) {
                            if (ocrStarted >= MAX_OCR_PER_FRAME) break
                            if (trackId < 0L) continue

                            val wO = (d0.right - d0.left).coerceAtLeast(1f)
                            val hO = (d0.bottom - d0.top).coerceAtLeast(1f)
                            val arO = wO / hO
                            val hNO = hO / 640f
                            val areaNO = (wO * hO) / (640f * 640f)

                            val OCR_AR_MIN = 1.20f
                            val OCR_HN_MIN = 0.014f
                            val OCR_AREA_MIN = 0.00035f
                            val passOcrGate = (arO >= OCR_AR_MIN) && (hNO >= OCR_HN_MIN) && (areaNO >= OCR_AREA_MIN)
                            if (!passOcrGate) continue

                            val st = ocrTracks.getOrPut(trackId) { OcrTrackState() }
                            st.lastSeenMs = nowMs

                            val ocrDet640 = forcePlateAspect(d0, 2.6f)
                            val ocrSrcPx = det640ToSrcPx(ocrDet640, lb)

                            val roiSrc = cropFromSrcBitmap(bmp, ocrSrcPx) ?: continue

                            val hitPreview: Bitmap? = try {
                                buildHitPreviewWithBox(bmp, ocrSrcPx)
                            } catch (_: Throwable) {
                                null
                            }

                            try {
                                st.pendingFullJpeg = compressFullFrameJpegSmall(bmp, maxW = 1280, quality = 78)
                                st.pendingBoxNorm = boxToNormRectF(bmp.width, bmp.height, ocrSrcPx)
                            } catch (_: Throwable) {
                                st.pendingFullJpeg = null
                                st.pendingBoxNorm = null
                            }

                            val roiForOcr = ensureMinOcrHeight(roiSrc)
                            val rectified = rectifyPlateRoiForOcr(roiForOcr)
                            val finalRoi = rectified ?: roiForOcr

                            if (runOcrForTrackIfNeeded(finalRoi, trackId, st, hitPreview)) {
                                ocrStarted++
                            }
                        }

                        cleanupOcrTracks(nowMs)
// ===== Anchor END: ema_update_alpha_beta =====
                    }
                } catch (t: Throwable) {
                    Log.e("CAM", "analyze error", t)
                } finally {
                    imageProxy.close()
                }
            }

            val selector = CameraSelector.DEFAULT_BACK_CAMERA
            cp.unbindAll()
            boundCamera = cp.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
        }, ContextCompat.getMainExecutor(appContext))
    }

    // ===== Anchor START: resetTrack =====
    private fun resetTrack() {
        stableDet640 = null
        stableFrames = 0
        emaDet640 = null

        // reset predictive smoother state
        alphaBetaState = null

        isLocked = false
        lostFrames = 0
        plateEvidence = -6

        // reset locked ownership
        primaryTrackId = -1L
    }
    // ===== Anchor END: resetTrack =====

    private fun cleanupOcrTracks(nowMs: Long) {
        val it = ocrTracks.entries.iterator()
        while (it.hasNext()) {
            val e = it.next()
            val st = e.value
            val expired = (nowMs - st.lastSeenMs) > TRACK_EXPIRE_MS
            if (expired && !st.busy.get()) {
                it.remove()
            }
        }
    }

    // ===== Anchor START: runOcrForTrackIfNeeded =====
    private fun runOcrForTrackIfNeeded(
        roi: Bitmap,
        trackKey: Long,
        st: OcrTrackState,
        hitPreview: Bitmap?
    ): Boolean {
        val now = System.currentTimeMillis()
        val isPrimary = (trackKey == primaryTrackId)

        // Primary fast-lane:
        // - shorter cooldown after good text
        // - shorter OCR interval
        val cooldownAfterGoodMs = if (isPrimary) 450L else 1200L
        val ocrIntervalMs = if (isPrimary) 55L else OCR_INTERVAL_MS

        val cur0 = ocrTracks[trackKey]
        if (cur0 != null && !cur0.lastGoodText.isNullOrBlank()) {
            if (now - cur0.lastGoodTextMs < cooldownAfterGoodMs) {
                return false
            }
        }

        if (now - st.lastOcrMs < ocrIntervalMs) return false
        if (!st.busy.compareAndSet(false, true)) return false
        st.lastOcrMs = now

        ocrExecutor.execute {
            try {
                val roiForOcr = ensureMinOcrHeight(roi)
                val raw = ocrRec.recognize(roiForOcr)
                val text = normalizePlateText(raw)

                val alnumCount = text.count { it.isLetterOrDigit() }
                val okWeak = alnumCount >= 2
                val okStrong = okWeak && text.length >= 4 && isLikelyPlateText(text)

                previewView.post {
                    val cur = ocrTracks[trackKey]
                    if (cur == null) {
                        st.busy.set(false)
                        return@post
                    }

                    if (okWeak) {
                        if (cur.stableText == text) {
                            cur.stableCount++
                        } else {
                            cur.stableText = text
                            cur.stableCount = 1
                        }
                    } else {
                        cur.stableCount = 0
                    }

                    val requiredStable = if (trackKey == primaryTrackId) 2 else OCR_STABLE_REQUIRED
                    val finalText = if (cur.stableCount >= requiredStable) cur.stableText else null
                    val now2 = System.currentTimeMillis()

                    // pre-lock can accumulate stableCount already.
                    // emit still requires locked, but once locked the primary can emit faster.
                    val canEmitByLock = isLocked

                    if (okStrong && !finalText.isNullOrBlank()) {
                        // Keep recent good text hot so overlay can show it sooner after lock.
                        cur.lastGoodText = finalText
                        cur.lastGoodTextMs = now2
                    }

                    if (okStrong && canEmitByLock && !finalText.isNullOrBlank()) {
                        val valid = PlateFormatValidator.isValid(finalText)

                        Log.d(
                            "EMIT",
                            "try plate=$finalText valid=$valid preview=${hitPreview != null} track=$trackKey primary=${trackKey == primaryTrackId} raw='$raw' norm='$text' stableCount=${cur.stableCount} locked=$isLocked"
                        )

                        if (valid) {
                            val lastPlate = cur.lastEmittedPlate
                            val lastMs = cur.lastEmittedMs
                            val emitCooldownMs = if (trackKey == primaryTrackId) 1800L else EMIT_COOLDOWN_MS

                            if (lastPlate == finalText && (now2 - lastMs) < emitCooldownMs) {
                                Log.d(
                                    "EMIT",
                                    "EMIT_SUPPRESS_COOLDOWN plate=$finalText track=$trackKey dt=${now2 - lastMs}ms primary=${trackKey == primaryTrackId}"
                                )
                            } else {
                                val boxNorm: RectF? = cur.pendingBoxNorm

                                val fullPath: String? = try {
                                    val jpg = cur.pendingFullJpeg
                                    val box = cur.pendingBoxNorm
                                    if (jpg != null && box != null) {
                                        saveHitFullFrameJpegWithBox(jpg, box)
                                    } else {
                                        null
                                    }
                                } catch (_: Throwable) {
                                    null
                                } finally {
                                    cur.pendingFullJpeg = null
                                    cur.pendingBoxNorm = null
                                }

                                cur.lastEmittedPlate = finalText
                                cur.lastEmittedMs = now2

                                onStablePlateCandidate?.invoke(
                                    StablePlateCandidate(
                                        plate = finalText,
                                        preview = hitPreview,
                                        fullFrameJpegPath = fullPath,
                                        plateBoxNorm = boxNorm
                                    )
                                )

                                Log.d(
                                    "EMIT",
                                    "EMIT_OK plate=$finalText track=$trackKey primary=${trackKey == primaryTrackId} fullPath=${!fullPath.isNullOrBlank()}"
                                )
                            }
                        } else {
                            Log.d("EMIT", "EMIT_BLOCKED_BY_VALIDATOR plate=$finalText track=$trackKey")
                        }
                    }

                    Log.d(
                        "OCRDBG",
                        "track=$trackKey primary=${trackKey == primaryTrackId} raw='$raw' norm='$text' okWeak=$okWeak okStrong=$okStrong stableCount=${cur.stableCount} requiredStable=$requiredStable locked=$isLocked roi=${roi.width}x${roi.height}"
                    )

                    st.busy.set(false)
                }
            } catch (e: Exception) {
                Log.e("OCR", "ONNX OCR fail track=$trackKey", e)
                previewView.post { st.busy.set(false) }
            }
        }

        return true
    }
    // ===== Anchor END: runOcrForTrackIfNeeded =====

    // ---------- Utils ----------
    private fun imageProxyToBitmap(image: ImageProxy): Bitmap {
        val full = Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
        yuvToRgb.yuvToRgb(image, full)

        val cr = image.cropRect
        val safeLeft = cr.left.coerceIn(0, full.width - 1)
        val safeTop = cr.top.coerceIn(0, full.height - 1)
        val safeRight = cr.right.coerceIn(safeLeft + 1, full.width)
        val safeBottom = cr.bottom.coerceIn(safeTop + 1, full.height)

        val cropped = try {
            Bitmap.createBitmap(full, safeLeft, safeTop, safeRight - safeLeft, safeBottom - safeTop)
        } catch (_: Throwable) {
            full
        }

        val rot = image.imageInfo.rotationDegrees
        if (rot == 0) return cropped

        val m = Matrix().apply { postRotate(rot.toFloat()) }
        return Bitmap.createBitmap(cropped, 0, 0, cropped.width, cropped.height, m, true)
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
}