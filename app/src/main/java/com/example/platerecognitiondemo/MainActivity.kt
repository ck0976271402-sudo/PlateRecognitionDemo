package com.example.platerecognitiondemo

import android.util.Size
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
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class MainActivity : ComponentActivity() {

    private lateinit var ocrRec: OcrPpOcrV4RecOnnx

    /**
     * 單執行緒：避免 ORT/PP-OCR 同時跑造成抖動與資源競爭
     */
    private val ocrExecutor = Executors.newSingleThreadExecutor()

    // ---------- Multi-box OCR state (per box) ----------
    private data class OcrTrackState(
        val busy: AtomicBoolean = AtomicBoolean(false),
        var lastOcrMs: Long = 0L,

        var stableText: String? = null,
        var stableCount: Int = 0,

        var lastGoodText: String? = null,
        var lastGoodTextMs: Long = 0L,

        var lastSeenMs: Long = 0L
    )

    private val ocrTracks = ConcurrentHashMap<Long, OcrTrackState>()

    // ---------- Stable IoU tracker (for per-box OCR identity) ----------
    private data class TrackBox(
        val id: Long,
        var det640: Detection,
        var lastSeenMs: Long
    )

    // NOTE: accessed only inside runOnUiThread analyzer block
    private val boxTracks = LinkedHashMap<Long, TrackBox>()
    private var nextBoxTrackId: Long = 1L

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

    // ---------- UI ----------
    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView

    // ---------- Camera Control ----------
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

            val rgba = org.opencv.core.Mat()
            org.opencv.android.Utils.bitmapToMat(bmp, rgba)
            if (rgba.empty()) return null

            val gray = org.opencv.core.Mat()
            org.opencv.imgproc.Imgproc.cvtColor(rgba, gray, org.opencv.imgproc.Imgproc.COLOR_RGBA2GRAY)

            // Normalize a bit to reduce exposure variance
            val blur = org.opencv.core.Mat()
            org.opencv.imgproc.Imgproc.GaussianBlur(gray, blur, org.opencv.core.Size(3.0, 3.0), 0.0)

            // Use horizontal gradient (Sobel X): text strokes create strong vertical edges
            val gradX = org.opencv.core.Mat()
            org.opencv.imgproc.Imgproc.Sobel(
                blur,
                gradX,
                org.opencv.core.CvType.CV_16S,
                1,
                0,
                3
            )
            val absGradX = org.opencv.core.Mat()
            org.opencv.core.Core.convertScaleAbs(gradX, absGradX)

            val h = absGradX.rows()
            val w = absGradX.cols()
            if (h <= 1 || w <= 1) return null

            // Row energy = sum(|gradX|) per row (use reduce for speed)
            val rowSum = org.opencv.core.Mat()
            org.opencv.core.Core.reduce(absGradX, rowSum, 1, org.opencv.core.Core.REDUCE_SUM, org.opencv.core.CvType.CV_32F)

            // Extract to float array
            val energies = FloatArray(h)
            rowSum.get(0, 0, energies)

            // Smooth with moving average (window ~ 5% of height, odd)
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

            // Compute mean/std to set threshold
            var mean = 0.0
            for (v in sm) mean += v.toDouble()
            mean /= h.toDouble()

            var varSum = 0.0
            for (v in sm) {
                val dv = v.toDouble() - mean
                varSum += dv * dv
            }
            val std = kotlin.math.sqrt(varSum / h.toDouble()).coerceAtLeast(1e-6)

            // Threshold: mean + k*std (k tuned for text band separation)
            val thr = (mean + 0.7 * std).toFloat()

            // Find best contiguous band above threshold (prefer wider band)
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

            // Band sanity: must be a reasonable portion of height
            if (bestStart < 0 || bestEnd < 0) return null
            val bandH = bestEnd - bestStart + 1
            if (bandH < (h * 0.25f).toInt()) return null
            if (bandH > (h * 0.95f).toInt()) return null

            // Expand a bit to keep full glyph strokes
            val pad = (h * 0.08f).toInt().coerceIn(6, h / 4)
            val y0 = (bestStart - pad).coerceAtLeast(0)
            val y1 = (bestEnd + pad).coerceAtMost(h - 1)
            val outH = (y1 - y0 + 1).coerceAtLeast(1)

            // Crop bitmap
            val tightened = Bitmap.createBitmap(bmp, 0, y0, bmp.width, outH)
            return tightened
        } catch (_: Throwable) {
            return null
        }
    }

    // ===== OpenCV ROI rectify (minAreaRect + perspective warp) =====
// ===== OpenCV ROI rectify (minAreaRect + perspective warp) =====
    private fun rectifyPlateRoiForOcr(srcRoi: Bitmap): Bitmap? {
        try {
            if (srcRoi.width < 80 || srcRoi.height < 40) return null

            val rgba = org.opencv.core.Mat()
            org.opencv.android.Utils.bitmapToMat(srcRoi, rgba)
            if (rgba.empty()) return null

            val gray = org.opencv.core.Mat()
            org.opencv.imgproc.Imgproc.cvtColor(rgba, gray, org.opencv.imgproc.Imgproc.COLOR_RGBA2GRAY)

            val blur = org.opencv.core.Mat()
            org.opencv.imgproc.Imgproc.GaussianBlur(gray, blur, org.opencv.core.Size(5.0, 5.0), 0.0)

            val edges = org.opencv.core.Mat()
            org.opencv.imgproc.Imgproc.Canny(blur, edges, 60.0, 160.0)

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

            val imgArea = (srcRoi.width.toDouble() * srcRoi.height.toDouble()).coerceAtLeast(1.0)
            var bestRect: org.opencv.core.RotatedRect? = null
            var bestScore = 0.0

            for (c in contours) {
                val area = org.opencv.imgproc.Imgproc.contourArea(c)
                if (area < imgArea * 0.02) continue

                val c2f = org.opencv.core.MatOfPoint2f(*c.toArray())
                val rr = org.opencv.imgproc.Imgproc.minAreaRect(c2f)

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

            val pts = arrayOf(
                org.opencv.core.Point(),
                org.opencv.core.Point(),
                org.opencv.core.Point(),
                org.opencv.core.Point()
            )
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

            val outBmp = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            org.opencv.android.Utils.matToBitmap(warped, outBmp)

            // 1) Prefer adaptive vertical tighten to keep only text band
            val tightenedAdaptive = tightenTextBandVerticalForOcr(outBmp)
            val tightened1 = if (tightenedAdaptive != null) {
                tightenedAdaptive
            } else {
                // 2) Fallback: your original fixed cut (10%/10%)
                val cutTop = (outBmp.height * 0.10f).toInt().coerceAtMost(outBmp.height / 3)
                val cutBot = (outBmp.height * 0.10f).toInt().coerceAtMost(outBmp.height / 3)
                val y = cutTop
                val h2 = (outBmp.height - cutTop - cutBot).coerceAtLeast(1)
                Bitmap.createBitmap(outBmp, 0, y, outBmp.width, h2)
            }

            // 3) Ensure minimum OCR height for your rec input stability
            return ensureMinOcrHeight(tightened1)
        } catch (t: Throwable) {
            Log.e("OCRRECT", "rectifyPlateRoiForOcr failed", t)
            return null
        }
    }

    private fun orderQuadPoints(pts: Array<org.opencv.core.Point>): Array<org.opencv.core.Point> {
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

    private fun normalizePlateText(raw: String): String {
        val t0 = raw.uppercase()
            .replace(" ", "")
            .replace("\n", "")
            .replace("\r", "")
            .replace("-", "")
            .trim()
            .filter { it in 'A'..'Z' || it in '0'..'9' }

        if (t0.isBlank()) return t0

        val t = if (t0.length == 7 &&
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
        // AAA### -> AAA-###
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
        // normalizePlateText() 可能會插入 '-'（例如 125-LVX / ABC-1234）
        // strong 判斷要以「去除分隔符後」的純字母數字來做
        val tNorm = normalizePlateText(raw)
        val t = tNorm.replace("-", "")

        if (t.length !in 5..8) return false

        val hasLetter = t.any { it in 'A'..'Z' }
        val hasDigit = t.any { it in '0'..'9' }
        if (!hasLetter || !hasDigit) return false

        // 常見台灣格式（去掉 '-' 後）
        val reA = Regex("^[A-Z]{2,3}[0-9]{3,4}$") // AB1234 / ABC1234 / AB123
        val reB = Regex("^[0-9]{3}[A-Z]{3}$")     // 125LVX
        val reC = Regex("^[A-Z0-9]+$")            // fallback：只要是純英數（已移除 '-'）

        return reA.matches(t) || reB.matches(t) || reC.matches(t)
    }
    // ---------- Params / State ----------
    companion object {
        private const val INPUT_SIZE = 640
        private const val EDGE_MARGIN_NORM = 0.02f
        private const val EDGE_MARGIN_HARD_NORM = 0.015f
        private const val STABLE_FRAMES_REQUIRED = 1
        private const val EMA_ALPHA = 0.70f

        private const val KEEP_TEXT_MS = 4000L

        private const val IOU_SWITCH_TH = 0.20f
        private const val CENTER_SWITCH_TH = 0.25f

        private const val SRC_OCR_MIN_W_PX = 72
        private const val SRC_OCR_MIN_H_PX = 22

        private const val OCR_MIN_HEIGHT_PX = 160
        private const val OCR_MAX_HEIGHT_PX = 448
        private const val OCR_MAX_WIDTH_PX = 768

        // Multi-box OCR 控制
        private const val OCR_INTERVAL_MS = 120L
        private const val MAX_OCR_PER_FRAME = 2
        private const val TRACK_EXPIRE_MS = 2500L

        // (保留你原本的 tracking state：框穩定性仍以「主框」為主)
        private var stableDet640: Detection? = null
        private var stableFrames = 0
        private var emaDet640: Detection? = null

        private var isLocked = false
        private var lostFrames = 0
        private const val LOST_FRAMES_TOLERANCE = 8

        // evidence 保留（但 OCR 不再影響框）
        private var plateEvidence = -6
        private const val PLATE_EVIDENCE_MAX = 10
        private const val PLATE_EVIDENCE_UNLOCK_TH = -50

        private const val REQ_CODE = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }

    // ---------- Lifecycle ----------
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        run {
            val ok = org.opencv.android.OpenCVLoader.initDebug()
            Log.d("OPENCV", "initDebug=$ok")
        }

        ocrRec = OcrPpOcrV4RecOnnx(this, assetModelName = "en_PP-OCRv4_rec_sim.onnx")

        setContentView(R.layout.activity_main)
        previewView = findViewById(R.id.previewView)
        overlayView = findViewById(R.id.overlayView)
        overlayView.bringToFront()

        setupCameraGestures()

        yolo = YoloOnnx(this, "best.onnx", INPUT_SIZE)
        yuvToRgb = YuvToRgbConverter(this)

        if (allPermissionsGranted()) startCamera()
        else ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQ_CODE)
    }

    override fun onDestroy() {
        super.onDestroy()
        try { yolo.close() } catch (_: Exception) {}
        try { ocrRec.close() } catch (_: Exception) {}
        ocrExecutor.shutdown()
        cameraExecutor.shutdown()
    }

    private fun setupCameraGestures() {
        scaleGestureDetector = ScaleGestureDetector(this,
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

            val resolutionSelector =
                androidx.camera.core.resolutionselector.ResolutionSelector.Builder()
                    .setAspectRatioStrategy(
                        androidx.camera.core.resolutionselector.AspectRatioStrategy(
                            AspectRatio.RATIO_16_9,
                            androidx.camera.core.resolutionselector.AspectRatioStrategy.FALLBACK_RULE_AUTO
                        )
                    )
                    .setResolutionStrategy(
                        androidx.camera.core.resolutionselector.ResolutionStrategy(
                            Size(2560, 1440),
                            androidx.camera.core.resolutionselector.ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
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
                    Log.d("CAMSIZE", "bmp=${bmp.width}x${bmp.height}")

                    Log.d(
                        "CAMSRC",
                        "proxy=${imageProxy.width}x${imageProxy.height} rotDeg=${imageProxy.imageInfo.rotationDegrees} " +
                                "view=${previewView.width}x${previewView.height} dispRot=${previewView.display.rotation}"
                    )
                    Log.d("CAMSRC", "bmpAfterConvert=${bmp.width}x${bmp.height}")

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
                            resetTrack()
                            cleanupOcrTracks(System.currentTimeMillis())
                            overlayView.setDetections(emptyList())
                            return@runOnUiThread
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
                            resetTrack()
                            cleanupOcrTracks(System.currentTimeMillis())
                            overlayView.setDetections(emptyList())
                            return@runOnUiThread
                        }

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
                                        cleanupOcrTracks(System.currentTimeMillis())
                                        overlayView.setDetections(emptyList())
                                        return@runOnUiThread
                                    }
                                    prev
                                }
                            }
                        }

                        if (bestRaw640 == null) {
                            resetTrack()
                            cleanupOcrTracks(System.currentTimeMillis())
                            overlayView.setDetections(emptyList())
                            return@runOnUiThread
                        }

                        val prevStable = stableDet640
                        val closeEnough = if (prevStable == null) false else (iou(bestRaw640, prevStable) >= 0.20f)
                        stableFrames = if (closeEnough) stableFrames + 1 else 1
                        stableDet640 = bestRaw640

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

                        if (stableFrames >= STABLE_FRAMES_REQUIRED) isLocked = true

                        if (isLocked && plateEvidence <= PLATE_EVIDENCE_UNLOCK_TH) {
                            resetTrack()
                            cleanupOcrTracks(System.currentTimeMillis())
                            overlayView.setDetections(emptyList())
                            return@runOnUiThread
                        }

                        val candidates640 = ArrayList<Detection>(5)
                        candidates640.add(final640)

                        val CENTER_DUP_TH = 0.07f
                        val IOU_DUP_TH = 0.80f

                        candidates640.addAll(
                            plateLike
                                .sortedByDescending { it.score }
                                .filter { d ->
                                    val iouVal = iou(d, final640)
                                    val centerDist = centerDistanceNorm640(d, final640)
                                    !(iouVal >= IOU_DUP_TH || centerDist <= CENTER_DUP_TH)
                                }
                                .take(4)
                        )
                        val nowMs = System.currentTimeMillis()

                        val trackedCands: List<Pair<Long, Detection>> =
                            assignStableTrackIds(candidates640, nowMs)

                        val outList = ArrayList<Detection>(trackedCands.size)

                        for ((trackId, d0) in trackedCands) {
                            val srcPx0 = det640ToSrcPx(d0, lb)
                            val viewNorm0 = srcPxToViewNorm(srcPx0, lb.srcW, lb.srcH, vw, vh)

                            val st = ocrTracks.getOrPut(trackId) { OcrTrackState() }
                            st.lastSeenMs = nowMs

                            val label = when {
                                // 1) 連續命中（weak gate）後的穩定字串
                                (st.stableCount >= 2 && !st.stableText.isNullOrBlank()) -> st.stableText

                                // 2) 曾經 strong 命中：在保留時間內持續顯示，避免遠距離「一閃就掉字」
                                (!st.lastGoodText.isNullOrBlank() && (nowMs - st.lastGoodTextMs) <= KEEP_TEXT_MS) -> st.lastGoodText

                                else -> null
                            }

                            val outText = label ?: "plate"

                            outList.add(
                                Detection(
                                    left = viewNorm0.left,
                                    top = viewNorm0.top,
                                    right = viewNorm0.right,
                                    bottom = viewNorm0.bottom,
                                    score = d0.score,
                                    classId = 0,
                                    text = outText
                                )
                            )
                        }

                        overlayView.setDetections(outList)

                        val sortedForOcr = trackedCands
                            .sortedByDescending { it.second.score }
                            .take(MAX_OCR_PER_FRAME)

                        var ocrStarted = 0
                        for ((trackId, d0) in sortedForOcr) {
                            if (ocrStarted >= MAX_OCR_PER_FRAME) break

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

                            val roiForOcr = ensureMinOcrHeight(roiSrc)
                            val rectified = rectifyPlateRoiForOcr(roiForOcr)
                            val finalRoi = rectified ?: roiForOcr

                            if (runOcrForTrackIfNeeded(finalRoi, trackId, st)) {
                                ocrStarted++
                            }
                        }

                        cleanupOcrTracks(nowMs)
                    }
                } catch (t: Throwable) {
                    Log.e("CAM", "analyze error", t)
                } finally {
                    imageProxy.close()
                }
            }

            val selector = CameraSelector.DEFAULT_BACK_CAMERA
            cameraProvider.unbindAll()
            boundCamera = cameraProvider.bindToLifecycle(this, selector, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun resetTrack() {
        stableDet640 = null
        stableFrames = 0
        emaDet640 = null
        isLocked = false
        lostFrames = 0
        plateEvidence = -6
    }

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

    private fun runOcrForTrackIfNeeded(roi: Bitmap, trackKey: Long, st: OcrTrackState): Boolean {
        val now = System.currentTimeMillis()

        val COOLDOWN_AFTER_GOOD_MS = 1200L
        val cur0 = ocrTracks[trackKey]
        if (cur0 != null && !cur0.lastGoodText.isNullOrBlank()) {
            if (now - cur0.lastGoodTextMs < COOLDOWN_AFTER_GOOD_MS) {
                return false
            }
        }

        if (now - st.lastOcrMs < OCR_INTERVAL_MS) return false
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

                runOnUiThread {
                    val cur = ocrTracks[trackKey]
                    if (cur == null) {
                        st.busy.set(false)
                        return@runOnUiThread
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

                    val finalText = if (cur.stableCount >= 2) cur.stableText else null
                    val now2 = System.currentTimeMillis()
                    if (okStrong && !finalText.isNullOrBlank()) {
                        cur.lastGoodText = finalText
                        cur.lastGoodTextMs = now2
                    }

                    Log.d(
                        "OCRDBG",
                        "track=$trackKey raw='$raw' norm='$text' okWeak=$okWeak okStrong=$okStrong stableCount=${cur.stableCount} roi=${roi.width}x${roi.height}"
                    )

                    st.busy.set(false)
                }
            } catch (e: Exception) {
                Log.e("OCR", "ONNX OCR fail track=$trackKey", e)
                runOnUiThread { st.busy.set(false) }
            }
        }

        return true
    }

    // ---------- Utils ----------
    private fun imageProxyToBitmap(image: androidx.camera.core.ImageProxy): Bitmap {
        // 1) Convert full buffer (in ImageProxy buffer orientation)
        val full = Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
        yuvToRgb.yuvToRgb(image, full)

        // 2) Apply CameraX cropRect (align with what PreviewView shows, usually center-crop)
        //    cropRect is in the buffer coordinate system BEFORE rotation.
        val cr = image.cropRect
        val safeLeft = cr.left.coerceIn(0, full.width - 1)
        val safeTop = cr.top.coerceIn(0, full.height - 1)
        val safeRight = cr.right.coerceIn(safeLeft + 1, full.width)
        val safeBottom = cr.bottom.coerceIn(safeTop + 1, full.height)

        val cropped = try {
            Bitmap.createBitmap(full, safeLeft, safeTop, safeRight - safeLeft, safeBottom - safeTop)
        } catch (_: Throwable) {
            // Fallback: if anything odd happens, keep full buffer
            full
        }

        // 3) Rotate to upright orientation for your downstream (letterbox / mapping)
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