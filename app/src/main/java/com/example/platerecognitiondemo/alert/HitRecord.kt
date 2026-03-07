package com.example.platerecognitiondemo.alert

import android.graphics.Bitmap
import android.graphics.RectF

data class HitRecord(
    val plate: String,
    val hitAtEpochMs: Long,
    val modeText: String,        // "AUTO" or "PIN"
    val placeName: String?,      // PIN name
    val lat: Double?,
    val lng: Double?,
    val address: String?,

    // snapshot
    val fullFrameJpegPath: String?,
    val previewBitmap: Bitmap?,

    // NEW: plate box (normalized) aligned to fullFrameJpegPath image
    // RectF(left, top, right, bottom) all in [0..1]
    val plateBoxNorm: RectF?,

    // ---- DBF target fields for UI ----
    val company2: String?,   // 圖1左上「寶果」
    val company: String?,    // 圖1「#ABDC245」(已去空白)
    val grade: String?,      // 等級
    val carType: String?,
    val carColor: String?,
    val carAge: String?,
    val addr1: String?,
    val tel2: String?,
    val oth2: String?,       // 主保2
    val oth3: String?,       // 主保3
    val dateText: String?,   // 建檔日期
    val chgDateText: String? // 異動日期
)