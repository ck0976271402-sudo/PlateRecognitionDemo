package com.example.platerecognitiondemo.data

import androidx.room.Entity
import androidx.room.Index
import androidx.room.PrimaryKey

@Entity(
    tableName = "scan_logs",
    indices = [
        Index(value = ["plate"], name = "index_scan_logs_plate"),
        Index(value = ["detectedAtEpochMs"], name = "index_scan_logs_time")
    ]
)
data class ScanLogEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0L,

    val plate: String,                    // stable plate
    val detectedAtEpochMs: Long,

    val isHit: Boolean,

    val modeText: String? = null,         // "AUTO" / "PIN"
    val placeName: String? = null,

    val lat: Double? = null,
    val lng: Double? = null,
    val address: String? = null,

    val fullFrameJpegPath: String? = null,
    val plateBoxNormText: String? = null, // "l,t,r,b" normalized

    // minimal target header fields for quick list rendering
    val company2: String? = null,
    val company: String? = null
)