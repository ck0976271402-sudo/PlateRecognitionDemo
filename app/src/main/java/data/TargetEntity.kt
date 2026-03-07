package com.example.platerecognitiondemo.data

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "targets")
data class TargetEntity(
    @PrimaryKey val plate: String,           // normalized with '-'
    val sourceUpdatedEpochMs: Long,          // from DBF date or import time
    val importedAtEpochMs: Long,             // when saved on device

    // ---- DBF fields (v2) ----
    val no: String? = null,
    val carType: String? = null,
    val carColor: String? = null,
    val carAge: String? = null,

    val dateText: String? = null,
    val chgDateText: String? = null,
    val chgRec: String? = null,

    val man: String? = null,

    val oth1: String? = null,
    val addr1: String? = null,
    val tel1: String? = null,

    val oth2: String? = null,
    val addr2: String? = null,
    val tel2: String? = null,

    val oth3: String? = null,
    val addr3: String? = null,
    val tel3: String? = null,

    val oth4: String? = null,
    val addr4: String? = null,
    val tel4: String? = null,

    val company2: String? = null,   // "寶果" 對應欄位
    val company: String? = null,    // "#ABDC245" 對應欄位（顯示前去空白）

    val accNo: String? = null,
    val grade: String? = null,
    val compMan: String? = null,
    val caseNo: String? = null,
    val bnkData: String? = null
)