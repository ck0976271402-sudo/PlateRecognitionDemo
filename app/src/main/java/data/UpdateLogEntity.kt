package com.example.platerecognitiondemo.data

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "update_logs")
data class UpdateLogEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0L,
    val startedAtEpochMs: Long,
    val finishedAtEpochMs: Long,
    val sourceDateText: String?,     // e.g. "2025-04-09" from DBF header
    val recordCountInFile: Int,      // DBF header recordCount
    val storedCount: Int,            // valid plates stored
    val status: String,              // "SUCCESS" / "FAIL"
    val message: String?             // error detail if fail
)