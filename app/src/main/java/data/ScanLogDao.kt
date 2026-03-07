package com.example.platerecognitiondemo.data

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface ScanLogDao {

    @Insert
    suspend fun insert(item: ScanLogEntity)

    @Query("SELECT * FROM scan_logs ORDER BY detectedAtEpochMs DESC LIMIT :limit")
    fun recentFlow(limit: Int = 200): Flow<List<ScanLogEntity>>

    @Query("SELECT * FROM scan_logs WHERE id = :id LIMIT 1")
    suspend fun getById(id: Long): ScanLogEntity?

    @Query("DELETE FROM scan_logs")
    suspend fun clearAll()
}