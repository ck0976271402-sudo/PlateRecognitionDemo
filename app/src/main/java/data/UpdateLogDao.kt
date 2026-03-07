package com.example.platerecognitiondemo.data

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface UpdateLogDao {

    @Insert
    suspend fun insert(log: UpdateLogEntity)

    @Query("SELECT * FROM update_logs ORDER BY finishedAtEpochMs DESC LIMIT 1")
    fun latestFlow(): Flow<UpdateLogEntity?>

    @Query("SELECT * FROM update_logs ORDER BY finishedAtEpochMs DESC LIMIT 50")
    fun recentFlow(): Flow<List<UpdateLogEntity>>
}