package com.example.platerecognitiondemo.data

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query

@Dao
interface TargetDao {

    @Query("DELETE FROM targets")
    suspend fun clearAll()

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertAll(items: List<TargetEntity>)

    @Query("SELECT COUNT(*) FROM targets")
    suspend fun countAll(): Int

    @Query("SELECT EXISTS(SELECT 1 FROM targets WHERE plate = :plate LIMIT 1)")
    suspend fun exists(plate: String): Boolean

    @Query("SELECT * FROM targets WHERE plate = :plate LIMIT 1")
    suspend fun getByPlate(plate: String): TargetEntity?
}