package com.example.platerecognitiondemo.repo

import android.content.Context
import android.net.Uri
import com.example.platerecognitiondemo.PlateFormatValidator
import com.example.platerecognitiondemo.data.AppDatabase
import com.example.platerecognitiondemo.data.TargetEntity
import com.example.platerecognitiondemo.data.UpdateLogEntity
import com.example.platerecognitiondemo.importer.DbfParser
import kotlinx.coroutines.flow.Flow
import java.time.ZoneId

class TargetRepository(private val context: Context) {

    private val db = AppDatabase.get(context)
    private val targetDao = db.targetDao()
    private val logDao = db.updateLogDao()

    fun latestLogFlow(): Flow<UpdateLogEntity?> = logDao.latestFlow()
    fun recentLogsFlow(): Flow<List<UpdateLogEntity>> = logDao.recentFlow()

    suspend fun importDbfFromUri(uri: Uri) {
        val startedAt = System.currentTimeMillis()

        try {
            val cr = context.contentResolver
            cr.openInputStream(uri).use { ins ->
                if (ins == null) throw IllegalStateException("openInputStream returned null")

                val rows = DbfParser.parseTargetRowsFromDbf(ins, plateFieldName = "CARNO")

                // derive source date (best effort): use first non-null dateText if parseable not required; keep old behavior fallback
                val sourceEpochMs = startedAt

                val now = System.currentTimeMillis()

                val entities = rows
                    .asSequence()
                    .map { r ->
                        val plate = r.plate.trim().uppercase()
                        plate to r
                    }
                    .filter { (plate, _) -> plate.isNotBlank() }
                    .filter { (plate, _) -> PlateFormatValidator.isValid(plate) }
                    .distinctBy { (plate, _) -> plate }
                    .map { (plate, r) ->
                        TargetEntity(
                            plate = plate,
                            sourceUpdatedEpochMs = sourceEpochMs,
                            importedAtEpochMs = now,

                            no = r.no,
                            carType = r.carType,
                            carColor = r.carColor,
                            carAge = r.carAge,

                            dateText = r.dateText,
                            chgDateText = r.chgDateText,
                            chgRec = r.chgRec,
                            man = r.man,

                            oth1 = r.oth1,
                            addr1 = r.addr1,
                            tel1 = r.tel1,

                            oth2 = r.oth2,
                            addr2 = r.addr2,
                            tel2 = r.tel2,

                            oth3 = r.oth3,
                            addr3 = r.addr3,
                            tel3 = r.tel3,

                            oth4 = r.oth4,
                            addr4 = r.addr4,
                            tel4 = r.tel4,

                            company2 = r.company2,
                            company = r.company,

                            accNo = r.accNo,
                            grade = r.grade,
                            compMan = r.compMan,
                            caseNo = r.caseNo,
                            bnkData = r.bnkData
                        )
                    }
                    .toList()

                targetDao.clearAll()
                if (entities.isNotEmpty()) {
                    targetDao.upsertAll(entities)
                }

                val finishedAt = System.currentTimeMillis()
                logDao.insert(
                    UpdateLogEntity(
                        startedAtEpochMs = startedAt,
                        finishedAtEpochMs = finishedAt,
                        sourceDateText = null,
                        recordCountInFile = rows.size,
                        storedCount = entities.size,
                        status = "SUCCESS",
                        message = null
                    )
                )
            }
        } catch (t: Throwable) {
            val finishedAt = System.currentTimeMillis()
            logDao.insert(
                UpdateLogEntity(
                    startedAtEpochMs = startedAt,
                    finishedAtEpochMs = finishedAt,
                    sourceDateText = null,
                    recordCountInFile = 0,
                    storedCount = 0,
                    status = "FAIL",
                    message = t.message ?: t.javaClass.simpleName
                )
            )
            throw t
        }
    }
}