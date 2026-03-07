package com.example.platerecognitiondemo.data

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase

@Database(
    entities = [
        TargetEntity::class,
        UpdateLogEntity::class,
        ScanLogEntity::class
    ],
    version = 3,
    exportSchema = false
)
abstract class AppDatabase : RoomDatabase() {

    abstract fun targetDao(): TargetDao
    abstract fun updateLogDao(): UpdateLogDao
    abstract fun scanLogDao(): ScanLogDao

    companion object {
        @Volatile private var INSTANCE: AppDatabase? = null

        private val MIGRATION_1_2 = object : Migration(1, 2) {
            override fun migrate(db: SupportSQLiteDatabase) {
                // Add nullable columns (no default needed)
                db.execSQL("ALTER TABLE targets ADD COLUMN `no` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `carType` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `carColor` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `carAge` TEXT")

                db.execSQL("ALTER TABLE targets ADD COLUMN `dateText` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `chgDateText` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `chgRec` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `man` TEXT")

                db.execSQL("ALTER TABLE targets ADD COLUMN `oth1` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `addr1` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `tel1` TEXT")

                db.execSQL("ALTER TABLE targets ADD COLUMN `oth2` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `addr2` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `tel2` TEXT")

                db.execSQL("ALTER TABLE targets ADD COLUMN `oth3` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `addr3` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `tel3` TEXT")

                db.execSQL("ALTER TABLE targets ADD COLUMN `oth4` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `addr4` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `tel4` TEXT")

                db.execSQL("ALTER TABLE targets ADD COLUMN `company2` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `company` TEXT")

                db.execSQL("ALTER TABLE targets ADD COLUMN `accNo` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `grade` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `compMan` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `caseNo` TEXT")
                db.execSQL("ALTER TABLE targets ADD COLUMN `bnkData` TEXT")
            }
        }

        private val MIGRATION_2_3 = object : Migration(2, 3) {
            override fun migrate(db: SupportSQLiteDatabase) {
                db.execSQL(
                    """
                    CREATE TABLE IF NOT EXISTS `scan_logs` (
                        `id` INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
                        `plate` TEXT NOT NULL,
                        `detectedAtEpochMs` INTEGER NOT NULL,
                        `isHit` INTEGER NOT NULL,
                        `modeText` TEXT,
                        `placeName` TEXT,
                        `lat` REAL,
                        `lng` REAL,
                        `address` TEXT,
                        `fullFrameJpegPath` TEXT,
                        `plateBoxNormText` TEXT,
                        `company2` TEXT,
                        `company` TEXT
                    )
                    """.trimIndent()
                )
                db.execSQL("CREATE INDEX IF NOT EXISTS `index_scan_logs_plate` ON `scan_logs` (`plate`)")
                db.execSQL("CREATE INDEX IF NOT EXISTS `index_scan_logs_time` ON `scan_logs` (`detectedAtEpochMs`)")
            }
        }

        fun get(context: Context): AppDatabase {
            return INSTANCE ?: synchronized(this) {
                INSTANCE ?: Room.databaseBuilder(
                    context.applicationContext,
                    AppDatabase::class.java,
                    "plate_demo.db"
                )
                    .addMigrations(MIGRATION_1_2, MIGRATION_2_3)
                    .build()
                    .also { INSTANCE = it }
            }
        }
    }
}