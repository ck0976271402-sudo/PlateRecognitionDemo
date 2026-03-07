package com.example.platerecognitiondemo.importer

import java.io.BufferedInputStream
import java.io.EOFException
import java.io.InputStream
import java.nio.charset.Charset
import java.time.LocalDate
import java.time.YearMonth

object DbfParser {

    data class ParseResult(
        val lastUpdateDate: LocalDate?,
        val recordCount: Int,
        val rawCountRead: Int,
        val plates: List<String>
    )

    data class TargetRow(
        val plate: String,
        val no: String?,
        val carType: String?,
        val carColor: String?,
        val carAge: String?,
        val dateText: String?,
        val chgDateText: String?,
        val chgRec: String?,
        val man: String?,
        val oth1: String?,
        val addr1: String?,
        val tel1: String?,
        val oth2: String?,
        val addr2: String?,
        val tel2: String?,
        val oth3: String?,
        val addr3: String?,
        val tel3: String?,
        val oth4: String?,
        val addr4: String?,
        val tel4: String?,
        val company2: String?,
        val company: String?,
        val accNo: String?,
        val grade: String?,
        val compMan: String?,
        val caseNo: String?,
        val bnkData: String?
    )

    private data class FieldDesc(
        val name: String,
        val type: Char,
        val length: Int,
        val offset: Int // offset from record start (after deleted flag)
    )

    fun parsePlatesFromDbf(
        inputStream: InputStream,
        plateFieldName: String = "CARNO",
        charset: Charset = Charset.forName("MS950")
    ): ParseResult {
        val rows = parseTargetRowsFromDbf(inputStream, plateFieldName, charset)
        return ParseResult(
            lastUpdateDate = rows.firstOrNull()?.let { null }, // keep old signature behavior minimal
            recordCount = rows.size,
            rawCountRead = rows.size,
            plates = rows.map { it.plate }
        )
    }

    /**
     * NEW: parse full target rows from DBF (for showing detail fields).
     */
    fun parseTargetRowsFromDbf(
        inputStream: InputStream,
        plateFieldName: String = "CARNO",
        charset: Charset = Charset.forName("MS950")
    ): List<TargetRow> {
        val bis = BufferedInputStream(inputStream)

        // ---- Header (32 bytes) ----
        val header = ByteArray(32)
        readFully(bis, header)

        val version = u8(header[0])
        if (version != 0x03) {
            throw IllegalArgumentException("Unsupported DBF version: 0x${version.toString(16)}")
        }

        val yyRaw = u8(header[1])
        val mmRaw = u8(header[2])
        val ddRaw = u8(header[3])
        @Suppress("UNUSED_VARIABLE")
        val lastUpdateDate = parseDbfHeaderDate(yyRaw, mmRaw, ddRaw)

        val recordCount = leInt32(header, 4)
        val headerLength = leUInt16(header, 8)
        val recordLength = leUInt16(header, 10)

        if (headerLength < 33 || recordLength < 2) {
            throw IllegalArgumentException("Invalid DBF headerLength=$headerLength recordLength=$recordLength")
        }

        // ---- Field descriptors ----
        val remainingHeader = headerLength - 32
        if (remainingHeader <= 0) throw IllegalArgumentException("Invalid DBF header length")

        val fieldBytes = ByteArray(remainingHeader)
        readFully(bis, fieldBytes)

        val fields = ArrayList<FieldDesc>()
        var pos = 0
        var offset = 0 // after deleted flag
        while (pos + 1 <= fieldBytes.size) {
            val b = fieldBytes[pos]
            if (b == 0x0D.toByte()) break
            if (pos + 32 > fieldBytes.size) break

            val desc = fieldBytes.copyOfRange(pos, pos + 32)
            val nameRaw = desc.copyOfRange(0, 11)
            val name = nameRaw.toString(Charset.forName("US-ASCII"))
                .trimEnd('\u0000')
                .trim()
                .uppercase()

            val type = desc[11].toInt().toChar()
            val length = u8(desc[16])

            fields.add(FieldDesc(name = name, type = type, length = length, offset = offset))
            offset += length
            pos += 32
        }

        fun field(name: String): FieldDesc? = fields.firstOrNull { it.name == name.uppercase() }

        val fPlate = field(plateFieldName)
            ?: throw IllegalArgumentException("Field '$plateFieldName' not found in DBF. Fields=${fields.map { it.name }}")

        val fNO = field("NO")
        val fCARTYPE = field("CARTYPE")
        val fCARCOLOR = field("CARCOLOR")
        val fCARAGE = field("CARAGE")
        val fDATE = field("DATE")
        val fCHGDATE = field("CHGDATE")
        val fCHGREC = field("CHGREC")
        val fMAN = field("MAN")
        val fOTH1 = field("OTH1")
        val fADDR1 = field("ADDR1")
        val fTEL1 = field("TEL1")
        val fOTH2 = field("OTH2")
        val fADDR2 = field("ADDR2")
        val fTEL2 = field("TEL2")
        val fOTH3 = field("OTH3")
        val fADDR3 = field("ADDR3")
        val fTEL3 = field("TEL3")
        val fOTH4 = field("OTH4")
        val fADDR4 = field("ADDR4")
        val fTEL4 = field("TEL4")
        val fCOMPANY2 = field("COMPANY2")
        val fCOMPANY = field("COMPANY")
        val fACCNO = field("ACCNO")
        val fGRADE = field("GRADE")
        val fCOMPMAN = field("COMPMAN")
        val fCASENO = field("CASENO")
        val fBNKDATA = field("BNKDATA")

        fun readField(record: ByteArray, fd: FieldDesc?): String? {
            if (fd == null) return null
            val start = 1 + fd.offset
            val end = (start + fd.length).coerceAtMost(record.size)
            if (start >= end) return null
            val raw = record.copyOfRange(start, end).toString(charset).trim()
            return raw.ifBlank { null }
        }

        fun cleanSpaces(s: String?): String? {
            if (s.isNullOrBlank()) return null
            val t = s.replace(" ", "").trim()
            return t.ifBlank { null }
        }

        val out = ArrayList<TargetRow>(minOf(recordCount, 30000))
        val recordBuf = ByteArray(recordLength)

        var readCount = 0
        for (i in 0 until recordCount) {
            readFully(bis, recordBuf)
            readCount++

            val deletedFlag = recordBuf[0]
            if (deletedFlag == 0x2A.toByte()) continue

            val plateRaw = readField(recordBuf, fPlate)
            val plateNorm = plateRaw?.let { normalizeDbfPlate(it) }.orEmpty()
            if (plateNorm.isBlank()) continue

            out.add(
                TargetRow(
                    plate = plateNorm,
                    no = cleanSpaces(readField(recordBuf, fNO)),
                    carType = readField(recordBuf, fCARTYPE),
                    carColor = readField(recordBuf, fCARCOLOR),
                    carAge = cleanSpaces(readField(recordBuf, fCARAGE)),
                    dateText = cleanSpaces(readField(recordBuf, fDATE)),
                    chgDateText = cleanSpaces(readField(recordBuf, fCHGDATE)),
                    chgRec = readField(recordBuf, fCHGREC),
                    man = readField(recordBuf, fMAN),
                    oth1 = readField(recordBuf, fOTH1),
                    addr1 = readField(recordBuf, fADDR1),
                    tel1 = cleanSpaces(readField(recordBuf, fTEL1)),
                    oth2 = readField(recordBuf, fOTH2),
                    addr2 = readField(recordBuf, fADDR2),
                    tel2 = cleanSpaces(readField(recordBuf, fTEL2)),
                    oth3 = readField(recordBuf, fOTH3),
                    addr3 = readField(recordBuf, fADDR3),
                    tel3 = cleanSpaces(readField(recordBuf, fTEL3)),
                    oth4 = readField(recordBuf, fOTH4),
                    addr4 = readField(recordBuf, fADDR4),
                    tel4 = cleanSpaces(readField(recordBuf, fTEL4)),
                    company2 = readField(recordBuf, fCOMPANY2),
                    company = cleanSpaces(readField(recordBuf, fCOMPANY)),
                    accNo = cleanSpaces(readField(recordBuf, fACCNO)),
                    grade = readField(recordBuf, fGRADE),
                    compMan = readField(recordBuf, fCOMPMAN),
                    caseNo = cleanSpaces(readField(recordBuf, fCASENO)),
                    bnkData = cleanSpaces(readField(recordBuf, fBNKDATA))
                )
            )
        }

        return out
    }

    private fun parseDbfHeaderDate(yy: Int, mm: Int, dd: Int): LocalDate? {
        return try {
            val year = if (yy in 0..79) 2000 + yy else 1900 + yy
            val month = mm.coerceIn(1, 12)
            val maxDay = YearMonth.of(year, month).lengthOfMonth()
            val day = dd.coerceIn(1, maxDay)
            LocalDate.of(year, month, day)
        } catch (_: Throwable) {
            null
        }
    }

    private fun normalizeDbfPlate(raw: String): String {
        val t0 = raw.uppercase()
            .replace(" ", "")
            .replace("\n", "")
            .replace("\r", "")
            .trim()

        val filtered = buildString(t0.length) {
            for (ch in t0) {
                if (ch in 'A'..'Z' || ch in '0'..'9' || ch == '-') append(ch)
            }
        }.trim('-')

        if (filtered.isBlank()) return ""

        if (filtered.contains('-')) {
            val parts = filtered.split("-").filter { it.isNotBlank() }
            return when {
                parts.size == 2 -> parts[0] + "-" + parts[1]
                parts.size > 2 -> parts.first() + "-" + parts.drop(1).joinToString("")
                else -> filtered
            }
        }

        val t = filtered
        fun isAllLetters(s: String) = s.all { it in 'A'..'Z' }
        fun isAllDigits(s: String) = s.all { it in '0'..'9' }

        if (t.length == 7 && isAllLetters(t.substring(0, 3)) && isAllDigits(t.substring(3, 7))) {
            return t.substring(0, 3) + "-" + t.substring(3, 7)
        }
        if (t.length == 6 && isAllDigits(t.substring(2, 6))) {
            return t.substring(0, 2) + "-" + t.substring(2, 6)
        }
        if (t.length == 6 && isAllDigits(t.substring(0, 3)) && isAllLetters(t.substring(3, 6))) {
            return t.substring(0, 3) + "-" + t.substring(3, 6)
        }
        if (t.length == 6 && isAllLetters(t.substring(0, 3)) && isAllDigits(t.substring(3, 6))) {
            return t.substring(0, 3) + "-" + t.substring(3, 6)
        }
        if (t.length == 5 && isAllLetters(t.substring(0, 2)) && isAllDigits(t.substring(2, 5))) {
            return t.substring(0, 2) + "-" + t.substring(2, 5)
        }
        if (t.length == 6 && isAllDigits(t.substring(0, 4)) && isAllLetters(t.substring(4, 6))) {
            return t.substring(0, 4) + "-" + t.substring(4, 6)
        }
        if (t.length == 4 && isAllLetters(t.substring(0, 2)) && isAllDigits(t.substring(2, 4))) {
            return t.substring(0, 2) + "-" + t.substring(2, 4)
        }
        if (t.length == 4 && isAllDigits(t.substring(0, 2)) && (t[2] in 'A'..'Z') && (t[3] in '0'..'9')) {
            return t.substring(0, 2) + "-" + t.substring(2, 4)
        }

        return t
    }

    private fun readFully(input: InputStream, buf: ByteArray) {
        var off = 0
        while (off < buf.size) {
            val n = input.read(buf, off, buf.size - off)
            if (n <= 0) throw EOFException("Unexpected EOF")
            off += n
        }
    }

    private fun u8(b: Byte): Int = b.toInt() and 0xFF

    private fun leUInt16(buf: ByteArray, offset: Int): Int {
        val b0 = u8(buf[offset])
        val b1 = u8(buf[offset + 1])
        return (b1 shl 8) or b0
    }

    private fun leInt32(buf: ByteArray, offset: Int): Int {
        val b0 = u8(buf[offset])
        val b1 = u8(buf[offset + 1])
        val b2 = u8(buf[offset + 2])
        val b3 = u8(buf[offset + 3])
        return (b3 shl 24) or (b2 shl 16) or (b1 shl 8) or b0
    }
}