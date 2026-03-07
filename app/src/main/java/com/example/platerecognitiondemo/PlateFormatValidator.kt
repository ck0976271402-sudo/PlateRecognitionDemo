package com.example.platerecognitiondemo

object PlateFormatValidator {

    private val regexList = listOf(

        // 新式 3英+4數
        Regex("^[A-Z]{3}-\\d{4}$"),

        // 舊式 2碼+4數
        Regex("^[A-Z0-9]{2}-\\d{4}$"),

        // 舊式 4數+2英
        Regex("^\\d{4}-[A-Z]{2}$"),

        // 舊式 4數+1英1數
        Regex("^\\d{4}-[A-Z]\\d$"),

        // 舊式 2碼+3數
        Regex("^[A-Z0-9]{2}-\\d{3}$"),

        // 舊式 3數+2英
        Regex("^\\d{3}-[A-Z]{2}$"),

        // 拖車 2英+2數
        Regex("^[A-Z]{2}-\\d{2}$"),

        // 拖車 2數+1英1數
        Regex("^\\d{2}-[A-Z]\\d$")
    )

    fun isValid(input: String): Boolean {

        val s = input.uppercase()

        // 1. 必須只有一個 -
        if (s.count { it == '-' } != 1) return false

        // 2. 只允許 0-9 A-Z -
        if (!s.matches(Regex("^[A-Z0-9-]+$"))) return false

        val parts = s.split("-")
        val prefix = parts[0]
        val suffix = parts[1]

        // 3. 長度限制
        if (prefix.length < 2) return false
        if (suffix.length !in 1..4) return false

        // 4. 尾段全0不允許
        if (suffix.all { it == '0' }) return false

        // 5. 3英+4數 禁 I O
        if (Regex("^[A-Z]{3}-\\d{4}$").matches(s)) {
            if (prefix.contains('I') || prefix.contains('O')) return false
        }

        // 6. 必須符合其中一種合法格式
        return regexList.any { it.matches(s) }
    }
}