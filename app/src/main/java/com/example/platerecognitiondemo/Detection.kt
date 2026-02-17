package com.example.platerecognitiondemo

data class Detection(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val score: Float,
    val classId: Int,
    val text: String? = null   // ✅ 新增：預設 null，避免其他地方建構報錯
)
