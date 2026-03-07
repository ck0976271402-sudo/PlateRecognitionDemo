package com.example.platerecognitiondemo.location

import android.content.Context
import android.location.Geocoder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.Locale

class ReverseGeocoderZhTw(private val context: Context) {

    suspend fun reverse(lat: Double, lng: Double): String? = withContext(Dispatchers.IO) {
        try {
            val geocoder = Geocoder(context, Locale("zh", "TW"))
            @Suppress("DEPRECATION")
            val list = geocoder.getFromLocation(lat, lng, 1)
            val addr = list?.firstOrNull() ?: return@withContext null

            // 組合中文可讀地址（你可依需求調整）
            val parts = listOfNotNull(
                addr.adminArea,     // 例如：台北市
                addr.subAdminArea,  // 例如：大安區
                addr.locality,      // 例如：台北市（有時會重複）
                addr.thoroughfare,  // 路名
                addr.subThoroughfare // 門牌
            ).distinct()

            val joined = parts.joinToString("")
            if (joined.isBlank()) addr.getAddressLine(0) else joined
        } catch (_: Throwable) {
            null
        }
    }
}