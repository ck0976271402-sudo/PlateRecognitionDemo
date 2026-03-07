package com.example.platerecognitiondemo.location

import android.content.Context
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.longPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

private val Context.placeDataStore by preferencesDataStore(name = "place_prefs")

enum class ActiveMode { AUTO, PIN }

data class SavedPlace(
    val id: String,
    val name: String,
    val lat: Double,
    val lng: Double,
    val createdAt: Long
)

class PlaceDataStore(private val context: Context) {

    private object Keys {
        val SAVED_PLACES_JSON = stringPreferencesKey("saved_places_json")
        val ACTIVE_MODE = stringPreferencesKey("active_mode")
        val ACTIVE_PLACE_ID = stringPreferencesKey("active_place_id")
        val LAST_ADDR = stringPreferencesKey("last_success_address")
        val LAST_ADDR_AT = longPreferencesKey("last_success_address_at")
    }

    val savedPlacesFlow: Flow<List<SavedPlace>> =
        context.placeDataStore.data.map { prefs ->
            decodePlaces(prefs[Keys.SAVED_PLACES_JSON].orEmpty())
        }

    val activeModeFlow: Flow<ActiveMode> =
        context.placeDataStore.data.map { prefs ->
            when (prefs[Keys.ACTIVE_MODE]) {
                ActiveMode.PIN.name -> ActiveMode.PIN
                else -> ActiveMode.AUTO
            }
        }

    val activePlaceIdFlow: Flow<String?> =
        context.placeDataStore.data.map { prefs -> prefs[Keys.ACTIVE_PLACE_ID] }

    val lastSuccessAddressFlow: Flow<String?> =
        context.placeDataStore.data.map { prefs -> prefs[Keys.LAST_ADDR] }

    suspend fun setLastSuccessAddress(address: String) {
        context.placeDataStore.edit { prefs ->
            prefs[Keys.LAST_ADDR] = address
            prefs[Keys.LAST_ADDR_AT] = System.currentTimeMillis()
        }
    }

    suspend fun setModeAuto() {
        context.placeDataStore.edit { prefs ->
            prefs[Keys.ACTIVE_MODE] = ActiveMode.AUTO.name
            prefs.remove(Keys.ACTIVE_PLACE_ID)
        }
    }

    suspend fun setModePin(placeId: String) {
        context.placeDataStore.edit { prefs ->
            prefs[Keys.ACTIVE_MODE] = ActiveMode.PIN.name
            prefs[Keys.ACTIVE_PLACE_ID] = placeId
        }
    }

    suspend fun addPlace(name: String, lat: Double, lng: Double): SavedPlace {
        val newPlace = SavedPlace(
            id = UUID.randomUUID().toString(),
            name = name,
            lat = lat,
            lng = lng,
            createdAt = System.currentTimeMillis()
        )

        context.placeDataStore.edit { prefs ->
            val current = decodePlaces(prefs[Keys.SAVED_PLACES_JSON].orEmpty()).toMutableList()
            current.add(0, newPlace) // newest first
            prefs[Keys.SAVED_PLACES_JSON] = encodePlaces(current)
        }
        return newPlace
    }

    suspend fun renamePlace(placeId: String, newName: String) {
        context.placeDataStore.edit { prefs ->
            val current = decodePlaces(prefs[Keys.SAVED_PLACES_JSON].orEmpty()).toMutableList()
            val idx = current.indexOfFirst { it.id == placeId }
            if (idx >= 0) {
                val p = current[idx]
                current[idx] = p.copy(name = newName)
                prefs[Keys.SAVED_PLACES_JSON] = encodePlaces(current)
            }
        }
    }

    suspend fun deletePlace(placeId: String) {
        context.placeDataStore.edit { prefs ->
            val current = decodePlaces(prefs[Keys.SAVED_PLACES_JSON].orEmpty()).toMutableList()
            val removed = current.removeAll { it.id == placeId }
            if (removed) {
                prefs[Keys.SAVED_PLACES_JSON] = encodePlaces(current)
            }

            val activeId = prefs[Keys.ACTIVE_PLACE_ID]
            if (activeId == placeId) {
                // if deleting active pin -> fallback to AUTO
                prefs[Keys.ACTIVE_MODE] = ActiveMode.AUTO.name
                prefs.remove(Keys.ACTIVE_PLACE_ID)
            }
        }
    }

    private fun decodePlaces(json: String): List<SavedPlace> {
        if (json.isBlank()) return emptyList()
        return try {
            val arr = JSONArray(json)
            buildList {
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    add(
                        SavedPlace(
                            id = o.optString("id"),
                            name = o.optString("name"),
                            lat = o.optDouble("lat"),
                            lng = o.optDouble("lng"),
                            createdAt = o.optLong("createdAt")
                        )
                    )
                }
            }
        } catch (_: Throwable) {
            emptyList()
        }
    }

    private fun encodePlaces(list: List<SavedPlace>): String {
        val arr = JSONArray()
        for (p in list) {
            val o = JSONObject()
            o.put("id", p.id)
            o.put("name", p.name)
            o.put("lat", p.lat)
            o.put("lng", p.lng)
            o.put("createdAt", p.createdAt)
            arr.put(o)
        }
        return arr.toString()
    }
}