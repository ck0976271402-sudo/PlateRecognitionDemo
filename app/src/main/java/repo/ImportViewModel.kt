package com.example.platerecognitiondemo.repo

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.platerecognitiondemo.data.UpdateLogEntity
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class ImportViewModel(app: Application) : AndroidViewModel(app) {

    private val repo = TargetRepository(app.applicationContext)

    val latestLog: StateFlow<UpdateLogEntity?> =
        repo.latestLogFlow().stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), null)

    val recentLogs: StateFlow<List<UpdateLogEntity>> =
        repo.recentLogsFlow().stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    fun importFromUri(uri: Uri, onError: (Throwable) -> Unit) {
        viewModelScope.launch {
            try {
                repo.importDbfFromUri(uri)
            } catch (t: Throwable) {
                onError(t)
            }
        }
    }
}