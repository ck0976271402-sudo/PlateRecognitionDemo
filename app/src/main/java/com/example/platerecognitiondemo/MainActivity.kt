package com.example.platerecognitiondemo

import android.Manifest
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.location.Location
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.view.ViewGroup
import android.widget.FrameLayout
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.navigation.NavHostController
import androidx.navigation.compose.*
import com.example.platerecognitiondemo.alert.HitRecord
import com.example.platerecognitiondemo.alert.HitRecordHolder
import com.example.platerecognitiondemo.alert.TargetExistsCache
import com.example.platerecognitiondemo.camera.CameraPipelineController
import com.example.platerecognitiondemo.data.AppDatabase
import com.example.platerecognitiondemo.data.ScanLogEntity
import com.example.platerecognitiondemo.location.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { PlateRecognitionApp() }
    }
}

private object Routes {
    const val SCAN = "scan"
    const val RECORDS = "records"
    const val IMPORT = "import"
    const val MAP = "map"
    const val SETTINGS = "settings"

    const val HIT_DETAIL = "hitDetail"                 // popup hit detail (HitRecordHolder.last)
    const val RECORD_DETAIL = "recordDetail"           // arg: id
    const val PLATE_HISTORY = "plateHistory"           // arg: plate (HIT/MISS)
    const val HIT_RECORDS = "hitRecords"               // arg: plate (HIT only)
}

private data class BottomItem(val route: String, val label: String)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PlateRecognitionApp() {
    val navController = rememberNavController()

    val items = remember {
        listOf(
            BottomItem(Routes.SCAN, "掃描"),
            BottomItem(Routes.RECORDS, "紀錄"),
            BottomItem(Routes.IMPORT, "後台"),
            BottomItem(Routes.MAP, "地圖"),
            BottomItem(Routes.SETTINGS, "設定")
        )
    }

    val backStack by navController.currentBackStackEntryAsState()
    val currentRoute = backStack?.destination?.route

    fun goBottom(route: String) {
        navController.navigate(route) {
            launchSingleTop = true
            restoreState = true
            popUpTo(Routes.SCAN) { saveState = true }
        }
    }

    Scaffold(
        topBar = { TopAppBar(title = { Text("PlateRecognition") }) },
        bottomBar = {
            NavigationBar {
                items.forEach { item ->
                    val selected = currentRoute == item.route || (currentRoute?.startsWith(item.route) == true)
                    NavigationBarItem(
                        selected = selected,
                        onClick = { goBottom(item.route) },
                        label = { Text(item.label) },
                        icon = { Text(item.label.take(1)) }
                    )
                }
            }
        }
    ) { padding ->
        NavHost(
            navController = navController,
            startDestination = Routes.SCAN,
            modifier = Modifier.padding(padding)
        ) {
            composable(Routes.SCAN) { ScanScreen(navController) }
            composable(Routes.RECORDS) { RecordsScreen(navController) }
            composable(Routes.IMPORT) { ImportScreen(onBack = { }) }
            composable(Routes.MAP) { MapScreen() }
            composable(Routes.SETTINGS) { SettingsScreen() }

            composable(Routes.HIT_DETAIL) {
                HitDetailScreen(onBack = { navController.popBackStack() })
            }

            composable("${Routes.RECORD_DETAIL}/{id}") { entry ->
                val id = entry.arguments?.getString("id")?.toLongOrNull()
                RecordDetailScreen(
                    recordId = id,
                    onBack = { navController.popBackStack() },
                    onOpenPlateHistory = { plate ->
                        navController.navigate("${Routes.PLATE_HISTORY}/${Uri.encode(plate)}") {
                            launchSingleTop = true
                        }
                    }
                )
            }

            composable("${Routes.PLATE_HISTORY}/{plate}") { entry ->
                val plateArg = entry.arguments?.getString("plate")
                PlateHistoryScreen(
                    navController = navController,
                    plateArg = plateArg
                )
            }

            composable("${Routes.HIT_RECORDS}/{plate}") { entry ->
                val plateArg = entry.arguments?.getString("plate")
                HitRecordsScreen(
                    navController = navController,
                    plateArg = plateArg
                )
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ScanScreen(navController: NavHostController) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA)
                    == android.content.pm.PackageManager.PERMISSION_GRANTED
        )
    }
    val cameraPermLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted -> hasCameraPermission = granted }

    var hasLocationPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION)
                    == android.content.pm.PackageManager.PERMISSION_GRANTED ||
                    ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION)
                    == android.content.pm.PackageManager.PERMISSION_GRANTED
        )
    }
    val locationPermLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestMultiplePermissions()
    ) { result ->
        val fine = result[Manifest.permission.ACCESS_FINE_LOCATION] == true
        val coarse = result[Manifest.permission.ACCESS_COARSE_LOCATION] == true
        hasLocationPermission = fine || coarse
    }

    val controller = remember { CameraPipelineController(context.applicationContext) }

    val db = remember { AppDatabase.get(context.applicationContext) }
    val targetDao = remember { db.targetDao() }
    val scanLogDao = remember { db.scanLogDao() }

    val existsCache = remember { TargetExistsCache(maxSize = 512, ttlMs = 60_000L) }

    val hitEngine = remember {
        com.example.platerecognitiondemo.alert.HitAlertEngine(
            requiredCount = 1,
            windowMs = 3000L,
            cooldownMs = 6000L
        )
    }

    var showHitDialog by remember { mutableStateOf(false) }
    var hitPlate by remember { mutableStateOf<String?>(null) }
    var hitFullFrameJpegPath by remember { mutableStateOf<String?>(null) }
    var hitPreview by remember { mutableStateOf<Bitmap?>(null) }

    var hitCompany2 by remember { mutableStateOf<String?>(null) }
    var hitCompanyCode by remember { mutableStateOf<String?>(null) }
    var hitCarType by remember { mutableStateOf<String?>(null) }
    var hitCarColor by remember { mutableStateOf<String?>(null) }
    var hitCarAge by remember { mutableStateOf<String?>(null) }

    fun vibrateOnce() {
        try {
            val appCtx = context.applicationContext
            val vibrator = if (android.os.Build.VERSION.SDK_INT >= 31) {
                val vm = appCtx.getSystemService(android.os.VibratorManager::class.java)
                vm?.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                appCtx.getSystemService(android.os.Vibrator::class.java)
            }
            if (android.os.Build.VERSION.SDK_INT >= 26) {
                vibrator?.vibrate(
                    android.os.VibrationEffect.createOneShot(
                        160L,
                        android.os.VibrationEffect.DEFAULT_AMPLITUDE
                    )
                )
            } else {
                @Suppress("DEPRECATION")
                vibrator?.vibrate(160L)
            }
        } catch (_: Throwable) {
        }
    }

    val placeStore = remember { PlaceDataStore(context.applicationContext) }
    val savedPlaces by placeStore.savedPlacesFlow.collectAsStateWithLifecycle(initialValue = emptyList())
    val activeMode by placeStore.activeModeFlow.collectAsStateWithLifecycle(initialValue = ActiveMode.AUTO)
    val activePlaceId by placeStore.activePlaceIdFlow.collectAsStateWithLifecycle(initialValue = null)
    val lastSuccessAddr by placeStore.lastSuccessAddressFlow.collectAsStateWithLifecycle(initialValue = null)

    val locationRepo = remember { LocationRepository(context.applicationContext) }
    val geocoder = remember { ReverseGeocoderZhTw(context.applicationContext) }

    var latestLoc by remember { mutableStateOf<Location?>(null) }
    var latestAddr by remember { mutableStateOf<String?>(null) }
    var isGeocoding by remember { mutableStateOf(false) }
    var showSheet by remember { mutableStateOf(false) }

    val activeModeU by rememberUpdatedState(activeMode)
    val activePlaceIdU by rememberUpdatedState(activePlaceId)
    val savedPlacesU by rememberUpdatedState(savedPlaces)
    val latestLocU by rememberUpdatedState(latestLoc)
    val latestAddrU by rememberUpdatedState(latestAddr)
    val lastSuccessAddrU by rememberUpdatedState(lastSuccessAddr)

    // 你原本的防噴：保留（避免 30fps 一直寫 DB）
    val lastLogAtByPlate = remember { LinkedHashMap<String, Long>(256, 0.75f, true) }
    fun shouldWriteScanLog(plate: String, nowMs: Long, minIntervalMs: Long = 1200L): Boolean {
        val key = plate.trim().uppercase()
        val last = lastLogAtByPlate[key]
        if (last != null && nowMs - last < minIntervalMs) return false
        lastLogAtByPlate[key] = nowMs
        if (lastLogAtByPlate.size > 512) {
            val it = lastLogAtByPlate.entries.iterator()
            if (it.hasNext()) {
                it.next()
                it.remove()
            }
        }
        return true
    }

    DisposableEffect(controller) {
        val mainHandler = android.os.Handler(android.os.Looper.getMainLooper())

        controller.setOnStablePlateCandidateListener { cand ->
            mainHandler.post {
                kotlin.runCatching {
                    val rawPlate = cand.plate
                    val plateNorm = rawPlate.trim().uppercase()
                    if (plateNorm.isBlank()) return@runCatching

                    val detectAtMs = System.currentTimeMillis()
                    val cached = existsCache.getIfFresh(plateNorm, detectAtMs)

                    scope.launch {
                        kotlin.runCatching {
                            suspend fun loadTargetOrNull(p: String): com.example.platerecognitiondemo.data.TargetEntity? {
                                return withContext(Dispatchers.IO) { targetDao.getByPlate(p) }
                            }

                            fun fireHit(
                                plate: String,
                                atMs: Long,
                                preview: Bitmap?,
                                fullFrameJpegPath: String?,
                                plateBoxNorm: android.graphics.RectF?,
                                target: com.example.platerecognitiondemo.data.TargetEntity?
                            ) {
                                val modeText = when (activeModeU) {
                                    ActiveMode.AUTO -> "AUTO"
                                    ActiveMode.PIN -> "PIN"
                                }

                                val placeName = if (activeModeU == ActiveMode.PIN) {
                                    savedPlacesU.firstOrNull { it.id == activePlaceIdU }?.name
                                } else null

                                val lat = if (activeModeU == ActiveMode.AUTO) {
                                    latestLocU?.latitude
                                } else {
                                    savedPlacesU.firstOrNull { it.id == activePlaceIdU }?.lat
                                }

                                val lng = if (activeModeU == ActiveMode.AUTO) {
                                    latestLocU?.longitude
                                } else {
                                    savedPlacesU.firstOrNull { it.id == activePlaceIdU }?.lng
                                }

                                val addr = when {
                                    activeModeU == ActiveMode.PIN -> null
                                    !latestAddrU.isNullOrBlank() -> latestAddrU
                                    !lastSuccessAddrU.isNullOrBlank() -> lastSuccessAddrU
                                    else -> null
                                }

                                val record = HitRecord(
                                    plate = plate,
                                    hitAtEpochMs = atMs,
                                    modeText = modeText,
                                    placeName = placeName,
                                    lat = lat,
                                    lng = lng,
                                    address = addr,
                                    fullFrameJpegPath = fullFrameJpegPath,
                                    previewBitmap = preview,
                                    plateBoxNorm = plateBoxNorm,

                                    company2 = target?.company2,
                                    company = target?.company,
                                    grade = target?.grade,
                                    carType = target?.carType,
                                    carColor = target?.carColor,
                                    carAge = target?.carAge,
                                    addr1 = target?.addr1,
                                    tel2 = target?.tel2,
                                    oth2 = target?.oth2,
                                    oth3 = target?.oth3,
                                    dateText = target?.dateText,
                                    chgDateText = target?.chgDateText
                                )
                                HitRecordHolder.last = record

                                hitPlate = plate
                                hitFullFrameJpegPath = fullFrameJpegPath
                                hitPreview = preview

                                hitCompany2 = target?.company2
                                hitCompanyCode = target?.company
                                hitCarType = target?.carType
                                hitCarColor = target?.carColor
                                hitCarAge = target?.carAge

                                showHitDialog = true
                                vibrateOnce()
                            }

                            val exists = when (cached) {
                                true -> true
                                null -> {
                                    val ex = withContext(Dispatchers.IO) { targetDao.exists(plateNorm) }
                                    existsCache.put(plateNorm, ex, detectAtMs)
                                    ex
                                }
                                else -> false
                            }

                            val target = if (exists) loadTargetOrNull(plateNorm) else null

                            // ✅ 不管 HIT/MISS 都寫入掃描紀錄
                            if (shouldWriteScanLog(plateNorm, detectAtMs)) {
                                withContext(Dispatchers.IO) {
                                    try {
                                        val boxText = cand.plateBoxNorm?.let { b ->
                                            "${b.left},${b.top},${b.right},${b.bottom}"
                                        }

                                        scanLogDao.insert(
                                            com.example.platerecognitiondemo.data.ScanLogEntity(
                                                plate = plateNorm,
                                                detectedAtEpochMs = detectAtMs,
                                                isHit = exists,
                                                modeText = when (activeModeU) {
                                                    ActiveMode.AUTO -> "AUTO"
                                                    ActiveMode.PIN -> "PIN"
                                                },
                                                placeName = if (activeModeU == ActiveMode.PIN) {
                                                    savedPlacesU.firstOrNull { it.id == activePlaceIdU }?.name
                                                } else null,
                                                lat = if (activeModeU == ActiveMode.AUTO) {
                                                    latestLocU?.latitude
                                                } else {
                                                    savedPlacesU.firstOrNull { it.id == activePlaceIdU }?.lat
                                                },
                                                lng = if (activeModeU == ActiveMode.AUTO) {
                                                    latestLocU?.longitude
                                                } else {
                                                    savedPlacesU.firstOrNull { it.id == activePlaceIdU }?.lng
                                                },
                                                address = when {
                                                    activeModeU == ActiveMode.PIN -> null
                                                    !latestAddrU.isNullOrBlank() -> latestAddrU
                                                    !lastSuccessAddrU.isNullOrBlank() -> lastSuccessAddrU
                                                    else -> null
                                                },
                                                fullFrameJpegPath = cand.fullFrameJpegPath,
                                                plateBoxNormText = boxText,
                                                company2 = target?.company2,
                                                company = target?.company
                                            )
                                        )
                                    } catch (t: Throwable) {
                                        Log.e("SCANLOG", "insert scan log failed plate=$plateNorm", t)
                                    }
                                }
                            }

                            // ✅ 只有 HIT 才彈窗（維持你穩定性）
                            if (!exists) return@runCatching

                            val fire = hitEngine.record(plateNorm, detectAtMs)
                            if (!fire) return@runCatching

                            fireHit(
                                plate = plateNorm,
                                atMs = detectAtMs,
                                preview = cand.preview,
                                fullFrameJpegPath = cand.fullFrameJpegPath,
                                plateBoxNorm = cand.plateBoxNorm,
                                target = target
                            )
                        }.onFailure { t ->
                            Log.e("HITCRASH", "Crash inside hit coroutine plate=${cand.plate}", t)
                        }
                    }
                }.onFailure { t ->
                    Log.e("HITCRASH", "Crash inside onStablePlateCandidate plate=${cand.plate}", t)
                }
            }
        }

        onDispose { controller.setOnStablePlateCandidateListener(null) }
    }

    LaunchedEffect(activeMode, hasLocationPermission) {
        if (activeMode != ActiveMode.AUTO) return@LaunchedEffect
        if (!hasLocationPermission) return@LaunchedEffect

        locationRepo.locationUpdatesFlow(intervalMs = 1500L).collect { loc ->
            latestLoc = loc
            val l = loc ?: return@collect

            if (!isGeocoding) {
                isGeocoding = true
                val addr = geocoder.reverse(l.latitude, l.longitude)
                if (!addr.isNullOrBlank()) {
                    latestAddr = addr
                    placeStore.setLastSuccessAddress(addr)
                }
                isGeocoding = false
            }
        }
    }

    Column(modifier = Modifier.fillMaxSize()) {
        LocationStatusBar(
            activeMode = activeMode,
            activePlaceName = if (activeMode == ActiveMode.PIN) {
                savedPlaces.firstOrNull { it.id == activePlaceId }?.name
            } else null,
            latLngText = if (activeMode == ActiveMode.AUTO) {
                val l = latestLoc
                if (l != null) "Lat ${"%.6f".format(l.latitude)}, Lng ${"%.6f".format(l.longitude)}" else null
            } else {
                val p = savedPlaces.firstOrNull { it.id == activePlaceId }
                if (p != null) "Lat ${"%.6f".format(p.lat)}, Lng ${"%.6f".format(p.lng)}" else null
            },
            addressText = when {
                activeMode == ActiveMode.PIN -> null
                !latestAddr.isNullOrBlank() -> latestAddr
                !lastSuccessAddr.isNullOrBlank() -> lastSuccessAddr
                else -> null
            },
            permissionStateText = if (!hasLocationPermission) "定位未授權" else null,
            onClickPlus = { showSheet = true },
            onRequestLocationPermission = {
                locationPermLauncher.launch(
                    arrayOf(
                        Manifest.permission.ACCESS_FINE_LOCATION,
                        Manifest.permission.ACCESS_COARSE_LOCATION
                    )
                )
            }
        )

        Box(modifier = Modifier.fillMaxSize()) {
            if (!hasCameraPermission) {
                Column(
                    modifier = Modifier.fillMaxSize().padding(16.dp),
                    verticalArrangement = Arrangement.Center
                ) {
                    Text("Camera permission required.")
                    Spacer(Modifier.height(12.dp))
                    Button(onClick = { cameraPermLauncher.launch(Manifest.permission.CAMERA) }) {
                        Text("Grant Camera Permission")
                    }
                }
            } else {
                CameraPreviewWithOverlay(controller = controller, lifecycleOwner = lifecycleOwner)
            }
        }
    }

    // 命中彈窗：首屏全景
    if (showHitDialog && !hitPlate.isNullOrBlank()) {
        AlertDialog(
            onDismissRequest = { showHitDialog = false },
            confirmButton = {
                TextButton(onClick = {
                    showHitDialog = false
                    navController.navigate(Routes.HIT_DETAIL) { launchSingleTop = true }
                }) { Text("查看詳情") }
            },
            dismissButton = { TextButton(onClick = { showHitDialog = false }) { Text("知道了") } },
            title = {
                val codeClean = hitCompanyCode?.replace(" ", "")?.trim()?.trimStart('#')

                Column {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = hitCompany2 ?: "",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                            color = Color.Black
                        )
                        AssistChip(onClick = {}, label = { Text("待尋") })
                    }

                    if (!codeClean.isNullOrBlank()) {
                        Text(
                            text = "#$codeClean",
                            style = MaterialTheme.typography.titleLarge,
                            fontWeight = FontWeight.Bold,
                            color = Color.Black
                        )
                    }

                    Spacer(Modifier.height(6.dp))

                    Text(
                        text = hitPlate!!,
                        style = MaterialTheme.typography.headlineMedium,
                        fontWeight = FontWeight.Bold,
                        color = Color.Black
                    )
                }
            },
            text = {
                Column {
                    val path = hitFullFrameJpegPath
                    if (!path.isNullOrBlank()) {
                        AndroidView(
                            modifier = Modifier.fillMaxWidth().height(260.dp),
                            factory = { ctx ->
                                android.widget.ImageView(ctx).apply {
                                    scaleType = android.widget.ImageView.ScaleType.FIT_CENTER
                                }
                            },
                            update = { iv ->
                                (iv as android.widget.ImageView).setImageBitmap(BitmapFactory.decodeFile(path))
                            }
                        )
                    } else {
                        val bmp = hitPreview
                        if (bmp != null) {
                            AndroidView(
                                modifier = Modifier.fillMaxWidth().height(260.dp),
                                factory = { ctx ->
                                    android.widget.ImageView(ctx).apply {
                                        scaleType = android.widget.ImageView.ScaleType.FIT_CENTER
                                        setImageBitmap(bmp)
                                    }
                                },
                                update = { iv -> (iv as android.widget.ImageView).setImageBitmap(bmp) }
                            )
                        } else {
                            Text("（無預覽圖）", style = MaterialTheme.typography.bodySmall)
                        }
                    }

                    Spacer(Modifier.height(10.dp))

                    val parts = buildList {
                        if (!hitCarType.isNullOrBlank()) add(hitCarType!!)
                        if (!hitCarColor.isNullOrBlank()) add(hitCarColor!!)
                        if (!hitCarAge.isNullOrBlank()) add("年份：${hitCarAge!!}")
                    }
                    if (parts.isNotEmpty()) {
                        Text(
                            text = parts.joinToString("  •  "),
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                            color = Color.Black
                        )
                    }
                }
            }
        )
    }

    if (showSheet) {
        PlaceBottomSheet(
            savedPlaces = savedPlaces,
            activeMode = activeMode,
            activePlaceId = activePlaceId,
            canAddCurrent = hasLocationPermission && latestLoc != null,
            defaultNameForCurrent = (latestAddr ?: lastSuccessAddr ?: "未命名位置"),
            onDismiss = { showSheet = false },
            onRestoreAuto = {
                showSheet = false
                scope.launch { placeStore.setModeAuto() }
            },
            onAddCurrent = { name ->
                val l = latestLoc
                if (l != null) {
                    scope.launch {
                        val newPlace = placeStore.addPlace(name, l.latitude, l.longitude)
                        placeStore.setModePin(newPlace.id)
                    }
                }
                showSheet = false
            },
            onPickPlace = { placeId ->
                scope.launch { placeStore.setModePin(placeId) }
                showSheet = false
            },
            onRenamePlace = { placeId, newName ->
                scope.launch { placeStore.renamePlace(placeId, newName) }
            },
            onDeletePlace = { placeId ->
                scope.launch { placeStore.deletePlace(placeId) }
            }
        )
    }
}

@Composable
private fun InfoRow(label: String, value: String?, modifier: Modifier = Modifier) {
    if (value.isNullOrBlank()) return
    Row(
        modifier = modifier.fillMaxWidth().padding(vertical = 6.dp),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(label, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, color = Color.Black)
        Text(value, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, color = Color.Black)
    }
}

@Composable
fun HitDetailScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val db = remember { AppDatabase.get(context.applicationContext) }
    val targetDao = remember { db.targetDao() }

    val r = HitRecordHolder.last
    val scrollState = rememberScrollState()

    var target by remember { mutableStateOf<com.example.platerecognitiondemo.data.TargetEntity?>(null) }

    LaunchedEffect(r?.plate) {
        target = null
        val plate = r?.plate ?: return@LaunchedEffect
        target = withContext(Dispatchers.IO) { targetDao.getByPlate(plate) }
    }

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(scrollState).padding(16.dp)
    ) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("詳細資訊", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold, color = Color.Black)
            TextButton(onClick = onBack) { Text("完成") }
        }

        if (r == null) {
            Text("尚無命中資料")
            return
        }

        Spacer(Modifier.height(8.dp))
        Text(r.plate, style = MaterialTheme.typography.headlineLarge, fontWeight = FontWeight.Bold, color = Color.Black)
        Spacer(Modifier.height(12.dp))

        val fullPath = r.fullFrameJpegPath
        var bumperBmp by remember(fullPath) { mutableStateOf<Bitmap?>(null) }

        LaunchedEffect(fullPath) {
            bumperBmp = null
            if (!fullPath.isNullOrBlank()) {
                val box = r.plateBoxNorm
                bumperBmp = withContext(Dispatchers.Default) { cropBumperPreviewFromGreenBoxV2(fullPath, box) }
            }
        }

        val showBmp = bumperBmp
        if (showBmp != null) {
            AndroidView(
                modifier = Modifier.fillMaxWidth().height(200.dp),
                factory = { ctx ->
                    android.widget.ImageView(ctx).apply { scaleType = android.widget.ImageView.ScaleType.FIT_CENTER }
                },
                update = { iv -> (iv as android.widget.ImageView).setImageBitmap(showBmp) }
            )
        } else {
            Text("（無預覽圖）", style = MaterialTheme.typography.bodyLarge)
        }

        Spacer(Modifier.height(14.dp))

        val timeText = run {
            val sdf = java.text.SimpleDateFormat("yyyy/MM/dd HH:mm:ss", java.util.Locale.TAIWAN)
            sdf.format(java.util.Date(r.hitAtEpochMs))
        }

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(14.dp)) {
                Text("狀態", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold, color = Color.Black)
                Spacer(Modifier.height(10.dp))
                InfoRow("狀態", "待尋")
                InfoRow("偵測時間", timeText)
            }
        }

        Spacer(Modifier.height(14.dp))

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(14.dp)) {
                Text("定位資訊", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold, color = Color.Black)
                Spacer(Modifier.height(10.dp))
                InfoRow("模式", r.modeText)
                InfoRow("PIN 名稱", r.placeName)
                InfoRow("緯度", r.lat?.let { "%.6f".format(it) })
                InfoRow("經度", r.lng?.let { "%.6f".format(it) })
                InfoRow("地址", r.address)
            }
        }

        Spacer(Modifier.height(14.dp))

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(14.dp)) {
                Text("資訊欄位", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold, color = Color.Black)
                Spacer(Modifier.height(10.dp))

                val t = target
                if (t == null) {
                    Text("（讀取中 / 或此車牌不在 targets）", style = MaterialTheme.typography.bodyMedium)
                } else {
                    InfoRow("車牌", t.plate)
                    InfoRow("編號", t.no)
                    InfoRow("車型", t.carType)
                    InfoRow("車色", t.carColor)
                    InfoRow("年份", t.carAge)
                    InfoRow("建檔日期", t.dateText)
                    InfoRow("異動日期", t.chgDateText)
                    InfoRow("CHGREC", t.chgRec)
                    InfoRow("MAN", t.man)
                    InfoRow("OTH1", t.oth1)
                    InfoRow("地址", t.addr1)
                    InfoRow("電話1", t.tel1)
                    InfoRow("主保2", t.oth2)
                    InfoRow("地址2", t.addr2)
                    InfoRow("電話2", t.tel2)
                    InfoRow("主保3", t.oth3)
                    InfoRow("ADDR3", t.addr3)
                    InfoRow("TEL3", t.tel3)
                    InfoRow("OTH4", t.oth4)
                    InfoRow("ADDR4", t.addr4)
                    InfoRow("TEL4", t.tel4)
                    InfoRow("公司名稱2", t.company2)
                    val companyCode = t.company?.replace(" ", "")?.trim()?.trimStart('#')?.let { "#$it" }
                    InfoRow("公司代碼", companyCode)
                    InfoRow("ACCNO", t.accNo)
                    InfoRow("等級", t.grade)
                    InfoRow("COMPMAN", t.compMan)
                    InfoRow("CASENO", t.caseNo)
                    InfoRow("備註", t.bnkData)
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RecordsScreen(navController: NavHostController) {
    val context = LocalContext.current
    val db = remember { AppDatabase.get(context.applicationContext) }
    val scanLogDao = remember { db.scanLogDao() }

    val logs by scanLogDao.recentFlow(limit = 300).collectAsStateWithLifecycle(initialValue = emptyList())

    var q by remember { mutableStateOf("") }
    val qNorm = q.trim().uppercase()

    val filtered = remember(logs, qNorm) {
        if (qNorm.isBlank()) logs else logs.filter { it.plate.trim().uppercase().contains(qNorm) }
    }

    Column(modifier = Modifier.fillMaxSize().padding(12.dp)) {
        Text("掃描紀錄", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        Spacer(Modifier.height(10.dp))

        OutlinedTextField(
            value = q,
            onValueChange = { q = it },
            modifier = Modifier.fillMaxWidth(),
            singleLine = true,
            label = { Text("搜尋車牌") },
            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search)
        )

        Spacer(Modifier.height(10.dp))

        if (filtered.isEmpty()) {
            Text("尚無紀錄")
            return
        }

        val sdf = remember { java.text.SimpleDateFormat("yyyy/MM/dd HH:mm:ss", java.util.Locale.TAIWAN) }

        Column(modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
            filtered.forEach { item ->
                val timeText = sdf.format(java.util.Date(item.detectedAtEpochMs))
                val hitText = if (item.isHit) "HIT" else "MISS"

                Card(
                    modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp).clickable {
                        navController.navigate("${Routes.RECORD_DETAIL}/${item.id}") { launchSingleTop = true }
                    }
                ) {
                    Column(modifier = Modifier.padding(12.dp)) {
                        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                            Text(item.plate, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                            Text(hitText, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                        }

                        Spacer(Modifier.height(4.dp))
                        Text(timeText, style = MaterialTheme.typography.bodyMedium)

                        val company2 = item.company2
                        val companyCode = item.company?.replace(" ", "")?.trim()?.trimStart('#')
                        if (!company2.isNullOrBlank() || !companyCode.isNullOrBlank()) {
                            Spacer(Modifier.height(4.dp))
                            Text(
                                listOfNotNull(
                                    company2?.takeIf { it.isNotBlank() },
                                    companyCode?.takeIf { it.isNotBlank() }?.let { "#$it" }
                                ).joinToString("  "),
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = FontWeight.Bold
                            )
                        }

                        if (!item.address.isNullOrBlank()) {
                            Spacer(Modifier.height(2.dp))
                            Text(item.address!!, style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun RecordDetailScreen(
    recordId: Long?,
    onBack: () -> Unit,
    onOpenPlateHistory: (plate: String) -> Unit
) {
    val context = LocalContext.current
    val db = remember { AppDatabase.get(context.applicationContext) }
    val scanLogDao = remember { db.scanLogDao() }
    val targetDao = remember { db.targetDao() }

    var logItem by remember { mutableStateOf<ScanLogEntity?>(null) }
    var target by remember { mutableStateOf<com.example.platerecognitiondemo.data.TargetEntity?>(null) }

    LaunchedEffect(recordId) {
        logItem = null
        target = null
        val id = recordId ?: return@LaunchedEffect
        val item = withContext(Dispatchers.IO) { scanLogDao.getById(id) }
        logItem = item
        if (item != null && item.isHit) {
            target = withContext(Dispatchers.IO) { targetDao.getByPlate(item.plate) }
        }
    }

    val scrollState = rememberScrollState()
    val item = logItem

    val sdf = remember { java.text.SimpleDateFormat("yyyy/MM/dd HH:mm:ss", java.util.Locale.TAIWAN) }

    Scaffold(
        bottomBar = {
            Surface(tonalElevation = 2.dp) {
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp),
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Button(
                        onClick = {
                            val p = item?.plate?.trim()?.uppercase()
                            if (!p.isNullOrBlank()) onOpenPlateHistory(p)
                        },
                        enabled = item != null,
                        modifier = Modifier.weight(1f)
                    ) {
                        Text("命中紀錄")
                    }

                    OutlinedButton(onClick = onBack, modifier = Modifier.weight(1f)) {
                        Text("返回")
                    }
                }
            }
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier.fillMaxSize().padding(innerPadding).verticalScroll(scrollState).padding(16.dp)
        ) {
            Text("紀錄詳情", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)

            if (item == null) {
                Spacer(Modifier.height(12.dp))
                Text("（讀取中 / 無此紀錄）")
                return@Column
            }

            Spacer(Modifier.height(12.dp))

            InfoRow("車牌", item.plate)
            InfoRow("時間", sdf.format(java.util.Date(item.detectedAtEpochMs)))
            InfoRow("命中", if (item.isHit) "HIT" else "MISS")
            InfoRow("模式", item.modeText)
            InfoRow("PIN 名稱", item.placeName)
            InfoRow("緯度", item.lat?.let { "%.6f".format(it) })
            InfoRow("經度", item.lng?.let { "%.6f".format(it) })
            InfoRow("地址", item.address)

            Spacer(Modifier.height(12.dp))

            val path = item.fullFrameJpegPath
            if (!path.isNullOrBlank()) {
                AndroidView(
                    modifier = Modifier.fillMaxWidth().height(220.dp),
                    factory = { ctx ->
                        android.widget.ImageView(ctx).apply { scaleType = android.widget.ImageView.ScaleType.FIT_CENTER }
                    },
                    update = { iv -> (iv as android.widget.ImageView).setImageBitmap(BitmapFactory.decodeFile(path)) }
                )
            }

            if (item.isHit) {
                Spacer(Modifier.height(12.dp))
                Card(modifier = Modifier.fillMaxWidth()) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        Text("targets 全欄位", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.height(8.dp))

                        val t = target
                        if (t == null) {
                            Text("（targets 讀取中 / 或查無）")
                        } else {
                            InfoRow("編號", t.no)
                            InfoRow("車型", t.carType)
                            InfoRow("車色", t.carColor)
                            InfoRow("年份", t.carAge)
                            InfoRow("建檔日期", t.dateText)
                            InfoRow("異動日期", t.chgDateText)
                            InfoRow("CHGREC", t.chgRec)
                            InfoRow("MAN", t.man)
                            InfoRow("OTH1", t.oth1)
                            InfoRow("地址", t.addr1)
                            InfoRow("電話1", t.tel1)
                            InfoRow("主保2", t.oth2)
                            InfoRow("地址2", t.addr2)
                            InfoRow("電話2", t.tel2)
                            InfoRow("主保3", t.oth3)
                            InfoRow("ADDR3", t.addr3)
                            InfoRow("TEL3", t.tel3)
                            InfoRow("OTH4", t.oth4)
                            InfoRow("ADDR4", t.addr4)
                            InfoRow("TEL4", t.tel4)
                            InfoRow("公司名稱", t.company2)
                            val companyCode = t.company?.replace(" ", "")?.trim()?.trimStart('#')?.let { "#$it" }
                            InfoRow("公司代碼", companyCode)
                            InfoRow("ACCNO", t.accNo)
                            InfoRow("等級", t.grade)
                            InfoRow("COMPMAN", t.compMan)
                            InfoRow("CASENO", t.caseNo)
                            InfoRow("銀行資料", t.bnkData)
                        }
                    }
                }
            }

            Spacer(Modifier.height(16.dp))
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PlateHistoryScreen(
    navController: NavHostController,
    plateArg: String?
) {
    val context = LocalContext.current
    val db = remember { AppDatabase.get(context.applicationContext) }
    val scanLogDao = remember { db.scanLogDao() }

    val plateNorm = (plateArg ?: "").trim().uppercase()
    val logs by scanLogDao.recentFlow(limit = 1200).collectAsStateWithLifecycle(initialValue = emptyList())

    val history = remember(logs, plateNorm) {
        logs.filter { it.plate.trim().uppercase() == plateNorm }
            .sortedByDescending { it.detectedAtEpochMs }
            .take(300)
    }

    val hitCount = remember(history) { history.count { it.isHit } }
    val missCount = remember(history) { history.count { !it.isHit } }

    val sdf = remember { java.text.SimpleDateFormat("yyyy/MM/dd HH:mm:ss", java.util.Locale.TAIWAN) }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("此車定位紀錄：$plateNorm") },
                navigationIcon = { TextButton(onClick = { navController.popBackStack() }) { Text("返回") } },
                actions = {
                    Text("HIT $hitCount / MISS $missCount", modifier = Modifier.padding(end = 12.dp))
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier.fillMaxSize().padding(padding).padding(12.dp)
        ) {
            if (plateNorm.isBlank()) {
                Text("（缺少車牌參數）")
                return@Column
            }

            if (history.isEmpty()) {
                Text("尚無紀錄")
                return@Column
            }

            Column(modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
                history.forEach { item ->
                    val timeText = sdf.format(java.util.Date(item.detectedAtEpochMs))
                    val hitText = if (item.isHit) "HIT" else "MISS"

                    Card(
                        modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp).clickable {
                            navController.navigate("${Routes.RECORD_DETAIL}/${item.id}") { launchSingleTop = true }
                        }
                    ) {
                        Column(modifier = Modifier.padding(12.dp)) {
                            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                Text(timeText, fontWeight = FontWeight.Bold)
                                Text(hitText, fontWeight = FontWeight.Bold)
                            }

                            val lat = item.lat?.let { "%.6f".format(it) }
                            val lng = item.lng?.let { "%.6f".format(it) }
                            if (lat != null && lng != null) {
                                Spacer(Modifier.height(4.dp))
                                Text("Lat $lat, Lng $lng")
                            }
                            if (!item.address.isNullOrBlank()) {
                                Spacer(Modifier.height(2.dp))
                                Text(item.address!!)
                            }
                        }
                    }
                }

                Spacer(Modifier.height(12.dp))

                // 如果你要「只看 HIT」也保留入口
                TextButton(onClick = {
                    navController.navigate("${Routes.HIT_RECORDS}/${Uri.encode(plateNorm)}") { launchSingleTop = true }
                }) {
                    Text("只看 HIT（此車）")
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HitRecordsScreen(
    navController: NavHostController,
    plateArg: String?
) {
    val context = LocalContext.current
    val db = remember { AppDatabase.get(context.applicationContext) }
    val scanLogDao = remember { db.scanLogDao() }

    val plateNorm = (plateArg ?: "").trim().uppercase()
    val logs by scanLogDao.recentFlow(limit = 1200).collectAsStateWithLifecycle(initialValue = emptyList())

    val hitLogs = remember(logs, plateNorm) {
        logs.filter { it.isHit && it.plate.trim().uppercase() == plateNorm }
            .sortedByDescending { it.detectedAtEpochMs }
            .take(300)
    }

    val sdf = remember { java.text.SimpleDateFormat("yyyy/MM/dd HH:mm:ss", java.util.Locale.TAIWAN) }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("命中紀錄：$plateNorm") },
                navigationIcon = { TextButton(onClick = { navController.popBackStack() }) { Text("返回") } },
                actions = { Text("共 ${hitLogs.size} 筆", modifier = Modifier.padding(end = 12.dp)) }
            )
        }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(12.dp)) {
            if (plateNorm.isBlank()) {
                Text("（缺少車牌參數）")
                return@Column
            }
            if (hitLogs.isEmpty()) {
                Text("尚無命中紀錄")
                return@Column
            }

            Column(modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
                hitLogs.forEach { item ->
                    val timeText = sdf.format(java.util.Date(item.detectedAtEpochMs))
                    Card(
                        modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp).clickable {
                            navController.navigate("${Routes.RECORD_DETAIL}/${item.id}") { launchSingleTop = true }
                        }
                    ) {
                        Column(modifier = Modifier.padding(12.dp)) {
                            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                Text(item.plate, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                                Text("HIT", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                            }
                            Spacer(Modifier.height(4.dp))
                            Text(timeText, style = MaterialTheme.typography.bodyMedium)
                            if (!item.address.isNullOrBlank()) {
                                Spacer(Modifier.height(2.dp))
                                Text(item.address!!, style = MaterialTheme.typography.bodySmall)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun MapScreen() {
    Column(modifier = Modifier.fillMaxSize().padding(16.dp)) {
        Text("Map (placeholder)")
        Spacer(Modifier.height(8.dp))
        Text("之後接地圖功能。")
    }
}

@Composable
fun SettingsScreen() {
    Column(modifier = Modifier.fillMaxSize().padding(16.dp)) {
        Text("Settings (placeholder)")
        Spacer(Modifier.height(8.dp))
        Text("之後接設定頁。")
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun LocationStatusBar(
    activeMode: ActiveMode,
    activePlaceName: String?,
    latLngText: String?,
    addressText: String?,
    permissionStateText: String?,
    onClickPlus: () -> Unit,
    onRequestLocationPermission: () -> Unit
) {
    Surface(tonalElevation = 2.dp) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 10.dp),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Column(modifier = Modifier.weight(1f)) {
                val title = when (activeMode) {
                    ActiveMode.AUTO -> "AUTO"
                    ActiveMode.PIN -> "📍${activePlaceName ?: "未命名"}"
                }
                Text(title, style = MaterialTheme.typography.titleMedium)

                Spacer(Modifier.height(2.dp))

                val line1 = when {
                    permissionStateText != null -> permissionStateText
                    latLngText != null -> latLngText
                    else -> "定位中"
                }
                Text(line1, style = MaterialTheme.typography.bodyMedium)

                val line2 = when {
                    activeMode == ActiveMode.PIN -> ""
                    addressText != null -> addressText
                    permissionStateText != null -> "點此授權定位"
                    else -> "定位中"
                }
                if (line2.isNotBlank()) {
                    Text(
                        line2,
                        style = MaterialTheme.typography.bodySmall,
                        modifier = if (permissionStateText != null) {
                            Modifier.clickable { onRequestLocationPermission() }
                        } else Modifier
                    )
                }
            }

            Spacer(Modifier.width(12.dp))
            Button(onClick = onClickPlus) { Text("+") }
        }
    }
}

@Composable
private fun CameraPreviewWithOverlay(
    controller: CameraPipelineController,
    lifecycleOwner: androidx.lifecycle.LifecycleOwner
) {
    var previewView: PreviewView? by remember { mutableStateOf(null) }
    var overlayView: OverlayView? by remember { mutableStateOf(null) }

    AndroidView(
        modifier = Modifier.fillMaxSize(),
        factory = { ctx ->
            val root = FrameLayout(ctx).apply {
                layoutParams = ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT
                )
            }

            val pv = PreviewView(ctx).apply {
                layoutParams = FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT
                )
            }

            val ov = OverlayView(ctx).apply {
                layoutParams = FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT
                )
            }

            root.addView(pv)
            root.addView(ov)
            ov.bringToFront()

            previewView = pv
            overlayView = ov
            root
        }
    )

    DisposableEffect(previewView, overlayView, lifecycleOwner) {
        val pv = previewView
        val ov = overlayView
        if (pv != null && ov != null) {
            controller.start(
                lifecycleOwner = lifecycleOwner,
                previewView = pv,
                overlayView = ov
            )
        }
        onDispose { controller.stop() }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun PlaceBottomSheet(
    savedPlaces: List<SavedPlace>,
    activeMode: ActiveMode,
    activePlaceId: String?,
    canAddCurrent: Boolean,
    defaultNameForCurrent: String,
    onDismiss: () -> Unit,
    onRestoreAuto: () -> Unit,
    onAddCurrent: (name: String) -> Unit,
    onPickPlace: (placeId: String) -> Unit,
    onRenamePlace: (placeId: String, newName: String) -> Unit,
    onDeletePlace: (placeId: String) -> Unit
) {
    var showAddDialog by remember { mutableStateOf(false) }
    var addName by remember { mutableStateOf("") }

    var renameTargetId by remember { mutableStateOf<String?>(null) }
    var renameText by remember { mutableStateOf("") }

    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(modifier = Modifier.fillMaxWidth().padding(16.dp)) {
            Text("定位模式", style = MaterialTheme.typography.titleMedium)
            Spacer(Modifier.height(12.dp))

            ListItem(
                headlineContent = { Text("恢復預設（AUTO）") },
                trailingContent = { if (activeMode == ActiveMode.AUTO) Text("目前", style = MaterialTheme.typography.bodySmall) },
                modifier = Modifier.clickable { onRestoreAuto() }
            )

            Spacer(Modifier.height(8.dp))

            ListItem(
                headlineContent = { Text("新增目前位置") },
                modifier = Modifier.clickable(enabled = canAddCurrent) {
                    addName = defaultNameForCurrent
                    showAddDialog = true
                }
            )

            Spacer(Modifier.height(16.dp))
            Text("已保存位置", style = MaterialTheme.typography.titleMedium)
            Spacer(Modifier.height(8.dp))

            if (savedPlaces.isEmpty()) {
                Text("尚無保存位置", style = MaterialTheme.typography.bodyMedium)
                Spacer(Modifier.height(12.dp))
            } else {
                savedPlaces.forEach { p ->
                    ListItem(
                        headlineContent = { Text(p.name) },
                        supportingContent = { Text("Lat ${"%.6f".format(p.lat)}, Lng ${"%.6f".format(p.lng)}") },
                        trailingContent = {
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                TextButton(onClick = {
                                    renameTargetId = p.id
                                    renameText = p.name
                                }) { Text("改名") }

                                TextButton(onClick = { onDeletePlace(p.id) }) { Text("刪除") }
                            }
                        },
                        modifier = Modifier.clickable { onPickPlace(p.id) }
                    )

                    if (activeMode == ActiveMode.PIN && activePlaceId == p.id) {
                        Text("目前使用中", style = MaterialTheme.typography.bodySmall, modifier = Modifier.padding(start = 16.dp))
                    }
                }
            }

            Spacer(Modifier.height(24.dp))
        }
    }

    if (showAddDialog) {
        AlertDialog(
            onDismissRequest = { showAddDialog = false },
            confirmButton = {
                TextButton(onClick = {
                    showAddDialog = false
                    val name = addName.trim().ifBlank { "未命名位置" }
                    onAddCurrent(name)
                }) { Text("保存") }
            },
            dismissButton = { TextButton(onClick = { showAddDialog = false }) { Text("取消") } },
            title = { Text("新增位置") },
            text = {
                OutlinedTextField(
                    value = addName,
                    onValueChange = { addName = it },
                    singleLine = true
                )
            }
        )
    }

    val rid = renameTargetId
    if (rid != null) {
        AlertDialog(
            onDismissRequest = { renameTargetId = null },
            confirmButton = {
                TextButton(onClick = {
                    val newName = renameText.trim()
                    if (newName.isNotBlank()) onRenamePlace(rid, newName)
                    renameTargetId = null
                }) { Text("保存") }
            },
            dismissButton = { TextButton(onClick = { renameTargetId = null }) { Text("取消") } },
            title = { Text("改名") },
            text = {
                OutlinedTextField(
                    value = renameText,
                    onValueChange = { renameText = it },
                    singleLine = true
                )
            }
        )
    }
}

@Composable
fun ImportScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val vm: com.example.platerecognitiondemo.repo.ImportViewModel =
        androidx.lifecycle.viewmodel.compose.viewModel()

    val latest by vm.latestLog.collectAsState()
    val logs by vm.recentLogs.collectAsState()

    var errMsg by remember { mutableStateOf<String?>(null) }

    val pickDbf = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            try {
                context.contentResolver.takePersistableUriPermission(
                    uri,
                    android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION
                )
            } catch (_: Throwable) {
            }

            vm.importFromUri(uri) { t ->
                errMsg = t.message ?: t.javaClass.simpleName
            }
        }
    }

    Column(modifier = Modifier.fillMaxSize().padding(16.dp)) {
        Text("Import (DBF)", style = MaterialTheme.typography.titleLarge)
        Spacer(Modifier.height(12.dp))

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp)) {
                val status = latest?.status ?: "尚未更新"
                val timeText = latest?.finishedAtEpochMs?.let { ms ->
                    val sdf = java.text.SimpleDateFormat("yyyy/MM/dd HH:mm", java.util.Locale.TAIWAN)
                    sdf.format(java.util.Date(ms))
                } ?: "-"

                Text("狀態：$status")
                Text("時間：$timeText")
                Text("檔案筆數：${latest?.recordCountInFile ?: 0}")
                Text("存入筆數：${latest?.storedCount ?: 0}")
                if (!latest?.message.isNullOrBlank()) {
                    Spacer(Modifier.height(6.dp))
                    Text("訊息：${latest?.message}", color = MaterialTheme.colorScheme.error)
                }
            }
        }

        Spacer(Modifier.height(12.dp))

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = { pickDbf.launch(arrayOf("*/*")) }) { Text("選擇 DBF 並更新") }
            OutlinedButton(onClick = onBack) { Text("Back") }
        }

        if (errMsg != null) {
            Spacer(Modifier.height(10.dp))
            Text("錯誤：$errMsg", color = MaterialTheme.colorScheme.error)
        }

        Spacer(Modifier.height(18.dp))
        Text("最近更新紀錄", style = MaterialTheme.typography.titleMedium)
        Spacer(Modifier.height(8.dp))

        val shown = logs.take(10)
        if (shown.isEmpty()) {
            Text("尚無紀錄")
        } else {
            shown.forEach { log ->
                Card(modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp)) {
                    Column(modifier = Modifier.padding(12.dp)) {
                        val sdf = java.text.SimpleDateFormat("yyyy/MM/dd HH:mm", java.util.Locale.TAIWAN)
                        Text("時間：${sdf.format(java.util.Date(log.finishedAtEpochMs))}")
                        Text("狀態：${log.status}")
                        Text("檔案筆數：${log.recordCountInFile} / 存入：${log.storedCount}")
                        if (!log.sourceDateText.isNullOrBlank()) Text("來源日期：${log.sourceDateText}")
                        if (!log.message.isNullOrBlank()) Text("訊息：${log.message}")
                    }
                }
            }
        }
    }
}

private fun cropBumperPreviewFromGreenBoxV2(
    path: String,
    plateBoxNorm: android.graphics.RectF?,
    maxDecodeW: Int = 1920
): Bitmap? {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(path, bounds)
    val srcW0 = bounds.outWidth
    val srcH0 = bounds.outHeight
    if (srcW0 <= 0 || srcH0 <= 0) return null

    val inSample = run {
        var s = 1
        while (srcW0 / s > maxDecodeW) s *= 2
        if (s < 1) 1 else s
    }

    val bmp = BitmapFactory.decodeFile(
        path,
        BitmapFactory.Options().apply {
            inSampleSize = inSample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
    ) ?: return null

    val w = bmp.width
    val h = bmp.height
    if (w <= 2 || h <= 2) return bmp

    val box = plateBoxNorm ?: return bmp

    val boxL = (box.left * w).coerceIn(0f, (w - 2).toFloat())
    val boxT = (box.top * h).coerceIn(0f, (h - 2).toFloat())
    val boxR = (box.right * w).coerceIn(boxL + 1f, (w - 1).toFloat())
    val boxB = (box.bottom * h).coerceIn(boxT + 1f, (h - 1).toFloat())

    val boxW = (boxR - boxL).coerceAtLeast(2f)
    val boxH = (boxB - boxT).coerceAtLeast(2f)

    val cx = (boxL + boxR) * 0.5f
    val cy = (boxT + boxB) * 0.5f

    val topF = 4.15f
    val bottomF = 3.45f
    val plateMul = 3.0f

    val cropTop = (cy - boxH * topF).toInt().coerceIn(0, h - 2)
    val cropBottom = (cy + boxH * bottomF).toInt().coerceIn(cropTop + 2, h)

    val wantW = (boxW * plateMul).toInt().coerceIn(2, w)
    var left = (cx - wantW * 0.5f).toInt()
    var right = left + wantW

    if (left < 0) {
        right -= left
        left = 0
    }
    if (right > w) {
        val d = right - w
        left = (left - d).coerceAtLeast(0)
        right = w
    }

    val cropW = (right - left).coerceAtLeast(2)
    val cropH = (cropBottom - cropTop).coerceAtLeast(2)

    Log.d(
        "CROPDBG",
        "decode=${w}x$h boxPx=(${boxL.toInt()},${boxT.toInt()},${boxR.toInt()},${boxB.toInt()}) crop=($left,$cropTop,$right,$cropBottom)"
    )

    return try {
        Bitmap.createBitmap(bmp, left, cropTop, cropW, cropH)
    } catch (_: Throwable) {
        bmp
    }
}