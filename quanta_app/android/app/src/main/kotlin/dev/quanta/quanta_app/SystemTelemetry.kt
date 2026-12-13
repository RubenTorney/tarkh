package dev.quanta.quanta_app

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import java.io.File
import java.util.Locale
import kotlin.math.round

internal data class BatteryTelemetry(
    val watts: Double?,
    val tempC: Double?,
    val pct: Int?,
    val isCharging: Boolean?,
)

internal data class HardwareSnapshot(
    val manufacturer: String?,
    val model: String?,
    val socModel: String?,
    val osVersion: String?,
    val cpuCores: Int,
)

/**
 * Strictly anonymous hardware, battery, CPU frequency, and thermal readers.
 *
 * Privacy invariant: reads ONLY anonymous silicon/OS metadata (`Build.MANUFACTURER`,
 * `Build.MODEL`, `Build.SOC_*`, `Build.HARDWARE`, OS version, core count) and
 * best-effort thermal/frequency counters. NEVER reads user device names, serials,
 * IMEI, Android ID, MAC/IP addresses, or user file paths.
 */
internal object SystemTelemetry {
    private val ignoredThermalSubstrings = listOf(
        "battery",
        "bms",
        "chg",
        "charger",
        "usb",
        "wifi",
        "wlan",
        "modem",
        "pa-therm",
        "pa_therm",
        "flash",
        "camera",
        "display",
    )

    private val primaryCpuThermalSubstrings = listOf(
        "cpuss",
        "cpu-",
        "cpu_",
        "cpu0",
        "cpu1",
        "cpu7",
        "big-core",
        "prime",
        "soc",
        "tsens",
        "mtktscpu",
        "exynos-cpu",
        "ap_ntc",
        "ap-ntc",
    )

    private val secondaryThermalSubstrings = listOf(
        "xo-therm",
        "xo_therm",
        "skin",
        "quiet-therm",
        "quiet_therm",
        "sys-therm",
        "sys_therm",
        "therm-soc",
    )

    fun cleanAnonymousToken(raw: String?): String? {
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty() || trimmed.equals("unknown", ignoreCase = true)) {
            return null
        }
        return trimmed
    }

    fun formatSocModel(
        socManufacturer: String?,
        socModel: String?,
        hardwareFallback: String?,
    ): String? {
        val mfg = cleanAnonymousToken(socManufacturer)
        val model = cleanAnonymousToken(socModel)
        val combined = when {
            mfg != null && model != null -> {
                if (model.startsWith(mfg, ignoreCase = true)) model else "$mfg $model"
            }
            model != null -> model
            mfg != null -> mfg
            else -> null
        }
        return combined ?: cleanAnonymousToken(hardwareFallback)
    }

    fun readHardwareSnapshot(): HardwareSnapshot {
        val manufacturer = runCatching { cleanAnonymousToken(Build.MANUFACTURER) }.getOrNull()
        val model = runCatching { cleanAnonymousToken(Build.MODEL) }.getOrNull()
        val socModel = runCatching {
            val socMfg = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER else null
            val socMod = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else null
            formatSocModel(socMfg, socMod, Build.HARDWARE)
        }.getOrNull()
        val osVersion = runCatching {
            val release = cleanAnonymousToken(Build.VERSION.RELEASE)
            val sdk = Build.VERSION.SDK_INT
            when {
                release != null && sdk > 0 -> "Android $release (SDK $sdk)"
                sdk > 0 -> "Android (SDK $sdk)"
                release != null -> "Android $release"
                else -> null
            }
        }.getOrNull()
        val cores = runCatching { Runtime.getRuntime().availableProcessors().coerceAtLeast(1) }
            .getOrDefault(1)
        return HardwareSnapshot(
            manufacturer = manufacturer,
            model = model,
            socModel = socModel,
            osVersion = osVersion,
            cpuCores = cores,
        )
    }

    fun computeBatteryPct(level: Int?, scale: Int?, capacityProperty: Int?): Int? {
        if (level != null && scale != null && level >= 0 && scale > 0) {
            return ((level * 100) / scale).coerceIn(0, 100)
        }
        if (capacityProperty != null && capacityProperty in 0..100) {
            return capacityProperty
        }
        return null
    }

    fun computeIsCharging(status: Int?, plugged: Int?, managerCharging: Boolean?): Boolean? {
        if (status != null && status != -1) {
            if (status == BatteryManager.BATTERY_STATUS_CHARGING ||
                status == BatteryManager.BATTERY_STATUS_FULL
            ) {
                return true
            }
            if (status == BatteryManager.BATTERY_STATUS_DISCHARGING ||
                status == BatteryManager.BATTERY_STATUS_NOT_CHARGING
            ) {
                return false
            }
        }
        if (plugged != null && plugged >= 0) {
            return plugged > 0
        }
        return managerCharging
    }

    fun readBatteryTelemetry(appContext: Context): BatteryTelemetry {
        val sticky = runCatching {
            appContext.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        }.getOrNull()

        val tempTenths = sticky?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            ?.takeIf { it > -1000 && it < 2000 }
            ?: runCatching {
                File("/sys/class/power_supply/battery/temp").readText().trim().toIntOrNull()
            }.getOrNull()?.takeIf { it > -1000 && it < 2000 }
        val tempC = tempTenths?.let { round(it.toDouble()) / 10.0 }

        val voltageVolts: Double? = sticky?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1)
            ?.takeIf { it in 2000..15000 }
            ?.let { it / 1000.0 }
            ?: runCatching {
                val raw = File("/sys/class/power_supply/battery/voltage_now").readText().trim().toLongOrNull()
                when {
                    raw == null || raw <= 0L -> null
                    raw > 100_000L -> raw / 1_000_000.0
                    raw in 2000L..15000L -> raw / 1000.0
                    else -> null
                }
            }.getOrNull()

        val batteryMgr = runCatching { appContext.getSystemService(BatteryManager::class.java) }.getOrNull()
        val rawCurrent: Long? = runCatching {
            val prop = batteryMgr?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
            if (prop != null && prop != Int.MIN_VALUE && prop != 0) prop.toLong() else null
        }.getOrNull() ?: runCatching {
            File("/sys/class/power_supply/battery/current_now").readText().trim().toLongOrNull()
                ?.takeIf { it != 0L }
        }.getOrNull()

        val watts: Double? = if (voltageVolts != null && rawCurrent != null) {
            val absCur = kotlin.math.abs(rawCurrent).toDouble()
            // Android BATTERY_PROPERTY_CURRENT_NOW is documented in microamperes,
            // while some OEM kernels report milliamperes (e.g. 850 mA vs 850000 uA).
            val amps = if (absCur > 20_000.0) absCur / 1_000_000.0 else absCur / 1_000.0
            val w = amps * voltageVolts
            if (w in 0.05..60.0) round(w * 100.0) / 100.0 else null
        } else null

        val level = sticky?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)?.takeIf { it >= 0 }
        val scale = sticky?.getIntExtra(BatteryManager.EXTRA_SCALE, -1)?.takeIf { it > 0 }
        val capacityProp = runCatching {
            batteryMgr?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
                ?.takeIf { it in 0..100 }
        }.getOrNull()
        val pct = computeBatteryPct(level, scale, capacityProp)

        val status = sticky?.getIntExtra(BatteryManager.EXTRA_STATUS, -1)?.takeIf { it >= 0 }
        val plugged = sticky?.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1)?.takeIf { it >= 0 }
        val mgrCharging = runCatching { batteryMgr?.isCharging }.getOrNull()
        val isCharging = computeIsCharging(status, plugged, mgrCharging)

        return BatteryTelemetry(
            watts = watts,
            tempC = tempC,
            pct = pct,
            isCharging = isCharging,
        )
    }

    /**
     * Best-effort read of prime/big CPU ceiling (`scaling_max_freq`) and current frequency
     * (`scaling_cur_freq`) in MHz across `/sys/devices/system/cpu/cpu*`.
     * Returns `(null, null)` cleanly when blocked by SELinux.
     */
    fun readCpuFreqsMhz(cpuRoot: File = File("/sys/devices/system/cpu")): Pair<Int?, Int?> {
        var maxCapMhz: Int? = null
        var maxCurMhz: Int? = null
        runCatching {
            val entries = cpuRoot.listFiles { file ->
                val name = file.name
                name.startsWith("cpu") && name.length > 3 && name.drop(3).all(Char::isDigit)
            } ?: return@runCatching
            for (cpuDir in entries.take(32)) {
                val cpufreq = File(cpuDir, "cpufreq")
                val capMhz = readFreqMhzFile(File(cpufreq, "scaling_max_freq"))
                if (capMhz != null && (maxCapMhz == null || capMhz > maxCapMhz)) {
                    maxCapMhz = capMhz
                }
                val curMhz = readFreqMhzFile(File(cpufreq, "scaling_cur_freq"))
                if (curMhz != null && (maxCurMhz == null || curMhz > maxCurMhz)) {
                    maxCurMhz = curMhz
                }
            }
        }
        return maxCapMhz to maxCurMhz
    }

    private fun readFreqMhzFile(file: File): Int? = runCatching {
        if (!file.isFile || !file.canRead()) return@runCatching null
        val khz = file.readText().trim().toLongOrNull() ?: return@runCatching null
        if (khz < 100_000L || khz > 10_000_000L) return@runCatching null
        (khz / 1000L).toInt()
    }.getOrNull()

    /**
     * Best-effort read of CPU die / SoC / skin thermal zone temperature in °C.
     * Returns `null` cleanly when blocked by SELinux.
     */
    fun readCpuDieTempC(thermalRoot: File = File("/sys/class/thermal")): Double? {
        var primaryPeak: Double? = null
        var secondaryPeak: Double? = null
        runCatching {
            val zones = thermalRoot.listFiles { file ->
                file.name.startsWith("thermal_zone")
            } ?: return@runCatching
            for (zone in zones.take(64)) {
                val type = runCatching {
                    val f = File(zone, "type")
                    if (f.isFile && f.canRead()) f.readText().trim().lowercase(Locale.ROOT) else null
                }.getOrNull() ?: continue
                if (ignoredThermalSubstrings.any { type.contains(it) }) continue
                val isPrimary = primaryCpuThermalSubstrings.any { type.contains(it) }
                val isSecondary = !isPrimary && secondaryThermalSubstrings.any { type.contains(it) }
                if (!isPrimary && !isSecondary) continue

                val tempC = readThermalZoneTempC(File(zone, "temp")) ?: continue
                if (isPrimary) {
                    if (primaryPeak == null || tempC > primaryPeak) primaryPeak = tempC
                } else {
                    if (secondaryPeak == null || tempC > secondaryPeak) secondaryPeak = tempC
                }
            }
        }
        val chosen = primaryPeak ?: secondaryPeak ?: return null
        return round(chosen * 10.0) / 10.0
    }

    private fun readThermalZoneTempC(file: File): Double? = runCatching {
        if (!file.isFile || !file.canRead()) return@runCatching null
        val raw = file.readText().trim().toLongOrNull() ?: return@runCatching null
        val c = when {
            raw >= 1000L -> raw / 1000.0
            raw in 100L..999L -> raw / 10.0
            raw in 5L..125L -> raw.toDouble()
            else -> return@runCatching null
        }
        if (c in 5.0..125.0) c else null
    }.getOrNull()
}
