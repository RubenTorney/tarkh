package dev.quanta.quanta_app

import android.os.BatteryManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class SystemTelemetryTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun formatSocModelCombinesManufacturerAndModelWithoutDuplication() {
        assertEquals("Qualcomm SM8650", SystemTelemetry.formatSocModel("Qualcomm", "SM8650", "qcom"))
        assertEquals("Qualcomm SM8650", SystemTelemetry.formatSocModel("Qualcomm", "Qualcomm SM8650", "qcom"))
        assertEquals("Tensor G4", SystemTelemetry.formatSocModel("unknown", "Tensor G4", "zuma"))
        assertEquals("qcom", SystemTelemetry.formatSocModel(null, "", "qcom"))
        assertNull(SystemTelemetry.formatSocModel("unknown", "  ", "unknown"))
    }

    @Test
    fun readCpuFreqsMhzFindsPrimeCoreCapAndHandlesMissingSysfsSafely() {
        val missingRoot = File(tempFolder.root, "nonexistent-cpu")
        val (missingCap, missingCur) = SystemTelemetry.readCpuFreqsMhz(missingRoot)
        assertNull(missingCap)
        assertNull(missingCur)

        val cpuRoot = tempFolder.newFolder("cpu")
        fun writeCore(idx: Int, maxKhz: String, curKhz: String) {
            val dir = File(cpuRoot, "cpu$idx/cpufreq").apply { mkdirs() }
            File(dir, "scaling_max_freq").writeText("$maxKhz\n")
            File(dir, "scaling_cur_freq").writeText("$curKhz\n")
        }
        writeCore(0, "2265600", "1800000")
        writeCore(2, "3148800", "2950000")
        writeCore(7, "3398400", "3190000")
        // Non-numeric entry should be ignored safely
        File(cpuRoot, "cpuidle").mkdirs()

        val (capMhz, curMhz) = SystemTelemetry.readCpuFreqsMhz(cpuRoot)
        assertEquals(3398, capMhz)
        assertEquals(3190, curMhz)
    }

    @Test
    fun readCpuDieTempCPrioritizesCpuDieOverSkinAndIgnoresBatteryZones() {
        val missingRoot = File(tempFolder.root, "nonexistent-thermal")
        assertNull(SystemTelemetry.readCpuDieTempC(missingRoot))

        val thermalRoot = tempFolder.newFolder("thermal")
        fun writeZone(idx: Int, type: String, rawTemp: String) {
            val z = File(thermalRoot, "thermal_zone$idx").apply { mkdirs() }
            File(z, "type").writeText("$type\n")
            File(z, "temp").writeText("$rawTemp\n")
        }
        writeZone(0, "battery", "34200")
        writeZone(1, "xo-therm", "37800")
        writeZone(2, "cpuss-0", "76400")
        writeZone(3, "cpu-1-2-1", "81260")
        writeZone(4, "usb-therm", "95000")

        val dieTemp = SystemTelemetry.readCpuDieTempC(thermalRoot)
        assertEquals(81.3, dieTemp!!, 0.05)

        // When only secondary skin/xo zone is readable, fall back to it cleanly
        val skinOnlyRoot = tempFolder.newFolder("thermal-skin")
        val z0 = File(skinOnlyRoot, "thermal_zone0").apply { mkdirs() }
        File(z0, "type").writeText("xo-therm\n")
        File(z0, "temp").writeText("385\n") // tenths of degree C
        assertEquals(38.5, SystemTelemetry.readCpuDieTempC(skinOnlyRoot)!!, 0.05)
    }

    @Test
    fun batteryHelpersComputePctAndChargingSafely() {
        assertEquals(84, SystemTelemetry.computeBatteryPct(84, 100, null))
        assertEquals(50, SystemTelemetry.computeBatteryPct(1, 2, null))
        assertEquals(73, SystemTelemetry.computeBatteryPct(null, null, 73))
        assertNull(SystemTelemetry.computeBatteryPct(-1, 100, -1))

        assertTrue(SystemTelemetry.computeIsCharging(BatteryManager.BATTERY_STATUS_CHARGING, 0, false) == true)
        assertTrue(SystemTelemetry.computeIsCharging(BatteryManager.BATTERY_STATUS_FULL, 0, false) == true)
        assertFalse(SystemTelemetry.computeIsCharging(BatteryManager.BATTERY_STATUS_DISCHARGING, 0, true) == true)
        assertTrue(SystemTelemetry.computeIsCharging(null, 2, null) == true)
        assertFalse(SystemTelemetry.computeIsCharging(null, 0, null) == true)
        assertNull(SystemTelemetry.computeIsCharging(null, null, null))
    }
}
