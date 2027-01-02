package dev.quanta.quanta_app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CpuTopologyProfileTest {

    @Test
    fun parsesCpuPartsFromAndroidProcCpuinfo() {
        val sample = """
            processor	: 0
            BogoMIPS	: 26.00
            CPU implementer	: 0x41
            CPU part	: 0xd87

            processor	: 7
            CPU implementer	: 0x41
            CPU part	: 0xd87
        """.trimIndent()
        val parts = EngineProcess.parseCpuPartsFromCpuinfo(sample)
        assertEquals(0xd87, parts[0])
        assertEquals(0xd87, parts[7])
    }

    @Test
    fun classifiesDimensity8400UltraAllBigCoreWithoutDroppingLowerCluster() {
        // POCO X7 Pro: 4x A725 @ 2.10 GHz + 3x A725 @ 3.00 GHz + 1x A725 @ 3.25 GHz
        val allowed = (0..7).toList()
        val freqs = mapOf(
            0 to 2_100_000L, 1 to 2_100_000L, 2 to 2_100_000L, 3 to 2_100_000L,
            4 to 3_000_000L, 5 to 3_000_000L, 6 to 3_000_000L, 7 to 3_250_000L,
        )
        val parts = allowed.associateWith { 0xd87 }
        val topo = EngineProcess.classifyCpuTopology(allowed, freqs, parts)
        assertEquals(8, topo.fastCpus.size)
        assertEquals(0, topo.littleCount)
        assertTrue(topo.isAllBigCore)
        assertEquals(6, topo.recommendedDecodeThreads)
        assertEquals(7, topo.recommendedPrefillThreads)
        assertEquals(7, topo.nonPrimeBigCount) // unlocks Fast Cool Eco (4T, 0% duty penalty)
        assertEquals(7, topo.fastCpus.first()) // fastest prime core ranked first
    }

    @Test
    fun classifiesSnapdragon8EliteWithoutDroppingOryonMCores() {
        // Snapdragon 8 Elite: 6x Oryon-M @ 3.53 GHz + 2x Oryon-L @ 4.32 GHz (all part 0x002)
        val allowed = (0..7).toList()
        val freqs = mapOf(
            0 to 3_532_800L, 1 to 3_532_800L, 2 to 3_532_800L,
            3 to 3_532_800L, 4 to 3_532_800L, 5 to 3_532_800L,
            6 to 4_320_000L, 7 to 4_320_000L,
        )
        val parts = allowed.associateWith { 0x002 }
        val topo = EngineProcess.classifyCpuTopology(allowed, freqs, parts)
        assertEquals(8, topo.fastCpus.size)
        assertEquals(0, topo.littleCount)
        assertTrue(topo.isAllBigCore)
        assertEquals(6, topo.recommendedDecodeThreads)
        assertEquals(7, topo.recommendedPrefillThreads)
        assertEquals(6, topo.nonPrimeBigCount)
    }

    @Test
    fun preservesExactGalaxyS24UltraBehaviorZeroRegression() {
        // Samsung Galaxy S24 Ultra (SD8G3): 2x A520 + 5x A720 + 1x X4
        val allowed = (0..7).toList()
        val freqs = mapOf(
            0 to 2_265_600L, 1 to 2_265_600L,
            2 to 2_956_800L, 3 to 2_956_800L,
            4 to 3_148_800L, 5 to 3_148_800L, 6 to 3_148_800L,
            7 to 3_398_400L,
        )
        val parts = mapOf(
            0 to 0xd80, 1 to 0xd80,
            2 to 0xd81, 3 to 0xd81, 4 to 0xd81, 5 to 0xd81, 6 to 0xd81,
            7 to 0xd82,
        )
        val topo = EngineProcess.classifyCpuTopology(allowed, freqs, parts)
        assertEquals(6, topo.fastCpus.size)
        assertEquals(2, topo.littleCount)
        assertFalse(topo.isAllBigCore)
        assertEquals(6, topo.recommendedDecodeThreads)
        assertEquals(6, topo.recommendedPrefillThreads)
        assertEquals(5, topo.nonPrimeBigCount)
    }

    @Test
    fun classifiesExynos2400AndTensorG4G5Accurately() {
        // Exynos 2400: 4x A520 + 3x A720 + 2x A720 + 1x X4 (10 cores)
        val exAllowed = (0..9).toList()
        val exFreqs = mapOf(
            0 to 1_950_000L, 1 to 1_950_000L, 2 to 1_950_000L, 3 to 1_950_000L,
            4 to 2_600_000L, 5 to 2_600_000L, 6 to 2_600_000L,
            7 to 2_900_000L, 8 to 2_900_000L, 9 to 3_210_000L,
        )
        val exParts = mapOf(
            0 to 0xd80, 1 to 0xd80, 2 to 0xd80, 3 to 0xd80,
            4 to 0xd81, 5 to 0xd81, 6 to 0xd81, 7 to 0xd81, 8 to 0xd81, 9 to 0xd82,
        )
        val ex = EngineProcess.classifyCpuTopology(exAllowed, exFreqs, exParts)
        assertEquals(6, ex.fastCpus.size)
        assertEquals(4, ex.littleCount)
        assertEquals(6, ex.recommendedDecodeThreads)
        assertEquals(5, ex.nonPrimeBigCount)

        // Tensor G4: 4x A520 + 3x A720 + 1x X4
        val g4 = EngineProcess.classifyCpuTopology(
            (0..7).toList(),
            mapOf(
                0 to 1_920_000L, 1 to 1_920_000L, 2 to 1_920_000L, 3 to 1_920_000L,
                4 to 2_600_000L, 5 to 2_600_000L, 6 to 2_600_000L, 7 to 3_100_000L,
            ),
            mapOf(
                0 to 0xd80, 1 to 0xd80, 2 to 0xd80, 3 to 0xd80,
                4 to 0xd81, 5 to 0xd81, 6 to 0xd81, 7 to 0xd82,
            ),
        )
        assertEquals(4, g4.fastCpus.size)
        assertEquals(4, g4.littleCount)
        assertEquals(4, g4.recommendedDecodeThreads)
    }

    @Test
    fun preservesAllBigCoreWhenOneCoreLacksCpuPartId() {
        // P1 #7 regression guard: 1 core temporarily missing CPU part on Dimensity 8400
        val allowed = (0..7).toList()
        val freqs = mapOf(
            0 to 2_100_000L, 1 to 2_100_000L, 2 to 2_100_000L, 3 to 2_100_000L,
            4 to 3_000_000L, 5 to 3_000_000L, 6 to 3_000_000L, 7 to 3_250_000L,
        )
        val parts = (0..6).associateWith { 0xd87 } // cpu7 temporarily missing in /proc/cpuinfo
        val topo = EngineProcess.classifyCpuTopology(allowed, freqs, parts)
        assertEquals(8, topo.fastCpus.size)
        assertEquals(0, topo.littleCount)
        assertTrue(topo.isAllBigCore)
        assertEquals(6, topo.recommendedDecodeThreads)
        assertEquals(7, topo.recommendedPrefillThreads)
    }
}
