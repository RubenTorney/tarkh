package dev.quanta.quanta_app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class LiveCameraCodecTest {

    private fun buildSolidNv21(w: Int, h: Int, y: Int, u: Int, v: Int): ByteArray {
        val nv21 = ByteArray(w * h * 3 / 2)
        val ySize = w * h
        for (i in 0 until ySize) nv21[i] = y.toByte()
        var idx = ySize
        while (idx + 1 < nv21.size) {
            nv21[idx] = v.toByte()
            nv21[idx + 1] = u.toByte()
            idx += 2
        }
        return nv21
    }

    private fun buildQuadrantLumaNv21(w: Int, h: Int): ByteArray {
        // 4 distinct luma quadrants (neutral chroma U=128, V=128):
        // TL=20, TR=90, BL=170, BR=240
        val nv21 = ByteArray(w * h * 3 / 2)
        val halfW = w / 2
        val halfH = h / 2
        for (row in 0 until h) {
            for (col in 0 until w) {
                val luma = when {
                    row < halfH && col < halfW -> 20
                    row < halfH && col >= halfW -> 90
                    row >= halfH && col < halfW -> 170
                    else -> 240
                }
                nv21[row * w + col] = luma.toByte()
            }
        }
        for (i in w * h until nv21.size) {
            nv21[i] = 128.toByte()
        }
        return nv21
    }

    private fun redOf(argb: Int): Int = (argb ushr 16) and 0xFF
    private fun greenOf(argb: Int): Int = (argb ushr 8) and 0xFF
    private fun blueOf(argb: Int): Int = argb and 0xFF

    @Test
    fun yuvToArgbMatchesBt601PrimaryColorsWithinTolerance() {
        // Black, White, Red, Green, Blue in full-range JPEG BT.601
        val samples = listOf(
            Triple(Triple(0, 128, 128), Triple(0, 0, 0), "black"),
            Triple(Triple(255, 128, 128), Triple(255, 255, 255), "white"),
            Triple(Triple(76, 85, 255), Triple(255, 0, 0), "red"),
            Triple(Triple(150, 44, 21), Triple(0, 255, 0), "green"),
            Triple(Triple(29, 255, 107), Triple(0, 0, 255), "blue"),
        )
        for ((yuv, expectedRgb, name) in samples) {
            val argb = LiveCameraNv21Codec.yuvToArgb(yuv.first, yuv.second, yuv.third)
            assertEquals("Alpha must be 0xFF for $name", 0xFF, (argb ushr 24) and 0xFF)
            assertTrue("Red mismatch for $name: got ${redOf(argb)}", abs(redOf(argb) - expectedRgb.first) <= 2)
            assertTrue("Green mismatch for $name: got ${greenOf(argb)}", abs(greenOf(argb) - expectedRgb.second) <= 2)
            assertTrue("Blue mismatch for $name: got ${blueOf(argb)}", abs(blueOf(argb) - expectedRgb.third) <= 2)
        }
    }

    @Test
    fun singlePassDecodeScalesAndRotatesUprightWithOptionalMirror() {
        val nv21 = buildQuadrantLumaNv21(640, 480)

        // Back camera portrait (90 deg CW): 640x480 -> upright 252x336 (fast) and 384x512 (HD)
        val fastBack = LiveCameraNv21Codec.decodeNv21ToScaledUprightArgb(
            nv21 = nv21,
            srcW = 640,
            srcH = 480,
            maxDim = 336,
            rotationDeg = 90,
            mirrorHorizontal = false,
        )
        assertNotNull(fastBack)
        assertEquals(252, fastBack!!.width)
        assertEquals(336, fastBack.height)

        // After 90 deg CW: old BL(170) -> TL, old TL(20) -> TR, old BR(240) -> BL, old TR(90) -> BR
        fun sample(f: LiveCameraNv21Codec.ArgbFrame, rx: Double, ry: Double): Int {
            val px = (f.width * rx).toInt().coerceIn(0, f.width - 1)
            val py = (f.height * ry).toInt().coerceIn(0, f.height - 1)
            return redOf(f.pixels[py * f.width + px])
        }
        assertTrue("90 CW TL should be ~170, got ${sample(fastBack, 0.25, 0.25)}", abs(sample(fastBack, 0.25, 0.25) - 170) <= 2)
        assertTrue("90 CW TR should be ~20, got ${sample(fastBack, 0.75, 0.25)}", abs(sample(fastBack, 0.75, 0.25) - 20) <= 2)
        assertTrue("90 CW BL should be ~240, got ${sample(fastBack, 0.25, 0.75)}", abs(sample(fastBack, 0.25, 0.75) - 240) <= 2)
        assertTrue("90 CW BR should be ~90, got ${sample(fastBack, 0.75, 0.75)}", abs(sample(fastBack, 0.75, 0.75) - 90) <= 2)

        // HD mode (maxDim = 512) -> crisp 384x512 upright frame
        val hdBack = LiveCameraNv21Codec.decodeNv21ToScaledUprightArgb(
            nv21 = nv21,
            srcW = 640,
            srcH = 480,
            maxDim = 512,
            rotationDeg = 90,
            mirrorHorizontal = false,
        )
        assertNotNull(hdBack)
        assertEquals(384, hdBack!!.width)
        assertEquals(512, hdBack.height)

        // Front camera portrait (270 deg CW + horizontal mirror):
        // 270 CW puts TR(90)->TL, BR(240)->TR, TL(20)->BL, BL(170)->BR.
        // Horizontal mirror swaps L<->R: BR(240)->TL, TR(90)->TR, BL(170)->BL, TL(20)->BR.
        val frontMirror = LiveCameraNv21Codec.decodeNv21ToScaledUprightArgb(
            nv21 = nv21,
            srcW = 640,
            srcH = 480,
            maxDim = 336,
            rotationDeg = 270,
            mirrorHorizontal = true,
        )
        assertNotNull(frontMirror)
        assertEquals(252, frontMirror!!.width)
        assertEquals(336, frontMirror.height)
        assertTrue("270+mirror TL should be ~240, got ${sample(frontMirror, 0.25, 0.25)}", abs(sample(frontMirror, 0.25, 0.25) - 240) <= 2)
        assertTrue("270+mirror TR should be ~90, got ${sample(frontMirror, 0.75, 0.25)}", abs(sample(frontMirror, 0.75, 0.25) - 90) <= 2)
        assertTrue("270+mirror BL should be ~170, got ${sample(frontMirror, 0.25, 0.75)}", abs(sample(frontMirror, 0.25, 0.75) - 170) <= 2)
        assertTrue("270+mirror BR should be ~20, got ${sample(frontMirror, 0.75, 0.75)}", abs(sample(frontMirror, 0.75, 0.75) - 20) <= 2)

        // Solid color preserves exact chroma under 180 deg rotation
        val solidRed = buildSolidNv21(320, 240, y = 76, u = 85, v = 255)
        val rot180 = LiveCameraNv21Codec.decodeNv21ToScaledUprightArgb(
            nv21 = solidRed,
            srcW = 320,
            srcH = 240,
            maxDim = 336,
            rotationDeg = 180,
            mirrorHorizontal = false,
        )
        assertNotNull(rot180)
        assertEquals(320, rot180!!.width)
        assertEquals(240, rot180.height)
        val center = rot180.pixels[(rot180.height / 2) * rot180.width + rot180.width / 2]
        assertTrue("Center red expected >=252, got ${redOf(center)}", redOf(center) >= 252)
        assertTrue("Center green expected <=2, got ${greenOf(center)}", greenOf(center) <= 2)
        assertTrue("Center blue expected <=2, got ${blueOf(center)}", blueOf(center) <= 2)
    }

    @Test
    fun sceneStabilizerWaitsForMotionToSettle450msAndRejectsBlurOrReturnToSameScene() {
        val stabilizer = LiveSceneStabilizer()
        fun flatGrid(v: Int) = IntArray(192) { v }

        // Baseline steady scene at t=0
        assertFalse(stabilizer.evaluate(flatGrid(40), 0L).stabilized)
        assertFalse(stabilizer.evaluate(flatGrid(42), 200L).stabilized)

        // Active motion: must NOT emit while moving!
        assertFalse(stabilizer.evaluate(flatGrid(110), 400L).stabilized)
        assertFalse(stabilizer.evaluate(flatGrid(185), 600L).stabilized)

        // Settles on new scene (luma ~190) at t=800
        assertFalse(stabilizer.evaluate(flatGrid(190), 800L).stabilized)
        // Still only 200 ms calm -> wait
        assertFalse(stabilizer.evaluate(flatGrid(191), 1000L).stabilized)
        // Still only 400 ms calm -> wait
        assertFalse(stabilizer.evaluate(flatGrid(190), 1200L).stabilized)
        // At 1260 ms -> 460 ms calm >= 450 ms -> STABILIZED!
        val settled = stabilizer.evaluate(flatGrid(191), 1260L)
        assertTrue("Expected stabilized emission after 460 ms calm", settled.stabilized)
        assertTrue("Expected significant sceneDelta, got ${settled.sceneDelta}", settled.sceneDelta >= 0.5)

        // Brief wave of hand that returns to exact same settled scene (~190) must NOT emit
        assertFalse(stabilizer.evaluate(flatGrid(60), 3500L).stabilized)
        assertFalse(stabilizer.evaluate(flatGrid(189), 3700L).stabilized)
        assertFalse(stabilizer.evaluate(flatGrid(190), 3900L).stabilized)
        assertFalse(stabilizer.evaluate(flatGrid(190), 4300L).stabilized)

        // Second real scene change inside 2000 ms cooldown waits until cooldown passes
        stabilizer.reset(0L)
        assertFalse(stabilizer.evaluate(flatGrid(30), 0L).stabilized)
        assertFalse(stabilizer.evaluate(flatGrid(140), 200L).stabilized)
        assertFalse(stabilizer.evaluate(flatGrid(140), 400L).stabilized)
        assertTrue(stabilizer.evaluate(flatGrid(140), 900L).stabilized) // emitted at t=900
        // Move to third scene immediately at t=1100 and settle by t=1800 (< 900 + 2000)
        assertFalse(stabilizer.evaluate(flatGrid(230), 1100L).stabilized)
        assertFalse(stabilizer.evaluate(flatGrid(230), 1300L).stabilized)
        assertFalse(stabilizer.evaluate(flatGrid(230), 1800L).stabilized) // throttled
        // Once t >= 2900 (cooldown elapsed while still calm & changed), emits cleanly
        assertTrue(stabilizer.evaluate(flatGrid(230), 2950L).stabilized)
    }
}
