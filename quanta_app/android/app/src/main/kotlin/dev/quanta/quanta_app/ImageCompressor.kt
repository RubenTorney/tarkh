package dev.quanta.quanta_app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import kotlin.math.max
import kotlin.math.roundToInt

object ImageCompressor {
    fun compress(rawBytes: ByteArray, maxDim: Int, quality: Int): Map<String, Any> {
        val targetMax = maxDim.coerceIn(256, 2048)
        val jpegQuality = quality.coerceIn(45, 95)
        val originalSize = rawBytes.size

        // 1. Probe bounds without allocating full bitmap (safe even on 200MP Galaxy S24 Ultra photos!)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, bounds)
        val srcW = bounds.outWidth
        val srcH = bounds.outHeight
        if (srcW <= 0 || srcH <= 0) {
            return mapOf(
                "bytes" to rawBytes,
                "width" to 0,
                "height" to 0,
                "originalBytes" to originalSize,
                "mime" to "image/jpeg",
            )
        }

        // 2. Power-of-2 subsampling before decode to keep peak RAM tiny (<8 MiB)
        var inSample = 1
        while ((srcW / (inSample * 2)) >= targetMax || (srcH / (inSample * 2)) >= targetMax) {
            inSample *= 2
        }
        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = inSample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, decodeOpts)
            ?: return mapOf(
                "bytes" to rawBytes,
                "width" to srcW,
                "height" to srcH,
                "originalBytes" to originalSize,
                "mime" to "image/jpeg",
            )

        // 3. Apply EXIF orientation (camera photos are often stored rotated 90/270 deg)
        val rotation = runCatching {
            val exif = ExifInterface(ByteArrayInputStream(rawBytes))
            when (exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
        }.getOrDefault(0f)

        val oriented = if (rotation != 0f) {
            val matrix = Matrix().apply { postRotate(rotation) }
            Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, matrix, true).also {
                if (it !== decoded) decoded.recycle()
            }
        } else {
            decoded
        }

        // 4. Exact bilinear downscale to targetMax on longest edge
        val curW = oriented.width
        val curH = oriented.height
        val longest = max(curW, curH)
        val finalBmp = if (longest > targetMax) {
            val scale = targetMax.toFloat() / longest.toFloat()
            val dstW = max(1, (curW * scale).roundToInt())
            val dstH = max(1, (curH * scale).roundToInt())
            Bitmap.createScaledBitmap(oriented, dstW, dstH, true).also {
                if (it !== oriented) oriented.recycle()
            }
        } else {
            oriented
        }

        val outW = finalBmp.width
        val outH = finalBmp.height
        val out = ByteArrayOutputStream()
        finalBmp.compress(Bitmap.CompressFormat.JPEG, jpegQuality, out)
        finalBmp.recycle()

        val compressed = out.toByteArray()
        return mapOf(
            "bytes" to compressed,
            "width" to outW,
            "height" to outH,
            "originalBytes" to originalSize,
            "mime" to "image/jpeg",
        )
    }
}
