package dev.quanta.quanta_app

import android.speech.SpeechRecognizer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class VoiceInputPermissionTest {

    @Test
    fun allActivityRequestCodesAreGloballyUnique() {
        val codes = listOf(
            "MainActivity.GGUF_PICKER" to MainActivity.GGUF_PICKER,
            "MainActivity.BT_PERM_REQUEST" to MainActivity.BT_PERM_REQUEST,
            "MainActivity.BT_DISCOVERABLE_REQUEST" to MainActivity.BT_DISCOVERABLE_REQUEST,
            "MainActivity.BT_ENABLE_REQUEST" to MainActivity.BT_ENABLE_REQUEST,
            "MainActivity.NOTIF_PERM_REQUEST" to MainActivity.NOTIF_PERM_REQUEST,
            "VoiceInput.PERMISSION_REQUEST" to VoiceInput.PERMISSION_REQUEST,
            "LiveScreenStream.SCREEN_CAPTURE_REQUEST" to LiveScreenStream.SCREEN_CAPTURE_REQUEST,
            "LiveScreenStream.OVERLAY_PERM_REQUEST" to LiveScreenStream.OVERLAY_PERM_REQUEST,
            "LiveCameraStream.PERMISSION_REQUEST" to LiveCameraStream.PERMISSION_REQUEST,
        )
        assertNotEquals(
            "VoiceInput.PERMISSION_REQUEST must never collide with MainActivity.BT_PERM_REQUEST",
            MainActivity.BT_PERM_REQUEST,
            VoiceInput.PERMISSION_REQUEST,
        )
        val registryCodes = AndroidRequestCodes.ALL_ACTIVITY_REQUEST_CODES
        assertEquals(
            "AndroidRequestCodes registry must stay unique",
            registryCodes.size,
            registryCodes.map { it.second }.toSet().size,
        )
        assertEquals(codes.size, registryCodes.size)
        val seen = HashMap<Int, String>()
        for ((name, code) in codes) {
            val prev = seen.put(code, name)
            assertTrue(
                "Duplicate Android Activity request code $code shared by $prev and $name",
                prev == null,
            )
        }
    }

    @Test
    fun classifiesInsufficientPermissionsAccurately() {
        assertEquals(
            VoiceInputPermissionPolicy.InsufficientPermCause.APP_PERMISSION_MISSING,
            VoiceInputPermissionPolicy.classifyInsufficientPermission(
                appGranted = false,
                appOpAllowed = false,
            ),
        )
        assertEquals(
            VoiceInputPermissionPolicy.InsufficientPermCause.APP_PERMISSION_MISSING,
            VoiceInputPermissionPolicy.classifyInsufficientPermission(
                appGranted = false,
                appOpAllowed = true,
            ),
        )
        assertEquals(
            VoiceInputPermissionPolicy.InsufficientPermCause.SYSTEM_APP_OP_BLOCKED,
            VoiceInputPermissionPolicy.classifyInsufficientPermission(
                appGranted = true,
                appOpAllowed = false,
            ),
        )
        assertEquals(
            VoiceInputPermissionPolicy.InsufficientPermCause.SPEECH_SERVICE_DENIED,
            VoiceInputPermissionPolicy.classifyInsufficientPermission(
                appGranted = true,
                appOpAllowed = true,
            ),
        )
    }

    @Test
    fun advancesToFallbackSpeechServiceOnError9WhenAppHoldsMicPermission() {
        assertTrue(
            VoiceInputPermissionPolicy.shouldAdvanceOnError(
                code = SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS,
                appGranted = true,
                appOpAllowed = true,
                attemptConfirmedWorking = false,
                hasCapturedText = false,
                hasNextEligibleAttempt = true,
            ),
        )
        // Even if a broken ROM fired onReadyForSpeech before error 9 with no text, still advance.
        assertTrue(
            VoiceInputPermissionPolicy.shouldAdvanceOnError(
                code = SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS,
                appGranted = true,
                appOpAllowed = true,
                attemptConfirmedWorking = true,
                hasCapturedText = false,
                hasNextEligibleAttempt = true,
            ),
        )
        // Never spin through fallback providers if Tarkh itself lacks permission or AppOps blocks it.
        assertFalse(
            VoiceInputPermissionPolicy.shouldAdvanceOnError(
                code = SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS,
                appGranted = false,
                appOpAllowed = true,
                attemptConfirmedWorking = false,
                hasCapturedText = false,
                hasNextEligibleAttempt = true,
            ),
        )
        assertFalse(
            VoiceInputPermissionPolicy.shouldAdvanceOnError(
                code = SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS,
                appGranted = true,
                appOpAllowed = false,
                attemptConfirmedWorking = false,
                hasCapturedText = false,
                hasNextEligibleAttempt = true,
            ),
        )
        // Stop cleanly when no eligible provider remains.
        assertFalse(
            VoiceInputPermissionPolicy.shouldAdvanceOnError(
                code = SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS,
                appGranted = true,
                appOpAllowed = true,
                attemptConfirmedWorking = false,
                hasCapturedText = false,
                hasNextEligibleAttempt = false,
            ),
        )
    }

    @Test
    fun skipsDeniedBackendsAcrossLocaleVariants() {
        val plan = listOf(
            "ON_DEVICE" to null,
            "SYSTEM_DEFAULT" to null,
            "EXPLICIT_SERVICE" to "com.google.android.tts/.GoogleRecognitionService",
            "ON_DEVICE" to null,
            "SYSTEM_DEFAULT" to null,
        )
        val denied = mutableSetOf<Pair<String, String?>>("ON_DEVICE" to null)
        assertEquals(
            1,
            VoiceInputPermissionPolicy.findNextEligibleIndex(plan, 1, denied),
        )
        denied.add("SYSTEM_DEFAULT" to null)
        assertEquals(
            2,
            VoiceInputPermissionPolicy.findNextEligibleIndex(plan, 2, denied),
        )
        denied.add("EXPLICIT_SERVICE" to "com.google.android.tts/.GoogleRecognitionService")
        assertEquals(
            -1,
            VoiceInputPermissionPolicy.findNextEligibleIndex(plan, 3, denied),
        )
    }
}
