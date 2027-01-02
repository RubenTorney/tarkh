package dev.quanta.quanta_app

/**
 * Single source of truth for every Android Activity request code used across Tarkh.
 *
 * Never define raw integer request codes in individual bridges or activities: register
 * new codes here so `onRequestPermissionsResult` and `onActivityResult` can never
 * silently swallow another bridge's callback due to an integer collision.
 */
internal object AndroidRequestCodes {
    const val GGUF_PICKER = 5201
    const val BT_PERM_REQUEST = 5202
    const val BT_DISCOVERABLE_REQUEST = 5203
    const val BT_ENABLE_REQUEST = 5204
    const val NOTIF_PERM_REQUEST = 5205
    const val VOICE_PERM_REQUEST = 5206
    const val SCREEN_CAPTURE_REQUEST = 5301
    const val OVERLAY_PERM_REQUEST = 5302
    const val CAMERA_PERM_REQUEST = 9411

    val ALL_ACTIVITY_REQUEST_CODES: List<Pair<String, Int>> = listOf(
        "GGUF_PICKER" to GGUF_PICKER,
        "BT_PERM_REQUEST" to BT_PERM_REQUEST,
        "BT_DISCOVERABLE_REQUEST" to BT_DISCOVERABLE_REQUEST,
        "BT_ENABLE_REQUEST" to BT_ENABLE_REQUEST,
        "NOTIF_PERM_REQUEST" to NOTIF_PERM_REQUEST,
        "VOICE_PERM_REQUEST" to VOICE_PERM_REQUEST,
        "SCREEN_CAPTURE_REQUEST" to SCREEN_CAPTURE_REQUEST,
        "OVERLAY_PERM_REQUEST" to OVERLAY_PERM_REQUEST,
        "CAMERA_PERM_REQUEST" to CAMERA_PERM_REQUEST,
    )
}
