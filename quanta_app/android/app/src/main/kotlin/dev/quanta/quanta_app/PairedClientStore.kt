package dev.quanta.quanta_app

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.security.MessageDigest
import java.security.SecureRandom

internal data class PairedClientRecord(
    val id: String,
    val clientName: String,
    val createdAtMs: Long,
    val tokenHash: String,
    val lastUsedAtMs: Long = createdAtMs,
) {
    fun toPublicMap(): Map<String, Any> = mapOf(
        "id" to id,
        "clientName" to clientName,
        "label" to clientName,
        "createdAtMs" to createdAtMs,
        "lastUsedAtMs" to lastUsedAtMs,
    )

    fun toJson(): JSONObject = JSONObject()
        .put("id", id)
        .put("clientName", clientName)
        .put("createdAtMs", createdAtMs)
        .put("lastUsedAtMs", lastUsedAtMs)
        .put("tokenHash", tokenHash)

    companion object {
        fun fromJson(obj: JSONObject?): PairedClientRecord? {
            if (obj == null) return null
            val id = obj.optString("id", "").trim()
            val clientName = obj.optString("clientName", "").trim()
            val createdAtMs = obj.optLong("createdAtMs", 0L)
            val lastUsedAtMs = obj.optLong("lastUsedAtMs", createdAtMs).let { if (it > 0L) it else createdAtMs }
            val tokenHash = obj.optString("tokenHash", "").trim()
            if (id.isEmpty() || tokenHash.isEmpty()) return null
            return PairedClientRecord(
                id = id,
                clientName = clientName.ifEmpty { "Desktop Client" },
                createdAtMs = createdAtMs,
                tokenHash = tokenHash,
                lastUsedAtMs = lastUsedAtMs,
            )
        }
    }
}

internal interface PairedClientStore {
    fun list(): List<PairedClientRecord>
    fun add(record: PairedClientRecord)
    fun remove(id: String): Boolean
    fun clearAll()
    fun touchLastUsed(id: String, timestampMs: Long)
    fun matchesToken(rawToken: String, nowMs: Long = System.currentTimeMillis()): Boolean {
        if (rawToken.isBlank()) return false
        val digest = TokenCrypto.sha256Hex(rawToken).toByteArray(Charsets.UTF_8)
        var matchedId: String? = null
        for (record in list()) {
            val expected = record.tokenHash.toByteArray(Charsets.UTF_8)
            if (MessageDigest.isEqual(expected, digest)) {
                matchedId = record.id
            }
        }
        if (matchedId != null) {
            touchLastUsed(matchedId, nowMs)
            return true
        }
        return false
    }
}

internal object TokenCrypto {
    private val secureRandom = SecureRandom()
    private val hexChars = "0123456789abcdef".toCharArray()

    /** Generates a 256-bit cryptographically random per-PC bearer token. */
    fun generatePairedToken(): String {
        val bytes = ByteArray(32)
        secureRandom.nextBytes(bytes)
        return "tkp-" + bytesToHex(bytes)
    }

    /** Generates a 128-bit cryptographically random pairing request ID. */
    fun generateRequestId(): String {
        val bytes = ByteArray(16)
        secureRandom.nextBytes(bytes)
        return bytesToHex(bytes)
    }

    /** Generates a 6-digit numeric pairing code (e.g. "123456" -> "123-456"). */
    fun generateSixDigitCode(): Pair<String, String> {
        val num = secureRandom.nextInt(1_000_000)
        val raw = String.format(java.util.Locale.US, "%06d", num)
        val formatted = "${raw.substring(0, 3)}-${raw.substring(3, 6)}"
        return raw to formatted
    }

    fun sha256Hex(input: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(input.toByteArray(Charsets.UTF_8))
        return bytesToHex(digest)
    }

    private fun bytesToHex(bytes: ByteArray): String {
        val out = CharArray(bytes.size * 2)
        for (i in bytes.indices) {
            val v = bytes[i].toInt() and 0xFF
            out[i * 2] = hexChars[v ushr 4]
            out[i * 2 + 1] = hexChars[v and 0x0F]
        }
        return String(out)
    }
}

internal class SharedPreferencesPairedClientStore(context: Context) : PairedClientStore {
    private val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val lock = Any()

    override fun list(): List<PairedClientRecord> = synchronized(lock) {
        val raw = prefs.getString(KEY_PAIRED_CLIENTS, null)?.trim().orEmpty()
        if (raw.isEmpty()) return emptyList()
        val arr = runCatching { JSONArray(raw) }.getOrNull() ?: return emptyList()
        buildList {
            for (i in 0 until arr.length()) {
                PairedClientRecord.fromJson(arr.optJSONObject(i))?.let(::add)
            }
        }
    }

    override fun add(record: PairedClientRecord) = synchronized(lock) {
        val existing = list().filterNot { it.id == record.id }
        val updated = (listOf(record) + existing).take(MAX_PAIRED_CLIENTS)
        writeLocked(updated)
    }

    override fun remove(id: String): Boolean = synchronized(lock) {
        val existing = list()
        val kept = existing.filterNot { it.id == id }
        if (kept.size == existing.size) return false
        writeLocked(kept)
        true
    }

    override fun clearAll() = synchronized(lock) {
        prefs.edit().remove(KEY_PAIRED_CLIENTS).apply()
    }

    override fun touchLastUsed(id: String, timestampMs: Long) = synchronized(lock) {
        val existing = list()
        var changed = false
        val updated = existing.map { rec ->
            if (rec.id == id && timestampMs - rec.lastUsedAtMs >= LAST_USED_THROTTLE_MS) {
                changed = true
                rec.copy(lastUsedAtMs = timestampMs)
            } else {
                rec
            }
        }
        if (changed) writeLocked(updated)
    }

    private fun writeLocked(records: List<PairedClientRecord>) {
        val arr = JSONArray()
        for (r in records) arr.put(r.toJson())
        prefs.edit().putString(KEY_PAIRED_CLIENTS, arr.toString()).apply()
    }

    companion object {
        private const val PREFS_NAME = "tarkh_paired_clients"
        private const val KEY_PAIRED_CLIENTS = "paired_clients"
        private const val MAX_PAIRED_CLIENTS = 16
        private const val LAST_USED_THROTTLE_MS = 30_000L
    }
}

internal class InMemoryPairedClientStore : PairedClientStore {
    private val lock = Any()
    private val records = mutableListOf<PairedClientRecord>()

    override fun list(): List<PairedClientRecord> = synchronized(lock) { records.toList() }

    override fun add(record: PairedClientRecord) = synchronized(lock) {
        records.removeAll { it.id == record.id }
        records.add(0, record)
    }

    override fun remove(id: String): Boolean = synchronized(lock) {
        records.removeAll { it.id == id }
    }

    override fun clearAll() = synchronized(lock) {
        records.clear()
    }

    override fun touchLastUsed(id: String, timestampMs: Long) = synchronized(lock) {
        for (i in records.indices) {
            if (records[i].id == id && timestampMs > records[i].lastUsedAtMs) {
                records[i] = records[i].copy(lastUsedAtMs = timestampMs)
            }
        }
    }
}
