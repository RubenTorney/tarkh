package dev.quanta.quanta_app

import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

internal class PromptCache(val directory: File) {
    companion object {
        const val LIMIT_BYTES = 2L * 1024 * 1024 * 1024 // 2 GiB UFS flash quota for 8k-32k+ persistent sessions
        private const val MIN_FREE_BYTES = 1024L * 1024 * 1024 // Keep at least 1 GiB free on flash
        private val snapshotName = Regex("[0-9a-f]{64}-[0-9a-f]{64}\\.bin")

        fun digest(value: String) = MessageDigest.getInstance("SHA-256")
            .digest(value.toByteArray(Charsets.UTF_8))
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }

    init {
        directory.mkdirs()
        directory.listFiles()?.filter { it.name.endsWith(".part") }?.forEach { it.delete() }
        trim()
    }

    private fun files() = directory.listFiles()?.filter { it.isFile && snapshotName.matches(it.name) }.orEmpty()
    private fun file(chat: String, scope: String) = File(directory, "${digest(chat)}-$scope.bin")
    private val scopeIndexFile = File(directory, "model-scopes.idx")

    val bytes get() = files().sumOf { it.length() }

    fun registerScope(modelId: String, scope: String) {
        if (modelId.isBlank() || scope.isBlank()) return
        runCatching {
            val existing = readScopeIndex().toMutableMap()
            val set = existing.getOrPut(modelId) { linkedSetOf() }
            if (set.add(scope)) {
                writeScopeIndex(existing)
            }
        }
    }

    fun deleteModel(modelId: String): Long {
        if (modelId.isBlank()) return 0L
        var freed = 0L
        runCatching {
            val existing = readScopeIndex().toMutableMap()
            val scopes = existing.remove(modelId) ?: return@runCatching
            for (scope in scopes) {
                val suffix = "-$scope.bin"
                files().filter { it.name.endsWith(suffix) }.forEach { f ->
                    val len = f.length()
                    if (f.delete()) freed += len
                }
            }
            writeScopeIndex(existing)
        }
        return freed
    }

    private fun readScopeIndex(): Map<String, MutableSet<String>> {
        if (!scopeIndexFile.isFile) return emptyMap()
        val out = linkedMapOf<String, MutableSet<String>>()
        scopeIndexFile.forEachLine { line ->
            val tab = line.indexOf('\t')
            if (tab > 0 && tab < line.length - 1) {
                val id = line.substring(0, tab)
                val sc = line.substring(tab + 1)
                out.getOrPut(id) { linkedSetOf() }.add(sc)
            }
        }
        return out
    }

    private fun writeScopeIndex(map: Map<String, Set<String>>) {
        val sb = StringBuilder()
        for ((id, scopes) in map) {
            for (sc in scopes) {
                sb.append(id).append('\t').append(sc).append('\n')
            }
        }
        scopeIndexFile.writeText(sb.toString())
    }

    fun save(chat: String, scope: String, write: (String) -> Boolean) {
        if (directory.usableSpace < MIN_FREE_BYTES) return
        val target = file(chat, scope)
        val stage = File(directory, "${target.nameWithoutExtension}.part")
        try {
            if (!write(stage.name) || stage.length() !in 1..LIMIT_BYTES) return
            if (!trim(LIMIT_BYTES - stage.length(), target)) return
            Files.move(stage.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING)
            target.setLastModified(System.currentTimeMillis())
        } finally {
            stage.delete()
        }
    }

    fun restore(chat: String, scope: String, read: (String) -> Boolean): Boolean {
        val saved = file(chat, scope)
        if (!saved.isFile) return false
        if (!read(saved.name)) return false
        saved.setLastModified(System.currentTimeMillis())
        return true
    }

    fun deleteChat(chat: String) {
        val prefix = "${digest(chat)}-"
        files().filter { it.name.startsWith(prefix) }.forEach { it.delete() }
    }

    fun clear() {
        files().forEach { it.delete() }
        check(bytes == 0L) { "Could not clear every chat cache file." }
    }

    private fun trim(limit: Long = LIMIT_BYTES, exclude: File? = null): Boolean {
        val entries = files().filterNot { it == exclude }.sortedBy { it.lastModified() }
        var total = entries.sumOf { it.length() }
        for (entry in entries) {
            if (total <= limit) break
            val length = entry.length()
            if (entry.delete()) total -= length
        }
        return total <= limit
    }
}
