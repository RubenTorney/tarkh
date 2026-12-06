package dev.quanta.quanta_app

import android.content.ContentResolver
import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import android.os.StatFs
import java.io.File
import java.io.IOException
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean

internal class ModelLibrary(context: Context, private val strings: NativeStrings) {
    private val resolver = context.contentResolver
    private val root = File(context.noBackupFilesDir, "gguf").apply { mkdirs() }

    data class Entry(val file: File, val parts: List<File>, val projector: Boolean) {
        val group: String get() = file.parentFile!!.name
        val id: String get() = "$group/${file.name}"

        fun toMap() = mapOf(
            "id" to id,
            "name" to file.name,
            "bytes" to parts.sumOf { it.length() },
            "projector" to projector,
            "parts" to parts.size,
        )
    }

    private data class Source(val uri: Uri, val name: String, val bytes: Long?)

    private val shard = Regex("""(.+)-(\d{5})-of-(\d{5})\.gguf""", RegexOption.IGNORE_CASE)
    private val projectorName = Regex("""(^|[-_. ])mmproj([-_. ]|$)""", RegexOption.IGNORE_CASE)

    fun entries(): List<Entry> = root.listFiles().orEmpty()
        .filter { it.isDirectory && !it.name.startsWith('.') }
        .flatMap { entriesIn(it) }
        .sortedBy { it.file.name.lowercase() }

    fun requireEntry(id: String, projector: Boolean): Entry =
        entries().firstOrNull { it.id == id && it.projector == projector }
            ?: error(strings.text("The selected file is missing from the library.", "Le fichier sélectionné est introuvable dans la bibliothèque."))

    fun autoProjector(model: Entry): Entry? {
        val entries = entries()
        val group = entries.filter { it.group == model.group }
        val groupProjectors = group.filter { it.projector }
        if (group.count { !it.projector } == 1 && groupProjectors.size == 1) {
            return groupProjectors.single()
        }
        val modelKey = pairingKey(model.file.name)
        if (modelKey.isEmpty()) return null
        val matches = entries.filter { it.projector && pairingKey(it.file.name) == modelKey }
        return matches.singleOrNull { it.group == model.group } ?: matches.singleOrNull()
    }

    fun delete(id: String) {
        val entry = entries().firstOrNull { it.id == id }
            ?: error(strings.text("The file is already missing from the library.", "Le fichier est déjà absent de la bibliothèque."))
        entry.parts.forEach { check(it.delete()) { strings.text("Could not remove ${it.name}.", "Impossible de supprimer ${it.name}.") } }
        entry.file.parentFile?.delete()
    }

    fun import(
        uris: List<Uri>,
        cancelled: AtomicBoolean,
        progress: (name: String, bytes: Long, total: Long?) -> Unit,
    ): List<Entry> {
        check(uris.isNotEmpty()) { strings.text("No files selected.", "Aucun fichier sélectionné.") }
        val sources = uris.distinct().map(::source)
        check(sources.map { it.name.lowercase() }.distinct().size == sources.size) {
            strings.text("Two selected files have the same name.", "Deux fichiers sélectionnés ont le même nom.")
        }
        val total = if (sources.all { it.bytes != null }) sources.sumOf { it.bytes!! } else null
        check(total == null || total <= StatFs(root.path).availableBytes) {
            strings.text("Not enough storage to copy the GGUF files into Tarkh.", "Espace insuffisant pour copier les GGUF dans Tarkh.")
        }

        val group = UUID.randomUUID().toString()
        val pending = File(root, ".$group")
        check(pending.mkdir()) { strings.text("Could not prepare the model import.", "Impossible de préparer l’import des modèles.") }
        try {
            var written = 0L
            var lastUpdate = 0L
            val buffer = ByteArray(1024 * 1024)
            for (source in sources) {
                check(!cancelled.get()) { strings.text("Import canceled.", "Import annulé.") }
                progress(source.name, written, total)
                resolver.openInputStream(source.uri)?.use { input ->
                    val magic = input.readNBytesCompat(4)
                    val isGguf = magic.contentEquals(byteArrayOf(0x47, 0x47, 0x55, 0x46))
                    val isDf2Pack = source.name.endsWith(".pack", true) &&
                        magic.contentEquals(byteArrayOf(0x44, 0x46, 0x32, 0x50))
                    check(isGguf || isDf2Pack) {
                        strings.text("${source.name} is not a valid GGUF or DFlash2 pack file.", "${source.name} ne contient pas un fichier GGUF ou pack DFlash2 valide.")
                    }
                    File(pending, source.name).outputStream().use { output ->
                        output.write(magic)
                        written += magic.size
                        var fileBytes = magic.size.toLong()
                        while (true) {
                            check(!cancelled.get()) { strings.text("Import canceled.", "Import annulé.") }
                            val count = input.read(buffer)
                            if (count == -1) break
                            output.write(buffer, 0, count)
                            written += count
                            fileBytes += count
                            val now = android.os.SystemClock.elapsedRealtime()
                            if (now - lastUpdate >= 200) {
                                progress(source.name, written, total)
                                lastUpdate = now
                            }
                        }
                        check(source.bytes == null || fileBytes == source.bytes) {
                            strings.text("Only part of ${source.name} was copied.", "${source.name} a été copié partiellement.")
                        }
                    }
                } ?: error(strings.text("Could not open ${source.name}.", "Impossible d’ouvrir ${source.name}."))
            }
            check(!cancelled.get()) { strings.text("Import canceled.", "Import annulé.") }
            val imported = entriesIn(pending)
            val packCount = sources.count { it.name.endsWith(".pack", true) }
            check(imported.sumOf { it.parts.size } + packCount == sources.size) {
                strings.text("Select all shards of each split GGUF model.", "Sélectionnez toutes les parties de chaque modèle GGUF fractionné.")
            }
            val finalDir = File(root, group)
            check(pending.renameTo(finalDir)) { strings.text("Could not complete the import.", "Impossible de terminer l’import.") }
            return entriesIn(finalDir)
        } catch (error: IOException) {
            if (error.message?.contains("ENOSPC") == true) {
                throw IOException(strings.text("Not enough storage for the GGUF import.", "Espace insuffisant pour l’import du GGUF."), error)
            }
            throw error
        } finally {
            pending.deleteRecursively()
        }
    }

    fun removeIncompleteImports() {
        root.listFiles().orEmpty().filter { it.isDirectory && it.name.startsWith('.') }
            .forEach { it.deleteRecursively() }
    }

    private fun entriesIn(folder: File): List<Entry> {
        val files = folder.listFiles().orEmpty().filter { it.isFile && it.extension.equals("gguf", true) }
        val partsByModel = files.mapNotNull { file -> shard.matchEntire(file.name)?.let { it to file } }
            .groupBy { (match, _) -> match.groupValues[1].lowercase() }
        val standalone = files.filter { !shard.matches(it.name) }
            .map { Entry(it, listOf(it), projectorName.containsMatchIn(it.name)) }
        val split = partsByModel.values.mapNotNull { parts ->
            val count = parts.first().first.groupValues[3].toInt()
            val sorted = parts.sortedBy { (match, _) -> match.groupValues[2].toInt() }
            if (sorted.size != count || sorted.withIndex().any { (index, pair) ->
                pair.first.groupValues[2].toInt() != index + 1 ||
                    pair.first.groupValues[3].toInt() != count
            }) return@mapNotNull null
            val filesInModel = sorted.map { it.second }
            Entry(filesInModel.first(), filesInModel, false)
        }
        return standalone + split
    }

    private fun source(uri: Uri): Source {
        require(uri.scheme == ContentResolver.SCHEME_CONTENT) { strings.text("Invalid Android file.", "Fichier Android invalide.") }
        val fields = arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)
        return resolver.query(uri, fields, null, null, null)?.use { cursor ->
            check(cursor.moveToFirst()) { strings.text("Could not read file details.", "Impossible de lire les détails du fichier.") }
            val name = cursor.getString(0)
            check(name != null && name.length <= 220 &&
                (name.endsWith(".gguf", true) || name.endsWith(".pack", true)) &&
                name.none { it == '/' || it == '\\' || it.isISOControl() } && !name.startsWith('.')) {
                strings.text("Select a valid .gguf or .pack file.", "Sélectionnez un fichier .gguf ou .pack valide.")
            }
            val size = if (cursor.isNull(1)) null else cursor.getLong(1).takeIf { it > 0 }
            Source(uri, name, size)
        } ?: error(strings.text("Could not read file details.", "Impossible de lire les détails du fichier."))
    }

    private fun pairingKey(name: String): String {
        val stem = shard.matchEntire(name)?.groupValues?.get(1) ?: name.substringBeforeLast('.')
        return stem.lowercase()
            .replace(Regex("""(?:^|[-_. ])(?:mmproj|ud|iq[1-8][a-z0-9_]*|q[1-8][a-z0-9_]*|bf16|f16|f32|fp16|fp32)(?=[-_. ]|$)"""), "")
            .replace(Regex("""[^a-z0-9]+"""), "")
    }

    private fun java.io.InputStream.readNBytesCompat(count: Int): ByteArray {
        val bytes = ByteArray(count)
        var offset = 0
        while (offset < count) {
            val read = read(bytes, offset, count - offset)
            if (read < 0) break
            offset += read
        }
        return bytes.copyOf(offset)
    }
}
