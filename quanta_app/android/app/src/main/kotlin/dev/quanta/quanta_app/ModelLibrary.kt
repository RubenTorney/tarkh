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
    @Suppress("DEPRECATION")
    val dropRoot: File = (
        context.externalMediaDirs.firstOrNull()?.let { File(it, "models") }
            ?: context.getExternalFilesDir("models")
            ?: File(context.noBackupFilesDir, "models")
        ).apply { mkdirs() }

    data class Entry(
        val file: File,
        val parts: List<File>,
        val projector: Boolean,
        val companion: Boolean = false,
        val source: String = "imported",
    ) {
        val group: String get() = file.parentFile!!.name
        val id: String get() = if (source == "folder") "folder:$group/${file.name}" else "$group/${file.name}"

        fun toMap() = mapOf(
            "id" to id,
            "name" to file.name,
            "bytes" to parts.sumOf { it.length() },
            "projector" to projector,
            "companion" to companion,
            "parts" to parts.size,
            "source" to source,
            "directory" to (file.parentFile?.path ?: ""),
        )
    }

    private data class Source(val uri: Uri, val name: String, val bytes: Long?)

    private val shard = Regex("""(.+)-(\d{5})-of-(\d{5})\.gguf""", RegexOption.IGNORE_CASE)
    private val projectorName = Regex("""(^|[-_. ])mmproj([-_. ]|$)""", RegexOption.IGNORE_CASE)

    fun directoryInfo(): Map<String, String> = mapOf(
        "dropFolder" to dropRoot.path,
        "internalFolder" to root.path,
    )

    fun companionSearchDirs(model: Entry): List<File> {
        val dirs = linkedSetOf<File>()
        model.file.parentFile?.let(dirs::add)
        dirs.add(dropRoot)
        dropRoot.listFiles().orEmpty()
            .filter { it.isDirectory && !it.name.startsWith('.') }
            .forEach(dirs::add)
        root.listFiles().orEmpty()
            .filter { it.isDirectory && !it.name.startsWith('.') }
            .forEach(dirs::add)
        return dirs.toList()
    }

    fun entries(): List<Entry> {
        val imported = root.listFiles().orEmpty()
            .filter { it.isDirectory && !it.name.startsWith('.') }
            .flatMap { entriesIn(it, source = "imported") }
        val dropTop = entriesIn(dropRoot, source = "folder")
        val dropSub = dropRoot.listFiles().orEmpty()
            .filter { it.isDirectory && !it.name.startsWith('.') }
            .flatMap { entriesIn(it, source = "folder") }
        return (dropTop + dropSub + imported)
            .distinctBy { it.file.canonicalPath }
            .sortedBy { it.file.name.lowercase() }
    }

    fun requireEntry(id: String, projector: Boolean): Entry =
        entries().firstOrNull { it.id == id && it.projector == projector && !it.companion }
            ?: error(strings.text("The selected file is missing from the library.", "Le fichier sélectionné est introuvable dans la bibliothèque."))

    fun autoProjector(model: Entry): Entry? {
        val entries = entries()
        // Quanta Core native architectures: Qwen4 supports native `--mmproj` Vision directly inside
        // quanta_core (never falling back to legacy llama.cpp). MiniCPM5 / other Quanta Core models
        // remain text-only and must never auto-pair an mmproj projector.
        if (requiresQuantaCore(model.file.name)) {
            if (!isQwen4Model(model.file.name)) return null
            val projectors = entries.filter { it.projector && !it.companion }
            if (projectors.isEmpty()) return null
            val qwen4Matches = projectors.filter {
                val lower = it.file.name.lowercase()
                lower.contains("qwen4") || lower.contains("qwen-4") || lower.contains("qwen_4")
            }
            if (qwen4Matches.isNotEmpty()) {
                return qwen4Matches.maxWithOrNull(
                    compareBy<Entry>(
                        { it.group == model.group },
                        { it.file.name.contains("q8_0", ignoreCase = true) },
                        { it.file.name.contains("f16", ignoreCase = true) || it.file.name.contains("bf16", ignoreCase = true) },
                        { it.file.lastModified() },
                    ),
                )
            }
            val sameGroupProjectors = projectors.filter { it.group == model.group }
            return sameGroupProjectors.singleOrNull()
        }
        val group = entries.filter { it.group == model.group && !it.companion }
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
        val parent = entry.file.parentFile
        if (parent != null && parent != dropRoot && parent != root) {
            parent.delete()
        }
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
                openSourceStream(source.uri)?.use { input ->
                    val magic = input.readNBytesCompat(8)
                    val isGguf = source.name.endsWith(".gguf", true) &&
                        magic.size >= 4 &&
                        magic[0] == 0x47.toByte() && magic[1] == 0x47.toByte() &&
                        magic[2] == 0x55.toByte() && magic[3] == 0x46.toByte()
                    val isDf2Pack = source.name.endsWith(".pack", true) &&
                        magic.size >= 4 &&
                        magic[0] == 0x44.toByte() && magic[1] == 0x46.toByte() &&
                        magic[2] == 0x32.toByte() && magic[3] == 0x50.toByte()
                    val isEagle3Pack = source.name.endsWith(".pack", true) &&
                        magic.contentEquals("QE3Q4001".toByteArray(Charsets.US_ASCII))
                    val isInklingEagleBin = isCompanionBinName(source.name) &&
                        magic.contentEquals("QE3M0001".toByteArray(Charsets.US_ASCII))
                    val isPrefetchSafetensors = isCompanionSafetensorsName(source.name) &&
                        magic.size == 8 && run {
                            var hdrLen = 0L
                            for (i in 0 until 8) {
                                hdrLen = hdrLen or ((magic[i].toLong() and 0xFFL) shl (i * 8))
                            }
                            hdrLen in 2L..(16L * 1024L * 1024L)
                        }
                    check(isGguf || isDf2Pack || isEagle3Pack || isInklingEagleBin || isPrefetchSafetensors) {
                        strings.text(
                            "${source.name} is not a valid GGUF, .pack (DFlash2/EAGLE-3), or Tarkh companion drafter file.",
                            "${source.name} n’est pas un fichier GGUF, .pack (DFlash2/EAGLE-3) ou drafter compagnon Tarkh valide.",
                        )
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
            check(imported.sumOf { it.parts.size } == sources.size) {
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

    private fun entriesIn(folder: File, source: String = "imported"): List<Entry> {
        val allFiles = folder.listFiles().orEmpty().filter { it.isFile }
        val ggufFiles = allFiles.filter { it.extension.equals("gguf", true) }
        val partsByModel = ggufFiles.mapNotNull { file -> shard.matchEntire(file.name)?.let { it to file } }
            .groupBy { (match, _) -> match.groupValues[1].lowercase() }
        val standalone = ggufFiles.filter { !shard.matches(it.name) }
            .map {
                val isCompGguf = isCompanionGgufName(it.name)
                Entry(
                    it,
                    listOf(it),
                    projector = !isCompGguf && projectorName.containsMatchIn(it.name),
                    companion = isCompGguf,
                    source = source,
                )
            }
        val split = partsByModel.values.mapNotNull { parts ->
            val count = parts.first().first.groupValues[3].toInt()
            val sorted = parts.sortedBy { (match, _) -> match.groupValues[2].toInt() }
            if (sorted.size != count || sorted.withIndex().any { (index, pair) ->
                pair.first.groupValues[2].toInt() != index + 1 ||
                    pair.first.groupValues[3].toInt() != count
            }) return@mapNotNull null
            val filesInModel = sorted.map { it.second }
            Entry(filesInModel.first(), filesInModel, projector = false, companion = false, source = source)
        }
        val companions = allFiles.filter { isSupportedCompanionName(it.name) }
            .map { Entry(it, listOf(it), projector = false, companion = true, source = source) }
        return standalone + split + companions
    }

    private fun openSourceStream(uri: Uri) = when (uri.scheme) {
        ContentResolver.SCHEME_CONTENT -> resolver.openInputStream(uri)
        ContentResolver.SCHEME_FILE -> uri.path?.let { File(it).inputStream() }
        else -> null
    }

    private fun source(uri: Uri): Source {
        if (uri.scheme == ContentResolver.SCHEME_FILE) {
            val file = uri.path?.let(::File)
                ?: error(strings.text("Invalid Android file.", "Fichier Android invalide."))
            val name = file.name
            validateFileName(name)
            return Source(uri, name, file.length().takeIf { it > 0 })
        }
        require(uri.scheme == ContentResolver.SCHEME_CONTENT) { strings.text("Invalid Android file.", "Fichier Android invalide.") }
        val fields = arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)
        var name: String? = null
        var size: Long? = null
        resolver.query(uri, fields, null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                val sizeIdx = cursor.getColumnIndex(OpenableColumns.SIZE)
                if (nameIdx >= 0 && !cursor.isNull(nameIdx)) name = cursor.getString(nameIdx)
                if (sizeIdx >= 0 && !cursor.isNull(sizeIdx)) size = cursor.getLong(sizeIdx).takeIf { it > 0 }
            }
        }
        if (name.isNullOrBlank()) {
            name = uri.lastPathSegment?.substringAfterLast('/')?.substringAfterLast(':')
        }
        val safeName = name ?: error(strings.text("Could not read file details.", "Impossible de lire les détails du fichier."))
        validateFileName(safeName)
        return Source(uri, safeName, size)
    }

    private fun validateFileName(name: String) {
        check(
            name.length <= 220 &&
                (name.endsWith(".gguf", true) || isSupportedCompanionName(name)) &&
                name.none { it == '/' || it == '\\' || it.isISOControl() } &&
                !name.startsWith('.'),
        ) {
            strings.text(
                "Select a valid .gguf, .pack (DFlash2/EAGLE-3), EAGLE-3 .bin, or prefetch .safetensors file.",
                "Sélectionnez un fichier .gguf, .pack (DFlash2/EAGLE-3), .bin EAGLE-3 ou .safetensors valide.",
            )
        }
    }

    private fun isCompanionGgufName(name: String): Boolean {
        val lower = name.lowercase()
        return lower.endsWith(".gguf") &&
            (lower.startsWith("mtp-") ||
                lower.startsWith("mtp_") ||
                lower.contains("-mtp-") ||
                lower.contains("_mtp_") ||
                lower.contains("dspark"))
    }

    private fun isCompanionBinName(name: String): Boolean =
        name.endsWith(".bin", true) &&
            (name.contains("eagle3", true) || name.contains("hot16k", true))

    private fun isCompanionSafetensorsName(name: String): Boolean =
        name.endsWith(".safetensors", true) && name.contains("prefetch", true)

    private fun isSupportedCompanionName(name: String): Boolean =
        name.endsWith(".pack", true) || isCompanionBinName(name) || isCompanionSafetensorsName(name)

    companion object {
        fun isQwen4Model(name: String): Boolean {
            val lower = name.lowercase()
            return lower.contains("qwen4") ||
                lower.contains("qwen-4") ||
                lower.contains("qwen_4")
        }

        fun requiresQuantaCore(name: String): Boolean {
            val lower = name.lowercase()
            return isQwen4Model(name) ||
                lower.contains("minicpm5") ||
                lower.contains("minicpm-5") ||
                lower.contains("minicpm_5") ||
                lower.contains("nanbeige") ||
                lower.contains("tarkh-mobile") ||
                lower.contains("q4core") ||
                lower.contains("q2sym")
        }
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
