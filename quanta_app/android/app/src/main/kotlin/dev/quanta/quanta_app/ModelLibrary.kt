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
        val parentDirName: String get() = file.parentFile?.name.orEmpty()
        val format: String
            get() = when (val ext = file.extension.lowercase()) {
                "tarkh", "gguf" -> ext
                else -> ext
            }
        val cleanStem: String
            get() {
                val stem = file.nameWithoutExtension
                if (stem.equals("model", ignoreCase = true)) {
                    val parent = file.parentFile?.name?.trim().orEmpty()
                    if (parent.isNotEmpty() && !isGenericParentDir(parent)) {
                        return parent
                    }
                }
                return stem
            }
        val displayName: String
            get() {
                val stem = file.nameWithoutExtension
                val ext = file.extension.lowercase()
                if (stem.equals("model", ignoreCase = true) && cleanStem != stem) {
                    return if (ext.isNotEmpty()) "$cleanStem.$ext" else cleanStem
                }
                return file.name
            }
        val tier: String
            get() = classifyTier(
                displayName = displayName,
                fileName = file.name,
                parentDir = parentDirName,
            )
        val id: String get() = if (source == "folder") "folder:$group/${file.name}" else "$group/${file.name}"

        fun toMap() = mapOf(
            "id" to id,
            "name" to displayName,
            "fileName" to file.name,
            "parentDir" to parentDirName,
            "format" to format,
            "tier" to tier,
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
    private val projectorName = Regex("""(^|[-_. ])(mmproj|vision)([-_. ]|$)""", RegexOption.IGNORE_CASE)

    fun storageStats(): Map<String, Any> {
        val dir = dropRoot.apply { mkdirs() }
        val stat = StatFs(dir.path)
        val partBytesByFile = linkedMapOf<String, Long>()
        for (file in dir.listFiles().orEmpty()) {
            if (!file.isFile) continue
            val name = file.name
            if (name.startsWith(".") && name.endsWith(".part") && name.length > 6) {
                val targetName = name.substring(1, name.length - 5)
                val len = file.length()
                if (len > 0L) {
                    partBytesByFile[targetName] = len
                }
            }
        }
        return mapOf(
            "availableBytes" to stat.availableBytes,
            "totalBytes" to stat.totalBytes,
            "partBytesByFile" to partBytesByFile,
        )
    }

    fun directoryInfo(): Map<String, Any> {
        val stats = runCatching { storageStats() }.getOrDefault(emptyMap())
        return mapOf(
            "dropFolder" to dropRoot.path,
            "internalFolder" to root.path,
            "storageAvailableBytes" to ((stats["availableBytes"] as? Number)?.toLong() ?: 0L),
            "storageTotalBytes" to ((stats["totalBytes"] as? Number)?.toLong() ?: 0L),
        )
    }

    fun companionSearchDirs(model: Entry): List<File> {
        val dirs = linkedSetOf<File>()
        model.file.parentFile?.let { parent ->
            dirs.add(parent)
            parent.parentFile?.takeIf { it.isDirectory && it != dropRoot.parentFile }?.let(dirs::add)
        }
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
        val dropLevel1Dirs = dropRoot.listFiles().orEmpty()
            .filter { it.isDirectory && !it.name.startsWith('.') }
        val dropSub = dropLevel1Dirs.flatMap { entriesIn(it, source = "folder") }
        val dropSub2 = dropLevel1Dirs
            .flatMap { dir -> dir.listFiles().orEmpty().filter { it.isDirectory && !it.name.startsWith('.') } }
            .flatMap { entriesIn(it, source = "folder") }
        return (dropTop + dropSub + dropSub2 + imported)
            .distinctBy { it.file.canonicalPath }
            .sortedWith(compareBy<Entry>({ tierRank(it.tier) }, { it.cleanStem.lowercase() }))
    }

    fun requireEntry(id: String, projector: Boolean): Entry =
        entries().firstOrNull { it.id == id && it.projector == projector && !it.companion }
            ?: error(strings.text("The selected file is missing from the library.", "Le fichier sélectionné est introuvable dans la bibliothèque."))

    fun autoProjector(model: Entry): Entry? {
        val entries = entries()
        // Quanta Core native architectures: Qwen4 and MiniCPM-o 5.5 support native `--mmproj` Vision
        // directly inside quanta_core (never falling back to legacy runtimes). MiniCPM5 / other
        // Quanta Core models remain text-only and must never auto-pair an mmproj projector.
        if (requiresQuantaCore(model.displayName)) {
            val isQ4 = isQwen4Model(model.displayName)
            val isCpmO = isMiniCpmOModel(model.displayName)
            if (!isQ4 && !isCpmO) return null
            val projectors = entries.filter { it.projector && !it.companion }
            if (projectors.isEmpty()) return null
            val familyMatches = projectors.filter {
                val lower = it.file.name.lowercase()
                if (isCpmO) {
                    lower.contains("minicpm-o") || lower.contains("minicpm_o") || lower.contains("minicpmo") ||
                        (lower.contains("minicpm") && (lower.contains("vision") || lower.contains("mmproj")))
                } else {
                    lower.contains("qwen4") || lower.contains("qwen-4") || lower.contains("qwen_4")
                }
            }
            if (familyMatches.isNotEmpty()) {
                return familyMatches.maxWithOrNull(
                    compareBy<Entry>(
                        { it.group == model.group },
                        { it.file.name.contains("pad32", ignoreCase = true) },
                        { it.file.name.contains("q8_0", ignoreCase = true) },
                        { it.file.name.contains("f16", ignoreCase = true) || it.file.name.contains("bf16", ignoreCase = true) },
                        { it.file.lastModified() },
                    ),
                )
            }
            // Never cross-pair incompatible vision projectors (e.g. Qwen4 mmproj onto MiniCPM-o 5.5,
            // both share n_embd=2048 but use incompatible ViTs and image placeholder tokens).
            if (isCpmO) {
                return null
            }
            val sameGroupProjectors = projectors.filter {
                val low = it.file.name.lowercase()
                it.group == model.group &&
                    !low.contains("minicpm") &&
                    !low.contains("gemma") &&
                    !low.contains("ministral") &&
                    !low.contains("qwen3") &&
                    !low.contains("llama")
            }
            return sameGroupProjectors.singleOrNull()
        }
        val group = entries.filter { it.group == model.group && !it.companion }
        val groupProjectors = group.filter { it.projector }
        if (group.count { !it.projector } == 1 && groupProjectors.size == 1) {
            return groupProjectors.single()
        }
        val modelKey = pairingKey(model.file.name)
        if (modelKey.isEmpty()) return null
        val exactMatches = entries.filter { it.projector && !it.companion && pairingKey(it.file.name) == modelKey }
        if (exactMatches.isNotEmpty()) {
            return exactMatches.singleOrNull { it.group == model.group } ?: exactMatches.first()
        }
        // Prefix/family fallback so e.g. `mmproj-Qwen3.5-4B-F16.gguf` pairs cleanly with
        // `Qwen3.5-4B-Tarkh-QAT-DistillV5-Soup80-Q4_0.gguf` or `gemma-4-E4B-it-Q4_K_M.gguf`.
        val prefixMatches = entries.filter { proj ->
            if (!proj.projector || proj.companion) return@filter false
            val pk = pairingKey(proj.file.name)
            pk.length >= 6 && (modelKey.startsWith(pk) || pk.startsWith(modelKey))
        }
        return prefixMatches.maxWithOrNull(
            compareBy<Entry>(
                { it.group == model.group },
                { pairingKey(it.file.name).length },
                { it.file.name.contains("q8_0", ignoreCase = true) },
                { it.file.lastModified() },
            ),
        )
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

    fun pairedCompanions(
        model: Entry,
        sameSourceOnly: Boolean = false,
        onlyExclusive: Boolean = false,
    ): List<Entry> {
        if (model.projector || model.companion) return emptyList()
        val all = entries()
        val family = familyKey(model.displayName)
        val hasFamilySibling = family.isNotEmpty() && all.any {
            !it.projector && !it.companion && it.id != model.id && familyKey(it.displayName) == family
        }
        val candidates = linkedMapOf<String, Entry>()
        autoProjector(model)?.let { proj ->
            val projSameGroup = proj.file.parentFile == model.file.parentFile && model.file.parentFile != dropRoot
            if (!onlyExclusive || !hasFamilySibling || projSameGroup) {
                candidates[proj.id] = proj
            }
        }
        for (entry in all) {
            if (entry.id == model.id || (!entry.companion && !entry.projector)) continue
            val samePrivateDir = entry.file.parentFile == model.file.parentFile &&
                model.file.parentFile != dropRoot &&
                model.file.parentFile != root
            val matches = if (family.isNotEmpty()) {
                companionMatchesFamily(entry.file.name, family)
            } else {
                samePrivateDir && all.count {
                    !it.projector && !it.companion && it.file.parentFile == model.file.parentFile
                } == 1
            }
            if (!matches) continue
            if (onlyExclusive && hasFamilySibling && !samePrivateDir) continue
            candidates[entry.id] = entry
        }
        return candidates.values.filter { !sameSourceOnly || it.source == model.source }
    }

    fun deleteBundle(
        id: String,
        inUseCheck: (String) -> Boolean,
        clearPromptCache: (String) -> Long = { 0L },
    ): Map<String, Any> {
        val entry = entries().firstOrNull { it.id == id }
            ?: error(strings.text("The file is already missing from the library.", "Le fichier est déjà absent de la bibliothèque."))
        check(!inUseCheck(entry.id)) {
            strings.text(
                "Unload the model before removing a bundle it uses.",
                "Déchargez le modèle avant de supprimer un pack utilisé.",
            )
        }
        val paired = pairedCompanions(entry, onlyExclusive = true)
        for (comp in paired) {
            check(!inUseCheck(comp.id)) {
                strings.text(
                    "Unload the model before removing a bundle it uses.",
                    "Déchargez le modèle avant de supprimer un pack utilisé.",
                )
            }
        }
        val targets = listOf(entry) + paired
        var freedBytes = 0L
        val deletedNames = mutableListOf<String>()
        val parentDirs = linkedSetOf<File>()
        for (target in targets) {
            for (part in target.parts) {
                val len = part.length()
                check(part.delete()) {
                    strings.text("Could not remove ${part.name}.", "Impossible de supprimer ${part.name}.")
                }
                freedBytes += len
                deletedNames.add(part.name)
                part.parentFile?.let(parentDirs::add)
            }
        }
        for (parent in parentDirs) {
            if (parent != dropRoot && parent != root && parent.listFiles().orEmpty().isEmpty()) {
                parent.delete()
            }
        }
        val cacheFreed = clearPromptCache(entry.id)
        return mapOf(
            "deletedCount" to deletedNames.size,
            "freedBytes" to (freedBytes + cacheFreed),
            "cacheFreedBytes" to cacheFreed,
            "deletedNames" to deletedNames,
        )
    }

    fun cleanupOrphans(
        dryRun: Boolean = false,
        activeDownloadFile: String? = null,
        inUseCheck: (String) -> Boolean = { false },
    ): Map<String, Any> {
        val activePartName = activeDownloadFile?.takeIf { it.isNotBlank() }?.let { ".$it.part" }
        val activeMetaName = activeDownloadFile?.takeIf { it.isNotBlank() }?.let { ".$it.part.meta" }
        // Snapshot in-progress / resumable base model .part targets in dropRoot (and activeDownloadFile)
        // BEFORE removing temp files so companions/projectors belonging to a pending or paused bundle
        // download are NEVER falsely deleted as orphans.
        val pendingBaseNames = linkedSetOf<String>()
        if (!activeDownloadFile.isNullOrBlank()) {
            pendingBaseNames.add(activeDownloadFile)
        }
        for (f in dropRoot.listFiles().orEmpty()) {
            if (!f.isFile) continue
            val name = f.name
            if (name.startsWith(".") && name.endsWith(".part", ignoreCase = true) && name.length > 6) {
                val targetName = name.substring(1, name.length - 5)
                val lower = targetName.lowercase()
                val isBasePart = (lower.endsWith(".tarkh") &&
                    !lower.contains("_ple.") && !lower.contains("-ple.") &&
                    !lower.startsWith("ple_") && !lower.startsWith("ple-")) ||
                    (lower.endsWith(".gguf") &&
                        !isCompanionGgufName(targetName) &&
                        !projectorName.containsMatchIn(targetName))
                if (isBasePart) {
                    pendingBaseNames.add(targetName)
                }
            }
        }
        var freedBytes = 0L
        val removedNames = mutableListOf<String>()
        val scanDirs = linkedSetOf<File>().apply {
            add(dropRoot)
            dropRoot.listFiles().orEmpty().filter { it.isDirectory && !it.name.startsWith('.') }.forEach(::add)
            add(root)
            root.listFiles().orEmpty().filter { it.isDirectory }.forEach(::add)
        }
        // 1. Incomplete .part / .part.meta / .moving files and hidden pending import directories
        for (dir in scanDirs) {
            if (dir.parentFile == root && dir.name.startsWith('.')) {
                val dirSize = dir.walkTopDown().filter { it.isFile }.sumOf { it.length() }
                removedNames.add(dir.name)
                freedBytes += dirSize
                if (!dryRun) runCatching { dir.deleteRecursively() }
                continue
            }
            for (f in dir.listFiles().orEmpty().filter { it.isFile }) {
                val lower = f.name.lowercase()
                val isTemp = lower.endsWith(".part") || lower.endsWith(".part.meta") || lower.endsWith(".moving")
                if (!isTemp) continue
                if (activePartName != null && (f.name == activePartName || f.name == activeMetaName)) continue
                val len = f.length()
                removedNames.add(f.name)
                freedBytes += len
                if (!dryRun) runCatching { f.delete() }
            }
        }
        // 2. Orphaned companions / projectors with no matching installed (or pending .part) base model
        val all = entries()
        val bases = all.filter { !it.projector && !it.companion }
        val pairedIds = bases.flatMap { pairedCompanions(it) }.map { it.id }.toSet()
        for (entry in all) {
            if (!entry.projector && !entry.companion) continue
            val isActiveFile = !activeDownloadFile.isNullOrBlank() &&
                entry.file.name.equals(activeDownloadFile, ignoreCase = true)
            val protectedByPending = pendingBaseNames.any { baseName ->
                val fam = familyKey(baseName)
                if (fam.isNotEmpty() && companionMatchesFamily(entry.file.name, fam)) {
                    true
                } else if (entry.projector) {
                    val basePk = pairingKey(baseName)
                    val projPk = pairingKey(entry.file.name)
                    basePk.isNotEmpty() && projPk.length >= 6 &&
                        (basePk == projPk || basePk.startsWith(projPk) || projPk.startsWith(basePk))
                } else {
                    false
                }
            }
            if (entry.id in pairedIds || inUseCheck(entry.id) || isActiveFile || protectedByPending) continue
            val len = entry.parts.sumOf { it.length() }
            removedNames.add(entry.file.name)
            freedBytes += len
            if (!dryRun) {
                entry.parts.forEach { runCatching { it.delete() } }
                val parent = entry.file.parentFile
                if (parent != null && parent != dropRoot && parent != root && parent.listFiles().orEmpty().isEmpty()) {
                    parent.delete()
                }
            }
        }
        return mapOf(
            "removedCount" to removedNames.size,
            "freedBytes" to freedBytes,
            "removedNames" to removedNames,
        )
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
                    val isTarkh = source.name.endsWith(".tarkh", true) &&
                        ((magic.size >= 8 &&
                            (magic.contentEquals("TARKH001".toByteArray(Charsets.US_ASCII)) ||
                                magic.contentEquals("TARKH002".toByteArray(Charsets.US_ASCII)))) ||
                            (magic.size >= 4 &&
                                magic[0] == 0x54.toByte() && magic[1] == 0x41.toByte() &&
                                magic[2] == 0x52.toByte() && magic[3] == 0x4B.toByte()))
                    val isDf2Pack = source.name.endsWith(".pack", true) &&
                        magic.size >= 4 &&
                        magic[0] == 0x44.toByte() && magic[1] == 0x46.toByte() &&
                        magic[2] == 0x32.toByte() && magic[3] == 0x50.toByte()
                    val isIkssPack = source.name.endsWith(".pack", true) &&
                        magic.size >= 4 &&
                        magic[0] == 0x49.toByte() && magic[1] == 0x4B.toByte() &&
                        magic[2] == 0x53.toByte() && magic[3] == 0x53.toByte()
                    val isEagle3Pack = source.name.endsWith(".pack", true) &&
                        magic.contentEquals("QE3Q4001".toByteArray(Charsets.US_ASCII))
                    val isDsparkFile = source.name.endsWith(".dspk", true) &&
                        magic.contentEquals("DSPK0001".toByteArray(Charsets.US_ASCII))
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
                    val isPleFile = source.name.endsWith(".ple", true) && magic.size >= 4
                    val isSteerFile = source.name.endsWith(".steer", true) &&
                        magic.contentEquals("TSTEER01".toByteArray(Charsets.US_ASCII))
                    check(isGguf || isTarkh || isDf2Pack || isIkssPack || isEagle3Pack || isDsparkFile || isInklingEagleBin || isPrefetchSafetensors || isPleFile || isSteerFile) {
                        strings.text(
                            "${source.name} is not a valid TARKH, GGUF, .steer, .pack (DFlash2/EAGLE-3), or Tarkh companion drafter file.",
                            "${source.name} n’est pas un fichier TARKH, GGUF, .steer, .pack (DFlash2/EAGLE-3) ou drafter compagnon Tarkh valide.",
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
        val nativeFiles = allFiles.filter {
            it.extension.equals("tarkh", true)
        }.map {
            val lower = it.name.lowercase()
            val isPleTable = lower.contains("_ple.") || lower.contains("-ple.") || lower.contains("_ple_") || lower.contains("-ple-") || lower.startsWith("ple_") || lower.startsWith("ple-")
            Entry(it, listOf(it), projector = false, companion = isPleTable, source = source)
        }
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
        return nativeFiles + standalone + split + companions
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
                (name.endsWith(".gguf", true) ||
                    name.endsWith(".tarkh", true) ||
                    isSupportedCompanionName(name)) &&
                name.none { it == '/' || it == '\\' || it.isISOControl() } &&
                !name.startsWith('.'),
        ) {
            strings.text(
                "Select a valid .tarkh, .gguf, .pack (DFlash2/EAGLE-3), EAGLE-3 .bin, or prefetch .safetensors file.",
                "Sélectionnez un fichier .tarkh, .gguf, .pack (DFlash2/EAGLE-3), .bin EAGLE-3 ou .safetensors valide.",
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
        name.endsWith(".pack", true) ||
            name.endsWith(".dspk", true) ||
            name.endsWith(".ple", true) ||
            name.endsWith(".steer", true) ||
            isCompanionBinName(name) ||
            isCompanionSafetensorsName(name)

    fun isSupportedBundleFileName(name: String): Boolean =
        name.length in 5..220 &&
            !name.startsWith('.') &&
            name.none { it == '/' || it == '\\' || it.isISOControl() } &&
            (name.endsWith(".gguf", true) ||
                name.endsWith(".tarkh", true) ||
                isSupportedCompanionName(name))

    private fun companionMatchesFamily(fileName: String, family: String): Boolean {
        val lower = fileName.lowercase()
        return when (family) {
            "qwen4" -> isQwen4Model(lower)
            "minicpmo" -> isMiniCpmOModel(lower)
            "minicpm5" -> isMiniCpm5Model(lower) ||
                lower.contains("prefetch") ||
                lower.contains("dspark")
            "nanbeige" -> isNanbeigeModel(lower)
            "inkling" -> isInklingModel(lower) ||
                (lower.endsWith(".bin") && (lower.contains("eagle3") || lower.contains("hot16k")))
            else -> false
        }
    }

    companion object {
        const val TIER_TARKH_NATIVE = "tarkh_native"
        const val TIER_TARKH_SAUCE = "tarkh_sauce"
        const val TIER_GGUF_STANDARD = "gguf_standard"

        private val GENERIC_PARENT_DIRS = setOf(
            "models", "gguf", "tarkh", "tarkh_v1", "tarkh-v1",
            "files", "download", "downloads", "tmp", "temp", "cache",
        )
        private val UUID_DIR_REGEX = Regex("^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", RegexOption.IGNORE_CASE)
        private val TOKEN_RCO_REGEX = Regex("(^|[^a-z])rco([^a-z]|$)")
        private val TOKEN_GSQ_REGEX = Regex("(^|[^a-z])gsq([^a-z]|$)")

        fun isGenericParentDir(name: String): Boolean {
            val norm = name.trim().lowercase()
            return norm.isEmpty() || norm in GENERIC_PARENT_DIRS || UUID_DIR_REGEX.matches(norm)
        }

        fun isTarkhSauceText(text: String): Boolean {
            val lower = text.lowercase()
            return lower.contains("tarkh") ||
                TOKEN_RCO_REGEX.containsMatchIn(lower) ||
                TOKEN_GSQ_REGEX.containsMatchIn(lower) ||
                lower.contains("boost") ||
                lower.contains("apex") ||
                lower.contains("super20") ||
                lower.contains("turbo20") ||
                lower.contains("ultra20") ||
                lower.contains("quanta") ||
                lower.contains("rtorney") ||
                lower.contains("q4core") ||
                lower.contains("q2sym") ||
                lower.contains("prism-max") ||
                lower.contains("distillv") ||
                lower.contains("ultra-hybrid") ||
                lower.contains("omega-hybrid") ||
                lower.contains("hybrid8l") ||
                lower.contains("hybrid4l") ||
                lower.contains("perblockpv") ||
                lower.contains("dflash2") ||
                lower.contains("eagle3") ||
                lower.contains("dspark")
        }

        fun classifyTier(
            displayName: String,
            fileName: String = "",
            parentDir: String = "",
            hasDrafter: Boolean = false,
            explicitTarkhNativeFlag: Boolean = false,
        ): String {
            val fnLower = fileName.lowercase()
            val dnLower = displayName.lowercase()
            if (fnLower.endsWith(".tarkh") || dnLower.endsWith(".tarkh")) {
                return TIER_TARKH_NATIVE
            }
            val combined = "$dnLower $fnLower ${parentDir.lowercase()}"
            if (explicitTarkhNativeFlag || hasDrafter || isTarkhSauceText(combined) || requiresQuantaCore(displayName)) {
                return TIER_TARKH_SAUCE
            }
            return TIER_GGUF_STANDARD
        }

        fun tierRank(tier: String): Int = when (tier) {
            TIER_TARKH_NATIVE -> 0
            TIER_TARKH_SAUCE -> 1
            else -> 2
        }

        fun detectDrafterTag(companions: List<Entry>): String {
            val knownLangs = listOf("fr", "en", "es", "de", "ja", "zh")
            fun langSuffix(low: String): String {
                val matched = knownLangs.firstOrNull { l ->
                    low.contains("-$l-8k") || low.contains("-$l-12k") || low.contains("-$l-s8k")
                }
                return if (matched != null) " · ${matched.uppercase()}" else ""
            }
            // Prefer official general multilingual drafters first when tagging
            val ordered = companions.sortedByDescending { c ->
                langSuffix(c.file.name.lowercase()).isEmpty()
            }
            for (c in ordered) {
                if (c.projector) continue
                val low = c.file.name.lowercase()
                when {
                    low.contains("dspark") || low.endsWith(".dspk") ->
                        return "DSpark-Q4"
                    low.contains("dflash2") || low.contains("df2") || low.contains("-5l-") ->
                        return "DFLASH-2${langSuffix(low)}"
                    low.contains("eagle3") || low.contains("hot16k") ->
                        return "EAGLE-3${langSuffix(low)}"
                    low.contains("mtp") -> return "MTP"
                    low.contains("selfspec") -> return "SELF-SPEC"
                    low.contains("prefetch") -> return "PREFETCH-2L"
                }
            }
            return ""
        }

        fun isQwen4Model(name: String): Boolean {
            val lower = name.lowercase()
            return lower.contains("qwen4") ||
                lower.contains("qwen-4") ||
                lower.contains("qwen_4")
        }

        fun isMiniCpmOModel(name: String): Boolean {
            val lower = name.lowercase()
            return lower.contains("minicpm-o") ||
                lower.contains("minicpm_o") ||
                lower.contains("minicpmo")
        }

        fun isMiniCpm5Model(name: String): Boolean {
            val lower = name.lowercase()
            return !isMiniCpmOModel(lower) && (
                lower.contains("minicpm5") ||
                    lower.contains("minicpm-5") ||
                    lower.contains("minicpm_5")
                )
        }

        fun isNanbeigeModel(name: String): Boolean =
            name.lowercase().contains("nanbeige")

        fun isInklingModel(name: String): Boolean =
            name.lowercase().contains("inkling")

        fun familyKey(name: String): String = when {
            isQwen4Model(name) -> "qwen4"
            isMiniCpmOModel(name) -> "minicpmo"
            isMiniCpm5Model(name) -> "minicpm5"
            isNanbeigeModel(name) -> "nanbeige"
            isInklingModel(name) -> "inkling"
            else -> ""
        }

        fun requiresQuantaCore(name: String): Boolean {
            val lower = name.lowercase()
            return lower.endsWith(".tarkh") ||
                lower.contains(".tarkh") ||
                isQwen4Model(name) ||
                isMiniCpmOModel(name) ||
                isMiniCpm5Model(name) ||
                isNanbeigeModel(name) ||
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
