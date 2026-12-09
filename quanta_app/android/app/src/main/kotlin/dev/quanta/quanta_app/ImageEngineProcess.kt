package dev.quanta.quanta_app

import android.content.Context
import java.io.File
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * Process-isolated on-device image generation runner for Tarkh (`Ming-Image-0.2-Design` &
 * `Ming-Image-0.2-Design-Turbo`).
 *
 * Launches the bundled ARM64 Vulkan binary (`libquanta_image.so`) as a child process so the OS
 * immediately reclaims 100% of diffusion RAM (`~3.6-5.5 GiB`) when generation completes, never
 * contending with `quanta_core`'s resident LLM lock.
 */
internal class ImageEngineProcess(
    private val context: Context,
    private val library: ModelLibrary,
    private val strings: NativeStrings,
) {
    data class DiscoveredBundle(
        val diffusion: File?,
        val encoder: File?,
        val vae: File?,
        val tokenizer: File?,
        val searchDirs: List<String>,
    ) {
        val ready: Boolean get() = diffusion != null && encoder != null && vae != null && tokenizer != null
    }

    private val nativeDir = File(context.applicationInfo.nativeLibraryDir)
    private val imageBinary = File(nativeDir, "libquanta_image.so")
    private val outDir = File(context.cacheDir, "generated_images").apply { mkdirs() }
    private val activeProcess = AtomicReference<Process?>(null)

    val binaryAvailable: Boolean
        get() = imageBinary.isFile && imageBinary.canExecute()

    fun discoverBundle(): DiscoveredBundle {
        val dirs = linkedSetOf<File>()
        dirs.add(library.dropRoot)
        library.dropRoot.listFiles().orEmpty()
            .filter { it.isDirectory && !it.name.startsWith('.') }
            .forEach(dirs::add)
        val internalRoot = File(context.noBackupFilesDir, "gguf")
        if (internalRoot.isDirectory) {
            dirs.add(internalRoot)
            internalRoot.listFiles().orEmpty()
                .filter { it.isDirectory && !it.name.startsWith('.') }
                .forEach(dirs::add)
        }
        val imageSub = File(library.dropRoot, "ming-image")
        if (imageSub.isDirectory) dirs.add(imageSub)

        val allFiles = dirs.flatMap { d -> d.listFiles().orEmpty().filter { it.isFile } }

        // Prefer Turbo 4-step DiT if installed alongside full 30L Ming-Image-0.2-Design
        val dit = allFiles
            .filter { f ->
                val n = f.name.lowercase()
                (n.endsWith(".gguf") || n.endsWith(".safetensors")) &&
                    n.contains("ming") &&
                    !n.contains("vae") &&
                    !n.contains("ling") &&
                    !n.contains("text-encoder") &&
                    !n.contains("text_encoder") &&
                    !n.contains("student")
            }
            .sortedWith(
                compareByDescending<File> { it.name.lowercase().contains("turbo") }
                    .thenBy { it.length() }
            )
            .firstOrNull()

        // Prefer compact distilled Qwen3-1.7B student encoder over 10.5 GB Ling-mini-2.0 if present
        val encoder = allFiles
            .filter { f ->
                val n = f.name.lowercase()
                n.endsWith(".gguf") && (
                    (n.contains("ming") && (n.contains("student") || n.contains("ling") || n.contains("text-encoder") || n.contains("text_encoder"))) ||
                        n.contains("ming-turbo-te")
                    )
            }
            .sortedWith(
                compareByDescending<File> { it.name.lowercase().contains("student") || it.name.lowercase().contains("turbo") }
                    .thenBy { it.length() }
            )
            .firstOrNull()

        val vae = allFiles.firstOrNull { f ->
            val n = f.name.lowercase()
            (n.endsWith(".safetensors") || n.endsWith(".gguf")) && n.contains("ming") && n.contains("vae")
        }

        val tokenizer = allFiles.firstOrNull { f ->
            val n = f.name.lowercase()
            n == "tokenizer.json" || (n.contains("ming") && n.endsWith("tokenizer.json"))
        }

        return DiscoveredBundle(
            diffusion = dit,
            encoder = encoder,
            vae = vae,
            tokenizer = tokenizer,
            searchDirs = dirs.map { it.path },
        )
    }

    fun status(): Map<String, Any?> {
        val bundle = discoverBundle()
        val isTurbo = bundle.diffusion?.name?.lowercase()?.contains("turbo") == true
        return mapOf(
            "binaryAvailable" to binaryAvailable,
            "modelsReady" to (binaryAvailable && bundle.ready),
            "isTurbo" to isTurbo,
            "diffusionName" to bundle.diffusion?.name,
            "encoderName" to bundle.encoder?.name,
            "vaeName" to bundle.vae?.name,
            "tokenizerName" to bundle.tokenizer?.name,
            "dropFolder" to library.dropRoot.path,
            "busy" to (activeProcess.get() != null),
        )
    }

    fun cancel(): Boolean {
        val proc = activeProcess.getAndSet(null) ?: return false
        runCatching { proc.destroyForcibly() }
        return true
    }

    fun generate(
        prompt: String,
        width: Int,
        height: Int,
        steps: Int,
        seed: Long,
        transparent: Boolean,
        onProgress: (stage: String, step: Int, totalSteps: Int) -> Unit,
    ): Map<String, Any?> {
        check(binaryAvailable) {
            strings.text(
                "Local Vulkan image engine is not bundled in this APK build yet. Connect to a Tarkh Peer GPU server to generate images.",
                "Le moteur image Vulkan local n'est pas encore embarqué dans cet APK. Connectez un serveur Peer GPU Tarkh pour générer des images.",
            )
        }
        val bundle = discoverBundle()
        check(bundle.ready) {
            strings.text(
                "Missing Ming-Image model files in ${library.dropRoot.path} (need DiT GGUF, text encoder GGUF, RGBA VAE, and tokenizer.json).",
                "Fichiers Ming-Image manquants dans ${library.dropRoot.path} (DiT GGUF, encodeur texte GGUF, VAE RGBA et tokenizer.json requis).",
            )
        }
        check(activeProcess.get() == null) {
            strings.text("An image generation is already running.", "Une génération d'image est déjà en cours.")
        }

        val cleanW = ((width.coerceIn(256, 1536)) / 32) * 32
        val cleanH = ((height.coerceIn(256, 1536)) / 32) * 32
        val cleanSteps = steps.coerceIn(1, 24)
        val effectivePrompt = if (transparent && !prompt.lowercase().contains("transparent")) {
            "$prompt, isolated cleanly on a completely transparent RGBA background, no background, no floor, no drop shadow."
        } else {
            prompt
        }

        val outFile = File(outDir, "tarkh_img_${System.currentTimeMillis()}.png")
        // Verified empirically on Galaxy S24 Ultra (Snapdragon 8 Gen 3 / Adreno 750):
        // mmap + 6 CPU threads + flash diffusion attention avoids Adreno Vulkan K-quant
        // KGSL watchdog DeviceLost while keeping peak RAM under 5 GiB.
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(4, 8)
        val cmd = listOf(
            imageBinary.absolutePath,
            "--diffusion-model", bundle.diffusion!!.absolutePath,
            "--llm", bundle.encoder!!.absolutePath,
            "--vae", bundle.vae!!.absolutePath,
            "--tokenizer", bundle.tokenizer!!.absolutePath,
            "-p", effectivePrompt,
            "-o", outFile.absolutePath,
            "-W", cleanW.toString(),
            "-H", cleanH.toString(),
            "--steps", cleanSteps.toString(),
            "--cfg-scale", "1.0",
            "--sampling-method", "euler",
            "--seed", seed.toString(),
            "-t", threads.toString(),
            "--backend", "cpu",
            "--max-ram", "5",
            "--mmap",
            "--vae-tiling",
            "--attn-type", "off,diffusion=flash",
        )

        val startedAt = System.currentTimeMillis()
        onProgress("encode", 0, cleanSteps)
        val pb = ProcessBuilder(cmd)
            .directory(outDir)
            .redirectErrorStream(true)
        pb.environment()["LD_LIBRARY_PATH"] = nativeDir.absolutePath

        val proc = pb.start()
        if (!activeProcess.compareAndSet(null, proc)) {
            proc.destroyForcibly()
            error("Concurrent image generation")
        }

        val stepPattern = Regex("""\|\s*(\d+)\s*/\s*(\d+)""")
        val tail = ArrayDeque<String>(24)
        try {
            proc.inputStream.bufferedReader().useLines { lines ->
                for (line in lines) {
                    if (tail.size >= 24) tail.removeFirst()
                    tail.addLast(line)
                    val lower = line.lowercase()
                    if (lower.contains("decoding") || lower.contains("vae")) {
                        onProgress("decode", cleanSteps, cleanSteps)
                    } else {
                        val m = stepPattern.find(line)
                        if (m != null) {
                            val cur = m.groupValues[1].toIntOrNull() ?: 0
                            val tot = m.groupValues[2].toIntOrNull() ?: cleanSteps
                            onProgress("denoise", cur, tot)
                        }
                    }
                }
            }
            val finished = proc.waitFor(15, TimeUnit.MINUTES)
            if (!finished) {
                proc.destroyForcibly()
                error(strings.text("Image generation timed out.", "Délai de génération d'image dépassé."))
            }
            val code = proc.exitValue()
            check(code == 0 && outFile.isFile && outFile.length() > 0) {
                val diag = tail.takeLast(6).joinToString("\n")
                strings.text("Image engine failed (code $code): $diag", "Échec du moteur image (code $code) : $diag")
            }
            val bytes = outFile.readBytes()
            runCatching { outFile.delete() }
            val elapsedMs = System.currentTimeMillis() - startedAt
            return mapOf(
                "pngBytes" to bytes,
                "width" to cleanW,
                "height" to cleanH,
                "steps" to cleanSteps,
                "seed" to seed,
                "elapsedMs" to elapsedMs,
                "rgba" to true,
                "model" to bundle.diffusion.nameWithoutExtension,
                "backend" to "vulkan-local",
            )
        } finally {
            activeProcess.compareAndSet(proc, null)
            runCatching { if (outFile.exists()) outFile.delete() }
        }
    }
}
