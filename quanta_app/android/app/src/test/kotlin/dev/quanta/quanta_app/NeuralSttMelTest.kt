package dev.quanta.quanta_app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class NeuralSttMelTest {

    @Test
    fun powerSpectrum400MatchesExactDirectDft() {
        val frame = FloatArray(WhisperMelExtractor.N_FFT) { i ->
            (0.6 * sin(2.0 * PI * 440.0 * i / 16000.0) +
                0.3 * cos(2.0 * PI * 1760.0 * i / 16000.0)).toFloat()
        }
        val fastPower = FloatArray(WhisperMelExtractor.N_FREQS)
        WhisperMelExtractor.powerSpectrum400(frame, fastPower)

        var maxRelErr = 0.0
        for (k in 0 until WhisperMelExtractor.N_FREQS) {
            var re = 0.0
            var im = 0.0
            for (n in 0 until WhisperMelExtractor.N_FFT) {
                val angle = -2.0 * PI * k * n / WhisperMelExtractor.N_FFT
                re += frame[n] * cos(angle)
                im += frame[n] * sin(angle)
            }
            val exact = re * re + im * im
            val denom = maxOf(1.0, exact)
            val err = abs(fastPower[k].toDouble() - exact) / denom
            if (err > maxRelErr) maxRelErr = err
        }
        assertTrue("20x20 Cooley-Tukey 400-pt DFT error too high: $maxRelErr", maxRelErr < 1e-4)
    }

    @Test
    fun whisperMelExtractorProducesExactShapeRangeAndSilenceTail() {
        // 1.5 s 440 Hz sine wave at 16 kHz
        val audio = FloatArray(24000) { i ->
            (0.4 * sin(2.0 * PI * 440.0 * i / 16000.0)).toFloat()
        }
        val mel = WhisperMelExtractor.extract(audio)
        assertEquals(WhisperMelExtractor.N_MELS * WhisperMelExtractor.N_FRAMES, mel.size)
        var minV = Float.POSITIVE_INFINITY
        var maxV = Float.NEGATIVE_INFINITY
        for (v in mel) {
            assertTrue("Mel feature must be finite", v.isFinite())
            if (v < minV) minV = v
            if (v > maxV) maxV = v
        }
        // Dynamic range is clamped to [maxLog - 8, maxLog], so (clamped + 4) / 4 spans <= 2.0
        assertTrue("Dynamic range after /4 normalization should be <= 2.01, got ${maxV - minV}", (maxV - minV) <= 2.01f)
        // Active frame near 440 Hz must be well above the silence floor in trailing frames
        var activeMax = Float.NEGATIVE_INFINITY
        var tailMax = Float.NEGATIVE_INFINITY
        for (m in 0 until WhisperMelExtractor.N_MELS) {
            activeMax = maxOf(activeMax, mel[m * WhisperMelExtractor.N_FRAMES + 50])
            tailMax = maxOf(tailMax, mel[m * WhisperMelExtractor.N_FRAMES + 2500])
        }
        assertTrue("Active speech frame ($activeMax) should exceed silence tail ($tailMax)", activeMax > tailMax + 0.5f)
    }

    @Test
    fun whisperDynamicFramesAndMelExtractionMatch30sPrefixExactly() {
        // 1.6s audio -> 300 even frames (3.0s -> 150 encoder positions instead of 1500)
        assertEquals(300, WhisperMelExtractor.computeDynamicFrames(25600))
        // 3.5s audio -> 450 even frames
        assertEquals(450, WhisperMelExtractor.computeDynamicFrames(56000))
        // 35s audio -> clamped to 3000
        assertEquals(3000, WhisperMelExtractor.computeDynamicFrames(560000))

        val audio = FloatArray(24000) { i ->
            (0.4 * sin(2.0 * PI * 440.0 * i / 16000.0)).toFloat()
        }
        val melFull = WhisperMelExtractor.extract(audio, 3000)
        val melDyn = WhisperMelExtractor.extract(audio, 300)
        assertEquals(WhisperMelExtractor.N_MELS * 300, melDyn.size)
        for (m in 0 until WhisperMelExtractor.N_MELS) {
            for (t in 0 until 290) {
                assertEquals(
                    "Dynamic mel mismatch at m=$m t=$t",
                    melFull[m * 3000 + t],
                    melDyn[m * 300 + t],
                    1e-5f,
                )
            }
        }
    }

    @Test
    fun whisperOnnxDynamicPatcherRewritesStaticAdd2PositionalEmbedding() {
        // Build minimal synthetic ModelProto(graph=GraphProto(node=/Add_2, initializer=embed_positions.weight))
        fun varint(v: Int): ByteArray {
            val out = java.io.ByteArrayOutputStream()
            var x = v
            while (true) {
                val b = x and 0x7F
                x = x ushr 7
                if (x != 0) out.write(b or 0x80) else { out.write(b); break }
            }
            return out.toByteArray()
        }
        fun ld(fno: Int, data: ByteArray): ByteArray {
            val out = java.io.ByteArrayOutputStream()
            out.write(varint((fno shl 3) or 2))
            out.write(varint(data.size))
            out.write(data)
            return out.toByteArray()
        }
        val node = java.io.ByteArrayOutputStream().apply {
            write(ld(1, "/Transpose_output_0".toByteArray()))
            write(ld(1, "embed_positions.weight".toByteArray()))
            write(ld(2, "/Add_2_output_0".toByteArray()))
            write(ld(3, "/Add_2".toByteArray()))
            write(ld(4, "Add".toByteArray()))
        }.toByteArray()
        val init = ld(8, "embed_positions.weight".toByteArray())
        val graph = java.io.ByteArrayOutputStream().apply {
            write(ld(1, node))
            write(ld(5, init))
        }.toByteArray()
        val model = ld(7, graph)

        val patched = WhisperOnnxDynamicPatcher.patchBytes(model)
        assertTrue("Patcher should rewrite /Add_2 successfully", patched != null && patched.size > model.size)
        val asStr = String(patched!!, Charsets.ISO_8859_1)
        assertTrue("Patched graph must contain Slice node", asStr.contains("/t_pos_slice"))
        assertTrue("Patched graph must reference _t_pos_sl", asStr.contains("_t_pos_sl"))
        assertTrue("Patched graph must keep embed_positions.weight initializer", asStr.contains("embed_positions.weight"))
    }

    @Test
    fun allSixteenTarkhLanguagesMapToValidWhisperCodes() {
        val tarkh16 = listOf(
            "en", "zh", "zh-Hant", "ja", "ko", "fr", "es", "pt",
            "ru", "de", "it", "vi", "id", "th", "hi", "ar",
        )
        for (tag in tarkh16) {
            val code = WhisperLanguageMap.normalizeToWhisperCode(tag)
            assertTrue("Language $tag mapped to unsupported code $code", code in WhisperLanguageMap.ALL_WHISPER_CODES)
            if (tag == "zh-Hant") {
                assertEquals("zh", code)
            } else {
                assertEquals(tag, code)
            }
        }
    }

    @Test
    fun stopWordDetectorRequiresExplicitStopWordsAndRejectsNoiseOrSpeakerEcho() {
        // Explicit FR/EN/CJK audio-cut commands -> AUDIO_ONLY
        assertEquals(StopWordDetector.Action.AUDIO_ONLY, StopWordDetector.detect("Stop !").action)
        assertEquals(StopWordDetector.Action.AUDIO_ONLY, StopWordDetector.detect("Arrête s'il te plaît").action)
        assertEquals(StopWordDetector.Action.AUDIO_ONLY, StopWordDetector.detect("Coupe le son").action)
        assertEquals(StopWordDetector.Action.AUDIO_ONLY, StopWordDetector.detect("Tais-toi").action)
        assertEquals(StopWordDetector.Action.AUDIO_ONLY, StopWordDetector.detect("Silence").action)
        assertEquals(StopWordDetector.Action.AUDIO_ONLY, StopWordDetector.detect("Be quiet please").action)
        assertEquals(StopWordDetector.Action.AUDIO_ONLY, StopWordDetector.detect("止めて").action)
        assertEquals(StopWordDetector.Action.AUDIO_ONLY, StopWordDetector.detect("停止").action)

        // Explicit cancel/wait commands -> INTERRUPT
        assertEquals(StopWordDetector.Action.INTERRUPT, StopWordDetector.detect("Attends").action)
        assertEquals(StopWordDetector.Action.INTERRUPT, StopWordDetector.detect("Annule ça").action)
        assertEquals(StopWordDetector.Action.INTERRUPT, StopWordDetector.detect("Cancel").action)

        // Normal background chatter / non-stop words -> NONE (never cut prematurely!)
        assertEquals(StopWordDetector.Action.NONE, StopWordDetector.detect("").action)
        assertEquals(StopWordDetector.Action.NONE, StopWordDetector.detect("hmm").action)
        assertEquals(StopWordDetector.Action.NONE, StopWordDetector.detect("d'accord merci c'est super").action)
        assertEquals(StopWordDetector.Action.NONE, StopWordDetector.detect("oui continue").action)

        // Speaker self-echo guard: assistant itself saying "stop" in its own explanation must NOT self-cut!
        val assistantReply = "Pour arrêter un conteneur Docker, tapez la commande docker stop suivie du nom."
        assertEquals(
            StopWordDetector.Action.NONE,
            StopWordDetector.detect("tapez la commande docker stop suivie du nom", assistantReply).action,
        )
        // But a crisp user command "Stop" still cuts!
        assertEquals(
            StopWordDetector.Action.AUDIO_ONLY,
            StopWordDetector.detect("Stop", assistantReply).action,
        )
    }

    @Test
    fun endOfUtteranceHeuristicExtendsMidSentencePausesAndKeepsCompleteTurnsCrisp() {
        // Incomplete EN/FR trailing connectors, punctuation, and <= 2 words without terminal punct
        val incompleteCases = listOf(
            "I want to ask about the",
            "Can we compare Pi 5 and",
            "It works well because",
            "Je voudrais savoir comment faire pour",
            "Explique moi la différence entre le",
            "Je pense que.",
            "Je vais aller à",
            "Tu peux chercher dans",
            "Je crois qu'",
            "First of all,",
            "Voici le point:",
            "Attends;",
            "Alors...",
            "Bonjour",
            "Je veux",
        )
        for (sample in incompleteCases) {
            assertTrue(
                "Expected incomplete for \"$sample\"",
                EndOfUtteranceHeuristic.isLikelyIncomplete(sample),
            )
            assertEquals(
                EndOfUtteranceHeuristic.INCOMPLETE_SILENCE_MS,
                EndOfUtteranceHeuristic.silenceGraceMs(sample),
            )
        }

        // Complete sentences or >= 4 words with no trailing connector -> crisp 620 ms
        val completeCases = listOf(
            "Bonjour !",
            "Comment fonctionne le cache KV ?",
            "Explain how mobile quantization works.",
            "Give me three quick dinner ideas",
            "Résume les performances sur Galaxy S24 Ultra",
        )
        for (sample in completeCases) {
            assertEquals(
                "Expected complete silence window for \"$sample\"",
                EndOfUtteranceHeuristic.COMPLETE_SILENCE_MS,
                EndOfUtteranceHeuristic.silenceGraceMs(sample),
            )
        }
    }

    @Test
    fun stopWordDetectorIdentifiesSpeakerEchoWithoutSuppressingUserContinuation() {
        val assistantReply = "Le cache KV mémorise les clés et valeurs des tokens déjà calculés sur votre téléphone."
        assertTrue(
            StopWordDetector.isLikelyEcho("mémorise les clés et valeurs des tokens", assistantReply),
        )
        assertTrue(
            !StopWordDetector.isLikelyEcho("et ajoute un exemple en Python", assistantReply),
        )
        assertTrue(
            !StopWordDetector.isLikelyEcho("Stop", "Pour arrêter faites stop"),
        )
        // Catch 1-word speaker echo fragments (e.g. "shot." from "screenshot" or "offering.")
        assertTrue(
            StopWordDetector.isLikelyEcho("shot.", "This screenshot shows your notes app."),
        )
        assertTrue(
            StopWordDetector.isLikelyEcho("offering.", "It is offering several options on screen."),
        )
        // NEVER discard real user questions sharing stopwords ("is", "the") + 1 topic word ("logo")!
        assertTrue(
            !StopWordDetector.isLikelyEcho(
                "What is the logo?",
                "The screen shows a blue interface where there is a logo at the top.",
            ),
        )
        assertTrue(
            !StopWordDetector.isLikelyEcho(
                "Qu'est-ce qui est écrit en bleu ?",
                "Sur l'écran il est écrit un titre en rouge et un mot en bleu.",
            ),
        )
    }

    @Test
    fun bargeInSilenceGraceCommitsCrispAdditionsFastWhileRespectingConnectors() {
        // Crisp 1-3 word additions or questions commit fast (460 ms) during barge-in
        for (crisp in listOf("Plus court", "En anglais", "Tu vois quoi là ?", "Stop", "Ajoute du beurre")) {
            assertEquals(
                "Expected snappy barge-in commit for \"$crisp\"",
                EndOfUtteranceHeuristic.BARGE_IN_COMPLETE_SILENCE_MS,
                EndOfUtteranceHeuristic.bargeInSilenceGraceMs(crisp),
            )
        }
        // Dangling connectors / commas still get breathing room (880 ms)
        for (dangling in listOf("Et ajoute pour", "Mais,", "Je pense qu'", "Also with")) {
            assertEquals(
                "Expected extended barge-in grace for \"$dangling\"",
                EndOfUtteranceHeuristic.BARGE_IN_INCOMPLETE_SILENCE_MS,
                EndOfUtteranceHeuristic.bargeInSilenceGraceMs(dangling),
            )
        }
    }

    @Test
    fun stripNonSpeechArtifactsRemovesWhisperSoundTagsWithoutHurtingRealSpeech() {
        assertEquals("", NeuralStt.stripNonSpeechArtifacts("*Cough* *Cough*"))
        assertEquals("", NeuralStt.stripNonSpeechArtifacts("[Music]"))
        assertEquals("", NeuralStt.stripNonSpeechArtifacts("(laughter) ♪"))
        assertEquals("", NeuralStt.stripNonSpeechArtifacts("[BLANK_AUDIO]"))
        assertEquals(
            "Tu vois quoi là ?",
            NeuralStt.stripNonSpeechArtifacts("*Cough* Tu vois quoi là ?"),
        )
        assertEquals(
            "Salut ça va ?",
            NeuralStt.stripNonSpeechArtifacts("Salut (sigh) ça va ?"),
        )
    }

    @Test
    fun repetitionLoopGuardCatchesFourGramAndArbitraryNgramLoopsAndTrimsTail() {
        // Exact 4-token loop seen on live S24U: [" 1", " is", " this", ","] repeated 3x
        val fourGramLoop = mutableListOf(10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40)
        assertEquals(4, NeuralStt.detectRepetitionLoopPeriod(fourGramLoop))
        NeuralStt.trimTrailingRepetition(fourGramLoop, 4)
        assertEquals(listOf(10, 20, 30, 40), fourGramLoop)

        // 2-gram loop repeated 3x after normal prefix
        val twoGramLoop = mutableListOf(99, 5, 6, 5, 6, 5, 6)
        assertEquals(2, NeuralStt.detectRepetitionLoopPeriod(twoGramLoop))
        NeuralStt.trimTrailingRepetition(twoGramLoop, 2)
        assertEquals(listOf(99, 5, 6), twoGramLoop)

        // 6-gram loop repeated 2x
        val sixGramLoop = mutableListOf(1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6)
        assertEquals(6, NeuralStt.detectRepetitionLoopPeriod(sixGramLoop))
        NeuralStt.trimTrailingRepetition(sixGramLoop, 6)
        assertEquals(listOf(1, 2, 3, 4, 5, 6), sixGramLoop)

        // Normal non-looping phrase must return 0
        assertEquals(0, NeuralStt.detectRepetitionLoopPeriod(listOf(1, 2, 3, 4, 5, 6, 7, 8)))
    }

    @Test
    fun stripNonSpeechArtifactsCollapsesRepeatedHallucinationClausesWithoutHurtingNormalText() {
        val looped = "1 is this, 1 is this, 1 is this, 1 is this, 1 is this, 1 is this,"
        assertEquals("1 is this", NeuralStt.stripNonSpeechArtifacts(looped))
        // Normal 2x emphasis must remain intact
        assertEquals("very, very good", NeuralStt.stripNonSpeechArtifacts("very, very good"))
        assertEquals("What is this?", NeuralStt.stripNonSpeechArtifacts("What is this?"))
    }

    @Test
    fun stopWordDetectorExtractsPivotQuestionAfterStopCommandWithoutHurtingPureStops() {
        // Stop/wait followed by a real new request -> extract clean pivot question!
        assertEquals(
            "qu'est-ce qui est écrit en bleu ?",
            StopWordDetector.extractPivotAfterStopCommand("Stop, qu'est-ce qui est écrit en bleu ?"),
        )
        assertEquals(
            "lis ce qui est en bleu",
            StopWordDetector.extractPivotAfterStopCommand("Non arrête, lis ce qui est en bleu"),
        )
        assertEquals(
            "what is written in blue?",
            StopWordDetector.extractPivotAfterStopCommand("Wait a second, what is written in blue?"),
        )
        assertEquals(
            "fais une recherche web sur cette erreur",
            StopWordDetector.extractPivotAfterStopCommand("Attends, fais une recherche web sur cette erreur"),
        )

        // Pure stop / politeness commands must stay null so AUDIO_ONLY / INTERRUPT keep firing!
        for (pureStop in listOf("Stop !", "Arrête s'il te plaît", "Coupe le son", "Annule ça", "Be quiet please", "Wait", "Attends")) {
            assertEquals(
                "Expected null pivot for pure stop command \"$pureStop\"",
                null,
                StopWordDetector.extractPivotAfterStopCommand(pureStop),
            )
        }
    }
}
