// TarkhVoiceOutput.swift — Native iOS / iPadOS speech output, PCM playback & AEC barge-in (`dev.quanta/voice_output`)
// Features:
//  - Selects highest-quality Apple Neural voices (.premium > .enhanced > .default) matching the requested
//    language with automatic graceful fallback (exact BCP-47 -> base language -> Locale.current -> en-US).
//  - Supports 10 curated voice slots (F1..F5 female, M1..M5 male) with live preview & UserDefaults persistence.
//  - Streams raw 16-bit signed LE mono PCM via AVAudioEngine + AVAudioPlayerNode (for Pi 5 Omni 24 kHz bridge).
//  - Hardware AEC voice barge-in (`AVAudioSession.Mode.voiceChat`) during both speaking and thinking phases.

import AVFoundation
import Flutter
import Foundation

final class TarkhVoiceOutput: NSObject, AVSpeechSynthesizerDelegate {
    private struct UtteranceMeta {
        let id: String
        let allowBargeIn: Bool
        let isPreview: Bool
        let gen: Int
    }

    private static let voicePresets: [[String: String]] = [
        ["id": "F1", "name": "Clara", "gender": "female", "style": "Apple Neural · Clear"],
        ["id": "F2", "name": "Maya", "gender": "female", "style": "Apple Neural · Bright"],
        ["id": "F3", "name": "Elena", "gender": "female", "style": "Apple Neural · Calm"],
        ["id": "F4", "name": "Sofia", "gender": "female", "style": "Apple Neural · Expressive"],
        ["id": "F5", "name": "Nora", "gender": "female", "style": "Apple Neural · Soft"],
        ["id": "M1", "name": "Lucas", "gender": "male", "style": "Apple Neural · Balanced"],
        ["id": "M2", "name": "Marcus", "gender": "male", "style": "Apple Neural · Deep"],
        ["id": "M3", "name": "Hugo", "gender": "male", "style": "Apple Neural · Dynamic"],
        ["id": "M4", "name": "Leo", "gender": "male", "style": "Apple Neural · Natural"],
        ["id": "M5", "name": "Adam", "gender": "male", "style": "Apple Neural · Narrator"],
    ]

    private let channel: FlutterMethodChannel
    private let synthesizer = AVSpeechSynthesizer()
    private let prefs = UserDefaults.standard
    private let prefsKey = "tarkh_ios_voice_id"
    private let speakerPrefsKey = "tarkh_ios_speakerphone_enabled"

    private var selectedVoiceId: String
    private var speakerphoneEnabled: Bool
    private var ducked: Bool = false
    private var speakGen: Int = 0
    private var nextUttSeq: Int = 1
    private var metaByUtterance: [ObjectIdentifier: UtteranceMeta] = [:]

    // Raw 16-bit PCM player (e.g. Pi 5 Omni 24 kHz audio)
    private var pcmEngine: AVAudioEngine?
    private var pcmPlayer: AVAudioPlayerNode?
    private var pcmLevelTimer: Timer?

    // Hardware AEC barge-in monitor
    private var bargeEngine: AVAudioEngine?
    private var bargeGen: Int = 0
    private var bargeTapInstalled: Bool = false

    init(messenger: FlutterBinaryMessenger) {
        self.channel = FlutterMethodChannel(name: "dev.quanta/voice_output", binaryMessenger: messenger)
        self.selectedVoiceId = UserDefaults.standard.string(forKey: "tarkh_ios_voice_id") ?? "F1"
        if UserDefaults.standard.object(forKey: "tarkh_ios_speakerphone_enabled") == nil {
            self.speakerphoneEnabled = true
        } else {
            self.speakerphoneEnabled = UserDefaults.standard.bool(forKey: "tarkh_ios_speakerphone_enabled")
        }
        super.init()
        self.synthesizer.delegate = self
        self.channel.setMethodCallHandler { [weak self] call, result in
            self?.handle(call: call, result: result)
        }
    }

    private func statusMap() -> [String: Any] {
        [
            "installed": true,
            "downloading": false,
            "progress": 1.0,
            "status": "apple_native",
            "sizeMb": 0,
            "installedMb": 0.0,
            "voiceId": selectedVoiceId,
            "voices": Self.voicePresets,
        ]
    }

    private func handle(call: FlutterMethodCall, result: @escaping FlutterResult) {
        let args = call.arguments as? [String: Any] ?? [:]
        switch call.method {
        case "init":
            configureAudioSession(allowBargeIn: true)
            result(true)
        case "getSpeakerphone":
            result(speakerphoneEnabled)
        case "setSpeakerphone":
            let enabled = (args["enabled"] as? Bool) ?? true
            speakerphoneEnabled = enabled
            prefs.set(enabled, forKey: speakerPrefsKey)
            configureAudioSession(allowBargeIn: true)
            result(speakerphoneEnabled)
        case "voicePackStatus":
            result(statusMap())
        case "setVoice":
            if let v = (args["voiceId"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !v.isEmpty {
                selectedVoiceId = v
                prefs.set(v, forKey: prefsKey)
            }
            result(statusMap())
        case "downloadVoicePack", "cancelVoicePackDownload":
            result(true)
        case "deleteVoicePack":
            result(statusMap())
        case "previewVoice":
            let vId = ((args["voiceId"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap { $0.isEmpty ? nil : $0 } ?? selectedVoiceId
            let lang = (args["language"] as? String) ?? Locale.current.identifier
            speakInternal(
                text: previewSample(for: lang),
                language: lang,
                rate: 1.02,
                flush: true,
                voiceOverride: vId,
                allowBargeIn: false,
                isPreview: true
            )
            result(true)
        case "speak":
            let text = (args["text"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let lang = (args["language"] as? String) ?? Locale.current.identifier
            let rate = (args["rate"] as? Double) ?? 1.04
            let flush = (args["flush"] as? Bool) ?? false
            let allowBargeIn = (args["allowBargeIn"] as? Bool) ?? false
            if text.isEmpty {
                result(false)
            } else {
                speakInternal(
                    text: text,
                    language: lang,
                    rate: Float(rate),
                    flush: flush,
                    voiceOverride: nil,
                    allowBargeIn: allowBargeIn,
                    isPreview: false
                )
                result(true)
            }
        case "playPcm":
            guard let typed = args["pcm"] as? FlutterStandardTypedData, typed.data.count >= 2 else {
                result(false)
                return
            }
            let sr = max(8000, min(48000, (args["sampleRate"] as? Int) ?? 24000))
            playPcm16(data: typed.data, sampleRate: sr)
            result(true)
        case "startThinkingBargeIn":
            startBargeInMonitor(gen: speakGen, speakingMode: false)
            result(true)
        case "stopBargeIn":
            stopBargeInMonitor()
            result(nil)
        case "setDucking":
            let enabled = (args["ducked"] as? Bool) ?? false
            ducked = enabled
            pcmPlayer?.volume = enabled ? 0.18 : 1.0
            result(true)
        case "stop", "releaseSessions":
            stopAll()
            result(nil)
        default:
            result(FlutterMethodNotImplemented)
        }
    }

    private func previewSample(for language: String) -> String {
        let code = language.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "_", with: "-")
            .split(separator: "-")
            .first?
            .lowercased() ?? "en"
        switch code {
        case "fr": return "Bonjour, je suis Tarkh, votre assistant vocal entièrement local."
        case "es": return "Hola, soy Tarkh, tu asistente de voz completamente local."
        case "de": return "Hallo, ich bin Tarkh, dein lokaler Sprachassistent."
        case "it": return "Ciao, sono Tarkh, il tuo assistente vocale locale."
        case "pt": return "Olá, eu sou o Tarkh, seu assistente de voz local."
        case "ja": return "こんにちは、ローカル音声アシスタントのタークです。"
        case "ko": return "안녕하세요, 오프라인 음성 비서 타르크입니다."
        case "ru": return "Привет, я Тарх, твой локальный голосовой помощник."
        case "ar": return "مرحباً، أنا تارخ، مساعدك الصوتي المحلي."
        case "hi": return "नमस्ते, मैं टार्ख हूँ, आपका लोकल वॉइस असिस्टेंट।"
        case "vi": return "Xin chào, tôi là Tarkh, trợ lý giọng nói cục bộ của bạn."
        case "id": return "Halo, saya Tarkh, asisten suara lokal Anda."
        case "zh": return "你好，我是 Tarkh，你的本地语音助手。"
        case "th": return "สวัสดี ฉันคือ Tarkh ผู้ช่วยเสียงแบบออฟไลน์ของคุณ"
        default: return "Hello, I am Tarkh, your private on-device voice assistant."
        }
    }

    private func pickBestVoice(language: String, voiceId: String) -> AVSpeechSynthesisVoice? {
        let normTag = language.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "_", with: "-")
        let parts = normTag.split(separator: "-")
        let targetLang = parts.first.map { String($0).lowercased() } ?? "en"
        let targetRegion = parts.count > 1 ? String(parts[1]).lowercased() : ""
        let wantMale = voiceId.uppercased().hasPrefix("M")
        let slotIndex = max(0, (Int(voiceId.dropFirst()) ?? 1) - 1)

        let all = AVSpeechSynthesisVoice.speechVoices()
        let matching = all.filter { voice in
            let vLang = voice.language.replacingOccurrences(of: "_", with: "-").split(separator: "-").first.map { String($0).lowercased() } ?? ""
            return vLang == targetLang
        }

        let pool = matching.isEmpty ? all : matching
        let ranked = pool.sorted { a, b in
            func score(_ v: AVSpeechSynthesisVoice) -> Int {
                var s = 0
                switch v.quality {
                case .premium: s += 300
                case .enhanced: s += 200
                default: s += 100
                }
                let vParts = v.language.replacingOccurrences(of: "_", with: "-").split(separator: "-")
                if !targetRegion.isEmpty && vParts.count > 1 && String(vParts[1]).lowercased() == targetRegion {
                    s += 80
                }
                if wantMale && v.gender == .male { s += 60 }
                if !wantMale && v.gender == .female { s += 60 }
                return s
            }
            let sa = score(a)
            let sb = score(b)
            if sa != sb { return sa > sb }
            return a.name < b.name
        }

        if !ranked.isEmpty {
            let genderFiltered = ranked.filter { wantMale ? ($0.gender == .male) : ($0.gender == .female) }
            let pickPool = genderFiltered.isEmpty ? ranked : genderFiltered
            return pickPool[slotIndex % pickPool.count]
        }

        return AVSpeechSynthesisVoice(language: normTag)
            ?? AVSpeechSynthesisVoice(language: Locale.current.identifier)
            ?? AVSpeechSynthesisVoice(language: "en-US")
    }

    private func hasExternalHeadsetConnected(_ session: AVAudioSession) -> Bool {
        session.currentRoute.outputs.contains { out in
            switch out.portType {
            case .headphones, .bluetoothA2DP, .bluetoothHFP, .bluetoothLE, .usbAudio:
                return true
            default:
                return false
            }
        }
    }

    private func configureAudioSession(allowBargeIn: Bool) {
        let session = AVAudioSession.sharedInstance()
        do {
            let useSpeaker = speakerphoneEnabled && !hasExternalHeadsetConnected(session)
            if allowBargeIn || !speakerphoneEnabled {
                var opts: AVAudioSession.CategoryOptions = [.allowBluetooth]
                if useSpeaker {
                    opts.insert(.defaultToSpeaker)
                }
                try session.setCategory(.playAndRecord, mode: .voiceChat, options: opts)
                try session.setActive(true)
                try session.overrideOutputAudioPort(useSpeaker ? .speaker : .none)
            } else {
                try session.setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
                try session.setActive(true)
            }
        } catch {
            // Best-effort session setup
        }
    }

    private func speakInternal(
        text: String,
        language: String,
        rate: Float,
        flush: Bool,
        voiceOverride: String?,
        allowBargeIn: Bool,
        isPreview: Bool
    ) {
        if flush {
            stopAll()
        }
        let gen = speakGen
        configureAudioSession(allowBargeIn: allowBargeIn)

        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = pickBestVoice(language: language, voiceId: voiceOverride ?? selectedVoiceId)
        let mappedRate = AVSpeechUtteranceDefaultSpeechRate * max(0.75, min(1.35, rate))
        utterance.rate = max(AVSpeechUtteranceMinimumSpeechRate, min(AVSpeechUtteranceMaximumSpeechRate, mappedRate))
        utterance.volume = ducked ? 0.18 : 1.0
        utterance.preUtteranceDelay = 0.0
        utterance.postUtteranceDelay = 0.02

        let id = "tarkh_ios_\(nextUttSeq)"
        nextUttSeq += 1
        metaByUtterance[ObjectIdentifier(utterance)] = UtteranceMeta(
            id: id,
            allowBargeIn: allowBargeIn,
            isPreview: isPreview,
            gen: gen
        )
        synthesizer.speak(utterance)
    }

    private func playPcm16(data: Data, sampleRate: Int) {
        stopAll()
        let gen = speakGen
        configureAudioSession(allowBargeIn: true)

        let frameCount = data.count / 2
        guard frameCount > 0,
              let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: 1, interleaved: false),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frameCount)),
              let ch = buffer.floatChannelData?[0] else {
            emitEvent("done", args: ["id": "pcm", "error": true])
            return
        }
        buffer.frameLength = AVAudioFrameCount(frameCount)
        data.withUnsafeBytes { raw in
            let samples = raw.bindMemory(to: Int16.self)
            for i in 0..<frameCount {
                ch[i] = Float(Int16(littleEndian: samples[i])) / 32768.0
            }
        }

        let engine = AVAudioEngine()
        let player = AVAudioPlayerNode()
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)

        do {
            try engine.start()
        } catch {
            emitEvent("done", args: ["id": "pcm", "error": true])
            return
        }

        pcmEngine = engine
        pcmPlayer = player
        player.volume = ducked ? 0.18 : 1.0
        startBargeInMonitor(gen: gen, speakingMode: true)
        emitEvent("start", args: ["id": "pcm"])

        let startWall = CFAbsoluteTimeGetCurrent()
        let durationSec = Double(frameCount) / Double(sampleRate)
        pcmLevelTimer?.invalidate()
        pcmLevelTimer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in
            guard let self, self.speakGen == gen, let samplesPtr = buffer.floatChannelData?[0] else { return }
            let elapsed = CFAbsoluteTimeGetCurrent() - startWall
            let sampleIdx = min(frameCount - 1, max(0, Int(elapsed * Double(sampleRate))))
            let window = min(frameCount - sampleIdx, max(1, sampleRate / 25))
            var sumSq: Float = 0
            for i in 0..<window {
                let s = samplesPtr[sampleIdx + i]
                sumSq += s * s
            }
            let rms = sqrt(sumSq / Float(window))
            let norm = min(1.0, max(0.0, Double(rms) * 3.8))
            self.emitEvent("level", args: ["id": "pcm", "level": norm, "preview": false])
            if elapsed >= durationSec + 0.15 {
                self.pcmLevelTimer?.invalidate()
                self.pcmLevelTimer = nil
            }
        }

        player.scheduleBuffer(buffer) { [weak self] in
            DispatchQueue.main.async {
                guard let self else { return }
                let cancelled = self.speakGen != gen
                self.stopPcm()
                self.stopBargeInMonitor()
                self.emitEvent("done", args: ["id": "pcm", "cancelled": cancelled])
            }
        }
        player.play()
    }

    private func stopPcm() {
        pcmLevelTimer?.invalidate()
        pcmLevelTimer = nil
        pcmPlayer?.stop()
        pcmPlayer = nil
        pcmEngine?.stop()
        pcmEngine = nil
    }

    private func startBargeInMonitor(gen: Int, speakingMode: Bool) {
        guard AVAudioSession.sharedInstance().recordPermission == .granted else { return }
        stopBargeInMonitor()

        bargeGen += 1
        let myBargeGen = bargeGen
        configureAudioSession(allowBargeIn: true)

        let engine = AVAudioEngine()
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.channelCount > 0 && format.sampleRate > 0 else { return }

        let startedAt = CFAbsoluteTimeGetCurrent()
        let graceSec = speakingMode ? 0.42 : 0.22
        let minFloor = speakingMode ? 0.088 : 0.058
        let floorMult = speakingMode ? 2.35 : 2.50
        var noiseFloor = speakingMode ? 0.030 : 0.020
        var loudFrames = 0

        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            guard let self, self.bargeGen == myBargeGen, self.speakGen == gen else { return }
            guard let ch = buffer.floatChannelData?[0] else { return }
            let frames = Int(buffer.frameLength)
            guard frames > 0 else { return }
            var sumSq: Float = 0
            for i in 0..<frames {
                let s = ch[i]
                sumSq += s * s
            }
            let rms = Double(sqrt(sumSq / Float(frames)))
            let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
            if elapsed < graceSec {
                noiseFloor = min(0.095, max(0.012, noiseFloor * 0.75 + rms * 0.25))
                return
            }
            let threshold = max(minFloor, noiseFloor * floorMult)
            if rms > threshold {
                loudFrames += 1
                if loudFrames >= 3 {
                    DispatchQueue.main.async { [weak self] in
                        guard let self, self.bargeGen == myBargeGen, self.speakGen == gen else { return }
                        self.stopAll()
                        self.emitEvent("bargeIn", args: ["level": min(1.0, max(0.2, rms * 3.0))])
                    }
                }
            } else {
                noiseFloor = min(0.095, max(0.012, noiseFloor * 0.90 + rms * 0.10))
                if loudFrames > 0 { loudFrames -= 1 }
            }
        }
        bargeTapInstalled = true
        engine.prepare()
        do {
            try engine.start()
            bargeEngine = engine
        } catch {
            input.removeTap(onBus: 0)
            bargeTapInstalled = false
        }
    }

    private func stopBargeInMonitor() {
        bargeGen += 1
        if let eng = bargeEngine {
            if bargeTapInstalled {
                eng.inputNode.removeTap(onBus: 0)
                bargeTapInstalled = false
            }
            eng.stop()
            bargeEngine = nil
        }
    }

    func stopAll() {
        speakGen += 1
        ducked = false
        stopBargeInMonitor()
        stopPcm()
        if synthesizer.isSpeaking || synthesizer.isPaused {
            synthesizer.stopSpeaking(at: .immediate)
        }
    }

    // MARK: - AVSpeechSynthesizerDelegate

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didStart utterance: AVSpeechUtterance) {
        let key = ObjectIdentifier(utterance)
        let meta = metaByUtterance[key]
        if let meta, meta.allowBargeIn, speakGen == meta.gen {
            startBargeInMonitor(gen: meta.gen, speakingMode: true)
        }
        emitEvent("start", args: [
            "id": meta?.id ?? "",
            "preview": meta?.isPreview ?? false,
        ])
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, willSpeakRangeOfSpeechString characterRange: NSRange, utterance: AVSpeechUtterance) {
        let meta = metaByUtterance[ObjectIdentifier(utterance)]
        emitEvent("pulse", args: [
            "id": meta?.id ?? "",
            "level": 0.76,
            "preview": meta?.isPreview ?? false,
        ])
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        let meta = metaByUtterance.removeValue(forKey: ObjectIdentifier(utterance))
        stopBargeInMonitor()
        emitEvent("done", args: [
            "id": meta?.id ?? "",
            "preview": meta?.isPreview ?? false,
            "cancelled": (meta != nil && speakGen != meta!.gen),
        ])
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        let meta = metaByUtterance.removeValue(forKey: ObjectIdentifier(utterance))
        stopBargeInMonitor()
        emitEvent("done", args: [
            "id": meta?.id ?? "",
            "preview": meta?.isPreview ?? false,
            "cancelled": true,
        ])
    }

    private func emitEvent(_ method: String, args: [String: Any]) {
        DispatchQueue.main.async { [weak self] in
            self?.channel.invokeMethod(method, arguments: args)
        }
    }

    func dispose() {
        stopAll()
        metaByUtterance.removeAll()
        channel.setMethodCallHandler(nil)
    }
}
