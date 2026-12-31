// TarkhVoiceInput.swift — Native iOS / iPadOS speech recognition bridge (`dev.quanta/speech_input`)
// Features:
//  - Multi-tier locale resolution across SFSpeechRecognizer.supportedLocales() (exact -> device regional match
//    -> same base language -> device Locale.current -> en-US -> any available) so missing secondary language
//    packs NEVER dead-end dictation.
//  - On-device Apple Neural Engine dictation first when `supportsOnDeviceRecognition` is true, with seamless
//    automatic fallback to Apple hybrid recognition if a secondary offline dictation pack is not installed yet.
//  - Real-time 20 Hz mic RMS stream (`rms`) driving the 3D Spectral Orb smoothly on iPhone & iPad.
//  - Conversational auto-finish (`autoFinish = true`) with crisp ~0.85 s silence commit + continuous segment
//    stitching for long-form chat dictation (`autoFinish = false`).

import AVFoundation
import Flutter
import Foundation
import Speech

final class TarkhVoiceInput: NSObject {
    private struct Attempt: Equatable {
        let localeId: String
        let requireOnDevice: Bool
        let isFallbackLocale: Bool
    }

    private let channel: FlutterMethodChannel
    private let audioEngine = AVAudioEngine()

    private var recognizer: SFSpeechRecognizer?
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?

    private var activeId: Int?
    private var requestedLanguage: String = "en-US"
    private var activeAutoFinish: Bool = false
    private var activeUserStopping: Bool = false
    private var sessionGeneration: Int = 0
    private var attemptPlan: [Attempt] = []
    private var attemptIndex: Int = 0
    private var attemptConfirmedWorking: Bool = false
    private var fallbackNoticeSent: Bool = false

    private var accumulatedText: String = ""
    private var segmentLastPartial: String?
    private var tapInstalled: Bool = false
    private var lastRmsEmitTime: CFAbsoluteTime = 0
    private var silenceTimer: Timer?
    private var stopDeadlineTimer: Timer?

    init(messenger: FlutterBinaryMessenger) {
        self.channel = FlutterMethodChannel(name: "dev.quanta/speech_input", binaryMessenger: messenger)
        super.init()
        self.channel.setMethodCallHandler { [weak self] call, result in
            self?.handle(call: call, result: result)
        }
    }

    private func handle(call: FlutterMethodCall, result: @escaping FlutterResult) {
        let args = call.arguments as? [String: Any] ?? [:]
        switch call.method {
        case "start":
            guard let id = args["id"] as? Int else {
                result(FlutterError(code: "bad_args", message: "Missing speech request id", details: nil))
                return
            }
            let lang = (args["language"] as? String) ?? Locale.current.identifier
            let autoFinish = (args["autoFinish"] as? Bool) ?? false
            prepareStart(id: id, language: lang, autoFinish: autoFinish, result: result)
        case "stop":
            requestUserStop()
            result(nil)
        case "cancel":
            cancelActive(notify: true)
            result(nil)
        case "setNeuralSttKeepWarm":
            result(nil)
        default:
            result(FlutterMethodNotImplemented)
        }
    }

    private func isFrenchDevice() -> Bool {
        let code = Locale.preferredLanguages.first?.lowercased() ?? Locale.current.identifier.lowercased()
        return code.hasPrefix("fr")
    }

    private func tr(_ en: String, _ fr: String) -> String {
        isFrenchDevice() ? fr : en
    }

    private func normalizeTag(_ raw: String) -> String {
        raw.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "_", with: "-")
    }

    private func baseLanguage(of tag: String) -> String {
        normalizeTag(tag).split(separator: "-").first.map { String($0).lowercased() } ?? ""
    }

    private func prepareStart(id: Int, language: String, autoFinish: Bool, result: @escaping FlutterResult) {
        if activeId != nil {
            result(FlutterError(
                code: "busy",
                message: tr("Dictation is already active.", "La dictée est déjà active."),
                details: nil
            ))
            return
        }

        let authStatus = SFSpeechRecognizer.authorizationStatus()
        switch authStatus {
        case .authorized:
            checkMicPermissionAndStart(id: id, language: language, autoFinish: autoFinish, result: result)
        case .notDetermined:
            SFSpeechRecognizer.requestAuthorization { [weak self] newStatus in
                DispatchQueue.main.async {
                    guard let self else { return }
                    if newStatus == .authorized {
                        self.checkMicPermissionAndStart(id: id, language: language, autoFinish: autoFinish, result: result)
                    } else {
                        result(FlutterError(
                            code: "permission",
                            message: self.tr(
                                "Allow speech recognition in iOS Settings to use dictation.",
                                "Autorisez la reconnaissance vocale dans les réglages iOS."
                            ),
                            details: nil
                        ))
                    }
                }
            }
        default:
            result(FlutterError(
                code: "permission",
                message: tr(
                    "Allow speech recognition in iOS Settings to use dictation.",
                    "Autorisez la reconnaissance vocale dans les réglages iOS."
                ),
                details: nil
            ))
        }
    }

    private func checkMicPermissionAndStart(id: Int, language: String, autoFinish: Bool, result: @escaping FlutterResult) {
        let session = AVAudioSession.sharedInstance()
        switch session.recordPermission {
        case .granted:
            startSession(id: id, language: language, autoFinish: autoFinish, result: result)
        case .undetermined:
            session.requestRecordPermission { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self else { return }
                    if granted {
                        self.startSession(id: id, language: language, autoFinish: autoFinish, result: result)
                    } else {
                        result(FlutterError(
                            code: "permission",
                            message: self.tr(
                                "Allow microphone access to use dictation.",
                                "Autorisez le microphone pour utiliser la dictée."
                            ),
                            details: nil
                        ))
                    }
                }
            }
        default:
            result(FlutterError(
                code: "permission",
                message: tr(
                    "Allow microphone access to use dictation.",
                    "Autorisez le microphone pour utiliser la dictée."
                ),
                details: nil
            ))
        }
    }

    private func buildAttemptPlan(for requested: String) -> [Attempt] {
        let supported = SFSpeechRecognizer.supportedLocales()
        let supportedByNorm: [String: Locale] = Dictionary(
            supported.map { (normalizeTag($0.identifier).lowercased(), $0) },
            uniquingKeysWith: { first, _ in first }
        )

        var orderedLocales: [(Locale, Bool)] = []
        var seenIds = Set<String>()
        func addLocale(_ loc: Locale, isFallback: Bool) {
            let key = normalizeTag(loc.identifier).lowercased()
            guard !key.isEmpty, !seenIds.contains(key) else { return }
            if let matched = supportedByNorm[key] {
                seenIds.insert(key)
                orderedLocales.append((matched, isFallback))
            } else if let r = SFSpeechRecognizer(locale: loc), r.isAvailable {
                seenIds.insert(key)
                orderedLocales.append((loc, isFallback))
            }
        }

        let normReq = normalizeTag(requested)
        let reqBase = baseLanguage(of: normReq)
        let currentTag = normalizeTag(Locale.current.identifier)
        let currentBase = baseLanguage(of: currentTag)

        // 1. Prefer iPhone's exact regional locale when same base language (e.g. fr-CA, en-GB, es-MX)
        if !currentBase.isEmpty && currentBase == reqBase {
            addLocale(Locale.current, isFallback: false)
        }
        // 2. Exact requested locale tag
        if !normReq.isEmpty {
            addLocale(Locale(identifier: normReq), isFallback: false)
        }
        // 3. Any supported Apple locale matching the requested base language (prefer on-device capable first)
        if !reqBase.isEmpty {
            let sameLang = supported.filter { baseLanguage(of: $0.identifier) == reqBase }
                .sorted { a, b in
                    let aOn = SFSpeechRecognizer(locale: a)?.supportsOnDeviceRecognition ?? false
                    let bOn = SFSpeechRecognizer(locale: b)?.supportsOnDeviceRecognition ?? false
                    if aOn != bOn { return aOn }
                    return a.identifier < b.identifier
                }
            for loc in sameLang.prefix(2) {
                addLocale(loc, isFallback: false)
            }
        }
        // 4. Fallback to iPhone system locale, then en-US, then any supported locale
        addLocale(Locale.current, isFallback: currentBase != reqBase)
        addLocale(Locale(identifier: "en-US"), isFallback: reqBase != "en")
        if orderedLocales.isEmpty, let first = supported.first {
            addLocale(first, isFallback: true)
        }

        var plan: [Attempt] = []
        var seenAttempts = Set<String>()
        for (loc, isFallback) in orderedLocales {
            guard let rec = SFSpeechRecognizer(locale: loc) else { continue }
            let idStr = normalizeTag(loc.identifier)
            if rec.supportsOnDeviceRecognition {
                let k = "\(idStr)|1"
                if seenAttempts.insert(k).inserted {
                    plan.append(Attempt(localeId: idStr, requireOnDevice: true, isFallbackLocale: isFallback))
                }
            }
            let k2 = "\(idStr)|0"
            if seenAttempts.insert(k2).inserted {
                plan.append(Attempt(localeId: idStr, requireOnDevice: false, isFallbackLocale: isFallback))
            }
        }
        return plan
    }

    private func startSession(id: Int, language: String, autoFinish: Bool, result: @escaping FlutterResult) {
        let plan = buildAttemptPlan(for: language)
        guard !plan.isEmpty else {
            result(FlutterError(
                code: "unavailable",
                message: tr(
                    "Speech recognition is unavailable on this iPhone.",
                    "La reconnaissance vocale est indisponible sur cet iPhone."
                ),
                details: nil
            ))
            return
        }

        activeId = id
        requestedLanguage = language
        activeAutoFinish = autoFinish
        activeUserStopping = false
        attemptPlan = plan
        attemptIndex = 0
        attemptConfirmedWorking = false
        fallbackNoticeSent = false
        accumulatedText = ""
        segmentLastPartial = nil

        for idx in plan.indices {
            attemptIndex = idx
            if launchAttempt(id: id, attempt: plan[idx]) {
                result(nil)
                return
            }
        }

        cancelActive(notify: false)
        result(FlutterError(
            code: "speech",
            message: tr("Could not start voice dictation.", "Impossible de démarrer la dictée vocale."),
            details: nil
        ))
    }

    private func tearDownAudioAndTask() {
        silenceTimer?.invalidate()
        silenceTimer = nil
        stopDeadlineTimer?.invalidate()
        stopDeadlineTimer = nil

        recognitionRequest?.endAudio()
        recognitionRequest = nil
        recognitionTask?.cancel()
        recognitionTask = nil

        if tapInstalled {
            audioEngine.inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        if audioEngine.isRunning {
            audioEngine.stop()
        }
    }

    private func launchAttempt(id: Int, attempt: Attempt) -> Bool {
        tearDownAudioAndTask()
        sessionGeneration += 1
        let gen = sessionGeneration
        attemptConfirmedWorking = false
        segmentLastPartial = nil

        guard let rec = SFSpeechRecognizer(locale: Locale(identifier: attempt.localeId)), rec.isAvailable else {
            return false
        }
        recognizer = rec

        do {
            let audioSession = AVAudioSession.sharedInstance()
            try audioSession.setCategory(
                .playAndRecord,
                mode: .measurement,
                options: [.defaultToSpeaker, .allowBluetooth, .duckOthers]
            )
            try audioSession.setActive(true, options: .notifyOthersOnDeactivation)
        } catch {
            return false
        }

        let req = SFSpeechAudioBufferRecognitionRequest()
        req.shouldReportPartialResults = true
        req.requiresOnDeviceRecognition = attempt.requireOnDevice && rec.supportsOnDeviceRecognition
        req.taskHint = .dictation
        recognitionRequest = req

        let inputNode = audioEngine.inputNode
        let format = inputNode.outputFormat(forBus: 0)
        guard format.channelCount > 0 && format.sampleRate > 0 else {
            recognitionRequest = nil
            return false
        }

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            guard let self else { return }
            self.recognitionRequest?.append(buffer)
            self.emitRms(buffer: buffer, id: id, gen: gen)
        }
        tapInstalled = true

        audioEngine.prepare()
        do {
            try audioEngine.start()
        } catch {
            tearDownAudioAndTask()
            return false
        }

        if attempt.isFallbackLocale && !fallbackNoticeSent {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.45) { [weak self] in
                guard let self, self.activeId == id, self.sessionGeneration == gen, !self.fallbackNoticeSent else { return }
                self.fallbackNoticeSent = true
                let reqBadge = self.baseLanguage(of: self.requestedLanguage).uppercased()
                let actBadge = self.baseLanguage(of: attempt.localeId).uppercased()
                let msg = self.tr(
                    "\(reqBadge) speech pack unavailable · listening in \(actBadge)",
                    "Pack vocal \(reqBadge) indisponible · écoute en \(actBadge)"
                )
                self.channel.invokeMethod("notice", arguments: ["id": id, "message": msg])
            }
        }

        recognitionTask = rec.recognitionTask(with: req) { [weak self] speechResult, error in
            DispatchQueue.main.async {
                guard let self, self.activeId == id, self.sessionGeneration == gen else { return }

                if let speechResult {
                    let text = speechResult.bestTranscription.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !text.isEmpty {
                        self.attemptConfirmedWorking = true
                        self.segmentLastPartial = text
                        let combined = self.joinSegments(self.accumulatedText, text)
                        self.channel.invokeMethod("partial", arguments: ["id": id, "text": combined])

                        if self.activeAutoFinish && !self.activeUserStopping {
                            self.resetSilenceCommitTimer(id: id, gen: gen)
                        }
                    }

                    if speechResult.isFinal {
                        if let seg = self.segmentLastPartial, !seg.isEmpty {
                            self.accumulatedText = self.joinSegments(self.accumulatedText, seg)
                        }
                        self.segmentLastPartial = nil
                        if self.activeUserStopping || (self.activeAutoFinish && !self.accumulatedText.isEmpty) {
                            let finalTxt = self.accumulatedText.isEmpty ? nil : self.accumulatedText
                            self.finish(id: id, text: finalTxt, error: nil)
                        } else {
                            // Continuous segment restart (handles iOS ~60 s segment cap seamlessly)
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) { [weak self] in
                                guard let self, self.activeId == id, self.sessionGeneration == gen, !self.activeUserStopping else { return }
                                _ = self.launchAttempt(id: id, attempt: attempt)
                            }
                        }
                        return
                    }
                }

                if let nsErr = error as NSError? {
                    if self.activeUserStopping {
                        let combined = self.joinSegments(self.accumulatedText, self.segmentLastPartial)
                        self.finish(id: id, text: combined.isEmpty ? nil : combined, error: nil)
                        return
                    }

                    let captured = self.joinSegments(self.accumulatedText, self.segmentLastPartial)
                    if self.activeAutoFinish && !captured.isEmpty {
                        self.finish(id: id, text: captured, error: nil)
                        return
                    }

                    // Advance to next candidate (e.g. online fallback or next locale) if current attempt failed before producing text
                    if !self.attemptConfirmedWorking && captured.isEmpty && (self.attemptIndex + 1) < self.attemptPlan.count {
                        let nextIdx = self.attemptIndex + 1
                        self.attemptIndex = nextIdx
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) { [weak self] in
                            guard let self, self.activeId == id, !self.activeUserStopping else { return }
                            for i in nextIdx..<self.attemptPlan.count {
                                self.attemptIndex = i
                                if self.launchAttempt(id: id, attempt: self.attemptPlan[i]) {
                                    return
                                }
                            }
                            self.finish(id: id, text: nil, error: nsErr.localizedDescription)
                        }
                        return
                    }

                    // Quiet no-speech / timeout codes on iOS SFSpeechRecognizer (1110 = no speech detected, 203 = retry, 216/301 = cancelled)
                    let transientCodes: Set<Int> = [203, 209, 216, 301, 1110]
                    if transientCodes.contains(nsErr.code) {
                        if !captured.isEmpty {
                            self.accumulatedText = captured
                            self.segmentLastPartial = nil
                        }
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { [weak self] in
                            guard let self, self.activeId == id, self.sessionGeneration == gen, !self.activeUserStopping else { return }
                            _ = self.launchAttempt(id: id, attempt: attempt)
                        }
                        return
                    }

                    self.finish(id: id, text: captured.isEmpty ? nil : captured, error: nsErr.localizedDescription)
                }
            }
        }
        return true
    }

    private func emitRms(buffer: AVAudioPCMBuffer, id: Int, gen: Int) {
        let now = CFAbsoluteTimeGetCurrent()
        guard now - lastRmsEmitTime >= 0.05 else { return }
        guard let chData = buffer.floatChannelData else { return }
        let frames = Int(buffer.frameLength)
        guard frames > 0 else { return }
        let ptr = chData[0]
        var sumSq: Float = 0
        for i in 0..<frames {
            let s = ptr[i]
            sumSq += s * s
        }
        let rms = sqrt(sumSq / Float(frames))
        let norm = min(1.0, max(0.0, Double(rms) * 6.5))
        lastRmsEmitTime = now
        DispatchQueue.main.async { [weak self] in
            guard let self, self.activeId == id, self.sessionGeneration == gen else { return }
            self.channel.invokeMethod("rms", arguments: ["id": id, "level": norm])
        }
    }

    private func resetSilenceCommitTimer(id: Int, gen: Int) {
        silenceTimer?.invalidate()
        silenceTimer = Timer.scheduledTimer(withTimeInterval: 0.85, repeats: false) { [weak self] _ in
            guard let self, self.activeId == id, self.sessionGeneration == gen, !self.activeUserStopping else { return }
            self.requestUserStop()
        }
    }

    private func requestUserStop() {
        guard let id = activeId else { return }
        activeUserStopping = true
        silenceTimer?.invalidate()
        silenceTimer = nil
        recognitionRequest?.endAudio()
        if tapInstalled {
            audioEngine.inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        if audioEngine.isRunning {
            audioEngine.stop()
        }

        let gen = sessionGeneration
        stopDeadlineTimer?.invalidate()
        stopDeadlineTimer = Timer.scheduledTimer(withTimeInterval: 0.65, repeats: false) { [weak self] _ in
            guard let self, self.activeId == id, self.sessionGeneration == gen, self.activeUserStopping else { return }
            let finalText = self.joinSegments(self.accumulatedText, self.segmentLastPartial)
            self.finish(id: id, text: finalText.isEmpty ? nil : finalText, error: nil)
        }
    }

    private func joinSegments(_ prefix: String, _ segment: String?) -> String {
        let a = prefix.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = (segment ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if a.isEmpty { return b }
        if b.isEmpty { return a }
        return "\(a) \(b)"
    }

    private func resetState() {
        tearDownAudioAndTask()
        sessionGeneration += 1
        activeId = nil
        attemptPlan = []
        attemptIndex = 0
        activeAutoFinish = false
        activeUserStopping = false
        attemptConfirmedWorking = false
        fallbackNoticeSent = false
        accumulatedText = ""
        segmentLastPartial = nil
    }

    private func finish(id: Int, text: String?, error: String?) {
        guard activeId == id else { return }
        resetState()
        var payload: [String: Any] = ["id": id]
        if let text { payload["text"] = text }
        if let error { payload["error"] = error }
        channel.invokeMethod("finished", arguments: payload)
    }

    func cancelActive(notify: Bool) {
        guard let id = activeId else { return }
        resetState()
        if notify {
            channel.invokeMethod("finished", arguments: ["id": id])
        }
    }

    func dispose() {
        cancelActive(notify: false)
        channel.setMethodCallHandler(nil)
    }
}
