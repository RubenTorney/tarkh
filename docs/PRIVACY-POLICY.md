# Tarkh Privacy Policy

**Effective Date:** December 27, 2026  
**Developer:** Ruben Torney ([rubentorney.com](https://rubentorney.com))  
**Repository:** [github.com/RubenTorney/tarkh](https://github.com/RubenTorney/tarkh)  
**Applies to:** Tarkh Mobile (Android & iOS), Tarkh Desktop (Linux, macOS, Windows), Tarkh Engine (`quanta_core`), and TarkhOS (Raspberry Pi 5)

---

## 1. Summary: 100% On-Device, Zero Data Collection

Tarkh is an open-source, offline-first local AI application.

- **No accounts or logins.**
- **No analytics, advertising, or crash-tracking SDKs.**
- **No cloud AI servers operated by Ruben Torney.**
- **Zero collection, sale, or sharing of your prompts, chats, files, or personal data.**

Once you download an AI model to your device, Tarkh runs completely offline. You can enable Airplane Mode and continue chatting, coding, and analyzing files with zero network traffic.

---

## 2. Data Stored Locally on Your Device

All user data created or imported in Tarkh stays strictly on your own hardware:

- Conversations, system prompts, and app preferences (stored in local app storage).
- Downloaded AI model files (`.tarkh`, `.gguf`) and local KV caches.
- Attached images and documents processed locally by on-device vision or document tools.

Tarkh never uploads your conversations, prompts, or local files to any developer server.

---

## 3. Optional User-Initiated Network Actions

Tarkh only makes outbound network connections when you explicitly trigger an optional feature:

1. **Model & Catalog Downloads:** When you download models or refresh the signed model catalog, Tarkh connects directly to Hugging Face (`huggingface.co`) and GitHub (`github.com` / `raw.githubusercontent.com`).
2. **Optional Web Search & Deep Research (OFF by default):** Only when you explicitly enable Web Search or Deep Research for a message does Tarkh send your search query to public web search endpoints and fetch the referenced pages directly to your device.
3. **Optional Update Checks:** When checking for newer Tarkh releases (or refreshing the Patch Log), Tarkh queries the public GitHub Releases API (`api.github.com/repos/RubenTorney/tarkh/releases`) with no personal identifiers.
4. **Optional Local API / LAN / USB-C / Bluetooth Pairing (OFF by default):** The built-in OpenAI-compatible API listens only on `127.0.0.1` (localhost) by default. If you manually enable Wi-Fi/LAN sharing or pair your phone with Tarkh Desktop over USB-C or Bluetooth, requests remain strictly on your local cable or local network and are protected by a local Bearer API key.
5. **Optional Voice Dictation (OFF by default):** If you tap the microphone button to dictate text, speech-to-text uses your operating system or browser speech recognition service according to your platform's settings.
6. **Optional Benchmark & Bug Reports (Manual 1-Click Opt-In):** If you choose to click "Share Benchmark" or "Report a Bug", Tarkh generates a pre-filled GitHub Issue draft that you can inspect and edit before submitting. Diagnostic drafts automatically redact prompts, chat messages, API keys, IP/MAC addresses, device serials, hostnames, and local user paths.

External services you choose to contact (such as Hugging Face, GitHub, or web pages fetched via Web Search) are governed by their own privacy policies.

---

## 4. Permissions Explained (Android & iOS)

Tarkh requests only the minimum device permissions required for features you use:

| Permission | Purpose | Required? |
|---|---|---|
| **Internet / Network State** | Download models, optional Web Search, optional update checks, local loopback API. | Standard |
| **Foreground Service & Notifications** | Keep large model downloads and local inference running reliably in the background. | Optional |
| **Camera** | Capture photos for local vision models or scan QR codes to pair with Tarkh Desktop / TarkhOS. Images are never uploaded. | Optional (on demand) |
| **Microphone** | Voice dictation when you tap the mic button. Audio is never stored by Tarkh. | Optional (on demand) |
| **Bluetooth** | Optional local phone-to-Desktop bridge without Wi-Fi. | Optional (on demand) |
| **File / Photo Picker** | Import local models, images, or documents you explicitly select. | Optional (on demand) |

**Google Play vs. Direct GitHub APK:** The Google Play distribution (`play` flavor) omits direct APK self-install (`REQUEST_INSTALL_PACKAGES`) and background battery exemption (`REQUEST_IGNORE_BATTERY_OPTIMIZATIONS`) permissions; updates are managed directly through Google Play.

---

## 5. Data Retention & Deletion

Because Ruben Torney does not collect or store your data on any server, you have full control over retention at all times:

- Delete individual conversations or downloaded models directly inside Tarkh.
- Clear app data in your operating system settings or uninstall Tarkh to permanently remove all local app data.

---

## 6. Children's Privacy

Tarkh does not knowingly collect personal information from anyone, including children under 13 (or the applicable age of digital consent in your jurisdiction), because Tarkh collects no personal information at all.

---

## 7. Open-Source Transparency

Tarkh is open source under `AGPL-3.0-or-later`. Anyone can audit the complete source code, network calls, and Android/iOS manifests at [github.com/RubenTorney/tarkh](https://github.com/RubenTorney/tarkh).

---

## 8. Changes to This Policy

If Tarkh adds new optional features that change how network access or permissions work, this document will be updated in the repository along with its effective date.

---

## 9. Contact

For privacy questions or security reports:

- **Developer:** Ruben Torney
- **Website:** [https://rubentorney.com](https://rubentorney.com)
- **GitHub Issues:** [https://github.com/RubenTorney/tarkh/issues](https://github.com/RubenTorney/tarkh/issues)
