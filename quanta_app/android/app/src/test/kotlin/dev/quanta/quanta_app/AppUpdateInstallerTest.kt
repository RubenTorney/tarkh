package dev.quanta.quanta_app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class AppUpdateInstallerTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun urlAllowlistAcceptsOfficialGitHubReleasesAndCdnRedirectsOnly() {
        val officialRelease =
            "https://github.com/RubenTorney/tarkh/releases/download/v2.3.0/Tarkh-v2.3.0-arm64.apk"
        val objectsCdn =
            "https://objects.githubusercontent.com/github-production-release-asset-2e65be/12345/abc?X-Amz-Signature=deadbeef"
        val releaseAssetsCdn =
            "https://release-assets.githubusercontent.com/github-production-release-asset-2e65be/12345/abc"

        assertTrue(AppUpdateInstaller.isAllowedInitialReleaseUrl(officialRelease))
        assertTrue(AppUpdateInstaller.isAllowedRedirectUrl(officialRelease))
        assertTrue(AppUpdateInstaller.isAllowedDownloadUrl(officialRelease))

        // CDN hosts are valid redirect targets, not initial URLs.
        assertFalse(AppUpdateInstaller.isAllowedInitialReleaseUrl(objectsCdn))
        assertTrue(AppUpdateInstaller.isAllowedRedirectUrl(objectsCdn))
        assertTrue(AppUpdateInstaller.isAllowedDownloadUrl(objectsCdn))
        assertTrue(AppUpdateInstaller.isAllowedRedirectUrl(releaseAssetsCdn))

        // Cleartext HTTP, untrusted repos/hosts, userInfo spoofing, non-443 ports, and traversal are rejected.
        val rejected = listOf(
            "http://github.com/RubenTorney/tarkh/releases/download/v2.3.0/Tarkh-v2.3.0-arm64.apk",
            "https://github.com/attacker/tarkh/releases/download/v2.3.0/Tarkh-v2.3.0-arm64.apk",
            "https://github.com/RubenTorney/other-repo/releases/download/v2.3.0/app.apk",
            "https://evil.example.com/Tarkh-v2.3.0-arm64.apk",
            "https://github.com@evil.example.com/RubenTorney/tarkh/releases/download/v2.3.0/app.apk",
            "https://github.com:8443/RubenTorney/tarkh/releases/download/v2.3.0/app.apk",
            "https://github.com/RubenTorney/tarkh/../../attacker/repo/app.apk",
            "https://github.com/RubenTorney/tarkh/%2e%2e/attacker/app.apk",
            "file:///sdcard/Download/Tarkh.apk",
            "https://objects.githubusercontent.com/path/with spaces.apk",
            "",
        )
        for (url in rejected) {
            assertFalse("Expected initial URL to be rejected: $url", AppUpdateInstaller.isAllowedInitialReleaseUrl(url))
            assertFalse("Expected redirect URL to be rejected: $url", AppUpdateInstaller.isAllowedRedirectUrl(url))
        }
    }

    @Test
    fun sanitizeApkFileNameStripsTraversalAndUnsafeCharacters() {
        assertEquals(
            "Tarkh-v2.3.0-arm64.apk",
            AppUpdateInstaller.sanitizeApkFileName("Tarkh-v2.3.0-arm64.apk"),
        )
        assertEquals(
            "evil.apk",
            AppUpdateInstaller.sanitizeApkFileName("../../etc/evil.apk"),
        )
        assertEquals(
            "nested.apk",
            AppUpdateInstaller.sanitizeApkFileName("C:\\temp\\..\\nested.apk"),
        )
        assertEquals(
            "Tarkh_v2.3.0_arm64.apk",
            AppUpdateInstaller.sanitizeApkFileName("Tarkh v2.3.0 (arm64)"),
        )
        assertEquals(
            "Tarkh-update.apk",
            AppUpdateInstaller.sanitizeApkFileName("   "),
        )
        assertEquals(
            "Tarkh-update.apk",
            AppUpdateInstaller.sanitizeApkFileName("....apk"),
        )
        val longInput = "a".repeat(140) + ".apk"
        val sanitizedLong = AppUpdateInstaller.sanitizeApkFileName(longInput)
        assertTrue(sanitizedLong.endsWith(".apk"))
        assertTrue(sanitizedLong.length <= 96)
    }

    @Test
    fun sha256HelpersComputeAndVerifyFileIntegrity() {
        val sampleFile = tempFolder.newFile("Tarkh-v2.3.0-arm64.apk")
        sampleFile.writeText("tarkh-apk-payload-v2.3.0", Charsets.UTF_8)

        val expected = AppUpdateInstaller.computeFileSha256(sampleFile)
        assertEquals(64, expected.length)
        assertEquals(expected, AppUpdateInstaller.normalizeSha256(expected.uppercase()))
        assertEquals(expected, AppUpdateInstaller.normalizeSha256("sha256:$expected"))
        assertNull(AppUpdateInstaller.normalizeSha256("not-a-hex-digest"))
        assertNull(AppUpdateInstaller.normalizeSha256("abcd"))

        assertTrue(AppUpdateInstaller.verifyFileSha256(sampleFile, expected))
        assertTrue(AppUpdateInstaller.verifyFileSha256(sampleFile, "sha256:${expected.uppercase()}"))

        // Tampering a single byte must fail verification.
        val corrupted = expected.dropLast(1) + if (expected.last() == '0') '1' else '0'
        assertFalse(AppUpdateInstaller.verifyFileSha256(sampleFile, corrupted))

        // Non-existent file must fail cleanly.
        val missing = File(tempFolder.root, "missing.apk")
        assertFalse(AppUpdateInstaller.verifyFileSha256(missing, expected))
    }
}
