package dev.quanta.quanta_app

import java.net.Inet4Address
import java.net.Inet6Address
import java.net.InetAddress

/**
 * Pure-Kotlin IPv4 allowlist and port policy for opt-in Wi-Fi / LAN API access.
 *
 * Supported allowlist entries (comma, semicolon, space, or newline separated):
 * - Exact IPv4: `192.168.1.42`
 * - CIDR subnet: `192.168.1.0/24`, `10.0.0.0/8`, `192.168.1.42/32`
 * - Wildcard / prefix: `192.168.1.*`, `192.168.*`, `10.*`, `192.168.1.`
 *
 * An empty allowlist matches any LAN IPv4 address (Bearer token auth is still required).
 */
internal object LanAccessPolicy {
    const val MIN_LAN_PORT = 1024
    const val MAX_LAN_PORT = 65535
    const val DEFAULT_LAN_PORT = 8080
    const val LAN_TOKEN_ID_PREFIX = "lan-"
    const val DEFAULT_LAN_TOKEN_LABEL = "Wi-Fi / LAN API"

    fun isValidPort(port: Int): Boolean = port in MIN_LAN_PORT..MAX_LAN_PORT

    /**
     * Extracts canonical IPv4 dotted-quad string from an [InetAddress],
     * cleanly unwrapping dual-stack IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`).
     */
    fun extractIpv4Bytes(address: InetAddress?): ByteArray? {
        if (address == null) return null
        if (address is Inet4Address) return address.address
        if (address is Inet6Address) {
            val raw = address.address
            if (raw.size == 16) {
                var isMapped = true
                for (i in 0 until 10) {
                    if (raw[i].toInt() != 0) {
                        isMapped = false
                        break
                    }
                }
                if (isMapped && (raw[10].toInt() and 0xFF) == 0xFF && (raw[11].toInt() and 0xFF) == 0xFF) {
                    return byteArrayOf(raw[12], raw[13], raw[14], raw[15])
                }
            }
        }
        return null
    }

    fun formatIpv4(address: InetAddress?): String? {
        val bytes = extractIpv4Bytes(address) ?: return address?.hostAddress
        return "${bytes[0].toInt() and 0xFF}.${bytes[1].toInt() and 0xFF}." +
            "${bytes[2].toInt() and 0xFF}.${bytes[3].toInt() and 0xFF}"
    }

    fun isLoopbackAddress(address: InetAddress?): Boolean {
        if (address == null) return false
        if (address.isLoopbackAddress) return true
        val v4 = extractIpv4Bytes(address) ?: return false
        return (v4[0].toInt() and 0xFF) == 127
    }

    fun isPrivateIpv4Bytes(b: ByteArray): Boolean {
        if (b.size != 4) return false
        val b0 = b[0].toInt() and 0xFF
        val b1 = b[1].toInt() and 0xFF
        return b0 == 10 ||
            (b0 == 172 && b1 in 16..31) ||
            (b0 == 192 && b1 == 168)
    }

    fun ipv4BytesToInt(b: ByteArray): Int =
        ((b[0].toInt() and 0xFF) shl 24) or
            ((b[1].toInt() and 0xFF) shl 16) or
            ((b[2].toInt() and 0xFF) shl 8) or
            (b[3].toInt() and 0xFF)

    fun parseIpv4String(text: String): Int? {
        val parts = text.split('.')
        if (parts.size != 4) return null
        var acc = 0
        for (p in parts) {
            if (p.isEmpty() || p.length > 3) return null
            if (p.length > 1 && p.startsWith('0')) return null
            val v = p.toIntOrNull() ?: return null
            if (v !in 0..255) return null
            acc = (acc shl 8) or v
        }
        return acc
    }
}

internal data class LanIpRule(
    val canonical: String,
    val network: Int,
    val mask: Int,
) {
    fun matches(ipv4Int: Int): Boolean = (ipv4Int and mask) == (network and mask)
}

internal data class LanIpAllowlist(
    val raw: String,
    val rules: List<LanIpRule>,
    val invalidEntries: List<String>,
) {
    val isEmpty: Boolean get() = rules.isEmpty()
    val isValid: Boolean get() = invalidEntries.isEmpty()
    val normalizedRaw: String get() = rules.joinToString(", ") { it.canonical }

    fun allows(address: InetAddress?): Boolean {
        if (isEmpty) return true
        val bytes = LanAccessPolicy.extractIpv4Bytes(address) ?: return false
        val ipInt = LanAccessPolicy.ipv4BytesToInt(bytes)
        return rules.any { it.matches(ipInt) }
    }

    fun allowsIpv4(ip: String): Boolean {
        if (isEmpty) return true
        val ipInt = LanAccessPolicy.parseIpv4String(ip.trim()) ?: return false
        return rules.any { it.matches(ipInt) }
    }

    companion object {
        val ALLOW_ALL = LanIpAllowlist(raw = "", rules = emptyList(), invalidEntries = emptyList())

        fun parse(rawInput: String?): LanIpAllowlist {
            val raw = rawInput?.trim().orEmpty()
            if (raw.isEmpty()) return ALLOW_ALL
            val tokens = raw.split(Regex("[,;\\s]+"))
                .map { it.trim() }
                .filter { it.isNotEmpty() }
            if (tokens.isEmpty()) return ALLOW_ALL

            val rules = mutableListOf<LanIpRule>()
            val invalid = mutableListOf<String>()
            val seen = HashSet<String>()

            for (token in tokens) {
                val parsed = parseRule(token)
                if (parsed == null) {
                    invalid.add(token)
                } else if (seen.add(parsed.canonical)) {
                    rules.add(parsed)
                }
            }
            return LanIpAllowlist(raw = raw, rules = rules, invalidEntries = invalid)
        }

        private fun maskForPrefix(prefix: Int): Int =
            if (prefix <= 0) 0 else (-1 shl (32 - prefix))

        private fun parseRule(token: String): LanIpRule? {
            if (token.contains('/')) {
                val slash = token.indexOf('/')
                if (token.indexOf('/', slash + 1) >= 0) return null
                val ipPart = token.substring(0, slash)
                val prefixPart = token.substring(slash + 1)
                val ipInt = LanAccessPolicy.parseIpv4String(ipPart) ?: return null
                val prefix = prefixPart.toIntOrNull() ?: return null
                if (prefix !in 0..32) return null
                val mask = maskForPrefix(prefix)
                val net = ipInt and mask
                val netStr = "${(net ushr 24) and 0xFF}.${(net ushr 16) and 0xFF}." +
                    "${(net ushr 8) and 0xFF}.${net and 0xFF}"
                return LanIpRule(canonical = "$netStr/$prefix", network = net, mask = mask)
            }

            if (token.endsWith(".*") || token.endsWith('.')) {
                val stripped = token.removeSuffix("*").removeSuffix(".")
                if (stripped.isEmpty()) return null
                val octets = stripped.split('.')
                if (octets.isEmpty() || octets.size > 3) return null
                var net = 0
                for (i in 0 until 4) {
                    val v = if (i < octets.size) {
                        val s = octets[i]
                        if (s.isEmpty() || s.length > 3) return null
                        if (s.length > 1 && s.startsWith('0')) return null
                        val n = s.toIntOrNull() ?: return null
                        if (n !in 0..255) return null
                        n
                    } else {
                        0
                    }
                    net = (net shl 8) or v
                }
                val prefix = octets.size * 8
                val mask = maskForPrefix(prefix)
                val netStr = "${(net ushr 24) and 0xFF}.${(net ushr 16) and 0xFF}." +
                    "${(net ushr 8) and 0xFF}.${net and 0xFF}"
                return LanIpRule(canonical = "$netStr/$prefix", network = net, mask = mask)
            }

            val exact = LanAccessPolicy.parseIpv4String(token) ?: return null
            return LanIpRule(canonical = token, network = exact, mask = -1)
        }
    }
}
