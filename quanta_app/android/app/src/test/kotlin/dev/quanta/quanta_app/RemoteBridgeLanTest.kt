package dev.quanta.quanta_app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference

class RemoteBridgeLanTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun lanAccessPolicyValidatesPortsAndIpv4Allowlists() {
        assertFalse(LanAccessPolicy.isValidPort(0))
        assertFalse(LanAccessPolicy.isValidPort(80))
        assertFalse(LanAccessPolicy.isValidPort(1023))
        assertTrue(LanAccessPolicy.isValidPort(1024))
        assertTrue(LanAccessPolicy.isValidPort(8080))
        assertTrue(LanAccessPolicy.isValidPort(65535))
        assertFalse(LanAccessPolicy.isValidPort(65536))

        val empty = LanIpAllowlist.parse("")
        assertTrue(empty.isEmpty)
        assertTrue(empty.isValid)
        assertTrue(empty.allowsIpv4("192.168.1.42"))

        val parsed = LanIpAllowlist.parse("192.168.1.42, 192.168.2.0/24; 10.0.* 172.16.5.")
        assertTrue(parsed.isValid)
        assertEquals(4, parsed.rules.size)
        assertTrue(parsed.allowsIpv4("192.168.1.42"))
        assertFalse(parsed.allowsIpv4("192.168.1.43"))
        assertTrue(parsed.allowsIpv4("192.168.2.200"))
        assertFalse(parsed.allowsIpv4("192.168.3.1"))
        assertTrue(parsed.allowsIpv4("10.0.99.5"))
        assertFalse(parsed.allowsIpv4("10.1.0.1"))
        assertTrue(parsed.allowsIpv4("172.16.5.9"))
        assertFalse(parsed.allowsIpv4("172.16.6.9"))

        // /0 and /32 edge cases
        val slashZero = LanIpAllowlist.parse("0.0.0.0/0")
        assertTrue(slashZero.isValid)
        assertTrue(slashZero.allowsIpv4("192.168.55.1"))

        val slash32 = LanIpAllowlist.parse("192.168.10.7/32")
        assertTrue(slash32.isValid)
        assertTrue(slash32.allowsIpv4("192.168.10.7"))
        assertFalse(slash32.allowsIpv4("192.168.10.8"))

        // IPv4-mapped IPv6 unwrapping (::ffff:192.168.1.42)
        val mapped = InetAddress.getByAddress(
            byteArrayOf(
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0xFF.toByte(), 0xFF.toByte(),
                192.toByte(), 168.toByte(), 1, 42,
            ),
        )
        assertEquals("192.168.1.42", LanAccessPolicy.formatIpv4(mapped))
        assertTrue(parsed.allows(mapped))

        // Invalid entries rejected explicitly
        val bad = LanIpAllowlist.parse("192.168.1.42, 999.1.1.1, 192.168.1.0/33, 01.2.3.4")
        assertFalse(bad.isValid)
        assertEquals(listOf("999.1.1.1", "192.168.1.0/33", "01.2.3.4"), bad.invalidEntries)
    }

    private fun pickFreePort(): Int =
        ServerSocket(0, 1, InetAddress.getByName("127.0.0.1")).use { it.localPort }

    private fun sendRawHttp(port: Int, rawRequest: String): String {
        Socket().use { sock ->
            sock.soTimeout = 5_000
            sock.connect(InetSocketAddress("127.0.0.1", port), 3_000)
            sock.getOutputStream().write(rawRequest.toByteArray(Charsets.ISO_8859_1))
            sock.getOutputStream().flush()
            val reader = BufferedReader(InputStreamReader(sock.getInputStream(), Charsets.UTF_8))
            val sb = StringBuilder()
            val buf = CharArray(4096)
            while (true) {
                val n = reader.read(buf)
                if (n <= 0) break
                sb.append(buf, 0, n)
            }
            return sb.toString()
        }
    }

    @Test
    fun lanGatewayEnforcesDefaultOffAuthAllowlistTokenLifecycleSseAndRebind() {
        val mockUpstreamAuth = AtomicReference<String>("")
        val upstreamServer = ServerSocket(0, 16, InetAddress.getByName("127.0.0.1"))
        val upstreamPool = Executors.newCachedThreadPool()
        upstreamPool.execute {
            while (!upstreamServer.isClosed) {
                val sock = try {
                    upstreamServer.accept()
                } catch (_: Exception) {
                    break
                }
                upstreamPool.execute {
                    sock.use { s ->
                        val inp = BufferedReader(InputStreamReader(s.getInputStream(), Charsets.ISO_8859_1))
                        val reqLine = inp.readLine() ?: return@use
                        var expectContinue = false
                        var contentLen = 0
                        while (true) {
                            val line = inp.readLine() ?: break
                            if (line.isEmpty()) break
                            if (line.startsWith("Authorization:", ignoreCase = true)) {
                                mockUpstreamAuth.set(line.substringAfter(':').trim())
                            }
                            if (line.startsWith("Expect:", ignoreCase = true) && line.contains("100-continue", ignoreCase = true)) {
                                expectContinue = true
                            }
                            if (line.startsWith("Content-Length:", ignoreCase = true)) {
                                contentLen = line.substringAfter(':').trim().toIntOrNull() ?: 0
                            }
                        }
                        val out = s.getOutputStream()
                        if (expectContinue) {
                            out.write("HTTP/1.1 100 Continue\r\n\r\n".toByteArray(Charsets.ISO_8859_1))
                            out.flush()
                        }
                        if (contentLen > 0) {
                            val bodyBuf = CharArray(contentLen)
                            var read = 0
                            while (read < contentLen) {
                                val n = inp.read(bodyBuf, read, contentLen - read)
                                if (n <= 0) break
                                read += n
                            }
                        }
                        if (reqLine.contains("/v1/chat/completions")) {
                            val sse = "HTTP/1.1 200 OK\r\n" +
                                "Content-Type: text/event-stream; charset=utf-8\r\n" +
                                "Connection: close\r\n\r\n" +
                                "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
                                "data: [DONE]\n\n"
                            out.write(sse.toByteArray(Charsets.UTF_8))
                            out.flush()
                        } else {
                            val body = """{"object":"list","data":[{"id":"quanta-local"}]}"""
                            val resp = "HTTP/1.1 200 OK\r\n" +
                                "Content-Type: application/json\r\n" +
                                "Content-Length: ${body.length}\r\n" +
                                "Connection: close\r\n\r\n$body"
                            out.write(resp.toByteArray(Charsets.UTF_8))
                            out.flush()
                        }
                    }
                }
            }
        }

        val simulatedRemote = AtomicReference<InetAddress>(InetAddress.getByName("192.168.1.42"))
        val usbPortPref = pickFreePort()
        val lanPort = pickFreePort()
        val store = InMemoryPairedClientStore()
        val bridge = RemoteBridge(
            context = null,
            strings = NativeStrings(),
            pairedStore = store,
            sessionsDirProvider = { File(tempFolder.root, "sessions") },
            preferredUsbPort = usbPortPref,
            lanIpProvider = { "192.168.1.10" },
            remoteAddressResolver = { simulatedRemote.get() },
        )

        try {
            bridge.updateTarget(upstreamServer.localPort, "Qwen4-35B", "tk-internal-loopback-secret")

            // 1. Default OFF (strictly 127.0.0.1 loopback)
            val initStatus = bridge.status()
            assertEquals(false, initStatus["wifiEnabled"])
            assertEquals("127.0.0.1", initStatus["wifiBindHost"])
            assertEquals(0, initStatus["wifiPort"])
            assertEquals("192.168.1.10", initStatus["lanIp"])

            // 2. Reject invalid ports & invalid allowlists
            val badPort = bridge.setWifiEnabled(true, port = 80)
            assertEquals(false, badPort["wifiEnabled"])
            assertNotNull(badPort["wifiError"])

            val badAllow = bridge.setWifiEnabled(true, port = lanPort, allowlist = "999.1.1.1")
            assertEquals(false, badAllow["wifiEnabled"])
            assertNotNull(badAllow["wifiError"])

            // 3. Enable LAN on custom port -> binds 0.0.0.0:<lanPort> & auto-mints first LAN Bearer token
            val enabled = bridge.setWifiEnabled(true, port = lanPort, allowlist = "")
            assertEquals(true, enabled["wifiEnabled"])
            assertEquals("0.0.0.0", enabled["wifiBindHost"])
            assertEquals(lanPort, enabled["wifiPort"])
            assertNull(enabled["wifiError"])
            val lanToken = enabled["generatedToken"] as? String
            assertNotNull(lanToken)
            assertTrue(lanToken!!.startsWith("tkp-"))

            // 4. Non-loopback LAN request WITHOUT Bearer token -> 401 Unauthorized JSON
            val noAuthResp = sendRawHttp(lanPort, "GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:$lanPort\r\n\r\n")
            assertTrue("Expected 401, got: $noAuthResp", noAuthResp.startsWith("HTTP/1.1 401 Unauthorized"))
            assertTrue(noAuthResp.contains("authentication_error"))

            // 5. Internal engineApiKey MUST NOT authenticate over LAN!
            val engineKeyOnLan = sendRawHttp(
                lanPort,
                "GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:$lanPort\r\nAuthorization: Bearer tk-internal-loopback-secret\r\n\r\n",
            )
            assertTrue("Expected 401 for internal key over LAN, got: $engineKeyOnLan", engineKeyOnLan.startsWith("HTTP/1.1 401 Unauthorized"))

            // 6. Loopback-only pairing endpoint MUST return 403 over LAN
            val pairOnLan = sendRawHttp(
                lanPort,
                "POST /tarkh/pair/request HTTP/1.1\r\nHost: 192.168.1.10:$lanPort\r\nContent-Length: 2\r\n\r\n{}",
            )
            assertTrue("Expected 403 loopback_only, got: $pairOnLan", pairOnLan.startsWith("HTTP/1.1 403 Forbidden"))
            assertTrue(pairOnLan.contains("loopback_only"))

            // 7. Valid LAN Bearer token -> 200 OK & translates upstream auth to engineApiKey
            val okResp = sendRawHttp(
                lanPort,
                "GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:$lanPort\r\nAuthorization: Bearer $lanToken\r\n\r\n",
            )
            assertTrue("Expected 200 OK, got: $okResp", okResp.startsWith("HTTP/1.1 200 OK"))
            assertTrue(okResp.contains("quanta-local"))
            assertEquals("Bearer tk-internal-loopback-secret", mockUpstreamAuth.get())

            // 8. SSE streaming with Expect: 100-continue works cleanly over LAN
            val sseBody = """{"model":"quanta-local","stream":true,"messages":[{"role":"user","content":"hi"}]}"""
            val sseResp = sendRawHttp(
                lanPort,
                "POST /v1/chat/completions HTTP/1.1\r\n" +
                    "Host: 192.168.1.10:$lanPort\r\n" +
                    "Authorization: Bearer $lanToken\r\n" +
                    "Content-Type: application/json\r\n" +
                    "Expect: 100-continue\r\n" +
                    "Content-Length: ${sseBody.length}\r\n\r\n$sseBody",
            )
            assertTrue("Expected 100 Continue + 200 SSE, got: $sseResp", sseResp.contains("HTTP/1.1 100 Continue") && sseResp.contains("HTTP/1.1 200 OK"))
            assertTrue(sseResp.contains("data: [DONE]"))

            // 9. Optional IP allowlist rejects non-matching LAN client with 403 Forbidden JSON
            val allowRes = bridge.updateLanConfig(lanPort, "192.168.1.42, 10.0.0.0/24")
            assertEquals(true, allowRes["wifiEnabled"])
            assertEquals("192.168.1.42, 10.0.0.0/24", allowRes["lanAllowlist"])

            simulatedRemote.set(InetAddress.getByName("192.168.1.99"))
            val blockedIpResp = sendRawHttp(
                lanPort,
                "GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:$lanPort\r\nAuthorization: Bearer $lanToken\r\n\r\n",
            )
            assertTrue("Expected 403 Forbidden, got: $blockedIpResp", blockedIpResp.startsWith("HTTP/1.1 403 Forbidden"))
            assertTrue(blockedIpResp.contains("access_denied"))

            // Matching CIDR IP is allowed
            simulatedRemote.set(InetAddress.getByName("10.0.0.77"))
            val cidrOkResp = sendRawHttp(
                lanPort,
                "GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:$lanPort\r\nAuthorization: Bearer $lanToken\r\n\r\n",
            )
            assertTrue("Expected 200 OK for CIDR match, got: $cidrOkResp", cidrOkResp.startsWith("HTTP/1.1 200 OK"))

            // 10. Rotate LAN token -> old token immediately rejected (401), new token succeeds (200)
            val rotated = bridge.generateLanToken(rotate = true)
            val newToken = rotated["token"] as String
            assertNotEquals(lanToken, newToken)

            val oldAfterRotate = sendRawHttp(
                lanPort,
                "GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:$lanPort\r\nAuthorization: Bearer $lanToken\r\n\r\n",
            )
            assertTrue("Old token should be 401 after rotate, got: $oldAfterRotate", oldAfterRotate.startsWith("HTTP/1.1 401 Unauthorized"))

            val newAfterRotate = sendRawHttp(
                lanPort,
                "GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:$lanPort\r\nAuthorization: Bearer $newToken\r\n\r\n",
            )
            assertTrue("New token should be 200 after rotate, got: $newAfterRotate", newAfterRotate.startsWith("HTTP/1.1 200 OK"))

            // 11. Revoke LAN tokens -> LAN immediately returns 401, while loopback engineApiKey stays working!
            val revokedStatus = bridge.revokeLanTokens()
            assertEquals(0, revokedStatus["lanTokensCount"])
            val afterRevoke = sendRawHttp(
                lanPort,
                "GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:$lanPort\r\nAuthorization: Bearer $newToken\r\n\r\n",
            )
            assertTrue("Revoked token should be 401, got: $afterRevoke", afterRevoke.startsWith("HTTP/1.1 401 Unauthorized"))

            // Verify loopback USB-C proxy is completely unaffected by LAN allowlist & LAN revocation!
            simulatedRemote.set(InetAddress.getByName("127.0.0.1"))
            val loopbackOk = sendRawHttp(
                bridge.status()["usbPort"] as Int,
                "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer tk-internal-loopback-secret\r\n\r\n",
            )
            assertTrue("Loopback should remain 200 OK, got: $loopbackOk", loopbackOk.startsWith("HTTP/1.1 200 OK"))

            // 12. Toggle LAN OFF -> closes 0.0.0.0 listener and returns cleanly to 127.0.0.1
            val disabled = bridge.setWifiEnabled(false)
            assertEquals(false, disabled["wifiEnabled"])
            assertEquals("127.0.0.1", disabled["wifiBindHost"])
            assertEquals(0, disabled["wifiPort"])
            assertTrue((disabled["usbPort"] as Int) > 0)
        } finally {
            bridge.destroy()
            runCatching { upstreamServer.close() }
            upstreamPool.shutdownNow()
        }
    }

    @Test
    fun enablingLanOnSamePortAsUsbCoordinatesCleanlyAndRebindsLoopbackOnOff() {
        val sharedPort = pickFreePort()
        val bridge = RemoteBridge(
            context = null,
            strings = NativeStrings(),
            pairedStore = InMemoryPairedClientStore(),
            sessionsDirProvider = { File(tempFolder.root, "sessions2") },
            preferredUsbPort = sharedPort,
            lanIpProvider = { "192.168.1.55" },
        )
        try {
            assertEquals(sharedPort, bridge.ensureUsbReady())

            // Enable LAN on the exact same port (e.g. 8080): releases 127.0.0.1:<port> and binds 0.0.0.0:<port>
            val onStatus = bridge.setWifiEnabled(true, port = sharedPort)
            assertEquals(true, onStatus["wifiEnabled"])
            assertEquals("0.0.0.0", onStatus["wifiBindHost"])
            assertEquals(sharedPort, onStatus["wifiPort"])
            assertEquals(sharedPort, onStatus["usbPort"])

            // Toggle OFF: closes 0.0.0.0:<port> and immediately re-binds 127.0.0.1:<port>
            val offStatus = bridge.setWifiEnabled(false)
            assertEquals(false, offStatus["wifiEnabled"])
            assertEquals("127.0.0.1", offStatus["wifiBindHost"])
            assertEquals(0, offStatus["wifiPort"])
            assertEquals(sharedPort, offStatus["usbPort"])
        } finally {
            bridge.destroy()
        }
    }

    @Test
    fun lanGatewayForwardsChunkedPostAndCancelsUpstreamImmediatelyOnClientDisconnect() {
        val upstreamClosedLatch = java.util.concurrent.CountDownLatch(1)
        val receivedChunkedBody = AtomicReference<String>("")
        val upstreamServer = ServerSocket(0, 16, InetAddress.getByName("127.0.0.1"))
        val upstreamPool = Executors.newCachedThreadPool()
        upstreamPool.execute {
            while (!upstreamServer.isClosed) {
                val sock = try {
                    upstreamServer.accept()
                } catch (_: Exception) {
                    break
                }
                upstreamPool.execute {
                    sock.use { s ->
                        val inp = s.getInputStream()
                        val raw = StringBuilder()
                        val buf = ByteArray(4096)
                        while (!raw.contains("\r\n\r\n")) {
                            val n = inp.read(buf)
                            if (n <= 0) return@use
                            raw.append(String(buf, 0, n, Charsets.ISO_8859_1))
                        }
                        val headerEnd = raw.indexOf("\r\n\r\n")
                        val headers = raw.substring(0, headerEnd)
                        val rem = StringBuilder(raw.substring(headerEnd + 4))
                        if (headers.contains("chunked", ignoreCase = true)) {
                            while (!rem.contains("0\r\n\r\n")) {
                                val n = inp.read(buf)
                                if (n <= 0) break
                                rem.append(String(buf, 0, n, Charsets.ISO_8859_1))
                            }
                            receivedChunkedBody.set(rem.toString())
                            val resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" +
                                "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n" +
                                "data: [DONE]\n\n"
                            s.getOutputStream().write(resp.toByteArray(Charsets.UTF_8))
                            s.getOutputStream().flush()
                        } else {
                            // Simulate a slow prefill / queued request: wait for peer disconnect (EOF/RST)
                            s.soTimeout = 4_000
                            try {
                                while (true) {
                                    val n = inp.read(buf)
                                    if (n <= 0) break
                                }
                            } catch (_: Exception) {
                                // RST / SocketException on client abort!
                            } finally {
                                upstreamClosedLatch.countDown()
                            }
                        }
                    }
                }
            }
        }

        val simulatedRemote = AtomicReference<InetAddress>(InetAddress.getByName("192.168.1.42"))
        val lanPort = pickFreePort()
        val bridge = RemoteBridge(
            context = null,
            strings = NativeStrings(),
            pairedStore = InMemoryPairedClientStore(),
            sessionsDirProvider = { File(tempFolder.root, "sessions3") },
            preferredUsbPort = pickFreePort(),
            lanIpProvider = { "192.168.1.10" },
            remoteAddressResolver = { simulatedRemote.get() },
        )

        try {
            bridge.updateTarget(upstreamServer.localPort, "Nanbeige4.3-3B", "tk-internal-secret")
            val enabled = bridge.setWifiEnabled(true, port = lanPort, allowlist = "")
            val lanToken = enabled["generatedToken"] as String

            // 1. Transfer-Encoding: chunked POST forwards cleanly over LAN and streams SSE back
            val chunkPayload = """{"model":"quanta-local","stream":true,"messages":[{"role":"user","content":"hi"}]}"""
            val chunkHex = chunkPayload.toByteArray(Charsets.UTF_8).size.toString(16)
            val chunkedResp = sendRawHttp(
                lanPort,
                "POST /v1/chat/completions HTTP/1.1\r\n" +
                    "Host: 192.168.1.10:$lanPort\r\n" +
                    "Authorization: Bearer $lanToken\r\n" +
                    "Content-Type: application/json\r\n" +
                    "Transfer-Encoding: chunked\r\n\r\n" +
                    "$chunkHex\r\n$chunkPayload\r\n0\r\n\r\n",
            )
            assertTrue("Expected 200 SSE on chunked POST, got: $chunkedResp", chunkedResp.startsWith("HTTP/1.1 200 OK"))
            assertTrue(chunkedResp.contains("data: [DONE]"))
            assertTrue(receivedChunkedBody.get().contains(chunkPayload))

            // 2. Premature LAN client disconnect (e.g. DSH Go idle-timeout retry) MUST abort upstream promptly!
            val slowBody = """{"model":"quanta-local","stream":true,"messages":[{"role":"user","content":"slow"}]}"""
            val sock = Socket()
            sock.connect(InetSocketAddress("127.0.0.1", lanPort), 3_000)
            val req = "POST /v1/chat/completions HTTP/1.1\r\n" +
                "Host: 192.168.1.10:$lanPort\r\n" +
                "Authorization: Bearer $lanToken\r\n" +
                "Content-Type: application/json\r\n" +
                "Content-Length: ${slowBody.length}\r\n\r\n$slowBody"
            sock.getOutputStream().write(req.toByteArray(Charsets.ISO_8859_1))
            sock.getOutputStream().flush()
            Thread.sleep(100)
            // Client aborts & closes its socket before receiving any response bytes
            sock.close()

            assertTrue(
                "Upstream socket MUST be aborted promptly when LAN client disconnects mid-prefill",
                upstreamClosedLatch.await(2_000, java.util.concurrent.TimeUnit.MILLISECONDS),
            )
        } finally {
            bridge.destroy()
            runCatching { upstreamServer.close() }
            upstreamPool.shutdownNow()
        }
    }
}
