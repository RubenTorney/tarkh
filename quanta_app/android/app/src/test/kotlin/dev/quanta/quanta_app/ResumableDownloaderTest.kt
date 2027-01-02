package dev.quanta.quanta_app

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketTimeoutException
import java.net.URL
import java.net.UnknownHostException
import java.util.Random
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/** Minimal pure-JVM HTTP/1.1 test server backed by [ServerSocket] (zero dependency on com.sun.net.httpserver). */
private class LocalTestHttpServer : AutoCloseable {
    class Headers {
        private val map = linkedMapOf<String, String>()
        fun add(name: String, value: String) {
            map[name] = value
        }
        fun getFirst(name: String): String? =
            map.entries.firstOrNull { it.key.equals(name, ignoreCase = true) }?.value
        fun entries(): Set<Map.Entry<String, String>> = map.entries
    }

    class Exchange(
        val requestMethod: String,
        val requestPath: String,
        val requestHeaders: Headers,
        private val socket: Socket,
    ) {
        val responseHeaders = Headers()
        val responseBody: OutputStream = socket.getOutputStream()
        private var headersSent = false

        fun sendResponseHeaders(code: Int, contentLength: Long) {
            if (headersSent) return
            headersSent = true
            val sb = StringBuilder()
            sb.append("HTTP/1.1 ").append(code).append(" OK\r\n")
            for ((k, v) in responseHeaders.entries()) {
                sb.append(k).append(": ").append(v).append("\r\n")
            }
            if (contentLength >= 0 && responseHeaders.getFirst("Content-Length") == null) {
                sb.append("Content-Length: ").append(contentLength).append("\r\n")
            }
            sb.append("Connection: close\r\n\r\n")
            responseBody.write(sb.toString().toByteArray(Charsets.ISO_8859_1))
            responseBody.flush()
        }

        fun close() {
            runCatching { responseBody.flush() }
            runCatching { socket.close() }
        }
    }

    private val server = ServerSocket(0, 32, InetAddress.getByName("127.0.0.1"))
    private val handlers = ConcurrentHashMap<String, (Exchange) -> Unit>()
    private val executor = Executors.newCachedThreadPool()
    private val running = AtomicBoolean(true)

    val port: Int get() = server.localPort

    init {
        executor.execute {
            while (running.get() && !server.isClosed) {
                val sock = try {
                    server.accept()
                } catch (_: Exception) {
                    break
                }
                executor.execute { handle(sock) }
            }
        }
    }

    fun createContext(path: String, handler: (Exchange) -> Unit) {
        handlers[path] = handler
    }

    private fun handle(sock: Socket) {
        try {
            sock.soTimeout = 5_000
            val input = BufferedInputStream(sock.getInputStream())
            val headerBytes = ByteArrayOutputStream()
            var state = 0
            while (headerBytes.size() < 64 * 1024) {
                val b = input.read()
                if (b < 0) return
                headerBytes.write(b)
                state = when (state) {
                    0 -> if (b == '\r'.code) 1 else 0
                    1 -> if (b == '\n'.code) 2 else if (b == '\r'.code) 1 else 0
                    2 -> if (b == '\r'.code) 3 else 0
                    3 -> if (b == '\n'.code) 4 else if (b == '\r'.code) 1 else 0
                    else -> 0
                }
                if (state == 4) break
            }
            val lines = headerBytes.toString(Charsets.ISO_8859_1.name()).split("\r\n")
            val first = lines.firstOrNull().orEmpty().split(' ')
            if (first.size < 2) {
                sock.close()
                return
            }
            val method = first[0]
            val rawPath = first[1].substringBefore('?')
            val reqHeaders = Headers()
            for (line in lines.drop(1)) {
                val colon = line.indexOf(':')
                if (colon > 0) {
                    reqHeaders.add(line.substring(0, colon).trim(), line.substring(colon + 1).trim())
                }
            }
            val exchange = Exchange(method, rawPath, reqHeaders, sock)
            val handler = handlers[rawPath]
            if (handler != null) {
                handler(exchange)
            } else {
                exchange.sendResponseHeaders(404, 0)
                exchange.close()
            }
        } catch (_: Exception) {
            runCatching { sock.close() }
        }
    }

    fun stop() {
        running.set(false)
        runCatching { server.close() }
        executor.shutdownNow()
    }

    override fun close() = stop()
}

class ResumableDownloaderTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun randomBytes(size: Int, seed: Long): ByteArray {
        val bytes = ByteArray(size)
        Random(seed).nextBytes(bytes)
        return bytes
    }

    private fun startServer(): LocalTestHttpServer = LocalTestHttpServer()

    @Test
    fun http206RangeResumePreservesExactByteIntegrity() {
        val payload = randomBytes(256 * 1024, seed = 42L)
        val splitOffset = 96 * 1024
        val etag = "\"model-v1-etag\""
        val seenRangeHeader = AtomicReference<String?>(null)
        val seenIfRangeHeader = AtomicReference<String?>(null)
        val requestCount = AtomicInteger(0)

        val server = startServer()
        try {
            server.createContext("/model.tarkh") { ex ->
                if (ex.requestMethod == "HEAD") {
                    ex.responseHeaders.add("ETag", etag)
                    ex.responseHeaders.add("Content-Length", payload.size.toString())
                    ex.sendResponseHeaders(200, -1)
                    ex.close()
                    return@createContext
                }
                val attempt = requestCount.incrementAndGet()
                val range = ex.requestHeaders.getFirst("Range")
                val ifRange = ex.requestHeaders.getFirst("If-Range")
                if (attempt == 1) {
                    // Simulate abrupt connection drop after sending only first splitOffset bytes
                    ex.responseHeaders.add("ETag", etag)
                    ex.sendResponseHeaders(200, payload.size.toLong())
                    ex.responseBody.write(payload, 0, splitOffset)
                    ex.responseBody.flush()
                    ex.close()
                } else {
                    seenRangeHeader.set(range)
                    seenIfRangeHeader.set(ifRange)
                    val start = range!!.removePrefix("bytes=").substringBefore('-').toInt()
                    val remaining = payload.size - start
                    ex.responseHeaders.add("ETag", etag)
                    ex.responseHeaders.add("Content-Range", "bytes $start-${payload.size - 1}/${payload.size}")
                    ex.sendResponseHeaders(206, remaining.toLong())
                    ex.responseBody.write(payload, start, remaining)
                    ex.responseBody.flush()
                    ex.close()
                }
            }

            val destDir = tempFolder.newFolder("resume-206")
            val url = "http://127.0.0.1:${server.port}/model.tarkh"
            val spec = DownloadFileSpec(url = url, safeName = "test-model.tarkh")

            // First call with 0 retries -> fails mid-stream, preserving .part and .part.meta
            val firstDownloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { 4L * 1024L * 1024L * 1024L },
                retryBackoffsMs = longArrayOf(),
            )
            try {
                firstDownloader.downloadBundle(
                    destDir = destDir,
                    modelId = "m1",
                    modelName = "TestModel",
                    items = listOf(spec),
                    cancelled = AtomicBoolean(false),
                    onProgress = {},
                )
                fail("Expected truncated stream failure on first call")
            } catch (e: FriendlyDownloadException) {
                assertFalse("Must not leak Java class names", e.message.contains("java.io."))
            }

            val part = firstDownloader.partFile(destDir, spec.safeName)
            val meta = firstDownloader.metaFile(destDir, spec.safeName)
            assertTrue(part.isFile)
            assertEquals(splitOffset.toLong(), part.length())
            assertTrue(meta.isFile)

            // Second call -> resumes via HTTP 206 + If-Range and finalizes byte-exact file
            val secondDownloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { 4L * 1024L * 1024L * 1024L },
                retryBackoffsMs = longArrayOf(),
            )
            val outcome = secondDownloader.downloadBundle(
                destDir = destDir,
                modelId = "m1",
                modelName = "TestModel",
                items = listOf(spec),
                cancelled = AtomicBoolean(false),
                onProgress = {},
            )

            assertTrue(outcome.ok)
            assertEquals(1, outcome.downloadedCount)
            assertEquals(payload.size.toLong(), outcome.totalBytes)
            assertEquals("bytes=$splitOffset-", seenRangeHeader.get())
            assertEquals(etag, seenIfRangeHeader.get())

            val dest = File(destDir, spec.safeName)
            assertTrue(dest.isFile)
            assertFalse(part.exists())
            assertFalse(meta.exists())
            assertArrayEquals(payload, dest.readBytes())
        } finally {
            server.stop()
        }
    }

    @Test
    fun ifRangeMismatchReturns200AndRestartsCleanlyWithoutCorruption() {
        val oldV1Payload = randomBytes(128 * 1024, seed = 100L)
        val newV2Payload = randomBytes(160 * 1024, seed = 200L)
        val oldEtag = "\"v1-old\""
        val newEtag = "\"v2-new\""
        val seenIfRange = AtomicReference<String?>(null)

        val server = startServer()
        try {
            server.createContext("/changed.tarkh") { ex ->
                if (ex.requestMethod == "HEAD") {
                    ex.responseHeaders.add("ETag", newEtag)
                    ex.responseHeaders.add("Content-Length", newV2Payload.size.toString())
                    ex.sendResponseHeaders(200, -1)
                    ex.close()
                    return@createContext
                }
                val ifRange = ex.requestHeaders.getFirst("If-Range")
                seenIfRange.set(ifRange)
                // Standard HTTP RFC 7233 behavior: If-Range != current ETag -> return 200 with full new entity
                assertEquals(oldEtag, ifRange)
                ex.responseHeaders.add("ETag", newEtag)
                ex.sendResponseHeaders(200, newV2Payload.size.toLong())
                ex.responseBody.write(newV2Payload)
                ex.responseBody.flush()
                ex.close()
            }

            val destDir = tempFolder.newFolder("if-range-mismatch")
            val downloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { 4L * 1024L * 1024L * 1024L },
                retryBackoffsMs = longArrayOf(),
            )
            val safeName = "changed.tarkh"
            val part = downloader.partFile(destDir, safeName)
            val meta = downloader.metaFile(destDir, safeName)
            part.writeBytes(oldV1Payload.copyOfRange(0, 64 * 1024))
            PartMetadata.writeTo(
                meta,
                PartMetadata(etag = oldEtag, total = oldV1Payload.size.toLong()),
            )

            val url = "http://127.0.0.1:${server.port}/changed.tarkh"
            val outcome = downloader.downloadBundle(
                destDir = destDir,
                modelId = "m2",
                modelName = "ChangedModel",
                items = listOf(DownloadFileSpec(url = url, safeName = safeName)),
                cancelled = AtomicBoolean(false),
                onProgress = {},
            )

            assertTrue(outcome.ok)
            assertEquals(oldEtag, seenIfRange.get())
            val dest = File(destDir, safeName)
            assertTrue(dest.isFile)
            assertFalse(part.exists())
            assertFalse(meta.exists())
            // Must equal V2 byte-for-byte with ZERO V1 corruption
            assertArrayEquals(newV2Payload, dest.readBytes())
        } finally {
            server.stop()
        }
    }

    @Test
    fun http416WhenPartAlreadyCompleteFinalizesAtomicallyWithoutRedownload() {
        val payload = randomBytes(128 * 1024, seed = 303L)
        val etag = "\"complete-etag\""
        val getCount = AtomicInteger(0)

        val server = startServer()
        try {
            server.createContext("/done.tarkh") { ex ->
                if (ex.requestMethod == "HEAD") {
                    ex.responseHeaders.add("ETag", etag)
                    ex.responseHeaders.add("Content-Length", payload.size.toString())
                    ex.sendResponseHeaders(200, -1)
                    ex.close()
                    return@createContext
                }
                getCount.incrementAndGet()
                // Client requests Range: bytes=<fullSize>- -> server returns 416 with Content-Range: bytes */<fullSize>
                ex.responseHeaders.add("ETag", etag)
                ex.responseHeaders.add("Content-Range", "bytes */${payload.size}")
                ex.sendResponseHeaders(416, -1)
                ex.close()
            }

            val destDir = tempFolder.newFolder("http-416-complete")
            val downloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { 4L * 1024L * 1024L * 1024L },
                retryBackoffsMs = longArrayOf(),
            )
            val safeName = "done.tarkh"
            val part = downloader.partFile(destDir, safeName)
            val meta = downloader.metaFile(destDir, safeName)
            part.writeBytes(payload)
            PartMetadata.writeTo(meta, PartMetadata(etag = etag, total = payload.size.toLong()))

            val url = "http://127.0.0.1:${server.port}/done.tarkh"
            val outcome = downloader.downloadBundle(
                destDir = destDir,
                modelId = "m3",
                modelName = "DoneModel",
                items = listOf(DownloadFileSpec(url = url, safeName = safeName)),
                cancelled = AtomicBoolean(false),
                onProgress = {},
            )

            assertTrue(outcome.ok)
            assertEquals(1, outcome.downloadedCount)
            assertEquals(payload.size.toLong(), outcome.totalBytes)
            // Must NOT issue a second GET to re-download the entire file!
            assertEquals(1, getCount.get())
            val dest = File(destDir, safeName)
            assertTrue(dest.isFile)
            assertFalse(part.exists())
            assertFalse(meta.exists())
            assertArrayEquals(payload, dest.readBytes())
        } finally {
            server.stop()
        }
    }

    @Test
    fun totalBundleDiskSpacePreCheckRejectsBeforeDownloadingAnyByte() {
        val getRequests = AtomicInteger(0)
        val server = startServer()
        try {
            server.createContext("/base.tarkh") { ex ->
                if (ex.requestMethod == "HEAD") {
                    ex.responseHeaders.add("Content-Length", (400L * 1024L * 1024L).toString())
                    ex.sendResponseHeaders(200, -1)
                    ex.close()
                    return@createContext
                }
                getRequests.incrementAndGet()
                ex.sendResponseHeaders(500, -1)
                ex.close()
            }
            server.createContext("/drafter.pack") { ex ->
                if (ex.requestMethod == "HEAD") {
                    ex.responseHeaders.add("Content-Length", (300L * 1024L * 1024L).toString())
                    ex.sendResponseHeaders(200, -1)
                    ex.close()
                    return@createContext
                }
                getRequests.incrementAndGet()
                ex.sendResponseHeaders(500, -1)
                ex.close()
            }

            val destDir = tempFolder.newFolder("disk-space-check")
            // 700 MiB bundle + 512 MiB headroom = 1212 MiB required; only 1000 MiB free!
            val downloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { 1000L * 1024L * 1024L },
                retryBackoffsMs = longArrayOf(),
            )
            val port = server.port
            val items = listOf(
                DownloadFileSpec("http://127.0.0.1:$port/base.tarkh", "base.tarkh"),
                DownloadFileSpec("http://127.0.0.1:$port/drafter.pack", "drafter.pack"),
            )

            try {
                downloader.downloadBundle(
                    destDir = destDir,
                    modelId = "m4",
                    modelName = "BigBundle",
                    items = items,
                    cancelled = AtomicBoolean(false),
                    onProgress = {},
                )
                fail("Expected insufficient_storage rejection upfront")
            } catch (e: FriendlyDownloadException) {
                assertEquals("insufficient_storage", e.code)
                assertTrue(e.message.contains("Not enough storage"))
            }
            // Zero GET requests must have been sent to download any file
            assertEquals(0, getRequests.get())
        } finally {
            server.stop()
        }
    }

    @Test
    fun cancelDeletesPartAndMetaFilesCleanly() {
        val totalSize = 512 * 1024
        val chunk = randomBytes(16 * 1024, seed = 505L)
        val startedLatch = CountDownLatch(1)
        val cancelled = AtomicBoolean(false)

        val server = startServer()
        try {
            server.createContext("/slow.tarkh") { ex ->
                if (ex.requestMethod == "HEAD") {
                    ex.responseHeaders.add("Content-Length", totalSize.toString())
                    ex.sendResponseHeaders(200, -1)
                    ex.close()
                    return@createContext
                }
                ex.responseHeaders.add("ETag", "\"slow-etag\"")
                ex.sendResponseHeaders(200, totalSize.toLong())
                try {
                    repeat(totalSize / chunk.size) { i ->
                        ex.responseBody.write(chunk)
                        ex.responseBody.flush()
                        if (i == 2) startedLatch.countDown()
                        Thread.sleep(25)
                    }
                } catch (_: Exception) {
                    // Expected when client cancels mid-stream
                } finally {
                    runCatching { ex.close() }
                }
            }

            val destDir = tempFolder.newFolder("cancel-cleanup")
            val downloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { 4L * 1024L * 1024L * 1024L },
                retryBackoffsMs = longArrayOf(),
            )
            val safeName = "slow.tarkh"
            val spec = DownloadFileSpec(
                url = "http://127.0.0.1:${server.port}/slow.tarkh",
                safeName = safeName,
            )

            val cancelThread = Thread {
                assertTrue(startedLatch.await(5, TimeUnit.SECONDS))
                cancelled.set(true)
                downloader.abortActiveConnection()
            }
            cancelThread.start()

            try {
                downloader.downloadBundle(
                    destDir = destDir,
                    modelId = "m5",
                    modelName = "SlowModel",
                    items = listOf(spec),
                    cancelled = cancelled,
                    onProgress = {},
                )
                fail("Expected DownloadCancelledException")
            } catch (_: DownloadCancelledException) {
                // Expected
            }
            cancelThread.join(3000)

            assertFalse("Target file must not exist", File(destDir, safeName).exists())
            assertFalse(".part file must be deleted on cancel", downloader.partFile(destDir, safeName).exists())
            assertFalse(".part.meta file must be deleted on cancel", downloader.metaFile(destDir, safeName).exists())
        } finally {
            server.stop()
        }
    }

    @Test
    fun autoRetriesTransientNetworkDropsWithExponentialBackoffAndFriendlyErrors() {
        val payload = randomBytes(192 * 1024, seed = 606L)
        val etag = "\"retry-etag\""
        val attempts = AtomicInteger(0)
        val recordedSleeps = mutableListOf<Long>()

        val server = startServer()
        try {
            server.createContext("/flaky.tarkh") { ex ->
                if (ex.requestMethod == "HEAD") {
                    ex.responseHeaders.add("ETag", etag)
                    ex.responseHeaders.add("Content-Length", payload.size.toString())
                    ex.sendResponseHeaders(200, -1)
                    ex.close()
                    return@createContext
                }
                val n = attempts.incrementAndGet()
                val range = ex.requestHeaders.getFirst("Range")
                val start = if (range != null && range.startsWith("bytes=")) {
                    range.removePrefix("bytes=").substringBefore('-').toInt()
                } else 0
                ex.responseHeaders.add("ETag", etag)
                if (n == 1) {
                    ex.sendResponseHeaders(200, payload.size.toLong())
                    ex.responseBody.write(payload, 0, 64 * 1024)
                    ex.responseBody.flush()
                    ex.close()
                } else if (n == 2) {
                    val remaining = payload.size - start
                    ex.responseHeaders.add("Content-Range", "bytes $start-${payload.size - 1}/${payload.size}")
                    ex.sendResponseHeaders(206, remaining.toLong())
                    ex.responseBody.write(payload, start, 64 * 1024)
                    ex.responseBody.flush()
                    ex.close()
                } else {
                    val remaining = payload.size - start
                    ex.responseHeaders.add("Content-Range", "bytes $start-${payload.size - 1}/${payload.size}")
                    ex.sendResponseHeaders(206, remaining.toLong())
                    ex.responseBody.write(payload, start, remaining)
                    ex.responseBody.flush()
                    ex.close()
                }
            }

            val destDir = tempFolder.newFolder("retry-backoff")
            val downloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { 4L * 1024L * 1024L * 1024L },
                sleepMs = { chunk ->
                    // Accumulate chunks into backoff bucket
                    recordedSleeps.add(chunk)
                },
                retryBackoffsMs = longArrayOf(2_000L, 5_000L, 10_000L),
            )
            val url = "http://127.0.0.1:${server.port}/flaky.tarkh"
            val outcome = downloader.downloadBundle(
                destDir = destDir,
                modelId = "m6",
                modelName = "FlakyModel",
                items = listOf(DownloadFileSpec(url = url, safeName = "flaky.tarkh")),
                cancelled = AtomicBoolean(false),
                onProgress = {},
            )

            assertTrue(outcome.ok)
            assertEquals(3, attempts.get())
            assertEquals(7_000L, recordedSleeps.sum())
            assertArrayEquals(payload, File(destDir, "flaky.tarkh").readBytes())

            // Friendly error translation never leaks raw Java class names
            val dnsErr = downloader.translateThrowable(UnknownHostException("huggingface.co"))
            assertEquals("no_network", dnsErr.code)
            assertFalse(dnsErr.message.contains("UnknownHostException"))

            val timeoutErr = downloader.translateThrowable(SocketTimeoutException("Read timed out"))
            assertEquals("network_timeout", timeoutErr.code)
            assertFalse(timeoutErr.message.contains("SocketTimeoutException"))
        } finally {
            server.stop()
        }
    }

    @Test
    fun remoteBridgeRejectsUnauthenticatedLoopbackAndSupportsOneTapPairingAndRevocation() {
        val engineApiKey = "tk-engine-master-secret-key-9999"
        val mockUpstreamAuthSeen = AtomicReference<String?>(null)
        val mockEngine = startServer()
        val fakeClock = AtomicLong(1_700_000_000_000L)
        val pairingEvents = mutableListOf<Map<String, Any?>>()
        val sessionsDir = tempFolder.newFolder("bridge-sessions")
        val bridge = RemoteBridge(
            context = null,
            strings = NativeStrings(),
            pairedStore = InMemoryPairedClientStore(),
            clockMs = { fakeClock.get() },
            deviceNameProvider = { "Pixel Test" },
            sessionsDirProvider = { sessionsDir },
            preferredUsbPort = 0,
            maxPairRequestsPerMinute = 5,
        )

        try {
            mockEngine.createContext("/v1/models") { ex ->
                mockUpstreamAuthSeen.set(ex.requestHeaders.getFirst("Authorization"))
                val body = """{"data":[{"id":"quanta-local"}]}""".toByteArray(Charsets.UTF_8)
                ex.responseHeaders.add("Content-Type", "application/json")
                ex.sendResponseHeaders(200, body.size.toLong())
                ex.responseBody.write(body)
                ex.close()
            }

            bridge.setCallbacks(
                onShutdown = null,
                engineAlive = { true },
                listModels = { """{"installed":[],"catalog":[],"running":true}""" },
                pairingRequest = { payload -> synchronized(pairingEvents) { pairingEvents.add(payload) } },
            )
            bridge.updateTarget(mockEngine.port, "Qwen4-35B-Tarkh", engineApiKey)
            val usbPort = bridge.ensureUsbReady()
            assertTrue(usbPort > 0)

            fun http(
                method: String,
                path: String,
                bearer: String? = null,
                body: String? = null,
                origin: String? = null,
            ): Pair<Int, String> {
                if (origin != null) {
                    // Use a raw TCP socket because HttpURLConnection strips the restricted Origin header.
                    val payloadBytes = body?.toByteArray(Charsets.UTF_8) ?: ByteArray(0)
                    Socket("127.0.0.1", usbPort).use { sock ->
                        sock.soTimeout = 3_000
                        val req = buildString {
                            append("$method $path HTTP/1.1\r\n")
                            append("Host: 127.0.0.1:$usbPort\r\n")
                            append("Origin: $origin\r\n")
                            if (bearer != null) append("Authorization: Bearer $bearer\r\n")
                            if (body != null) {
                                append("Content-Type: application/json\r\n")
                                append("Content-Length: ${payloadBytes.size}\r\n")
                            }
                            append("Connection: close\r\n\r\n")
                        }
                        val out = sock.getOutputStream()
                        out.write(req.toByteArray(Charsets.ISO_8859_1))
                        if (payloadBytes.isNotEmpty()) out.write(payloadBytes)
                        out.flush()
                        val raw = sock.getInputStream().readBytes().toString(Charsets.UTF_8)
                        val statusCode = raw.lineSequence().firstOrNull()
                            ?.split(' ')?.getOrNull(1)?.toIntOrNull() ?: 0
                        val respBody = raw.substringAfter("\r\n\r\n", "")
                        return statusCode to respBody
                    }
                }
                val conn = (URL("http://127.0.0.1:$usbPort$path").openConnection() as HttpURLConnection).apply {
                    requestMethod = method
                    connectTimeout = 3_000
                    readTimeout = 3_000
                    if (bearer != null) setRequestProperty("Authorization", "Bearer $bearer")
                    if (body != null) {
                        doOutput = true
                        setRequestProperty("Content-Type", "application/json")
                        outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
                    }
                }
                return try {
                    val code = conn.responseCode
                    val stream = if (code >= 400) conn.errorStream else conn.inputStream
                    val txt = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
                    code to txt
                } finally {
                    conn.disconnect()
                }
            }

            // 1. Minimal /health stays accessible on loopback without leaking sensitive data
            val (healthCode, healthBody) = http("GET", "/health")
            assertEquals(200, healthCode)
            assertEquals("ok", JSONObject(healthBody).getString("status"))

            // 2. Unauthenticated loopback requests to /tarkh/* and /v1/* MUST be rejected with 401!
            assertEquals(401, http("GET", "/tarkh/control/status").first)
            assertEquals(401, http("GET", "/tarkh/models").first)
            assertEquals(401, http("GET", "/tarkh/sessions").first)
            assertEquals(401, http("GET", "/v1/models").first)
            assertNull("Upstream engine must never be contacted on 401", mockUpstreamAuthSeen.get())

            // 3. Cross-origin webpage attempting pairing MUST be rejected with 403
            val (evilCode, _) = http(
                method = "POST",
                path = "/tarkh/pair/request",
                body = """{"client_name":"Evil Site"}""",
                origin = "https://evil.example",
            )
            assertEquals(403, evilCode)

            // 4. Legitimate 1-Tap Pairing request on loopback
            val (pairReqCode, pairReqBody) = http(
                method = "POST",
                path = "/tarkh/pair/request",
                body = """{"client_name":"Tarkh Desktop"}""",
            )
            assertEquals(200, pairReqCode)
            val pairReqJson = JSONObject(pairReqBody)
            val reqId = pairReqJson.getString("request_id")
            val codeFormatted = pairReqJson.getString("code")
            assertEquals("pending", pairReqJson.getString("status"))
            assertTrue("6-digit code format XXX-XXX", Regex("^\\d{3}-\\d{3}$").matches(codeFormatted))
            assertEquals(1, pairingEvents.size)
            assertEquals("Tarkh Desktop", pairingEvents.first()["clientName"])

            // 5. Polling while pending returns status=pending with NO token
            val (pendingCode, pendingBody) = http("GET", "/tarkh/pair/status?id=$reqId")
            assertEquals(200, pendingCode)
            val pendingJson = JSONObject(pendingBody)
            assertEquals("pending", pendingJson.getString("status"))
            assertFalse(pendingJson.has("token"))

            // 5b. A concurrent POST /tarkh/pair/request MUST return 409 Conflict ("pairing_busy"), never overwrite!
            val (busyCode, busyBody) = http(
                method = "POST",
                path = "/tarkh/pair/request",
                body = """{"client_name":"Sneaky Local App"}""",
            )
            assertEquals(409, busyCode)
            assertEquals("pairing_busy", JSONObject(busyBody).getString("error"))
            assertEquals(1, pairingEvents.size)

            // 5c. Approving with a wrong 6-digit code MUST fail with code_mismatch and mint NO token
            val wrongCode = if (codeFormatted == "000-000") "999-999" else "000-000"
            val mismatchRes = bridge.respondPairingRequest(reqId, approved = true, code = wrongCode)
            assertEquals(false, mismatchRes["ok"])
            assertEquals("code_mismatch", mismatchRes["status"])
            assertEquals("pending", JSONObject(http("GET", "/tarkh/pair/status?id=$reqId").second).getString("status"))

            // 6. User taps [Allow] on phone with matching requestId + code -> per-PC 256-bit token returned ONCE
            val approveRes = bridge.respondPairingRequest(reqId, approved = true, code = codeFormatted)
            assertEquals(true, approveRes["ok"])
            assertEquals("approved", approveRes["status"])

            val (approvedCode1, approvedBody1) = http("GET", "/tarkh/pair/status?id=$reqId")
            assertEquals(200, approvedCode1)
            val approvedJson1 = JSONObject(approvedBody1)
            assertEquals("approved", approvedJson1.getString("status"))
            val pairedToken = approvedJson1.optString("token", "")
            assertTrue("Must return 256-bit tkp- token", pairedToken.startsWith("tkp-") && pairedToken.length == 68)

            // Polling a second time MUST NOT replay the token
            val (approvedCode2, approvedBody2) = http("GET", "/tarkh/pair/status?id=$reqId")
            assertEquals(200, approvedCode2)
            assertFalse("Token must be delivered only once", JSONObject(approvedBody2).has("token"))

            // 7. Paired per-PC token unlocks BOTH /tarkh/* AND /v1/* and updates lastUsedAtMs
            fakeClock.addAndGet(5_000L)
            val (statusCode, statusBody) = http("GET", "/tarkh/control/status", bearer = pairedToken)
            assertEquals(200, statusCode)
            val statusJson = JSONObject(statusBody)
            assertFalse(statusJson.getBoolean("usbNoAuth"))
            assertEquals(1, statusJson.getInt("pairedClientsCount"))

            val (modelsCode, modelsBody) = http("GET", "/v1/models", bearer = pairedToken)
            assertEquals(200, modelsCode)
            assertTrue(modelsBody.contains("quanta-local"))
            assertEquals("Bearer $engineApiKey", mockUpstreamAuthSeen.get())

            // 7b. Pair a SECOND PC and verify per-PC revocation revokes ONLY the selected PC!
            val (pc2ReqCode, pc2ReqBody) = http("POST", "/tarkh/pair/request", body = """{"client_name":"Workstation Linux"}""")
            assertEquals(200, pc2ReqCode)
            val pc2ReqJson = JSONObject(pc2ReqBody)
            val pc2Id = pc2ReqJson.getString("request_id")
            val pc2Code = pc2ReqJson.getString("code")
            assertEquals(true, bridge.respondPairingRequest(pc2Id, approved = true, code = pc2Code)["ok"])
            val pc2Token = JSONObject(http("GET", "/tarkh/pair/status?id=$pc2Id").second).getString("token")
            assertEquals(2, bridge.listPairedClients().size)
            val listedFirst = bridge.listPairedClients().first { it["id"] == reqId }
            assertTrue(((listedFirst["lastUsedAtMs"] as Number).toLong()) > ((listedFirst["createdAtMs"] as Number).toLong()))

            // Revoke ONLY the first PC -> first token gets 401, second PC still gets 200!
            bridge.revokePairedClient(reqId)
            assertEquals(401, http("GET", "/tarkh/control/status", bearer = pairedToken).first)
            assertEquals(200, http("GET", "/tarkh/control/status", bearer = pc2Token).first)
            assertEquals(1, bridge.listPairedClients().size)
            assertEquals(pc2Id, bridge.listPairedClients().first()["id"])

            // 8. User taps "Revoke all" -> remaining paired token is immediately rejected with 401!
            bridge.revokeAllPairedClients()
            assertEquals(401, http("GET", "/tarkh/control/status", bearer = pc2Token).first)
            assertEquals(401, http("GET", "/v1/models", bearer = pc2Token).first)
            // Engine session API key still works
            assertEquals(200, http("GET", "/tarkh/control/status", bearer = engineApiKey).first)

            // 9. Denied pairing request returns status=denied and never mints a token
            val (_, denyReqBody) = http("POST", "/tarkh/pair/request", body = """{"client_name":"Guest PC"}""")
            val denyId = JSONObject(denyReqBody).getString("request_id")
            bridge.respondPairingRequest(denyId, approved = false)
            val (_, denyStatusBody) = http("GET", "/tarkh/pair/status?id=$denyId")
            assertEquals("denied", JSONObject(denyStatusBody).getString("status"))
            assertFalse(JSONObject(denyStatusBody).has("token"))

            // 10. Rate limit (> 5 requests within 60s) returns 429 Too Many Requests
            repeat(2) {
                val (rc, rb) = http("POST", "/tarkh/pair/request", body = """{"client_name":"Spam $it"}""")
                assertEquals(200, rc)
                bridge.respondPairingRequest(JSONObject(rb).getString("request_id"), approved = false)
            }
            assertEquals(429, http("POST", "/tarkh/pair/request", body = """{"client_name":"TooMany"}""").first)

            // 11. Advance clock past 60s TTL -> previous pending request expires and slot reopens
            fakeClock.addAndGet(65_000L)
            val (_, expReqBody) = http("POST", "/tarkh/pair/request", body = """{"client_name":"Late PC"}""")
            val expId = JSONObject(expReqBody).getString("request_id")
            // While active, another caller gets 409 Conflict
            assertEquals(409, http("POST", "/tarkh/pair/request", body = """{"client_name":"Intruder"}""").first)
            // After 60s TTL expires, status becomes expired AND a new request is allowed again
            fakeClock.addAndGet(65_000L)
            val (_, expStatusBody) = http("GET", "/tarkh/pair/status?id=$expId")
            assertEquals("expired", JSONObject(expStatusBody).getString("status"))
            assertEquals(200, http("POST", "/tarkh/pair/request", body = """{"client_name":"After Expiry"}""").first)
        } finally {
            bridge.destroy()
            mockEngine.stop()
        }
    }

    @Test
    fun multiFileBundleSpaceCheckDoesNotDoubleCountBaseAndCompanionSizes() {
        val baseBytes = 400L * 1024L * 1024L
        val companionBytes = 300L * 1024L * 1024L
        val headroom = 512L * 1024L * 1024L
        // Free space = 1300 MiB:
        //   True total needed: 400 + 300 + 512 = 1212 MiB -> MUST PASS!
        //   Double-counted bug (700 on file 0 + 300 on companion + 512): 1512 MiB -> WOULD FAIL!
        val freeSpace = 1300L * 1024L * 1024L
        val server = startServer()
        try {
            server.createContext("/base.tarkh") { ex ->
                ex.responseHeaders.add("Content-Length", baseBytes.toString())
                ex.sendResponseHeaders(200, -1)
                ex.close()
            }
            server.createContext("/drafter.pack") { ex ->
                ex.responseHeaders.add("Content-Length", companionBytes.toString())
                ex.sendResponseHeaders(200, -1)
                ex.close()
            }

            val destDir = tempFolder.newFolder("no-double-count")
            val downloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { freeSpace },
                retryBackoffsMs = longArrayOf(),
                safetyHeadroomBytes = headroom,
            )
            val port = server.port
            val items = listOf(
                DownloadFileSpec(
                    url = "http://127.0.0.1:$port/base.tarkh",
                    safeName = "base.tarkh",
                    expectedBytes = baseBytes,
                ),
                DownloadFileSpec(
                    url = "http://127.0.0.1:$port/drafter.pack",
                    safeName = "drafter.pack",
                    expectedBytes = companionBytes,
                ),
            )

            val check = downloader.checkBundleSpace(destDir, items, probeHeadWhenUnknown = true)
            assertTrue("1300 MiB free must satisfy 400+300+512 = 1212 MiB bundle", check.hasEnoughSpace)
            assertEquals(baseBytes + companionBytes, check.remainingBytes)
            assertEquals(baseBytes + companionBytes + headroom, check.requiredBytes)
        } finally {
            server.stop()
        }
    }

    @Test
    fun resumingExistingPartFileSucceedsWhenFreeSpacePlusPartCoversTotalPlusHeadroom() {
        val totalSize = 5 * 1024 * 1024 // 5 MiB (scaled 1:1024 mirror of 5 GiB bundle)
        val existingPartSize = 4 * 1024 * 1024 // 4 MiB already downloaded in .part
        val headroom = 512 * 1024L // 512 KiB safety margin
        // Free space = 1.6 MiB: strictly LESS than 5 MiB total,
        // yet >= (5 MiB - 4 MiB remaining) + 0.5 MiB headroom = 1.5 MiB -> MUST SUCCEED!
        val freeSpace = 1600 * 1024L
        val payload = randomBytes(totalSize, seed = 909L)
        val etag = "\"resume-tight-disk-etag\""
        val seenRange = AtomicReference<String?>(null)

        val server = startServer()
        try {
            server.createContext("/tight.tarkh") { ex ->
                if (ex.requestMethod == "HEAD") {
                    ex.responseHeaders.add("ETag", etag)
                    ex.responseHeaders.add("Content-Length", totalSize.toString())
                    ex.sendResponseHeaders(200, -1)
                    ex.close()
                    return@createContext
                }
                val range = ex.requestHeaders.getFirst("Range")
                seenRange.set(range)
                val start = range!!.removePrefix("bytes=").substringBefore('-').toInt()
                val remaining = payload.size - start
                ex.responseHeaders.add("ETag", etag)
                ex.responseHeaders.add("Content-Range", "bytes $start-${payload.size - 1}/${payload.size}")
                ex.sendResponseHeaders(206, remaining.toLong())
                ex.responseBody.write(payload, start, remaining)
                ex.responseBody.flush()
                ex.close()
            }

            val destDir = tempFolder.newFolder("resume-tight-disk")
            val downloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { freeSpace },
                retryBackoffsMs = longArrayOf(),
                safetyHeadroomBytes = headroom,
            )
            val safeName = "tight.tarkh"

            // Without .part on disk, 1.6 MiB free MUST be rejected for a 5 MiB bundle
            val beforePart = downloader.hasEnoughSpaceForBytes(destDir, totalSize.toLong(), listOf(safeName))
            assertFalse("Fresh 5 MiB download must fail with only 1.6 MiB free", beforePart.hasEnoughSpace)

            // Write existing 4 MiB .part + sidecar metadata
            val part = downloader.partFile(destDir, safeName)
            val meta = downloader.metaFile(destDir, safeName)
            part.writeBytes(payload.copyOfRange(0, existingPartSize))
            PartMetadata.writeTo(meta, PartMetadata(etag = etag, total = totalSize.toLong()))

            // With 4 MiB .part on disk, pre-check AND actual HTTP 206 resume MUST SUCCEED!
            val withPart = downloader.hasEnoughSpaceForBytes(destDir, totalSize.toLong(), listOf(safeName))
            assertTrue("Resume with 4 MiB .part + 1.6 MiB free must pass", withPart.hasEnoughSpace)
            assertEquals((totalSize - existingPartSize).toLong(), withPart.remainingBytes)
            assertEquals((totalSize - existingPartSize).toLong() + headroom, withPart.requiredBytes)

            val url = "http://127.0.0.1:${server.port}/tight.tarkh"
            val outcome = downloader.downloadBundle(
                destDir = destDir,
                modelId = "tight-model",
                modelName = "TightModel",
                items = listOf(DownloadFileSpec(url = url, safeName = safeName, expectedBytes = totalSize.toLong())),
                cancelled = AtomicBoolean(false),
                onProgress = {},
            )

            assertTrue(outcome.ok)
            assertEquals("bytes=$existingPartSize-", seenRange.get())
            val dest = File(destDir, safeName)
            assertTrue(dest.isFile)
            assertFalse(part.exists())
            assertFalse(meta.exists())
            assertArrayEquals(payload, dest.readBytes())
        } finally {
            server.stop()
        }
    }

    @Test
    fun blocksLoopbackRedirectInOpenWithRedirects() {
        val server = startServer()
        try {
            server.createContext("/redir.tarkh") { ex ->
                ex.responseHeaders.add("Location", "http://127.0.0.1:${server.port}/secret.tarkh")
                ex.sendResponseHeaders(302, 0)
                ex.close()
            }
            val destDir = tempFolder.newFolder("redir-block")
            val downloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { 4L * 1024L * 1024L * 1024L },
                retryBackoffsMs = longArrayOf(),
            )
            val spec = DownloadFileSpec(
                url = "http://127.0.0.1:${server.port}/redir.tarkh",
                safeName = "redir.tarkh",
                expectedBytes = 1024L,
            )
            try {
                downloader.downloadBundle(
                    destDir = destDir,
                    modelId = "m-redir",
                    modelName = "RedirModel",
                    items = listOf(spec),
                    cancelled = AtomicBoolean(false),
                    onProgress = {},
                )
                fail("Expected redirect to loopback to be blocked")
            } catch (e: FriendlyDownloadException) {
                assertEquals("invalid_redirect", e.code)
            }
        } finally {
            server.stop()
        }
    }

    @Test
    fun remoteBridgeDefaultsAutoUnloadFalseAndAllows256kContextLoad() {
        val capturedCtx = AtomicInteger(0)
        val sessionsDir = tempFolder.newFolder("bridge-256k-sessions")
        val engineApiKey = "tk-test-key-256k-0123456789"
        val bridge = RemoteBridge(
            context = null,
            strings = NativeStrings(),
            pairedStore = InMemoryPairedClientStore(),
            deviceNameProvider = { "Test Phone" },
            sessionsDirProvider = { sessionsDir },
            preferredUsbPort = 0,
        )
        try {
            bridge.setCallbacks(
                onShutdown = null,
                engineAlive = { true },
                loadModel = { _, ctx, _ ->
                    capturedCtx.set(ctx)
                    mapOf("ok" to true, "model" to "Qwen4", "port" to 18080, "engine" to "quanta_core")
                },
            )
            bridge.updateApiKey(engineApiKey)
            val usbPort = bridge.ensureUsbReady()
            assertEquals(false, bridge.status()["autoUnloadOnExit"])

            val conn = (URL("http://127.0.0.1:$usbPort/tarkh/models/load").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("Authorization", "Bearer $engineApiKey")
                setRequestProperty("Content-Type", "application/json")
                outputStream.use {
                    it.write("""{"id":"qwen4","context":262144,"codec":"full"}""".toByteArray(Charsets.UTF_8))
                }
            }
            try {
                assertEquals(200, conn.responseCode)
                assertEquals(262144, capturedCtx.get())
            } finally {
                conn.disconnect()
            }
        } finally {
            bridge.destroy()
        }
    }

    @Test
    fun idempotentBundleDownloadSkipsCompleteFilesAcrossSubfoldersWithoutOverwrite() {
        val basePayload = randomBytes(100_000, seed = 42L)
        val plePayload = randomBytes(50_000, seed = 43L)
        val drafterPayload = randomBytes(16_384, seed = 44L)
        val baseHits = AtomicInteger(0)
        val pleHits = AtomicInteger(0)
        val drafterHits = AtomicInteger(0)

        val server = startServer()
        try {
            server.createContext("/base.tarkh") { ex ->
                baseHits.incrementAndGet()
                ex.sendResponseHeaders(500, 0)
                ex.close()
            }
            server.createContext("/ple.tarkh") { ex ->
                pleHits.incrementAndGet()
                ex.sendResponseHeaders(500, 0)
                ex.close()
            }
            server.createContext("/drafter.pack") { ex ->
                drafterHits.incrementAndGet()
                ex.responseHeaders.add("Content-Length", drafterPayload.size.toString())
                ex.sendResponseHeaders(200, drafterPayload.size.toLong())
                if (ex.requestMethod != "HEAD") {
                    ex.responseBody.write(drafterPayload)
                }
                ex.close()
            }

            val destDir = tempFolder.newFolder("idempotent-bundle")
            // Base model already complete in destDir (rounded expectedBytes slightly differs, >= 90%).
            val existingBase = File(destDir, "Qwen4-35B-A3B-Tarkh-v2.tarkh")
            existingBase.writeBytes(basePayload)
            // PLE already complete inside a 1-level model subfolder.
            val subDir = File(destDir, "qwen4_bundle").apply { mkdirs() }
            val existingPle = File(subDir, "qwen4_ple.tarkh")
            existingPle.writeBytes(plePayload)

            val downloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { 100L * 1024L * 1024L },
                retryBackoffsMs = longArrayOf(),
                safetyHeadroomBytes = 1024L * 1024L,
            )
            val port = server.port
            val items = listOf(
                DownloadFileSpec(
                    url = "http://127.0.0.1:$port/base.tarkh",
                    safeName = "Qwen4-35B-A3B-Tarkh-v2.tarkh",
                    expectedBytes = 102_400L, // rounded size ~2.4% above actual
                ),
                DownloadFileSpec(
                    url = "http://127.0.0.1:$port/ple.tarkh",
                    safeName = "qwen4_ple.tarkh",
                    expectedBytes = 51_200L,
                ),
                DownloadFileSpec(
                    url = "http://127.0.0.1:$port/drafter.pack",
                    safeName = "qwen4-35b-dflash2-tarkh-v2.5.pack",
                    expectedBytes = drafterPayload.size.toLong(),
                ),
            )

            // Space check must count only the missing drafter!
            val space = downloader.checkBundleSpace(destDir, items, probeHeadWhenUnknown = false)
            assertTrue(space.hasEnoughSpace)
            assertEquals(drafterPayload.size.toLong(), space.remainingBytes)

            val result = downloader.downloadBundle(
                destDir = destDir,
                modelId = "qwen4_35b_tarkh_v2",
                modelName = "Qwen4-35B-A3B · Tarkh v2.1",
                items = items,
                cancelled = AtomicBoolean(false),
                onProgress = {},
            )
            assertEquals(0, baseHits.get())
            assertEquals(0, pleHits.get())
            assertEquals(1, drafterHits.get())
            assertArrayEquals(basePayload, existingBase.readBytes())
            assertArrayEquals(plePayload, existingPle.readBytes())
            val downloadedDrafter = File(destDir, "qwen4-35b-dflash2-tarkh-v2.5.pack")
            assertTrue(downloadedDrafter.isFile)
            assertArrayEquals(drafterPayload, downloadedDrafter.readBytes())
            assertTrue(result.ok)
            assertEquals(3, result.downloadedCount)
        } finally {
            server.stop()
        }
    }

    @Test
    fun allowsVpnFakeIpAndActiveVpnDomainRedirectsWhileBlockingPrivateLiteralsAndRebinding() {
        val hfUrl = URL("https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/model.tarkh")
        val cdnUrl = URL("https://cas-bridge.xethub.hf.co/xet-bridge-us/model.tarkh")

        fun makeDownloader(
            fakeDns: Map<String, List<InetAddress>>,
            vpnActive: Boolean = false,
            hasProxy: Boolean = false,
        ): ResumableDownloader = ResumableDownloader(
            strings = NativeStrings(),
            freeBytesProvider = { 4L * 1024L * 1024L * 1024L },
            retryBackoffsMs = longArrayOf(),
            dnsResolver = { host ->
                fakeDns[host]?.toTypedArray() ?: arrayOf(InetAddress.getByName(host))
            },
            isVpnActive = { vpnActive },
            hasProxyForUrl = { hasProxy },
        )

        // 1. Standard Clash / Sing-box / Mihomo Fake-IPv4 (198.18.0.0/15) & Fake-IPv6 (fc00::/18, fdfe:dcba:9876::/48)
        //    must be allowed on genuine public domain names even without Android TRANSPORT_VPN (e.g. OpenClash router).
        val fakeIpAddrs = listOf(
            InetAddress.getByName("198.18.0.42"),
            InetAddress.getByName("198.19.255.254"),
            InetAddress.getByName("fc00::42"),
            InetAddress.getByName("fc00:3fff::1"),
            InetAddress.getByName("fdfe:dcba:9876::42"),
        )
        for (addr in fakeIpAddrs) {
            val dl = makeDownloader(mapOf("cas-bridge.xethub.hf.co" to listOf(addr)), vpnActive = false)
            assertTrue("Expected Fake-IP recognition for ${addr.hostAddress}", dl.isVpnFakeIpAddress(addr))
            dl.validateRedirectTarget(hfUrl, cdnUrl)
        }

        // 2. Active Android TRANSPORT_VPN allows custom TUN pools (10.x, 100.64.x, 172.16.x, fc00::/7)
        //    on HTTPS public domain redirects, while STILL blocking loopback, metadata, and 192.168.x.
        for (vpnIp in listOf("10.0.0.42", "100.64.0.99", "172.16.0.10", "fd12:3456::1")) {
            val dlVpn = makeDownloader(
                mapOf("cas-bridge.xethub.hf.co" to listOf(InetAddress.getByName(vpnIp))),
                vpnActive = true,
            )
            dlVpn.validateRedirectTarget(hfUrl, cdnUrl)

            // Without VPN, the same private DNS rebinding MUST still be blocked!
            val dlNoVpn = makeDownloader(
                mapOf("cas-bridge.xethub.hf.co" to listOf(InetAddress.getByName(vpnIp))),
                vpnActive = false,
            )
            try {
                dlNoVpn.validateRedirectTarget(hfUrl, cdnUrl)
                fail("Expected non-VPN DNS rebinding to $vpnIp to be blocked")
            } catch (e: FriendlyDownloadException) {
                assertEquals("invalid_redirect", e.code)
            }
        }

        // 3. Even WITH an active VPN, loopback, link-local/metadata, and home LAN 192.168.x MUST stay blocked!
        for (forbiddenIp in listOf("127.0.0.1", "169.254.169.254", "192.168.1.1", "::1", "fe80::1")) {
            val dlVpn = makeDownloader(
                mapOf("cas-bridge.xethub.hf.co" to listOf(InetAddress.getByName(forbiddenIp))),
                vpnActive = true,
            )
            try {
                dlVpn.validateRedirectTarget(hfUrl, cdnUrl)
                fail("Expected $forbiddenIp to remain blocked even when VPN is active")
            } catch (e: FriendlyDownloadException) {
                assertEquals("invalid_redirect", e.code)
            }
        }

        // 4. Raw IP literals (including 198.18.0.1 and [fc00::1]) and local hostnames MUST ALWAYS be blocked,
        //    even when VPN and system HTTP proxy are both active.
        val dlAllOn = makeDownloader(emptyMap(), vpnActive = true, hasProxy = true)
        val alwaysBlockedUrls = listOf(
            "https://127.0.0.1/model.tarkh",
            "https://192.168.1.1/model.tarkh",
            "https://10.0.0.1/model.tarkh",
            "https://169.254.169.254/latest/meta-data/",
            "https://198.18.0.1/model.tarkh",
            "https://[fc00::1]/model.tarkh",
            "https://[fdfe:dcba:9876::1]/model.tarkh",
            "https://[::1]/model.tarkh",
            "https://localhost/model.tarkh",
            "https://router.local/model.tarkh",
            "https://metadata.google.internal/model.tarkh",
            "https://intranet/model.tarkh",
            "http://cas-bridge.xethub.hf.co/model.tarkh", // HTTPS -> HTTP downgrade
        )
        for (raw in alwaysBlockedUrls) {
            try {
                dlAllOn.validateRedirectTarget(hfUrl, URL(raw))
                fail("Expected redirect to $raw to be blocked")
            } catch (e: FriendlyDownloadException) {
                assertEquals("invalid_redirect", e.code)
            }
        }

        // 5. Explicit system HTTP/SOCKS proxy on HTTPS public domain skips failing local DNS safely.
        val dlProxy = ResumableDownloader(
            strings = NativeStrings(),
            freeBytesProvider = { 4L * 1024L * 1024L * 1024L },
            retryBackoffsMs = longArrayOf(),
            dnsResolver = { throw UnknownHostException("local DNS unavailable behind proxy") },
            isVpnActive = { false },
            hasProxyForUrl = { true },
        )
        dlProxy.validateRedirectTarget(hfUrl, cdnUrl)
    }

    @Test
    fun downloadSourceResolverOrdersAndRewritesAllFourModesCleanly() {
        val hfUrl =
            "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2.tarkh"

        // Global Auto: HF -> hf-mirror -> ModelScope
        val autoGlobal = DownloadSourceResolver.resolveCandidates(
            rawUrl = hfUrl,
            preference = DownloadSource.AUTO,
            preferChinaMirrors = false,
        )
        assertEquals(
            listOf(DownloadSource.HUGGINGFACE, DownloadSource.HF_MIRROR, DownloadSource.MODELSCOPE),
            autoGlobal.map { it.source },
        )
        assertEquals(
            "https://hf-mirror.com/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2.tarkh",
            autoGlobal[1].url,
        )
        assertEquals(
            "https://www.modelscope.cn/models/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/master/Qwen4-35B-A3B-Tarkh-v2.tarkh",
            autoGlobal[2].url,
        )

        // Mainland China Auto: hf-mirror -> ModelScope -> HF
        val autoChina = DownloadSourceResolver.resolveCandidates(
            rawUrl = hfUrl,
            preference = DownloadSource.AUTO,
            preferChinaMirrors = true,
        )
        assertEquals(
            listOf(DownloadSource.HF_MIRROR, DownloadSource.MODELSCOPE, DownloadSource.HUGGINGFACE),
            autoChina.map { it.source },
        )

        // Explicit ModelScope: ModelScope -> hf-mirror -> HF
        val msOrder = DownloadSourceResolver.resolveCandidates(
            rawUrl = hfUrl,
            preference = DownloadSource.MODELSCOPE,
            preferChinaMirrors = false,
        )
        assertEquals(
            listOf(DownloadSource.MODELSCOPE, DownloadSource.HF_MIRROR, DownloadSource.HUGGINGFACE),
            msOrder.map { it.source },
        )
        assertEquals("RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2", msOrder[0].repoKey)

        // Idempotent round-trip from ModelScope URL maps master -> main back to HF/hf-mirror
        val fromMs = DownloadSourceResolver.resolveCandidates(
            rawUrl = msOrder[0].url,
            preference = DownloadSource.HUGGINGFACE,
        )
        assertEquals(hfUrl, fromMs[0].url)

        // Non-hub custom/local URL passes through untouched as direct
        val local = DownloadSourceResolver.resolveCandidates(
            rawUrl = "http://127.0.0.1:9999/test.tarkh",
            preference = DownloadSource.MODELSCOPE,
        )
        assertEquals(1, local.size)
        assertTrue(local.single().isDirect)
        assertEquals("direct", local.single().sourceCode)
    }

    @Test
    fun modelScope404FailsOverImmediatelyToHfMirrorWithZeroBackoffAndReportsActiveSource() {
        val payload = randomBytes(96 * 1024, seed = 777L)
        val msHits = AtomicInteger(0)
        val mirrorHits = AtomicInteger(0)
        val sleeps = mutableListOf<Long>()
        val seenSources = mutableListOf<String>()

        val msServer = startServer()
        val mirrorServer = startServer()
        try {
            // Simulated ModelScope returns 404 for unmirrored RTorney repo
            msServer.createContext("/file1.tarkh") { ex ->
                msHits.incrementAndGet()
                ex.sendResponseHeaders(404, 0)
                ex.close()
            }
            msServer.createContext("/file2.pack") { ex ->
                msHits.incrementAndGet()
                ex.sendResponseHeaders(404, 0)
                ex.close()
            }

            // Simulated hf-mirror serves both files cleanly
            for (path in listOf("/file1.tarkh", "/file2.pack")) {
                mirrorServer.createContext(path) { ex ->
                    mirrorHits.incrementAndGet()
                    if (ex.requestMethod == "HEAD") {
                        ex.responseHeaders.add("Content-Length", payload.size.toString())
                        ex.sendResponseHeaders(200, -1)
                        ex.close()
                        return@createContext
                    }
                    ex.responseHeaders.add("ETag", "\"mirror-etag-$path\"")
                    ex.sendResponseHeaders(200, payload.size.toLong())
                    ex.responseBody.write(payload)
                    ex.responseBody.flush()
                    ex.close()
                }
            }

            val destDir = tempFolder.newFolder("ms-404-failover")
            val downloader = ResumableDownloader(
                strings = NativeStrings(),
                freeBytesProvider = { 4L * 1024L * 1024L * 1024L },
                sleepMs = { sleeps.add(it) },
                retryBackoffsMs = longArrayOf(2_000L, 5_000L),
                candidateResolver = { rawUrl ->
                    val path = rawUrl.substringAfterLast('/')
                    listOf(
                        DownloadCandidate(
                            source = DownloadSource.MODELSCOPE,
                            url = "http://127.0.0.1:${msServer.port}/$path",
                            repoKey = "RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2",
                        ),
                        DownloadCandidate(
                            source = DownloadSource.HF_MIRROR,
                            url = "http://127.0.0.1:${mirrorServer.port}/$path",
                            repoKey = "RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2",
                        ),
                    )
                },
            )

            val outcome = downloader.downloadBundle(
                destDir = destDir,
                modelId = "qwen4_test",
                modelName = "Qwen4 Test",
                items = listOf(
                    DownloadFileSpec("https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/file1.tarkh", "file1.tarkh", payload.size.toLong()),
                    DownloadFileSpec("https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/file2.pack", "file2.pack", payload.size.toLong()),
                ),
                cancelled = AtomicBoolean(false),
                onProgress = { ev -> ev.activeSource?.let { seenSources.add(it) } },
            )

            assertTrue(outcome.ok)
            assertEquals(2, outcome.downloadedCount)
            assertEquals("hfMirror", outcome.activeSource)
            // Zero retry backoff sleep on 404 failover!
            assertEquals(0L, sleeps.sum())
            // File 2 skipped dead (MODELSCOPE, repoKey) immediately -> only 1 ModelScope 404 hit total!
            assertEquals(1, msHits.get())
            assertEquals(2, mirrorHits.get())
            assertTrue("Expected hfMirror reported in progress events", "hfMirror" in seenSources)
            assertArrayEquals(payload, File(destDir, "file1.tarkh").readBytes())
            assertArrayEquals(payload, File(destDir, "file2.pack").readBytes())
        } finally {
            msServer.stop()
            mirrorServer.stop()
        }
    }

    @Test
    fun primaryTimeoutFailsOverFastToMirrorAndOpenWithFailoverWorksForVoicePacks() {
        val payload = randomBytes(48 * 1024, seed = 888L)
        val stallServer = startServer()
        val mirrorServer = startServer()
        val triedSources = mutableListOf<String>()
        try {
            // Primary server stalls past failoverConnectTimeout / readTimeout
            stallServer.createContext("/voice.onnx") { ex ->
                try {
                    Thread.sleep(2_500)
                } catch (_: InterruptedException) {
                }
                ex.close()
            }
            mirrorServer.createContext("/voice.onnx") { ex ->
                ex.sendResponseHeaders(200, payload.size.toLong())
                ex.responseBody.write(payload)
                ex.responseBody.flush()
                ex.close()
            }

            val opened = DownloadSourceResolver.openWithFailover(
                rawUrl = "https://huggingface.co/open-world-group/Supertonic-3-ONNX/resolve/main/voice.onnx",
                readTimeoutMs = 350,
                failoverConnectTimeoutMs = 350,
                finalConnectTimeoutMs = 2_000,
                onTryingSource = { triedSources.add(it.sourceCode) },
                candidateResolver = {
                    listOf(
                        DownloadCandidate(
                            source = DownloadSource.HUGGINGFACE,
                            url = "http://127.0.0.1:${stallServer.port}/voice.onnx",
                            repoKey = "open-world-group/Supertonic-3-ONNX",
                        ),
                        DownloadCandidate(
                            source = DownloadSource.HF_MIRROR,
                            url = "http://127.0.0.1:${mirrorServer.port}/voice.onnx",
                            repoKey = "open-world-group/Supertonic-3-ONNX",
                        ),
                    )
                },
            )
            try {
                assertEquals("hfMirror", opened.candidate.sourceCode)
                assertEquals(listOf("huggingface", "hfMirror"), triedSources)
                assertArrayEquals(payload, opened.connection.inputStream.readBytes())
            } finally {
                opened.connection.disconnect()
            }
        } finally {
            stallServer.stop()
            mirrorServer.stop()
        }
    }
}
