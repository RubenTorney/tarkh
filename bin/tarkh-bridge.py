#!/usr/bin/env python3
"""
Tarkh Wireless Compute Bridge (v1.3) — Free your phone's USB-C port for 25W–45W fast charging!

Connects your PC (OpenCode, Claude Code, Cline, Roo Code, curl) to Tarkh running on your Android phone via:
  1. Bluetooth RFCOMM/SPP (`--bt <MAC|auto> --port 8080`)
     Uses the multiplexed TKBT v1 framed stream protocol over a single encrypted Bluetooth RFCOMM socket,
     exposing standard http://127.0.0.1:8080/v1 locally with full concurrent HTTP & SSE token streaming!
     Zero Wi-Fi and zero USB-C required (ideal on planes/trains or with a 45W USB-PD power bank).
  2. Wi-Fi LAN Auto-Discovery (`--wifi-discover`)
     Discovers Tarkh phones advertising `_tarkh._tcp.local.` on your local Wi-Fi/hotspot via zero-dependency
     mDNS (RFC 6762) UDP multicast, printing the ready-to-use OpenAI Base URL.
  3. Built-in Protocol Self-Test (`--self-test`)
     Runs a full loopback TCP <-> TKBT v1 <-> TCP integration test (concurrent HTTP + chunked SSE streaming).

Zero third-party dependencies — pure Python 3.9+ standard library.
"""

from __future__ import annotations

import argparse
import http.server
import itertools
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request

BT_SPP_UUID = "7a8e4c20-5f11-4b9a-9e21-8c3d4f6a1b90"
FRAME_OPEN = 1
FRAME_DATA = 2
FRAME_CLOSE = 3
FRAME_PING = 4
FRAME_PONG = 5
MAX_FRAME_LEN = 65536
HDR_FMT = "!BII"
HDR_SIZE = struct.calcsize(HDR_FMT)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("link closed")
        buf.extend(chunk)
    return bytes(buf)


class TkbtClientMux:
    """Multiplexes unlimited local TCP HTTP/SSE connections onto one RFCOMM (or stream) link."""

    def __init__(self, transport_sock: socket.socket, listen_host: str = "127.0.0.1", listen_port: int = 8080):
        self.transport = transport_sock
        self.listen_host = listen_host
        self.listen_port = listen_port
        self._write_lock = threading.Lock()
        self._conns_lock = threading.Lock()
        self._conns: dict[int, socket.socket] = {}
        self._next_id = itertools.count(1)
        self._stop = threading.Event()
        self._srv: socket.socket | None = None
        self.bound_port: int = 0

    def send_frame(self, ftype: int, conn_id: int, payload: bytes = b"") -> None:
        hdr = struct.pack(HDR_FMT, ftype, conn_id, len(payload))
        with self._write_lock:
            self.transport.sendall(hdr)
            if payload:
                self.transport.sendall(payload)

    def start(self) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.listen_host, self.listen_port))
        srv.listen(32)
        srv.settimeout(0.5)
        self._srv = srv
        self.bound_port = srv.getsockname()[1]

        threading.Thread(target=self._rx_loop, name="tkbt-rx", daemon=True).start()
        threading.Thread(target=self._accept_loop, name="tkbt-accept", daemon=True).start()
        return self.bound_port

    def wait(self) -> None:
        try:
            while not self._stop.is_set():
                time.sleep(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        if self._srv is not None:
            try:
                self._srv.close()
            except OSError:
                pass
        with self._conns_lock:
            for c in list(self._conns.values()):
                try:
                    c.close()
                except OSError:
                    pass
            self._conns.clear()
        try:
            self.transport.close()
        except OSError:
            pass

    def _accept_loop(self) -> None:
        assert self._srv is not None
        while not self._stop.is_set():
            try:
                client, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            conn_id = next(self._next_id)
            with self._conns_lock:
                self._conns[conn_id] = client
            threading.Thread(
                target=self._pump_local_to_transport,
                args=(conn_id, client),
                daemon=True,
            ).start()

    def _pump_local_to_transport(self, conn_id: int, client: socket.socket) -> None:
        try:
            self.send_frame(FRAME_OPEN, conn_id)
            while not self._stop.is_set():
                data = client.recv(16384)
                if not data:
                    break
                self.send_frame(FRAME_DATA, conn_id, data)
        except OSError:
            pass
        finally:
            with self._conns_lock:
                self._conns.pop(conn_id, None)
            try:
                client.close()
            except OSError:
                pass
            try:
                self.send_frame(FRAME_CLOSE, conn_id)
            except OSError:
                pass

    def _rx_loop(self) -> None:
        try:
            while not self._stop.is_set():
                hdr = _recv_exact(self.transport, HDR_SIZE)
                ftype, conn_id, length = struct.unpack(HDR_FMT, hdr)
                if length > MAX_FRAME_LEN:
                    break
                payload = _recv_exact(self.transport, length) if length else b""
                if ftype == FRAME_DATA:
                    with self._conns_lock:
                        c = self._conns.get(conn_id)
                    if c is not None:
                        try:
                            c.sendall(payload)
                        except OSError:
                            with self._conns_lock:
                                self._conns.pop(conn_id, None)
                            try:
                                c.close()
                            except OSError:
                                pass
                elif ftype == FRAME_CLOSE:
                    with self._conns_lock:
                        c = self._conns.pop(conn_id, None)
                    if c is not None:
                        try:
                            c.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        try:
                            c.close()
                        except OSError:
                            pass
                elif ftype == FRAME_PING:
                    self.send_frame(FRAME_PONG, conn_id)
        except (EOFError, OSError):
            pass
        finally:
            self._stop.set()


def resolve_rfcomm_channel(mac: str, uuid: str = BT_SPP_UUID) -> int | None:
    """Resolve the Android RFCOMM channel assigned to Tarkh's SPP UUID via sdptool (Linux)."""
    try:
        out = subprocess.check_output(
            ["sdptool", "search", "--bdaddr", mac, uuid],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        m = re.search(r"Channel:\s*(\d+)", out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["sdptool", "browse", mac],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=12,
        )
        blocks = out.split("Service Name:")
        for b in blocks:
            if "Tarkh Compute API" in b or uuid.lower() in b.lower():
                m = re.search(r"Channel:\s*(\d+)", b)
                if m:
                    return int(m.group(1))
    except Exception:
        pass
    return None


def find_paired_bt_devices() -> list[tuple[str, str]]:
    """Return paired (mac, name) devices via bluetoothctl on Linux."""
    try:
        out = subprocess.check_output(
            ["bluetoothctl", "devices", "Paired"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        try:
            out = subprocess.check_output(
                ["bluetoothctl", "paired-devices"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except Exception:
            return []
    devices: list[tuple[str, str]] = []
    for line in out.splitlines():
        m = re.match(r"Device\s+([0-9A-Fa-f:]{17})\s+(.*)", line.strip())
        if m:
            devices.append((m.group(1), m.group(2).strip()))
    return devices


def connect_bluetooth(target: str, explicit_channel: int | None = None) -> tuple[socket.socket, str, int]:
    if not hasattr(socket, "AF_BLUETOOTH"):
        raise RuntimeError(
            "This Python build lacks AF_BLUETOOTH. On macOS, use Wi-Fi LAN mode or install a Python built with Bluetooth support."
        )
    candidates: list[tuple[str, str]] = []
    if target.lower() == "auto":
        candidates = find_paired_bt_devices()
        if not candidates:
            raise RuntimeError(
                "No paired Bluetooth devices found via bluetoothctl. Pair your phone first or pass --bt <AA:BB:CC:DD:EE:FF>."
            )
    else:
        candidates = [(target, target)]

    last_err: Exception | None = None
    for mac, name in candidates:
        ch = explicit_channel or resolve_rfcomm_channel(mac)
        channels = [ch] if ch is not None else [1, 2, 3, 4, 5, 6]
        for chan in channels:
            s = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM)
            s.settimeout(6.0)
            try:
                s.connect((mac, chan))
                s.settimeout(None)
                # Quick TKBT PING/PONG probe to confirm Tarkh Compute API is listening
                s.sendall(struct.pack(HDR_FMT, FRAME_PING, 0, 0))
                s.settimeout(3.0)
                hdr = _recv_exact(s, HDR_SIZE)
                ftype, _, _ = struct.unpack(HDR_FMT, hdr)
                if ftype == FRAME_PONG:
                    s.settimeout(None)
                    return s, f"{name} ({mac})", chan
            except Exception as e:
                last_err = e
            try:
                s.close()
            except OSError:
                pass
    raise RuntimeError(
        f"Could not connect to Tarkh Bluetooth RFCOMM service (last error: {last_err}). "
        "Make sure 'Bluetooth RFCOMM Bridge' is toggled ON inside Tarkh's Compute Server dialog."
    )


def discover_wifi_mdns(timeout_s: float = 2.5) -> list[dict[str, str | int]]:
    """Zero-dependency mDNS PTR query for `_tarkh._tcp.local.` on the local LAN."""
    def encode_name(name: str) -> bytes:
        out = bytearray()
        for part in name.strip(".").split("."):
            b = part.encode("utf-8")
            out.append(len(b))
            out.extend(b)
        out.append(0)
        return bytes(out)

    query = struct.pack("!HHHHHH", 0, 0, 1, 0, 0, 0) + encode_name("_tarkh._tcp.local") + struct.pack("!HH", 12, 1)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.settimeout(0.4)
    found: dict[str, dict[str, str | int]] = {}
    try:
        sock.sendto(query, ("224.0.0.251", 5353))
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                pkt, (src_ip, _) = sock.recvfrom(4096)
            except socket.timeout:
                continue
            if b"Tarkh" in pkt or b"_tarkh" in pkt:
                # Extract SRV port if present, default 8080
                port = 8080
                idx = pkt.find(b"\x00\x21")  # SRV record type 33
                if idx != -1 and idx + 16 <= len(pkt):
                    cand = struct.unpack("!H", pkt[idx + 14 : idx + 16])[0]
                    if 1024 <= cand <= 65535:
                        port = cand
                found[src_ip] = {"ip": src_ip, "port": port, "url": f"http://{src_ip}:{port}/v1"}
    finally:
        sock.close()
    return list(found.values())


def _run_self_test() -> int:
    """Full loopback integration test: Mock HTTP/SSE Engine <-> TKBT Server (exact Kotlin mirror) <-> TkbtClientMux."""
    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                body = b'{"status":"ok","engine":"tarkh-mock"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            auth = self.headers.get("Authorization", "")
            if auth != "Bearer tk-test-secret":
                self.send_response(401)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for tok in [b"Hello", b" wireless", b" Tarkh!"]:
                self.wfile.write(b"data: " + tok + b"\n\n")
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    engine_port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    # Connected socketpair standing in for the Bluetooth RFCOMM link
    client_link, server_link = socket.socketpair()

    # Exact Python mirror of Android RemoteBridge.handleBluetoothSession
    def phone_tkbt_server():
        wlock = threading.Lock()
        streams: dict[int, socket.socket] = {}

        def send_f(ftype: int, cid: int, data: bytes = b""):
            with wlock:
                server_link.sendall(struct.pack(HDR_FMT, ftype, cid, len(data)))
                if data:
                    server_link.sendall(data)

        try:
            while True:
                ftype, cid, length = struct.unpack(HDR_FMT, _recv_exact(server_link, HDR_SIZE))
                payload = _recv_exact(server_link, length) if length else b""
                if ftype == FRAME_OPEN:
                    def pump_up(c_id: int):
                        up = socket.create_connection(("127.0.0.1", engine_port), timeout=3)
                        streams[c_id] = up
                        try:
                            while True:
                                chunk = up.recv(16384)
                                if not chunk:
                                    break
                                send_f(FRAME_DATA, c_id, chunk)
                        finally:
                            streams.pop(c_id, None)
                            up.close()
                            try:
                                send_f(FRAME_CLOSE, c_id)
                            except OSError:
                                pass
                    threading.Thread(target=pump_up, args=(cid,), daemon=True).start()
                elif ftype == FRAME_DATA:
                    # Wait briefly if OPEN thread is still connecting
                    for _ in range(50):
                        up = streams.get(cid)
                        if up is not None:
                            break
                        time.sleep(0.002)
                    if up is not None:
                        up.sendall(payload)
                elif ftype == FRAME_CLOSE:
                    up = streams.pop(cid, None)
                    if up:
                        up.close()
                elif ftype == FRAME_PING:
                    send_f(FRAME_PONG, cid)
        except (EOFError, OSError):
            pass

    threading.Thread(target=phone_tkbt_server, daemon=True).start()

    mux = TkbtClientMux(client_link, "127.0.0.1", 0)
    local_port = mux.start()

    # 1. Health GET check
    with urllib.request.urlopen(f"http://127.0.0.1:{local_port}/health", timeout=5) as r:
        assert r.status == 200 and b"tarkh-mock" in r.read(), "Health check failed"

    # 2. Unauthorized check (Bearer token passthrough!)
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{local_port}/v1/chat/completions", data=b"{}", method="POST")
        urllib.request.urlopen(req, timeout=5)
        raise AssertionError("Expected 401")
    except urllib.error.HTTPError as e:
        assert e.code == 401, f"Expected 401, got {e.code}"

    # 3. 4 concurrent SSE streaming completions!
    results: list[bytes] = [b""] * 4
    def run_sse(idx: int):
        req = urllib.request.Request(
            f"http://127.0.0.1:{local_port}/v1/chat/completions",
            data=b'{"model":"quanta-local","stream":true}',
            headers={"Authorization": "Bearer tk-test-secret", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            results[idx] = r.read()

    threads = [threading.Thread(target=run_sse, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    for i, body in enumerate(results):
        assert b"Hello" in body and b"wireless" in body and b"[DONE]" in body, f"SSE stream {i} failed: {body!r}"

    mux.stop()
    httpd.shutdown()
    print("TKBT_BRIDGE_SELF_TEST PASS (health + 401 auth + 4x concurrent SSE streaming verified!)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Tarkh Wireless Compute Bridge (Bluetooth RFCOMM + Wi-Fi mDNS)")
    ap.add_argument("--bt", metavar="MAC|auto", help="Connect to Tarkh over Bluetooth RFCOMM ('auto' or AA:BB:CC:DD:EE:FF)")
    ap.add_argument("--channel", type=int, default=None, help="Explicit RFCOMM channel (optional, auto-resolved via SDP)")
    ap.add_argument("--host", default="127.0.0.1", help="Local bind host for OpenAI API (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Local bind port for OpenAI API (default: 8080)")
    ap.add_argument("--wifi-discover", action="store_true", help="Discover Tarkh Wi-Fi LAN servers via mDNS")
    ap.add_argument("--self-test", action="store_true", help="Run loopback TKBT multiplexed HTTP+SSE self-test")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()

    if args.wifi_discover:
        print("Scanning local Wi-Fi for Tarkh servers (_tarkh._tcp.local)...")
        peers = discover_wifi_mdns()
        if not peers:
            print("No Tarkh Wi-Fi servers found. Enable 'Wi-Fi LAN' inside Tarkh's Compute Server dialog.")
            return 1
        for p in peers:
            print(f"  ● Found Tarkh at {p['url']}")
        return 0

    if not args.bt:
        ap.print_help()
        return 2

    print(f"[tarkh-bridge] Connecting via Bluetooth RFCOMM to {args.bt} ...")
    bt_sock, peer_label, chan = connect_bluetooth(args.bt, args.channel)
    mux = TkbtClientMux(bt_sock, args.host, args.port)
    bound = mux.start()
    print(f"[tarkh-bridge] Connected to {peer_label} (RFCOMM ch {chan})")
    print(f"[tarkh-bridge] OpenAI API ready at http://{args.host}:{bound}/v1")
    print("[tarkh-bridge] USB-C port is free for fast charging. Press Ctrl+C to stop.")
    mux.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
