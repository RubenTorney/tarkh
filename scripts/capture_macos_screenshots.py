#!/usr/bin/env python3
"""Zero-dependency real UI screenshot capture for Tarkh Desktop on macOS (or Linux).

Launches Chrome/Chromium headless with Chrome DevTools Protocol (CDP) against a live
`tarkh-desktop` server and saves crisp 2x Retina PNG screenshots of:
  1. macos-desktop-cockpit.png  (Main workspace + Live Diagnostic Cockpit on real macOS host)
  2. macos-desktop-gallery.png  (Model Gallery / Tarkh v2 Champions 1-click bundles)
  3. macos-desktop-engine.png   (Local quanta_core engine, Safe Memory Limit & Eco/Balanced/Max)
  4. macos-desktop-dark.png     (Obsidian Dark mode workspace + Live Cockpit)

Requires only Python 3 stdlib + Google Chrome / Chromium (preinstalled on GitHub macos-latest).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request


def find_chrome() -> str:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise RuntimeError("No Chrome/Chromium binary found.")


class SimpleCdpClient:
    """Minimal RFC 6455 WebSocket + CDP client using Python stdlib only."""

    def __init__(self, ws_url: str, timeout: float = 20.0) -> None:
        if not ws_url.startswith("ws://"):
            raise ValueError(f"Expected ws:// URL, got {ws_url}")
        rest = ws_url[5:]
        host_port, path = rest.split("/", 1)
        path = "/" + path
        if ":" in host_port:
            host, port_s = host_port.split(":", 1)
            port = int(port_s)
        else:
            host, port = host_port, 80

        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed unexpectedly")
            buf += chunk
        header_bytes, leftover = buf.split(b"\r\n\r\n", 1)
        if b"101 " not in header_bytes.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"WebSocket upgrade failed: {header_bytes!r}")
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected.encode("ascii") not in header_bytes:
            raise RuntimeError("Invalid Sec-WebSocket-Accept header")
        self._buf = bytearray(leftover)
        self._msg_id = 0

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("WebSocket connection closed")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _recv_frame(self) -> tuple[int, bytes]:
        b1, b2 = self._read_exact(2)
        opcode = b1 & 0x0F
        masked = (b2 & 0x80) != 0
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._read_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._read_exact(8))[0]
        mask_key = self._read_exact(4) if masked else b""
        data = self._read_exact(length)
        if masked:
            data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))
        return opcode, data

    def call(self, method: str, params: dict | None = None) -> dict:
        self._msg_id += 1
        cid = self._msg_id
        self._send_text(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            opcode, data = self._recv_frame()
            if opcode == 0x8:
                raise RuntimeError("WebSocket closed by browser")
            if opcode == 0x9:
                # Ping -> Pong
                self.sock.sendall(bytes([0x8A, 0x80, 0, 0, 0, 0]))
                continue
            if opcode != 0x1:
                continue
            msg = json.loads(data.decode("utf-8"))
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result", {})

    def eval_js(self, expr: str) -> object:
        res = self.call("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
        return res.get("result", {}).get("value")

    def screenshot(self, out_path: pathlib.Path) -> None:
        res = self.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        raw = base64.b64decode(res["data"])
        out_path.write_bytes(raw)
        print(f"  [screenshot] saved {out_path} ({len(raw) // 1024} KiB)")

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def wait_cdp_target(port: int, timeout_s: float = 20.0) -> str:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2.0) as resp:
                targets = json.loads(resp.read().decode("utf-8"))
            for t in targets:
                if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                    return str(t["webSocketDebuggerUrl"])
        except Exception as e:
            last_err = str(e)
        time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for Chrome CDP on port {port}: {last_err}")


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture real Tarkh Desktop UI screenshots via headless Chrome CDP.")
    parser.add_argument("--url", required=True, help="Live Tarkh Desktop URL (e.g. http://127.0.0.1:4173)")
    parser.add_argument("--out-dir", required=True, type=pathlib.Path, help="Output directory for PNG screenshots")
    parser.add_argument("--prefix", default="macos-desktop", help="Filename prefix (default: macos-desktop)")
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--scale", type=float, default=2.0, help="Device scale factor (2.0 = macOS Retina)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    chrome_bin = find_chrome()
    cdp_port = pick_free_port()
    user_data = tempfile.mkdtemp(prefix="tarkh-cdp-")

    chrome_cmd = [
        chrome_bin,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--hide-scrollbars",
        f"--remote-debugging-port={cdp_port}",
        f"--user-data-dir={user_data}",
        f"--window-size={args.width},{args.height}",
        "about:blank",
    ]
    print(f"[capture] launching {chrome_bin} (CDP port {cdp_port})...")
    proc = subprocess.Popen(chrome_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cdp: SimpleCdpClient | None = None
    try:
        ws_url = wait_cdp_target(cdp_port)
        cdp = SimpleCdpClient(ws_url)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": args.width,
                "height": args.height,
                "deviceScaleFactor": args.scale,
                "mobile": False,
            },
        )
        cdp.call("Page.navigate", {"url": args.url})
        time.sleep(3.0)

        # Ensure English UI for global documentation clarity + open Diagnostic Cockpit
        cdp.eval_js(
            """(() => {
                const lang = document.getElementById('langSelect');
                if (lang && lang.value !== 'en') {
                    lang.value = 'en';
                    lang.dispatchEvent(new Event('change', {bubbles: true}));
                }
                const ck = document.getElementById('cockpitToggleBtn');
                if (ck && ck.getAttribute('aria-pressed') !== 'true') ck.click();
                return document.title;
            })()"""
        )
        time.sleep(2.2)

        # 1. Main Workspace + Live Diagnostic Cockpit (Light Paper)
        cdp.screenshot(args.out_dir / f"{args.prefix}-cockpit.png")

        # 2. Local Engine & Server Modal (showing auto-discovered macOS quanta_core + Safe Memory + Eco/Balanced/Max)
        cdp.eval_js(
            """(() => {
                const btn = document.getElementById('serverModalBtn');
                if (btn) btn.click();
                setTimeout(() => {
                    const qBtn = document.querySelector('#modeSeg button[data-mode="quanta"]');
                    if (qBtn) qBtn.click();
                }, 150);
            })()"""
        )
        time.sleep(1.2)
        cdp.screenshot(args.out_dir / f"{args.prefix}-engine.png")

        # 3. Local Model Bundles / Gallery Tab inside Server Modal (Tarkh v2 Champions)
        cdp.eval_js(
            """(() => {
                const bTab = document.querySelector('#modalTabSeg button[data-mtab="bundles"]');
                if (bTab) bTab.click();
            })()"""
        )
        time.sleep(1.5)
        cdp.screenshot(args.out_dir / f"{args.prefix}-gallery.png")

        # 4. IDE Gateway & LAN Wi-Fi Server Sharing Tab
        cdp.eval_js(
            """(() => {
                const iTab = document.querySelector('#modalTabSeg button[data-mtab="ide"]');
                if (iTab) iTab.click();
            })()"""
        )
        time.sleep(1.2)
        cdp.screenshot(args.out_dir / f"{args.prefix}-ide-lan.png")

        # 5. Close modal & switch to Obsidian Dark Mode + Live Cockpit
        cdp.eval_js(
            """(() => {
                const close = document.getElementById('closeModalBtn');
                if (close) close.click();
                const theme = document.getElementById('themeBtn');
                if (theme) theme.click();
                const ck = document.getElementById('cockpitToggleBtn');
                if (ck && ck.getAttribute('aria-pressed') !== 'true') ck.click();
            })()"""
        )
        time.sleep(1.2)
        cdp.screenshot(args.out_dir / f"{args.prefix}-dark.png")

        # 6. Switch to French UI (verifying live 16-language selector on macOS)
        cdp.eval_js(
            """(() => {
                const lang = document.getElementById('langSelect');
                if (lang) {
                    lang.value = 'fr';
                    lang.dispatchEvent(new Event('change', {bubbles: true}));
                }
            })()"""
        )
        time.sleep(1.0)
        cdp.screenshot(args.out_dir / f"{args.prefix}-fr.png")
        print("[capture] ALL 6 Tarkh Desktop screenshots captured cleanly.")
        return 0
    finally:
        if cdp is not None:
            cdp.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(user_data, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
