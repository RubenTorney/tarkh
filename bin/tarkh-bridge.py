#!/usr/bin/env python3
"""
Tarkh Compute Bridge (v2.0) — Cross-Platform Bluetooth Classic SPP, USB-C, & Wi-Fi LAN Bridge.

Connects your PC (browser Web UI, OpenCode, Claude Code, Cline, Roo Code, curl) to Tarkh on Android via:
  1. Bluetooth Classic SPP on Linux (`--bt <MAC|auto> --port 8080`)
     Uses BlueZ 5 D-Bus ProfileManager1 + Device1.ConnectProfile with standard SIG SPP UUID
     (00001101-0000-1000-8000-00805F9B34FB) and legacy Tarkh UUID — works out-of-the-box on modern
     Linux without `--compat` or `sdptool`, with intelligent paired-device filtering and graceful fallback.
  2. Cross-Platform Bluetooth Serial SPP on Windows / macOS / Linux (`--serial <COMx|/dev/cu.*|auto>`)
     Pure-stdlib serial transport (Win32 ctypes on Windows, termios on macOS/Linux — zero pip deps!)
     speaking the exact same TKBT v1 multiplexed protocol over standard Bluetooth SPP!
  3. USB-C Auto-Reconnecting Watchdog (`--usb --phone-port 8080 --port 8080`)
     Prefers physical USB devices (excluding emulators), surfaces `adb forward` stderr on error,
     verifies `/health`, and exposes BOTH the zero-install Web UI (http://127.0.0.1:8080/) and `/v1`.
  4. Opt-In Wi-Fi LAN Discovery (`--wifi-discover`)
     Pure-stdlib mDNS `_tarkh._tcp.local.` scanner with QU bit (0x8001) + 224.0.0.251:5353 multicast join.
  5. Built-in Protocol Self-Test (`--self-test`)
     Verifies health, FRAME_HALF_CLOSE, clean FIN on FRAME_CLOSE, 401 auth, 4x concurrent SSE,
     keepalive timeout enforcement (3x keepalive_s), and mDNS QU=0x8001 packet encoding/decoding.

Zero third-party pip dependencies — pure Python 3.9+ standard library (+ optional Linux system gi/dbus).
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import http.server
import itertools
import json
import os
import re
import select
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any

BT_STANDARD_SPP_UUID = "00001101-0000-1000-8000-00805f9b34fb"
BT_SPP_UUID = "7a8e4c20-5f11-4b9a-9e21-8c3d4f6a1b90"

FRAME_OPEN = 1
FRAME_DATA = 2
FRAME_CLOSE = 3
FRAME_PING = 4
FRAME_PONG = 5
FRAME_HALF_CLOSE = 6
MAX_FRAME_LEN = 65536
HDR_FMT = "!BII"
HDR_SIZE = struct.calcsize(HDR_FMT)

MDNS_ADDR = "224.0.0.251"
MDNS_PORT = 5353
MDNS_SERVICE = "_tarkh._tcp.local."
MDNS_QTYPE_PTR = 12
MDNS_QCLASS_IN_QU = 0x8001

_PHONE_NAME_HINTS = (
    "tarkh", "galaxy", "pixel", "phone", "android", "xiaomi", "redmi", "poco",
    "oneplus", "oppo", "huawei", "honor", "xperia", "sony", "nothing", "moto",
    "motorola", "vivo", "realme", "rog", "zenfone", "tab", "ipad", "iphone",
    "sm-", "s20", "s21", "s22", "s23", "s24", "s25",
)
_NON_PHONE_HINTS = (
    "buds", "airpods", "headset", "headphone", "earbud", "mouse", "keyboard",
    "trackpad", "speaker", "jbl", "bose", "wh-1000", "wf-1000", "watch",
    "band", "gamepad", "controller", "dualsense", "xbox", "joy-con",
)


def _recv_exact(stream: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.recv(n - len(buf))
        if not chunk:
            raise EOFError("link closed")
        buf.extend(chunk)
    return bytes(buf)


def _probe_tkbt_ping(stream: Any, timeout: float = 2.5) -> bool:
    """Send a TKBT FRAME_PING and verify FRAME_PONG reply to confirm Tarkh is on the other end."""
    try:
        if hasattr(stream, "settimeout"):
            stream.settimeout(timeout)
        stream.sendall(struct.pack(HDR_FMT, FRAME_PING, 0, 0))
        hdr = _recv_exact(stream, HDR_SIZE)
        ftype, _, length = struct.unpack(HDR_FMT, hdr)
        if 0 < length <= MAX_FRAME_LEN:
            _recv_exact(stream, length)
        if ftype == FRAME_PONG:
            if hasattr(stream, "settimeout"):
                stream.settimeout(None)
            return True
    except Exception:
        pass
    return False


# ---------------------------------------------------------------------------
# TKBT v1 Multiplexed Stream Client
# ---------------------------------------------------------------------------


class TkbtClientMux:
    """Multiplexes unlimited local TCP HTTP/SSE connections onto one RFCOMM or Serial link."""

    def __init__(
        self,
        transport_sock: Any,
        listen_host: str = "127.0.0.1",
        listen_port: int = 8080,
        keepalive_s: float = 15.0,
    ):
        self.transport = transport_sock
        self.listen_host = listen_host
        self.listen_port = listen_port
        self.keepalive_s = keepalive_s
        self._write_lock = threading.Lock()
        self._conns_lock = threading.Lock()
        self._conns: dict[int, tuple[socket.socket, threading.Event]] = {}
        self._next_id = itertools.count(1)
        self._stop = threading.Event()
        self._srv: socket.socket | None = None
        self.bound_port: int = 0
        self._last_rx = time.monotonic()
        self.timed_out: bool = False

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
        self._last_rx = time.monotonic()

        threading.Thread(target=self._rx_loop, name="tkbt-rx", daemon=True).start()
        threading.Thread(target=self._accept_loop, name="tkbt-accept", daemon=True).start()
        if self.keepalive_s > 0:
            threading.Thread(target=self._keepalive_loop, name="tkbt-ping", daemon=True).start()
        return self.bound_port

    def wait(self) -> bool:
        """Blocks until stopped. Returns True if stopped by Ctrl+C, False if link dropped."""
        try:
            while not self._stop.is_set():
                time.sleep(0.25)
            return False
        except KeyboardInterrupt:
            self.stop()
            return True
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
            for c, _ in list(self._conns.values()):
                try:
                    c.close()
                except OSError:
                    pass
            self._conns.clear()
        try:
            self.transport.close()
        except OSError:
            pass

    def _keepalive_loop(self) -> None:
        tick = min(self.keepalive_s, 1.0)
        last_ping = time.monotonic()
        timeout_limit = self.keepalive_s * 3.0
        while not self._stop.wait(tick):
            now = time.monotonic()
            if (now - self._last_rx) > timeout_limit:
                self.timed_out = True
                print(
                    f"[tarkh-bridge] Keepalive timeout ({now - self._last_rx:.1f}s silent) — resetting link...",
                    flush=True,
                )
                self._stop.set()
                try:
                    self.transport.close()
                except OSError:
                    pass
                break
            if (now - last_ping) >= self.keepalive_s:
                last_ping = now
                try:
                    self.send_frame(FRAME_PING, 0)
                except OSError:
                    self._stop.set()
                    try:
                        self.transport.close()
                    except OSError:
                        pass
                    break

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
            pump_done = threading.Event()
            with self._conns_lock:
                self._conns[conn_id] = (client, pump_done)
            threading.Thread(
                target=self._pump_local_to_transport,
                args=(conn_id, client, pump_done),
                daemon=True,
            ).start()

    def _pump_local_to_transport(
        self,
        conn_id: int,
        client: socket.socket,
        pump_done: threading.Event,
    ) -> None:
        abnormal = False
        try:
            self.send_frame(FRAME_OPEN, conn_id)
            while not self._stop.is_set():
                data = client.recv(16384)
                if not data:
                    break
                self.send_frame(FRAME_DATA, conn_id, data)
        except OSError:
            abnormal = True
        finally:
            pump_done.set()

        # CRITICAL: A clean EOF from local client.recv() may simply mean the client
        # half-closed its write side after sending the HTTP request (waiting for the
        # phone's HTTP/SSE response!). Send FRAME_HALF_CLOSE and keep the socket open
        # until the phone replies and closes the stream with FRAME_CLOSE.
        if not abnormal and not self._stop.is_set():
            with self._conns_lock:
                still_open = conn_id in self._conns
            if still_open:
                try:
                    self.send_frame(FRAME_HALF_CLOSE, conn_id)
                    return
                except OSError:
                    pass
            else:
                # Server already sent FRAME_CLOSE and called SHUT_WR; local client has now
                # cleanly closed its write half, so close socket cleanly with zero TCP RST.
                try:
                    client.close()
                except OSError:
                    pass
                return

        with self._conns_lock:
            entry = self._conns.pop(conn_id, None)
        sock_to_close = entry[0] if entry is not None else client
        try:
            sock_to_close.close()
        except OSError:
            pass
        if entry is not None:
            try:
                self.send_frame(FRAME_CLOSE, conn_id)
            except OSError:
                pass

    def _graceful_close_local(self, client: socket.socket, pump_done: threading.Event) -> None:
        """Send TCP FIN (SHUT_WR) and avoid premature TCP RST while local client finishes draining."""
        try:
            client.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        if pump_done.is_set():
            try:
                client.close()
            except OSError:
                pass
            return

        def _deferred_close() -> None:
            pump_done.wait(timeout=2.0)
            try:
                client.close()
            except OSError:
                pass

        threading.Thread(target=_deferred_close, daemon=True).start()

    def _rx_loop(self) -> None:
        try:
            while not self._stop.is_set():
                hdr = _recv_exact(self.transport, HDR_SIZE)
                self._last_rx = time.monotonic()
                ftype, conn_id, length = struct.unpack(HDR_FMT, hdr)
                if length > MAX_FRAME_LEN:
                    break
                payload = _recv_exact(self.transport, length) if length else b""
                if ftype == FRAME_DATA:
                    with self._conns_lock:
                        entry = self._conns.get(conn_id)
                    if entry is not None:
                        c = entry[0]
                        try:
                            c.sendall(payload)
                        except OSError:
                            with self._conns_lock:
                                self._conns.pop(conn_id, None)
                            try:
                                c.close()
                            except OSError:
                                pass
                            try:
                                self.send_frame(FRAME_CLOSE, conn_id)
                            except OSError:
                                pass
                elif ftype == FRAME_CLOSE:
                    with self._conns_lock:
                        entry = self._conns.pop(conn_id, None)
                    if entry is not None:
                        self._graceful_close_local(entry[0], entry[1])
                elif ftype == FRAME_PING:
                    self.send_frame(FRAME_PONG, conn_id)
                elif ftype == FRAME_PONG:
                    pass
        except (EOFError, OSError):
            pass
        finally:
            self._stop.set()


# ---------------------------------------------------------------------------
# Cross-Platform Pure-Stdlib Bluetooth Serial SPP Transport (Windows / macOS / Linux)
# ---------------------------------------------------------------------------


class _Win32DCB(ctypes.Structure):
    _fields_ = [
        ("DCBlength", ctypes.c_uint32),
        ("BaudRate", ctypes.c_uint32),
        ("fFlags", ctypes.c_uint32),
        ("wReserved", ctypes.c_uint16),
        ("XonLim", ctypes.c_uint16),
        ("XoffLim", ctypes.c_uint16),
        ("ByteSize", ctypes.c_uint8),
        ("Parity", ctypes.c_uint8),
        ("StopBits", ctypes.c_uint8),
        ("XonChar", ctypes.c_char),
        ("XoffChar", ctypes.c_char),
        ("ErrorChar", ctypes.c_char),
        ("EofChar", ctypes.c_char),
        ("EvtChar", ctypes.c_char),
        ("wReserved1", ctypes.c_uint16),
    ]


class _Win32CommTimeouts(ctypes.Structure):
    _fields_ = [
        ("ReadIntervalTimeout", ctypes.c_uint32),
        ("ReadTotalTimeoutMultiplier", ctypes.c_uint32),
        ("ReadTotalTimeoutConstant", ctypes.c_uint32),
        ("WriteTotalTimeoutMultiplier", ctypes.c_uint32),
        ("WriteTotalTimeoutConstant", ctypes.c_uint32),
    ]


class Win32SerialTransport:
    """Zero-dependency Windows serial transport via kernel32 ctypes (COMx Bluetooth SPP)."""

    _GENERIC_READ = 0x80000000
    _GENERIC_WRITE = 0x40000000
    _OPEN_EXISTING = 3
    _INVALID_HANDLE = ctypes.c_void_p(-1).value
    _PURGE_RXCLEAR = 0x0008
    _PURGE_TXCLEAR = 0x0004

    def __init__(self, port: str, timeout: float | None = None):
        self.port = port
        self._timeout = timeout
        self._closed = False
        self._k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        dev_path = port if port.startswith("\\\\.\\") else f"\\\\.\\{port}"
        self._handle = self._k32.CreateFileW(
            dev_path,
            self._GENERIC_READ | self._GENERIC_WRITE,
            0,
            None,
            self._OPEN_EXISTING,
            0,
            None,
        )
        if not self._handle or self._handle == self._INVALID_HANDLE:
            raise OSError(f"Failed to open serial port {port} (WinError {ctypes.GetLastError()})")
        try:
            dcb = _Win32DCB()
            dcb.DCBlength = ctypes.sizeof(_Win32DCB)
            if self._k32.GetCommState(self._handle, ctypes.byref(dcb)):
                dcb.BaudRate = 115200
                dcb.ByteSize = 8
                dcb.Parity = 0
                dcb.StopBits = 0
                dcb.fFlags = 1  # fBinary = 1, no flow control / parity / XON-XOFF
                self._k32.SetCommState(self._handle, ctypes.byref(dcb))
            self._k32.PurgeComm(self._handle, self._PURGE_RXCLEAR | self._PURGE_TXCLEAR)
            self.settimeout(timeout)
        except Exception:
            self.close()
            raise

    def settimeout(self, timeout: float | None) -> None:
        self._timeout = timeout
        if self._closed:
            return
        to = _Win32CommTimeouts()
        to.ReadIntervalTimeout = 10
        to.ReadTotalTimeoutMultiplier = 0
        # Use bounded 250ms kernel read chunks when blocking indefinitely so close() wakes cleanly.
        to.ReadTotalTimeoutConstant = 250 if timeout is None else max(50, int(timeout * 1000))
        to.WriteTotalTimeoutMultiplier = 0
        to.WriteTotalTimeoutConstant = 5000
        self._k32.SetCommTimeouts(self._handle, ctypes.byref(to))

    def recv(self, n: int) -> bytes:
        deadline = None if self._timeout is None else (time.monotonic() + self._timeout)
        buf = ctypes.create_string_buffer(max(1, n))
        read_n = ctypes.c_uint32(0)
        while not self._closed:
            ok = self._k32.ReadFile(self._handle, buf, n, ctypes.byref(read_n), None)
            if not ok:
                raise OSError(f"Serial ReadFile failed on {self.port} (WinError {ctypes.GetLastError()})")
            if read_n.value > 0:
                return buf.raw[: read_n.value]
            if deadline is not None and time.monotonic() >= deadline:
                raise socket.timeout("serial read timed out")
        return b""

    def sendall(self, data: bytes) -> None:
        mv = memoryview(data)
        sent = 0
        written = ctypes.c_uint32(0)
        while sent < len(mv):
            if self._closed:
                raise OSError("serial port closed")
            chunk = bytes(mv[sent:])
            ok = self._k32.WriteFile(self._handle, chunk, len(chunk), ctypes.byref(written), None)
            if not ok or written.value == 0:
                raise OSError(f"Serial WriteFile failed on {self.port} (WinError {ctypes.GetLastError()})")
            sent += written.value

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._k32.CloseHandle(self._handle)
            except Exception:
                pass


class PosixSerialTransport:
    """Zero-dependency macOS/Linux serial transport via termios + select (/dev/cu.*, /dev/rfcomm*)."""

    def __init__(self, port: str, timeout: float | None = None):
        import termios

        self.port = port
        self._timeout = timeout
        self._closed = False
        flags = os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK
        self._fd = os.open(port, flags)
        try:
            attrs = termios.tcgetattr(self._fd)
            # Raw 8N1 mode (cfmakeraw equivalent)
            attrs[0] &= ~(
                termios.IGNBRK | termios.BRKINT | termios.PARMRK | termios.ISTRIP
                | termios.INLCR | termios.IGNCR | termios.ICRNL | termios.IXON
            )
            attrs[1] &= ~termios.OPOST
            attrs[2] &= ~(termios.CSIZE | termios.PARENB)
            attrs[2] |= termios.CS8 | termios.CREAD | termios.CLOCAL
            attrs[3] &= ~(termios.ECHO | termios.ECHONL | termios.ICANON | termios.ISIG | termios.IEXTEN)
            attrs[6][termios.VMIN] = 1
            attrs[6][termios.VTIME] = 0
            speed = getattr(termios, "B115200", None)
            if speed is not None:
                attrs[4] = speed
                attrs[5] = speed
            termios.tcsetattr(self._fd, termios.TCSANOW, attrs)
            termios.tcflush(self._fd, termios.TCIOFLUSH)
        except Exception:
            self.close()
            raise

    def settimeout(self, timeout: float | None) -> None:
        self._timeout = timeout

    def recv(self, n: int) -> bytes:
        deadline = None if self._timeout is None else (time.monotonic() + self._timeout)
        while not self._closed:
            wait = 0.25 if deadline is None else max(0.0, min(0.25, deadline - time.monotonic()))
            try:
                rlist, _, _ = select.select([self._fd], [], [], wait)
            except (OSError, ValueError):
                return b""
            if rlist:
                try:
                    data = os.read(self._fd, max(1, n))
                    return data
                except BlockingIOError:
                    continue
                except OSError:
                    return b""
            if deadline is not None and time.monotonic() >= deadline:
                raise socket.timeout("serial read timed out")
        return b""

    def sendall(self, data: bytes) -> None:
        mv = memoryview(data)
        sent = 0
        while sent < len(mv):
            if self._closed:
                raise OSError("serial port closed")
            _, wlist, _ = select.select([], [self._fd], [], 5.0)
            if not wlist:
                raise socket.timeout("serial write timed out")
            n = os.write(self._fd, mv[sent:])
            if n <= 0:
                raise OSError("serial write returned 0")
            sent += n

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                os.close(self._fd)
            except OSError:
                pass


def open_serial_transport(port: str, timeout: float | None = 2.5) -> Any:
    if sys.platform == "win32":
        return Win32SerialTransport(port, timeout=timeout)
    return PosixSerialTransport(port, timeout=timeout)


def discover_serial_ports() -> list[str]:
    """Discover likely Bluetooth SPP serial ports across Windows, macOS, and Linux."""
    if sys.platform == "win32":
        ports: list[tuple[int, str]] = []
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
                idx = 0
                while True:
                    try:
                        name, val, _ = winreg.EnumValue(key, idx)
                        idx += 1
                    except OSError:
                        break
                    lname = str(name).lower()
                    prio = 0 if ("bth" in lname or "bluetooth" in lname) else 1
                    ports.append((prio, str(val)))
        except Exception:
            pass
        if ports:
            ports.sort(key=lambda x: (x[0], x[1]))
            return [p for _, p in ports]
        return [f"COM{i}" for i in range(1, 33)]

    if sys.platform == "darwin":
        raw = sorted(glob.glob("/dev/cu.*"))
        filtered = [
            p for p in raw
            if not any(skip in p.lower() for skip in ("bluetooth-incoming-port", "debug-console", "wlan-debug"))
        ]

        def mac_prio(path: str) -> int:
            lp = path.lower()
            if any(h in lp for h in ("tarkh", "spp", "serial") + _PHONE_NAME_HINTS):
                return 0
            return 1

        filtered.sort(key=mac_prio)
        return filtered

    # Linux / BSD
    rfcomms = sorted(glob.glob("/dev/rfcomm*"))
    return rfcomms


def connect_serial(target: str) -> tuple[Any, str]:
    candidates = discover_serial_ports() if target.lower() == "auto" else [target]
    if not candidates:
        raise RuntimeError(
            "No Bluetooth serial ports found. Pair your phone first (on Windows check Bluetooth COM ports; "
            "on macOS check /dev/cu.*; on Linux use --bt auto or bind /dev/rfcomm0)."
        )
    last_err: Exception | None = None
    for port in candidates:
        transport = None
        try:
            transport = open_serial_transport(port, timeout=2.2)
            if _probe_tkbt_ping(transport, timeout=2.5):
                return transport, port
            transport.close()
            last_err = RuntimeError(f"{port} did not answer TKBT ping")
        except Exception as e:
            last_err = e
            if transport is not None:
                try:
                    transport.close()
                except Exception:
                    pass
    raise RuntimeError(
        f"Could not connect to Tarkh over serial SPP ({target}; last error: {last_err}). "
        "Make sure your phone is paired and 'Bluetooth Bridge' is toggled ON in Tarkh."
    )


# ---------------------------------------------------------------------------
# Linux BlueZ 5 D-Bus ProfileManager1 + Device1.ConnectProfile (Zero --compat!)
# ---------------------------------------------------------------------------


def _score_bt_device(name: str, uuids: list[str], icon: str, connected: bool) -> int:
    lname = name.lower()
    luuids = {u.lower() for u in uuids}
    licon = icon.lower()
    if BT_SPP_UUID in luuids:
        return 0
    is_non_phone = (
        licon.startswith("audio-")
        or licon.startswith("input-")
        or any(h in lname for h in _NON_PHONE_HINTS)
    )
    is_phone = licon == "phone" or any(h in lname for h in _PHONE_NAME_HINTS)
    if BT_STANDARD_SPP_UUID in luuids and is_phone:
        return 1
    if BT_STANDARD_SPP_UUID in luuids and not is_non_phone:
        return 2
    if is_phone and connected:
        return 3
    if is_phone:
        return 4
    if not is_non_phone:
        return 5
    return 9


class _BluezProfileSocket:
    """Wraps a BlueZ Profile1 RFCOMM fd socket and unregisters the temporary profile on close."""

    def __init__(self, raw_sock: socket.socket, on_close: Any):
        self._sock = raw_sock
        self._on_close = on_close
        self._closed = False

    def recv(self, n: int) -> bytes:
        return self._sock.recv(n)

    def sendall(self, data: bytes) -> None:
        self._sock.sendall(data)

    def settimeout(self, timeout: float | None) -> None:
        self._sock.settimeout(timeout)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass
            try:
                self._on_close()
            except Exception:
                pass


_GLIB_LOOP_STARTED = False
_GLIB_LOOP_LOCK = threading.Lock()
_BLUEZ_PROFILE_SEQ = itertools.count(1)


def _ensure_glib_mainloop() -> None:
    global _GLIB_LOOP_STARTED
    with _GLIB_LOOP_LOCK:
        if _GLIB_LOOP_STARTED:
            return
        from gi.repository import GLib

        loop = GLib.MainLoop()
        threading.Thread(target=loop.run, name="bluez-glib", daemon=True).start()
        _GLIB_LOOP_STARTED = True


def _bluez_list_paired_devices() -> list[dict[str, Any]]:
    """Query paired BlueZ 5 devices directly via D-Bus ObjectManager (no bluetoothctl parsing)."""
    from gi.repository import Gio

    bus = Gio.bus_get_sync(Gio.BusType.SYSTEM, None)
    res = bus.call_sync(
        "org.bluez",
        "/",
        "org.freedesktop.DBus.ObjectManager",
        "GetManagedObjects",
        None,
        None,
        Gio.DBusCallFlags.NONE,
        5000,
        None,
    )
    objects = res.unpack()[0]
    devices: list[dict[str, Any]] = []
    for path, ifaces in objects.items():
        dev = ifaces.get("org.bluez.Device1")
        if not dev or not dev.get("Paired", False):
            continue
        mac = str(dev.get("Address", "")).upper()
        name = str(dev.get("Alias") or dev.get("Name") or mac)
        uuids = [str(u).lower() for u in dev.get("UUIDs", [])]
        icon = str(dev.get("Icon", ""))
        connected = bool(dev.get("Connected", False))
        devices.append({
            "path": path,
            "mac": mac,
            "name": name,
            "uuids": uuids,
            "icon": icon,
            "connected": connected,
            "score": _score_bt_device(name, uuids, icon, connected),
        })
    devices.sort(key=lambda d: (d["score"], not d["connected"], d["name"].lower()))
    return devices


def _bluez_connect_profile_fd(dev_path: str, uuid: str, timeout: float = 8.0) -> _BluezProfileSocket:
    """Connect a BlueZ 5 Device1 profile via ProfileManager1 and receive the RFCOMM fd cleanly."""
    from gi.repository import Gio, GLib

    _ensure_glib_mainloop()
    bus = Gio.bus_get_sync(Gio.BusType.SYSTEM, None)
    seq = next(_BLUEZ_PROFILE_SEQ)
    profile_path = f"/dev/quanta/tarkh_spp_{os.getpid()}_{seq}"

    node_xml = """
    <node>
      <interface name="org.bluez.Profile1">
        <method name="Release"/>
        <method name="NewConnection">
          <arg name="device" type="o" direction="in"/>
          <arg name="fd" type="h" direction="in"/>
          <arg name="fd_properties" type="a{sv}" direction="in"/>
        </method>
        <method name="RequestDisconnection">
          <arg name="device" type="o" direction="in"/>
        </method>
      </interface>
    </node>
    """
    iface_info = Gio.DBusNodeInfo.new_for_xml(node_xml).interfaces[0]

    ready = threading.Event()
    holder: dict[str, Any] = {"fd": None, "err": None}

    def on_method_call(connection, sender, obj_path, iface_name, method_name, params, invocation):
        if method_name == "NewConnection":
            try:
                _dev, fd_idx, _props = params.unpack()
                fd_list = invocation.get_message().get_unix_fd_list()
                raw_fd = fd_list.get(fd_idx)
                holder["fd"] = os.dup(raw_fd)
            except Exception as e:
                holder["err"] = e
            finally:
                invocation.return_value(None)
                ready.set()
        else:
            invocation.return_value(None)

    reg_id = bus.register_object(profile_path, iface_info, on_method_call, None, None)

    def cleanup_profile() -> None:
        try:
            bus.call_sync(
                "org.bluez",
                "/org/bluez",
                "org.bluez.ProfileManager1",
                "UnregisterProfile",
                GLib.Variant("(o)", (profile_path,)),
                None,
                Gio.DBusCallFlags.NONE,
                2000,
                None,
            )
        except Exception:
            pass
        try:
            bus.unregister_object(reg_id)
        except Exception:
            pass

    try:
        opts = {
            "Role": GLib.Variant("s", "client"),
            "AutoConnect": GLib.Variant("b", False),
            "RequireAuthentication": GLib.Variant("b", False),
            "RequireAuthorization": GLib.Variant("b", False),
        }
        bus.call_sync(
            "org.bluez",
            "/org/bluez",
            "org.bluez.ProfileManager1",
            "RegisterProfile",
            GLib.Variant("(osa{sv})", (profile_path, uuid, opts)),
            None,
            Gio.DBusCallFlags.NONE,
            4000,
            None,
        )

        connect_err: list[Exception] = []

        def _do_connect() -> None:
            try:
                bus.call_sync(
                    "org.bluez",
                    dev_path,
                    "org.bluez.Device1",
                    "ConnectProfile",
                    GLib.Variant("(s)", (uuid,)),
                    None,
                    Gio.DBusCallFlags.NONE,
                    int(timeout * 1000),
                    None,
                )
            except Exception as e:
                connect_err.append(e)
                ready.set()

        threading.Thread(target=_do_connect, daemon=True).start()
        ready.wait(timeout=timeout + 1.0)

        if holder["fd"] is None:
            cleanup_profile()
            if holder["err"] is not None:
                raise RuntimeError(f"Profile1 NewConnection error: {holder['err']}")
            if connect_err:
                raise RuntimeError(str(connect_err[0]))
            raise TimeoutError(f"BlueZ ConnectProfile({uuid}) timed out")

        dup_fd = holder["fd"]
        raw_sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM, fileno=dup_fd)
        return _BluezProfileSocket(raw_sock, cleanup_profile)
    except Exception:
        cleanup_profile()
        raise


def _connect_bluetooth_bluez_dbus(target: str) -> tuple[Any, str, str] | None:
    """Attempt clean BlueZ 5 D-Bus SPP connection (works without --compat / sdptool)."""
    try:
        devices = _bluez_list_paired_devices()
    except ImportError:
        print(
            "[tarkh-bridge] Note: python3-gi not installed — using AF_BLUETOOTH fallback "
            "(for instant BlueZ 5 D-Bus SPP on Raspberry Pi / Debian: "
            "sudo apt install -y python3-gi python3-dbus bluez).",
            flush=True,
        )
        return None
    except Exception:
        return None

    if target.lower() == "auto":
        # Skip obvious headphones/keyboards/mice in auto mode unless they expose Tarkh's UUID.
        candidates = [d for d in devices if d["score"] < 9]
        if not candidates:
            candidates = devices
    else:
        want = target.strip().upper()
        candidates = [d for d in devices if d["mac"] == want or d["name"].upper() == want]
        if not candidates:
            return None

    for dev in candidates:
        # Prefer standard SIG SPP first (matches Windows/macOS too), then legacy custom UUID.
        uuids_to_try = [BT_STANDARD_SPP_UUID, BT_SPP_UUID]
        if BT_SPP_UUID in dev["uuids"] and BT_STANDARD_SPP_UUID not in dev["uuids"]:
            uuids_to_try = [BT_SPP_UUID, BT_STANDARD_SPP_UUID]
        for uuid in uuids_to_try:
            sock = None
            try:
                sock = _bluez_connect_profile_fd(dev["path"], uuid, timeout=6.0)
                if _probe_tkbt_ping(sock, timeout=2.5):
                    return sock, f"{dev['name']} ({dev['mac']})", f"BlueZ D-Bus SPP ({uuid[:8]})"
                sock.close()
            except Exception:
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
    return None


def resolve_rfcomm_channel(mac: str) -> int | None:
    """Resolve Android RFCOMM channel via sdptool (if BlueZ --compat is enabled)."""
    for uuid in (BT_STANDARD_SPP_UUID, BT_SPP_UUID):
        try:
            out = subprocess.check_output(
                ["sdptool", "search", "--bdaddr", mac, uuid],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=6,
            )
            m = re.search(r"Channel:\s*(\d+)", out)
            if m:
                return int(m.group(1))
        except Exception:
            pass
    try:
        out = subprocess.check_output(
            ["sdptool", "browse", mac], text=True, stderr=subprocess.DEVNULL, timeout=8
        )
        for b in out.split("Service Name:"):
            if (
                "Tarkh Serial Bridge" in b
                or "Tarkh Compute API" in b
                or BT_SPP_UUID in b.lower()
                or "0x1101" in b.lower()
            ):
                m = re.search(r"Channel:\s*(\d+)", b)
                if m:
                    return int(m.group(1))
    except Exception:
        pass
    return None


def find_paired_bt_devices() -> list[tuple[str, str]]:
    """Return paired (mac, name) devices via bluetoothctl, prioritizing phones & Tarkh/SPP devices."""
    out = ""
    for cmd in (
        ["bluetoothctl", "devices", "Paired"],
        ["bluetoothctl", "paired-devices"],
    ):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5)
            break
        except Exception:
            continue
    scored: list[tuple[int, str, str]] = []
    for line in out.splitlines():
        m = re.match(r"Device\s+([0-9A-Fa-f:]{17})\s+(.*)", line.strip())
        if not m:
            continue
        mac, name = m.group(1).upper(), m.group(2).strip()
        uuids: list[str] = []
        icon = ""
        connected = False
        try:
            info = subprocess.check_output(
                ["bluetoothctl", "info", mac], text=True, stderr=subprocess.DEVNULL, timeout=3
            )
            for il in info.splitlines():
                low = il.strip().lower()
                if "uuid:" in low:
                    u_m = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", low)
                    if u_m:
                        uuids.append(u_m.group(1))
                elif low.startswith("icon:"):
                    icon = low.split(":", 1)[1].strip()
                elif low == "connected: yes":
                    connected = True
        except Exception:
            pass
        scored.append((_score_bt_device(name, uuids, icon, connected), mac, name))
    scored.sort(key=lambda item: (item[0], item[2].lower()))
    # In auto mode filter out obvious audio/HID devices unless no others exist
    non_audio = [(mac, name) for sc, mac, name in scored if sc < 9]
    return non_audio if non_audio else [(mac, name) for _, mac, name in scored]


def connect_bluetooth(target: str, explicit_channel: int | None = None) -> tuple[Any, str, str]:
    # Non-Linux platforms should guide users cleanly to --serial (standard Bluetooth SPP COMx / /dev/cu.*).
    if sys.platform != "linux" and not hasattr(socket, "AF_BLUETOOTH"):
        raise RuntimeError(
            "Direct AF_BLUETOOTH is Linux-only. On Windows/macOS, pair your phone and use `--serial auto` "
            "(or `--serial COM5` / `--serial /dev/cu.<Phone>`)."
        )

    # 1. Preferred modern Linux path: BlueZ 5 D-Bus ProfileManager1 + ConnectProfile (zero --compat, zero channel scan!)
    if sys.platform == "linux" and explicit_channel is None:
        dbus_res = _connect_bluetooth_bluez_dbus(target)
        if dbus_res is not None:
            return dbus_res

    # 2. Graceful fallback: direct AF_BLUETOOTH via explicit --channel, sdptool, or targeted scan
    if not hasattr(socket, "AF_BLUETOOTH"):
        raise RuntimeError(
            "This Python build lacks AF_BLUETOOTH and BlueZ D-Bus was unavailable. "
            "Use `--serial auto` (standard SPP) or `--usb`."
        )
    if target.lower() == "auto":
        candidates = find_paired_bt_devices()
        if not candidates:
            raise RuntimeError(
                "No paired Bluetooth phone found. Tap 'Make visible (Pair PC)' in Tarkh -> Share -> Bluetooth "
                "and pair your phone in PC Bluetooth settings first."
            )
    else:
        candidates = [(target, target)]

    last_err: Exception | None = None
    for mac, name in candidates:
        ch = explicit_channel or resolve_rfcomm_channel(mac)
        if ch is not None:
            channels = [ch]
        else:
            channels = list(range(10, 31)) + list(range(1, 10))
            print(
                f"[tarkh-bridge] D-Bus SPP unavailable; fallback RFCOMM scan on {name} ({mac})...",
                flush=True,
            )

        for chan in channels:
            s = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM)
            s.settimeout(2.2)
            try:
                s.connect((mac, chan))
                if _probe_tkbt_ping(s, timeout=2.5):
                    return s, f"{name} ({mac})", f"RFCOMM ch {chan}"
            except Exception as e:
                last_err = e
            try:
                s.close()
            except OSError:
                pass
    raise RuntimeError(
        f"Could not connect to Tarkh Bluetooth SPP service (last error: {last_err}). "
        "Make sure 'Bluetooth Bridge' is toggled ON inside Tarkh -> Share -> Bluetooth and the phone is paired."
    )


# ---------------------------------------------------------------------------
# Pure-Stdlib Opt-In Wi-Fi LAN mDNS Discovery (`_tarkh._tcp.local.`, QU=0x8001)
# ---------------------------------------------------------------------------


def _encode_dns_name(name: str) -> bytes:
    out = bytearray()
    for label in name.strip(".").split("."):
        b = label.encode("utf-8")
        out.append(len(b))
        out.extend(b)
    out.append(0)
    return bytes(out)


def _decode_dns_name(packet: bytes, offset: int) -> tuple[str, int]:
    labels: list[str] = []
    jumped = False
    orig_next = offset
    seen: set[int] = set()
    while offset < len(packet):
        if offset in seen:
            break
        seen.add(offset)
        length = packet[offset]
        if length == 0:
            offset += 1
            if not jumped:
                orig_next = offset
            break
        if (length & 0xC0) == 0xC0:
            if offset + 1 >= len(packet):
                break
            ptr = ((length & 0x3F) << 8) | packet[offset + 1]
            if not jumped:
                orig_next = offset + 2
                jumped = True
            offset = ptr
            continue
        offset += 1
        end = offset + length
        if end > len(packet):
            break
        labels.append(packet[offset:end].decode("utf-8", errors="replace"))
        offset = end
        if not jumped:
            orig_next = offset
    return ".".join(labels), orig_next


def build_mdns_ptr_query(service: str = MDNS_SERVICE) -> bytes:
    """Build an RFC 6762 mDNS PTR query with the QU (unicast response) bit 0x8001 set."""
    header = struct.pack("!HHHHHH", 0, 0, 1, 0, 0, 0)
    qname = _encode_dns_name(service)
    question = struct.pack("!HH", MDNS_QTYPE_PTR, MDNS_QCLASS_IN_QU)
    return header + qname + question


def parse_mdns_response(packet: bytes, sender_ip: str = "") -> list[dict[str, Any]]:
    """Parse mDNS PTR/SRV/TXT/A records for `_tarkh._tcp.local.` into structured peers."""
    if len(packet) < 12:
        return []
    _, flags, qdcount, ancount, nscount, arcount = struct.unpack("!HHHHHH", packet[:12])
    if (flags & 0x8000) == 0:
        return []  # Ignore queries
    off = 12
    for _ in range(qdcount):
        _, off = _decode_dns_name(packet, off)
        off += 4
        if off > len(packet):
            return []

    ptrs: set[str] = set()
    srvs: dict[str, tuple[int, str]] = {}
    txts: dict[str, dict[str, str]] = {}
    a_records: dict[str, str] = {}

    total_rr = ancount + nscount + arcount
    for _ in range(total_rr):
        if off >= len(packet):
            break
        rr_name, off = _decode_dns_name(packet, off)
        if off + 10 > len(packet):
            break
        rtype, _rclass, _ttl, rdlength = struct.unpack("!HHIH", packet[off : off + 10])
        off += 10
        rdata_end = off + rdlength
        if rdata_end > len(packet):
            break
        low_name = rr_name.lower()
        if rtype == 12 and "_tarkh._tcp" in low_name:  # PTR
            target, _ = _decode_dns_name(packet, off)
            ptrs.add(target)
        elif rtype == 33 and "_tarkh._tcp" in low_name:  # SRV
            if rdlength >= 6:
                _prio, _weight, port = struct.unpack("!HHH", packet[off : off + 6])
                host_target, _ = _decode_dns_name(packet, off + 6)
                srvs[rr_name] = (port, host_target)
                ptrs.add(rr_name)
        elif rtype == 16 and "_tarkh._tcp" in low_name:  # TXT
            kv: dict[str, str] = {}
            pos = off
            while pos < rdata_end:
                tlen = packet[pos]
                pos += 1
                if pos + tlen > rdata_end:
                    break
                entry = packet[pos : pos + tlen].decode("utf-8", errors="replace")
                pos += tlen
                if "=" in entry:
                    k, v = entry.split("=", 1)
                    kv[k.lower()] = v
            txts[rr_name] = kv
        elif rtype == 1 and rdlength == 4:  # A (IPv4)
            ip = socket.inet_ntoa(packet[off : off + 4])
            a_records[low_name] = ip
        off = rdata_end

    peers: list[dict[str, Any]] = []
    for inst in sorted(ptrs):
        srv = srvs.get(inst)
        if srv is None:
            continue
        port, target_host = srv
        ip = a_records.get(target_host.lower()) or sender_ip
        if not ip or ip.startswith("127.") or port <= 0:
            continue
        txt = txts.get(inst, {})
        short_name = inst.split("._tarkh._tcp")[0]
        peers.append({
            "name": short_name,
            "host": ip,
            "port": port,
            "model": txt.get("model", ""),
            "web_url": f"http://{ip}:{port}/",
            "api_url": f"http://{ip}:{port}/v1",
        })
    return peers


def discover_wifi_peers(timeout: float = 3.0) -> list[dict[str, Any]]:
    """Send mDNS `_tarkh._tcp.local.` PTR queries (QU=0x8001) on 224.0.0.251:5353 and collect peers."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except OSError:
            pass
    try:
        sock.bind(("", MDNS_PORT))
    except OSError:
        sock.bind(("", 0))
    try:
        mreq = struct.pack("4s4s", socket.inet_aton(MDNS_ADDR), socket.inet_aton("0.0.0.0"))
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 255)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
    except OSError:
        pass

    query = build_mdns_ptr_query(MDNS_SERVICE)
    found: dict[str, dict[str, Any]] = {}
    start = time.monotonic()
    resent = False
    try:
        sock.sendto(query, (MDNS_ADDR, MDNS_PORT))
        while (time.monotonic() - start) < timeout:
            elapsed = time.monotonic() - start
            if not resent and elapsed >= 0.7:
                resent = True
                try:
                    sock.sendto(query, (MDNS_ADDR, MDNS_PORT))
                except OSError:
                    pass
            remaining = max(0.05, timeout - elapsed)
            sock.settimeout(min(0.4, remaining))
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            for peer in parse_mdns_response(data, sender_ip=addr[0]):
                found[peer["api_url"]] = peer
    finally:
        sock.close()
    return sorted(found.values(), key=lambda p: p["name"].lower())


# ---------------------------------------------------------------------------
# USB-C Auto-Reconnecting Watchdog
# ---------------------------------------------------------------------------


def _probe_http(url: str, timeout: float = 2.5) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", errors="replace")[:160]
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception:
        return 0, ""


def _pick_physical_usb_device() -> tuple[str | None, str]:
    """Select an authorized physical USB Android device via `adb devices -l`, excluding emulators."""
    out = subprocess.check_output(["adb", "devices", "-l"], text=True, stderr=subprocess.DEVNULL, timeout=4)
    physical: list[tuple[int, str, str]] = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 2 or parts[1] != "device":
            continue
        serial = parts[0]
        if serial.startswith("emulator-"):
            continue
        # Prefer explicit USB transport entries over wireless ADB (`ip:port`)
        is_usb = any(tok.startswith("usb:") for tok in parts[2:])
        is_tcp = ":" in serial
        prio = 0 if is_usb else (2 if is_tcp else 1)
        physical.append((prio, serial, line.strip()))
    if not physical:
        return None, ""
    physical.sort(key=lambda x: x[0])
    return physical[0][1], physical[0][2]


def _detect_lan_ip() -> str:
    """Best-effort primary LAN IPv4 address for display when binding 0.0.0.0 (e.g. Raspberry Pi)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("192.0.2.1", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        finally:
            s.close()
    except OSError:
        pass
    return "raspberrypi.local"


def _format_bind_urls(host: str, port: int) -> tuple[str, str]:
    shown = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    extra = f"  (LAN: http://{_detect_lan_ip()}:{port}/)" if host in ("0.0.0.0", "::") else ""
    return f"http://{shown}:{port}/{extra}", f"http://{shown}:{port}/v1"


class TcpLanRelay:
    """Pure-stdlib TCP relay so `--usb --host 0.0.0.0` exposes ADB loopback forward on LAN (Raspberry Pi)."""

    def __init__(self, listen_host: str, listen_port: int, upstream_host: str, upstream_port: int):
        self.listen_host = listen_host
        self.listen_port = listen_port
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self._stop = threading.Event()
        self._srv: socket.socket | None = None
        self.bound_port: int = 0

    def start(self) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.listen_host, self.listen_port))
        srv.listen(64)
        srv.settimeout(0.5)
        self._srv = srv
        self.bound_port = srv.getsockname()[1]
        threading.Thread(target=self._accept_loop, name="tarkh-lan-relay", daemon=True).start()
        return self.bound_port

    def stop(self) -> None:
        self._stop.set()
        if self._srv is not None:
            try:
                self._srv.close()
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
            threading.Thread(target=self._handle_conn, args=(client,), daemon=True).start()

    def _handle_conn(self, client: socket.socket) -> None:
        try:
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            upstream = socket.create_connection((self.upstream_host, self.upstream_port), timeout=5.0)
            upstream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            try:
                client.close()
            except OSError:
                pass
            return

        def pipe(src: socket.socket, dst: socket.socket) -> None:
            try:
                while not self._stop.is_set():
                    data = src.recv(16384)
                    if not data:
                        break
                    dst.sendall(data)
            except OSError:
                pass
            finally:
                try:
                    dst.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        t1 = threading.Thread(target=pipe, args=(client, upstream), daemon=True)
        t2 = threading.Thread(target=pipe, args=(upstream, client), daemon=True)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        for s in (client, upstream):
            try:
                s.close()
            except OSError:
                pass


def _pick_free_loopback_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class AutoHealingUsbProxy:
    """Persistent local TCP/HTTP proxy over auto-reconnecting ADB forward.

    Eliminates raw `ECONNREFUSED` and `other side closed (UND_ERR_SOCKET)` failures in
    Pi / OpenCode / browser clients whenever USB-C is replugged or the phone engine restarts:
    - Always keeps `listen_host:local_port` bound across cable unplug/replug cycles.
    - Repairs `adb forward` on a 1s watchdog AND on-demand when an HTTP request arrives.
    - Returns clean OpenAI-compatible HTTP 503 JSON diagnostics if the phone is unplugged or
      no model is loaded in Tarkh, instead of abruptly closing the socket.
    - Streams SSE responses with TCP_NODELAY and zero buffering once upstream is ready.
    """

    def __init__(
        self,
        phone_port: int,
        local_port: int,
        listen_host: str = "127.0.0.1",
        *,
        quiet: bool = False,
        device_picker: Any = None,
        forward_fn: Any = None,
        upstream_override_port: int | None = None,
    ):
        self.phone_port = phone_port
        self.local_port = local_port
        self.listen_host = listen_host
        self.quiet = quiet
        self._device_picker = device_picker or _pick_physical_usb_device
        self._forward_fn = forward_fn
        self._upstream_override_port = upstream_override_port
        self._adb_local_port = upstream_override_port or _pick_free_loopback_port()
        self._stop = threading.Event()
        self._mu = threading.Lock()
        self._last_serial: str | None = None
        self._last_desc: str = ""
        self._last_healthy: bool = False
        self._last_reason: str = "Connecting to Tarkh phone over USB-C..."
        self._srv: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._watch_thread: threading.Thread | None = None
        self.bound_port: int = local_port

    def _log(self, msg: str, *, err: bool = False) -> None:
        if self.quiet:
            return
        print(msg, file=sys.stderr if err else sys.stdout, flush=True)

    def _ensure_forward_locked(self, force: bool = False) -> tuple[bool, str]:
        if self._upstream_override_port is not None:
            return True, "loopback-mock"
        try:
            serial, desc = self._device_picker()
        except FileNotFoundError:
            self._last_serial = None
            self._last_healthy = False
            self._last_reason = "'adb' not found in PATH. Install Android Platform Tools."
            return False, self._last_reason
        except Exception as exc:
            self._last_serial = None
            self._last_healthy = False
            self._last_reason = f"ADB query error: {exc}"
            return False, self._last_reason

        if not serial:
            if self._last_serial is not None:
                self._log("[tarkh-bridge] USB device disconnected — waiting for replug...")
            self._last_serial = None
            self._last_desc = ""
            self._last_healthy = False
            self._last_reason = (
                "Android phone not detected on USB-C. Plug the USB-C cable and make sure "
                "USB Debugging is enabled."
            )
            return False, self._last_reason

        if force or serial != self._last_serial:
            if self._forward_fn is not None:
                ok, err_txt = self._forward_fn(serial, self._adb_local_port, self.phone_port)
            else:
                subprocess.run(
                    ["adb", "-s", serial, "forward", "--remove", f"tcp:{self._adb_local_port}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                fwd = subprocess.run(
                    ["adb", "-s", serial, "forward", f"tcp:{self._adb_local_port}", f"tcp:{self.phone_port}"],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                ok = fwd.returncode == 0
                err_txt = (fwd.stderr or fwd.stdout or f"exit {fwd.returncode}").strip()
            if not ok:
                self._last_healthy = False
                self._last_reason = f"adb forward failed on {serial}: {err_txt}"
                return False, self._last_reason
            if serial != self._last_serial:
                web_url, api_url = _format_bind_urls(self.listen_host, self.bound_port)
                self._log(f"[tarkh-bridge] USB tunnel active on {desc or serial}")
                self._log(f"[tarkh-bridge]   Web UI     : {web_url}")
                self._log(f"[tarkh-bridge]   OpenAI API : {api_url}")
            self._last_serial = serial
            self._last_desc = desc or serial
        return True, self._last_desc

    def _connect_upstream_ready(self, retries: int = 2) -> tuple[socket.socket | None, str]:
        """Ensure ADB forward is alive, verify Tarkh responds on /health, and open a clean upstream socket."""
        for attempt in range(retries):
            with self._mu:
                ok, desc = self._ensure_forward_locked(force=(attempt > 0))
                port = self._adb_local_port
            if not ok:
                if attempt + 1 < retries:
                    time.sleep(0.4)
                    continue
                return None, desc
            code, _ = _probe_http(f"http://127.0.0.1:{port}/health", timeout=1.8)
            if code in (200, 401):
                try:
                    up = socket.create_connection(("127.0.0.1", port), timeout=5.0)
                    up.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    up.settimeout(None)
                    return up, ""
                except OSError as exc:
                    if attempt + 1 < retries:
                        time.sleep(0.3)
                        continue
                    return None, f"Upstream connect error: {exc}"
            if attempt + 1 < retries:
                time.sleep(0.4)
        phone_label = self._last_desc or "your Android phone"
        return (
            None,
            f"Tarkh engine is not running on {phone_label} (port {self.phone_port}). "
            "Open Tarkh on your phone and load a model (keep OLED screen lock enabled for full speed).",
        )

    @staticmethod
    def _send_http_503(client: socket.socket, message: str) -> None:
        payload = json.dumps(
            {"error": {"message": message, "type": "tarkh_usb_unavailable"}},
            ensure_ascii=False,
        ).encode("utf-8")
        hdr = (
            "HTTP/1.1 503 Service Unavailable\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            f"Content-Length: {len(payload)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        try:
            client.sendall(hdr + payload)
        except OSError:
            pass

    def _handle_client(self, client: socket.socket) -> None:
        up: socket.socket | None = None
        try:
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            client.settimeout(5.0)
            # Peek/read first chunk of HTTP request so we only probe upstream when a real request arrives
            first = client.recv(65536)
            if not first:
                return
            client.settimeout(None)
            up, err_msg = self._connect_upstream_ready(retries=2)
            if up is None:
                self._send_http_503(client, err_msg)
                return
            up.sendall(first)

            def pipe(src: socket.socket, dst: socket.socket) -> None:
                try:
                    while not self._stop.is_set():
                        data = src.recv(4096)
                        if not data:
                            break
                        dst.sendall(data)
                except OSError:
                    pass
                finally:
                    try:
                        dst.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass

            t1 = threading.Thread(target=pipe, args=(client, up), daemon=True)
            t2 = threading.Thread(target=pipe, args=(up, client), daemon=True)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
        except OSError:
            pass
        finally:
            if up is not None:
                try:
                    up.close()
                except OSError:
                    pass
            try:
                client.close()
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
            threading.Thread(target=self._handle_client, args=(client,), daemon=True).start()

    def _watchdog_loop(self) -> None:
        web_url, api_url = _format_bind_urls(self.listen_host, self.bound_port)
        while not self._stop.is_set():
            with self._mu:
                ok, _ = self._ensure_forward_locked(force=False)
                port = self._adb_local_port
            if ok:
                code, body = _probe_http(f"http://127.0.0.1:{port}/health", timeout=1.8)
                if code in (200, 401):
                    if not self._last_healthy:
                        self._last_healthy = True
                        msg = f"health=OK ({body})" if code == 200 else "reachable (Bearer API key active)"
                        self._log(f"[tarkh-bridge] READY ({msg})")
                        self._log(f"[tarkh-bridge]   Web UI     : {web_url}")
                        self._log(f"[tarkh-bridge]   OpenAI API : {api_url}")
                else:
                    if self._last_healthy:
                        self._log(f"[tarkh-bridge] Phone engine on :{self.phone_port} stopped — auto-reconnecting...")
                        self._last_healthy = False
                    with self._mu:
                        self._ensure_forward_locked(force=True)
            self._stop.wait(1.5)

    def start(self) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.listen_host, self.local_port))
        srv.listen(32)
        srv.settimeout(0.5)
        self._srv = srv
        self.bound_port = int(srv.getsockname()[1])
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._watch_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._accept_thread.start()
        self._watch_thread.start()
        return self.bound_port

    def stop(self) -> None:
        self._stop.set()
        if self._srv is not None:
            try:
                self._srv.close()
            except OSError:
                pass
        if self._upstream_override_port is None and self._last_serial:
            subprocess.run(
                ["adb", "-s", self._last_serial, "forward", "--remove", f"tcp:{self._adb_local_port}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )


def run_usb_watchdog(phone_port: int, local_port: int, listen_host: str = "127.0.0.1") -> int:
    """Auto-reconnecting USB-C proxy & ADB forward watchdog (zero ECONNREFUSED / UND_ERR_SOCKET)."""
    proxy = AutoHealingUsbProxy(phone_port, local_port, listen_host)
    try:
        proxy.start()
    except OSError as exc:
        print(
            f"[tarkh-bridge] ERROR: could not bind {listen_host}:{local_port} ({exc}). "
            "Stop any existing adb forward / bridge on that port first.",
            file=sys.stderr,
        )
        return 1
    print(
        f"[tarkh-bridge] Starting auto-healing USB-C proxy ({listen_host}:{proxy.bound_port} -> phone:{phone_port})...",
        flush=True,
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        proxy.stop()
        print("\n[tarkh-bridge] USB-C bridge stopped cleanly.")
        return 0


# ---------------------------------------------------------------------------
# Built-In Protocol Self-Test
# ---------------------------------------------------------------------------


def _run_self_test() -> int:
    """Full loopback integration test: TKBT framing, HALF_CLOSE, clean FIN, 401, 4x SSE, keepalive timeout & mDNS."""
    class MockHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                body = b'{"status":"ok","engine":"tarkh-mock"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            auth = self.headers.get("Authorization", "")
            if auth != "Bearer tk-test-secret":
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for tok in [b"Hello", b" wireless", b" Tarkh!"]:
                self.wfile.write(b"data: " + tok + b"\n\n")
                self.wfile.flush()
                time.sleep(0.02)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    engine_port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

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
                    up = socket.create_connection(("127.0.0.1", engine_port), timeout=3)
                    streams[cid] = up

                    def pump_up(c_id: int, sock: socket.socket):
                        try:
                            while True:
                                chunk = sock.recv(16384)
                                if not chunk:
                                    break
                                send_f(FRAME_DATA, c_id, chunk)
                        except OSError:
                            pass
                        finally:
                            streams.pop(c_id, None)
                            try:
                                sock.close()
                            except OSError:
                                pass
                            try:
                                send_f(FRAME_CLOSE, c_id)
                            except OSError:
                                pass

                    threading.Thread(target=pump_up, args=(cid, up), daemon=True).start()
                elif ftype == FRAME_DATA:
                    up = streams.get(cid)
                    if up is not None:
                        up.sendall(payload)
                elif ftype == FRAME_HALF_CLOSE:
                    up = streams.get(cid)
                    if up is not None:
                        try:
                            up.shutdown(socket.SHUT_WR)
                        except OSError:
                            pass
                elif ftype == FRAME_CLOSE:
                    up = streams.pop(cid, None)
                    if up:
                        up.close()
                elif ftype == FRAME_PING:
                    send_f(FRAME_PONG, cid)
        except (EOFError, OSError):
            pass

    threading.Thread(target=phone_tkbt_server, daemon=True).start()

    mux = TkbtClientMux(client_link, "127.0.0.1", 0, keepalive_s=0)
    local_port = mux.start()

    # 1. Health GET check
    with urllib.request.urlopen(f"http://127.0.0.1:{local_port}/health", timeout=5) as r:
        assert r.status == 200 and b"tarkh-mock" in r.read(), "Health check failed"

    # 2. Half-closed client check (explicitly tests FRAME_HALF_CLOSE regression!)
    raw_sock = socket.create_connection(("127.0.0.1", local_port), timeout=5)
    body = b'{"model":"quanta-local","stream":true}'
    raw_req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{local_port}\r\n"
        f"Authorization: Bearer tk-test-secret\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode("ascii") + body
    raw_sock.sendall(raw_req)
    raw_sock.shutdown(socket.SHUT_WR)
    resp_chunks = bytearray()
    while True:
        ch = raw_sock.recv(4096)
        if not ch:
            break
        resp_chunks.extend(ch)
    raw_sock.close()
    assert b"Hello" in resp_chunks and b"[DONE]" in resp_chunks, f"Half-close SSE failed: {resp_chunks!r}"

    # 3. Unauthorized check (Bearer token passthrough)
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{local_port}/v1/chat/completions", data=b"{}", method="POST")
        urllib.request.urlopen(req, timeout=5)
        raise AssertionError("Expected 401")
    except urllib.error.HTTPError as e:
        assert e.code == 401, f"Expected 401, got {e.code}"

    # 4. 4 concurrent SSE streaming completions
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

    for i, b in enumerate(results):
        assert b"Hello" in b and b"wireless" in b and b"[DONE]" in b, f"SSE stream {i} failed: {b!r}"

    mux.stop()

    # 5. Keepalive timeout enforcement test (dead/silent peer must trigger disconnect within ~3x keepalive_s)
    dead_c, dead_s = socket.socketpair()
    dead_mux = TkbtClientMux(dead_c, "127.0.0.1", 0, keepalive_s=0.12)
    dead_mux.start()
    t0 = time.monotonic()
    dead_mux._stop.wait(timeout=2.0)
    elapsed = time.monotonic() - t0
    assert dead_mux._stop.is_set() and dead_mux.timed_out, "Keepalive timeout did not fire on silent peer"
    assert elapsed < 1.5, f"Keepalive timeout took too long: {elapsed:.2f}s"
    dead_mux.stop()
    dead_s.close()

    # 6. mDNS QU=0x8001 query construction & response parsing test
    pkt = build_mdns_ptr_query(MDNS_SERVICE)
    qtype, qclass = struct.unpack("!HH", pkt[-4:])
    assert qtype == MDNS_QTYPE_PTR, f"Expected PTR (12), got {qtype}"
    assert qclass == 0x8001, f"Expected QU bit 0x8001, got 0x{qclass:04x}"

    # Build a synthetic mDNS response with PTR + SRV + TXT + A
    inst = _encode_dns_name("Tarkh-S24U._tarkh._tcp.local.")
    svc = _encode_dns_name("_tarkh._tcp.local.")
    host = _encode_dns_name("s24u.local.")
    txt_body = b"\x0fmodel=qwen4-35b\x07api=/v1"
    resp = (
        struct.pack("!HHHHHH", 0, 0x8400, 0, 4, 0, 0)
        + svc + struct.pack("!HHIH", 12, 1, 120, len(inst)) + inst
        + inst + struct.pack("!HHIH", 33, 1, 120, 6 + len(host)) + struct.pack("!HHH", 0, 0, 8080) + host
        + inst + struct.pack("!HHIH", 16, 1, 120, len(txt_body)) + txt_body
        + host + struct.pack("!HHIH", 1, 1, 120, 4) + socket.inet_aton("192.168.1.42")
    )
    peers = parse_mdns_response(resp)
    assert len(peers) == 1, f"Expected 1 mDNS peer, got {peers}"
    assert peers[0]["host"] == "192.168.1.42" and peers[0]["port"] == 8080
    assert peers[0]["model"] == "qwen4-35b"

    # 7. Raspberry Pi / LAN USB TCP relay test (health + SSE streaming)
    relay = TcpLanRelay("127.0.0.1", 0, "127.0.0.1", engine_port)
    relay_port = relay.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{relay_port}/health", timeout=5) as r:
            assert r.status == 200 and b"tarkh-mock" in r.read(), "LAN relay health failed"
        req = urllib.request.Request(
            f"http://127.0.0.1:{relay_port}/v1/chat/completions",
            data=b'{"model":"quanta-local","stream":true}',
            headers={"Authorization": "Bearer tk-test-secret", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            rb = r.read()
            assert b"Hello" in rb and b"[DONE]" in rb, f"LAN relay SSE failed: {rb!r}"
    finally:
        relay.stop()
        httpd.shutdown()

    # 8. 1-Tap Pairing + OpenCode config merge self-test
    pair_state = {"approved": False}

    class _PairMockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            if self.path == "/tarkh/pair/request":
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n) if n > 0 else b""
                body = json.dumps({
                    "request_id": "req-self-test",
                    "code": "123-456",
                    "raw_code": "123456",
                    "status": "pending",
                    "expires_in": 60,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self) -> None:
            if self.path.startswith("/tarkh/pair/status"):
                if not pair_state["approved"]:
                    pair_state["approved"] = True
                    payload = {"status": "pending"}
                else:
                    payload = {"status": "approved", "token": "tkp-selftest-secret-9999"}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.headers.get("Authorization") != "Bearer tkp-selftest-secret-9999":
                self.send_response(401)
                self.end_headers()
                return
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "quanta-local"}]}).encode("utf-8")
            elif self.path == "/tarkh/control/status":
                body = json.dumps({"model": "Qwen4-35B-A3B-Tarkh-v2-M", "deviceName": "SM-S928B"}).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    pair_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PairMockHandler)
    pair_port = pair_srv.server_address[1]
    threading.Thread(target=pair_srv.serve_forever, daemon=True).start()
    try:
        res = pair_with_phone(
            f"http://127.0.0.1:{pair_port}",
            client_name="OpenCode SelfTest",
            timeout_s=5.0,
            poll_interval_s=0.05,
        )
        assert res["token"] == "tkp-selftest-secret-9999", f"Unexpected pair token: {res}"
        assert res["model_id"] == "quanta-local"
        with tempfile.TemporaryDirectory() as td:
            cfg_file = os.path.join(td, "opencode.json")
            with open(cfg_file, "w", encoding="utf-8") as f:
                json.dump({"provider": {"existing-local": {"name": "KeepMe"}}}, f)
            write_opencode_config(
                cfg_file,
                f"http://127.0.0.1:{pair_port}/v1",
                res["token"],
                model_id=res["model_id"],
                model_name=res["model_label"],
            )
            saved = json.load(open(cfg_file, "r", encoding="utf-8"))
            assert "existing-local" in saved["provider"], "Existing provider was not preserved"
            assert saved["provider"]["tarkh-phone"]["options"]["apiKey"] == "tkp-selftest-secret-9999"
            assert saved["model"] == "tarkh-phone/quanta-local"
            assert saved["small_model"] == "tarkh-phone/quanta-local"
            assert saved["provider"]["tarkh-phone"]["models"]["quanta-local"]["tool_call"] is True
            # 9. Pi coding agent auto-pair config test (preserves existing providers & sets default)
            pi_dir = os.path.join(td, "pi-agent")
            os.makedirs(pi_dir, exist_ok=True)
            with open(os.path.join(pi_dir, "models.json"), "w", encoding="utf-8") as f:
                json.dump({"providers": {"keep-me": {"baseUrl": "http://127.0.0.1:11434/v1"}}}, f)
            pi_models_path, pi_settings_path = write_pi_config(
                pi_dir,
                f"http://127.0.0.1:{pair_port}/v1",
                res["token"],
                model_id=res["model_id"],
                model_name=res["model_label"],
            )
            pi_models = json.load(open(pi_models_path, "r", encoding="utf-8"))
            pi_settings = json.load(open(pi_settings_path, "r", encoding="utf-8"))
            assert "keep-me" in pi_models["providers"], "Existing Pi provider was not preserved"
            assert pi_models["providers"]["tarkh-phone"]["apiKey"] == "tkp-selftest-secret-9999"
            assert pi_models["providers"]["tarkh-phone"]["authHeader"] is True
            assert pi_models["providers"]["tarkh-phone"]["models"][0]["id"] == "quanta-local"
            assert pi_settings["defaultProvider"] == "tarkh-phone"
            assert pi_settings["defaultModel"] == "quanta-local"
            assert pi_settings["defaultThinkingLevel"] == "off"
            assert os.path.isfile(os.path.join(pi_dir, "SYSTEM.md")), "Lean Pi SYSTEM.md was not created"
            # 10. ISO-18004 QR code matrix + terminal renderer self-test
            qr_uri = "tarkh://approve?id=selftest-req-0001&code=123456"
            qr_mat = encode_qr_matrix(qr_uri)
            assert len(qr_mat) in (29, 33, 37) and len(qr_mat[0]) == len(qr_mat), "Invalid QR matrix shape"
            assert qr_mat[0][0] is True and qr_mat[1][1] is False and qr_mat[3][3] is True, "Finder pattern broken"
            qr_term = render_qr_terminal(qr_uri)
            assert "█" in qr_term and ("▀" in qr_term or "▄" in qr_term), "Terminal QR rendering empty"
            # 11. AutoHealingUsbProxy self-test (clean HTTP 503 when disconnected + transparent 200 when connected)
            dead_proxy = AutoHealingUsbProxy(
                8080,
                0,
                "127.0.0.1",
                quiet=True,
                device_picker=lambda: (None, ""),
            )
            dead_port = dead_proxy.start()
            try:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{dead_port}/v1/chat/completions", timeout=4)
                    raise AssertionError("Expected HTTP 503 when phone disconnected")
                except urllib.error.HTTPError as he:
                    assert he.code == 503, f"Expected 503, got {he.code}"
                    err_body = json.loads(he.read().decode("utf-8"))
                    assert err_body["error"]["type"] == "tarkh_usb_unavailable"
                    assert "USB-C" in err_body["error"]["message"]
            finally:
                dead_proxy.stop()

            live_proxy = AutoHealingUsbProxy(
                8080,
                0,
                "127.0.0.1",
                quiet=True,
                upstream_override_port=pair_port,
            )
            live_port = live_proxy.start()
            try:
                live_req = urllib.request.Request(
                    f"http://127.0.0.1:{live_port}/v1/models",
                    headers={"Authorization": "Bearer tkp-selftest-secret-9999"},
                )
                with urllib.request.urlopen(live_req, timeout=4) as r:
                    assert r.status == 200
                    live_models = json.loads(r.read().decode("utf-8"))
                    assert live_models["data"][0]["id"] == "quanta-local"
            finally:
                live_proxy.stop()
    finally:
        pair_srv.shutdown()

    print(
        "TKBT_BRIDGE_SELF_TEST PASS "
        "(health + FRAME_HALF_CLOSE + 401 auth + 4x concurrent SSE + keepalive 3x timeout + mDNS QU=0x8001 + LAN relay + OpenCode & Pi auto-pair + QR + AutoHealingUsbProxy verified!)"
    )
    return 0


def write_opencode_config(
    config_path: str,
    base_url: str,
    token: str,
    model_id: str = "quanta-local",
    model_name: str = "Tarkh Phone Compute (USB-C)",
    context_limit: int = 131072,
) -> str:
    """Merge Tarkh USB-C provider into OpenCode's config JSON atomically (chmod 600)."""
    expanded = os.path.expanduser(config_path)
    cfg: dict[str, Any] = {}
    if os.path.isfile(expanded):
        try:
            with open(expanded, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict):
                cfg = existing
        except Exception:
            cfg = {}
    cfg.setdefault("$schema", "https://opencode.ai/config.json")
    providers = cfg.get("provider")
    if not isinstance(providers, dict):
        providers = {}
    providers["tarkh-phone"] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Tarkh USB-C Compute",
        "options": {
            "baseURL": base_url.rstrip("/"),
            "apiKey": token,
            "timeout": 300000,
        },
        "models": {
            model_id: {
                "name": model_name,
                "tool_call": True,
                "limit": {
                    "context": max(4096, min(262144, int(context_limit))),
                    "output": 16384,
                },
            }
        },
    }
    cfg["provider"] = providers
    cfg["model"] = f"tarkh-phone/{model_id}"
    cfg["small_model"] = f"tarkh-phone/{model_id}"

    parent = os.path.dirname(expanded)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{expanded}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    try:
        os.chmod(tmp_path, 0o600)
    except OSError:
        pass
    os.replace(tmp_path, expanded)
    return expanded


def write_pi_config(
    agent_dir: str,
    base_url: str,
    token: str,
    model_id: str = "quanta-local",
    model_name: str = "Tarkh Phone Compute (USB-C)",
    context_limit: int = 131072,
) -> tuple[str, str]:
    """Merge Tarkh USB-C provider into Pi coding agent models.json (chmod 600) and settings.json."""
    expanded_dir = os.path.expanduser(agent_dir)
    os.makedirs(expanded_dir, mode=0o700, exist_ok=True)
    models_path = os.path.join(expanded_dir, "models.json")
    settings_path = os.path.join(expanded_dir, "settings.json")

    models_cfg: dict[str, Any] = {}
    if os.path.isfile(models_path):
        try:
            with open(models_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict):
                models_cfg = existing
        except Exception:
            models_cfg = {}
    models_cfg.setdefault("$schema", "https://pi.dev/schemas/models.schema.json")
    providers = models_cfg.get("providers")
    if not isinstance(providers, dict):
        providers = {}
    providers["tarkh-phone"] = {
        "name": "Tarkh USB-C Compute",
        "baseUrl": base_url.rstrip("/"),
        "api": "openai-completions",
        "apiKey": token,
        "authHeader": True,
        "compat": {
            "supportsStore": False,
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": True,
            "supportsUsageInStreaming": True,
            "supportsFinishReason": True,
            "maxTokensField": "max_tokens",
        },
        "models": [
            {
                "id": model_id,
                "name": model_name,
                "reasoning": True,
                "input": ["text"],
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "contextWindow": max(4096, min(262144, int(context_limit))),
                "maxTokens": 16384,
            }
        ],
    }
    models_cfg["providers"] = providers

    tmp_models = f"{models_path}.tmp.{os.getpid()}"
    with open(tmp_models, "w", encoding="utf-8") as f:
        json.dump(models_cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    try:
        os.chmod(tmp_models, 0o600)
    except OSError:
        pass
    os.replace(tmp_models, models_path)

    settings_cfg: dict[str, Any] = {}
    if os.path.isfile(settings_path):
        try:
            with open(settings_path, "r", encoding="utf-8") as f:
                existing_s = json.load(f)
            if isinstance(existing_s, dict):
                settings_cfg = existing_s
        except Exception:
            settings_cfg = {}
    settings_cfg.setdefault("$schema", "https://pi.dev/schemas/settings.schema.json")
    settings_cfg["defaultProvider"] = "tarkh-phone"
    settings_cfg["defaultModel"] = model_id
    settings_cfg.setdefault("defaultThinkingLevel", "off")
    settings_cfg.setdefault("defaultTools", ["read", "bash", "edit", "write"])
    settings_cfg.setdefault("skills", ["!**/*"])
    settings_cfg.setdefault("enableSkillCommands", False)
    settings_cfg.setdefault("extensions", ["-builtin:mcp", "-builtin:llama.cpp"])
    settings_cfg.setdefault("httpIdleTimeoutMs", 300000)

    tmp_settings = f"{settings_path}.tmp.{os.getpid()}"
    with open(tmp_settings, "w", encoding="utf-8") as f:
        json.dump(settings_cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_settings, settings_path)

    # Write ultra-lean SYSTEM.md (cuts Pi's cold system prompt from ~2.5 KB -> ~320 B,
    # making Turn 1 on mobile USB-C 2x-4x faster AND stopping redundant ls / full-file echo loops).
    system_md_path = os.path.join(expanded_dir, "SYSTEM.md")
    if not os.path.isfile(system_md_path):
        tmp_sys = f"{system_md_path}.tmp.{os.getpid()}"
        with open(tmp_sys, "w", encoding="utf-8") as f:
            f.write(
                "You are a fast, concise coding assistant running inside pi.\n"
                "Use read, bash, edit, and write tools directly.\n"
                "Do not run redundant ls checks or paste entire files into chat after writing them — "
                "write/edit the file directly and confirm with a short 1-2 line summary and file path.\n"
            )
        os.replace(tmp_sys, system_md_path)
    return models_path, settings_path


# ---------------------------------------------------------------------------
# Pure-Stdlib ISO-18004 QR Code Encoder (Versions 1-6, EC Level L, Byte Mode)
# ---------------------------------------------------------------------------

_QR_VER_L = (
    # (version, size, data_cw, blocks, ec_per_block, align_centers)
    (1, 21, 19, 1, 7, ()),
    (2, 25, 34, 1, 10, (6, 18)),
    (3, 29, 55, 1, 15, (6, 22)),
    (4, 33, 80, 1, 20, (6, 26)),
    (5, 37, 108, 1, 26, (6, 30)),
    (6, 41, 136, 2, 18, (6, 34)),
)


def _qr_gf_tables() -> tuple[list[int], list[int]]:
    exp = [0] * 512
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    return exp, log


_QR_GF_EXP, _QR_GF_LOG = _qr_gf_tables()


def _qr_rs_remainder(data: list[int], ec_len: int) -> list[int]:
    gen = [1]
    for i in range(ec_len):
        factor = _QR_GF_EXP[i]
        nxt = [0] * (len(gen) + 1)
        for j, c in enumerate(gen):
            nxt[j] ^= c
            if c:
                nxt[j + 1] ^= _QR_GF_EXP[_QR_GF_LOG[c] + i]
        gen = nxt
    rem = list(data) + [0] * ec_len
    for i in range(len(data)):
        coef = rem[i]
        if coef:
            lc = _QR_GF_LOG[coef]
            for j in range(1, len(gen)):
                if gen[j]:
                    rem[i + j] ^= _QR_GF_EXP[_QR_GF_LOG[gen[j]] + lc]
    return rem[len(data):]


def _qr_format_bits(mask: int) -> int:
    # EC level L = 0b01
    data = (0b01 << 3) | (mask & 7)
    rem = data << 10
    for shift in range(4, -1, -1):
        if rem & (1 << (shift + 10)):
            rem ^= 0x537 << shift
    return ((data << 10) | rem) ^ 0x5412


def encode_qr_matrix(text: str) -> list[list[bool]]:
    """Encode UTF-8 text (<= 134 bytes) into an ISO-18004 EC-L QR boolean matrix."""
    payload = text.encode("utf-8")
    spec = None
    for s in _QR_VER_L:
        if len(payload) + 2 <= s[2]:
            spec = s
            break
    if spec is None:
        raise ValueError(f"QR payload too long ({len(payload)} bytes > 134)")
    ver, size, data_cw, blocks, ec_len, align = spec

    bits: list[int] = []

    def push_bits(val: int, count: int) -> None:
        for b in range(count - 1, -1, -1):
            bits.append((val >> b) & 1)

    push_bits(0b0100, 4)  # Byte mode
    push_bits(len(payload), 8)
    for byte in payload:
        push_bits(byte, 8)
    max_bits = data_cw * 8
    for _ in range(min(4, max_bits - len(bits))):
        bits.append(0)
    while len(bits) % 8 != 0:
        bits.append(0)
    codewords = [
        sum(bits[i + k] << (7 - k) for k in range(8))
        for i in range(0, len(bits), 8)
    ]
    pad_idx = 0
    while len(codewords) < data_cw:
        codewords.append(0xEC if pad_idx % 2 == 0 else 0x11)
        pad_idx += 1

    # Split into RS blocks & interleave
    blk_sz = data_cw // blocks
    d_blocks = [codewords[b * blk_sz:(b + 1) * blk_sz] for b in range(blocks)]
    e_blocks = [_qr_rs_remainder(db, ec_len) for db in d_blocks]
    stream_cw: list[int] = []
    for i in range(blk_sz):
        for db in d_blocks:
            stream_cw.append(db[i])
    for i in range(ec_len):
        for eb in e_blocks:
            stream_cw.append(eb[i])

    mat = [[False] * size for _ in range(size)]
    func = [[False] * size for _ in range(size)]

    def set_func(r: int, c: int, dark: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            mat[r][c] = dark
            func[r][c] = True

    def draw_finder(r0: int, c0: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < size and 0 <= c < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    dark = in_outer and (
                        dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4)
                    )
                    set_func(r, c, dark)

    draw_finder(0, 0)
    draw_finder(0, size - 7)
    draw_finder(size - 7, 0)

    for i in range(8, size - 8):
        set_func(6, i, i % 2 == 0)
        set_func(i, 6, i % 2 == 0)

    for ar in align:
        for ac in align:
            if (ar == 6 and ac == 6) or (ar == 6 and ac == align[-1]) or (ar == align[-1] and ac == 6):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dark = max(abs(dr), abs(dc)) != 1
                    set_func(ar + dr, ac + dc, dark)

    # Dark module + reserve format info areas
    set_func(4 * ver + 9, 8, True)
    for i in range(9):
        if i != 6:
            set_func(8, i, False)
            set_func(i, 8, False)
    for i in range(8):
        set_func(8, size - 1 - i, False)
        set_func(size - 1 - i, 8, False)
    set_func(4 * ver + 9, 8, True)

    # Place data bits zig-zag
    bit_stream: list[bool] = []
    for cw in stream_cw:
        for b in range(7, -1, -1):
            bit_stream.append(bool((cw >> b) & 1))
    bi = 0
    up = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if up else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not func[r][c]:
                    mat[r][c] = bit_stream[bi] if bi < len(bit_stream) else False
                    bi += 1
        up = not up
        col -= 2

    def mask_fn(m: int, r: int, c: int) -> bool:
        if m == 0: return (r + c) % 2 == 0
        if m == 1: return r % 2 == 0
        if m == 2: return c % 3 == 0
        if m == 3: return (r + c) % 3 == 0
        if m == 4: return ((r // 2) + (c // 3)) % 2 == 0
        if m == 5: return ((r * c) % 2) + ((r * c) % 3) == 0
        if m == 6: return (((r * c) % 2) + ((r * c) % 3)) % 2 == 0
        return (((r + c) % 2) + ((r * c) % 3)) % 2 == 0

    def apply_mask_and_format(m: int) -> list[list[bool]]:
        g = [
            [
                (mat[r][c] ^ mask_fn(m, r, c)) if not func[r][c] else mat[r][c]
                for c in range(size)
            ]
            for r in range(size)
        ]
        fb = _qr_format_bits(m)
        # Copy 1: around top-left finder (bits 14..0)
        tl_coords = [
            (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
            (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
        ]
        # Copy 2: bottom-left vertical (bits 14..8) + top-right horizontal (bits 7..0)
        br_coords = [
            (size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8),
            (size - 5, 8), (size - 6, 8), (size - 7, 8),
            (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5),
            (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1),
        ]
        for idx in range(15):
            bit = bool((fb >> (14 - idx)) & 1)
            r1, c1 = tl_coords[idx]
            r2, c2 = br_coords[idx]
            g[r1][c1] = bit
            g[r2][c2] = bit
        return g

    def penalty(g: list[list[bool]]) -> int:
        score = 0
        for r in range(size):
            run = 1
            for c in range(1, size):
                if g[r][c] == g[r][c - 1]:
                    run += 1
                    if run == 5:
                        score += 3
                    elif run > 5:
                        score += 1
                else:
                    run = 1
        for c in range(size):
            run = 1
            for r in range(1, size):
                if g[r][c] == g[r - 1][c]:
                    run += 1
                    if run == 5:
                        score += 3
                    elif run > 5:
                        score += 1
                else:
                    run = 1
        for r in range(size - 1):
            for c in range(size - 1):
                v = g[r][c]
                if v == g[r][c + 1] == g[r + 1][c] == g[r + 1][c + 1]:
                    score += 3
        dark_n = sum(1 for r in g for v in r if v)
        score += (abs(dark_n * 20 - size * size * 10) // (size * size)) * 10
        return score

    best_grid = None
    best_score = 1 << 30
    for m in range(8):
        cand = apply_mask_and_format(m)
        sc = penalty(cand)
        if sc < best_score:
            best_score = sc
            best_grid = cand
    assert best_grid is not None
    return best_grid


def render_qr_terminal(text: str, quiet: int = 2) -> str:
    """Render a scannable high-contrast UTF-8 half-block QR code for dark terminals."""
    mat = encode_qr_matrix(text)
    n = len(mat)
    full = n + 2 * quiet
    # In dark terminals, white foreground block = light QR module, space = dark QR module.
    def is_light(r: int, c: int) -> bool:
        mr, mc = r - quiet, c - quiet
        if 0 <= mr < n and 0 <= mc < n:
            return not mat[mr][mc]
        return True

    lines: list[str] = []
    for r in range(0, full, 2):
        row_chars: list[str] = []
        for c in range(full):
            top = is_light(r, c)
            bot = is_light(r + 1, c) if (r + 1) < full else True
            if top and bot:
                row_chars.append("█")
            elif top:
                row_chars.append("▀")
            elif bot:
                row_chars.append("▄")
            else:
                row_chars.append(" ")
        lines.append("  " + "".join(row_chars))
    return "\n".join(lines)


def pair_with_phone(
    base_url: str,
    client_name: str,
    timeout_s: float = 65.0,
    poll_interval_s: float = 1.0,
) -> dict[str, Any]:
    """Run Tarkh's official 1-tap 6-digit pairing protocol over local HTTP."""
    root = base_url.rstrip("/")
    req_body = json.dumps({"client_name": client_name}).encode("utf-8")
    req = urllib.request.Request(
        f"{root}/tarkh/pair/request",
        data=req_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        created = json.loads(r.read().decode("utf-8"))

    req_id = str(created.get("request_id", "")).strip()
    code = str(created.get("code") or created.get("raw_code") or "").strip()
    raw_code = str(created.get("raw_code") or code.replace("-", "").replace(" ", "")).strip()
    expires_in = int(created.get("expires_in") or 60)
    if not req_id:
        raise RuntimeError(f"Unexpected pairing response: {created}")

    approve_uri = f"tarkh://approve?id={req_id}&code={raw_code}"
    print("", flush=True)
    print(f"[tarkh-bridge] Pairing request sent for '{client_name}'", flush=True)
    print(f"[tarkh-bridge]   6-digit code : {code}", flush=True)
    print(
        f"[tarkh-bridge]   Tap ALLOW on your Tarkh phone OR scan this QR in Tarkh -> Connect PC -> Scan PC QR ({expires_in}s):",
        flush=True,
    )
    try:
        print(render_qr_terminal(approve_uri), flush=True)
    except Exception:
        pass

    deadline = time.monotonic() + max(timeout_s, float(expires_in) + 5.0)
    token = ""
    while time.monotonic() < deadline:
        with urllib.request.urlopen(
            f"{root}/tarkh/pair/status?id={req_id}", timeout=5
        ) as r:
            st = json.loads(r.read().decode("utf-8"))
        status = str(st.get("status", "")).lower()
        if status == "approved":
            token = str(st.get("token", "")).strip()
            if not token:
                raise RuntimeError("Pairing approved but no token returned.")
            break
        if status in ("denied", "expired"):
            raise RuntimeError(f"Pairing {status} on phone.")
        time.sleep(poll_interval_s)

    if not token:
        raise TimeoutError("Timed out waiting for phone approval.")

    auth_headers = {"Authorization": f"Bearer {token}"}
    model_id = "quanta-local"
    try:
        mreq = urllib.request.Request(f"{root}/v1/models", headers=auth_headers)
        with urllib.request.urlopen(mreq, timeout=5) as r:
            mdata = json.loads(r.read().decode("utf-8"))
            items = mdata.get("data") or []
            if items and isinstance(items[0], dict) and items[0].get("id"):
                model_id = str(items[0]["id"])
    except Exception:
        pass

    model_label = "Tarkh Phone Compute (USB-C)"
    device_name = ""
    try:
        creq = urllib.request.Request(
            f"{root}/tarkh/control/status", headers=auth_headers
        )
        with urllib.request.urlopen(creq, timeout=5) as r:
            ctrl = json.loads(r.read().decode("utf-8"))
            active_model = str(ctrl.get("model") or "").strip()
            device_name = str(ctrl.get("deviceName") or "").strip()
            if active_model and device_name:
                model_label = f"{active_model} ({device_name} USB-C)"
            elif active_model:
                model_label = f"{active_model} (Tarkh USB-C)"
    except Exception:
        pass

    return {
        "token": token,
        "model_id": model_id,
        "model_label": model_label,
        "device_name": device_name,
    }


def _setup_usb_forward_once(phone_port: int, local_port: int) -> tuple[str, str]:
    serial, desc = _pick_physical_usb_device()
    if not serial:
        raise RuntimeError(
            "No authorized physical Android USB device detected. "
            "Plug USB-C and enable USB Debugging on your phone."
        )
    subprocess.run(
        ["adb", "-s", serial, "forward", "--remove", f"tcp:{local_port}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    fwd = subprocess.run(
        ["adb", "-s", serial, "forward", f"tcp:{local_port}", f"tcp:{phone_port}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if fwd.returncode != 0:
        raise RuntimeError(
            f"adb forward failed: {(fwd.stderr or fwd.stdout).strip()}"
        )
    return serial, desc


def run_pair_command(
    *,
    use_usb: bool,
    phone_port: int,
    local_port: int,
    mode: str,
    client_name: str,
    opencode_config: str,
    pi_agent_dir: str = "~/.pi/agent",
) -> int:
    """Set up USB-C forward (when --usb), run 1-tap pairing, and configure OpenCode, Pi, or print env."""
    if use_usb:
        try:
            serial, desc = _setup_usb_forward_once(phone_port, local_port)
            print(
                f"[tarkh-bridge] USB-C tunnel active: {desc or serial} -> http://127.0.0.1:{local_port}/",
                flush=True,
            )
        except FileNotFoundError:
            print(
                "[tarkh-bridge] ERROR: 'adb' not found in PATH. "
                "Install Android Platform Tools first.",
                file=sys.stderr,
            )
            return 1
        except Exception as e:
            print(f"[tarkh-bridge] ERROR: {e}", file=sys.stderr)
            return 1

    base_url = f"http://127.0.0.1:{local_port}"
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=4) as r:
            if r.status != 200:
                raise RuntimeError(f"/health returned HTTP {r.status}")
    except Exception as e:
        print(
            f"[tarkh-bridge] ERROR: Tarkh phone server not reachable at {base_url}/health ({e}). "
            "Open Tarkh on your phone and load a model first.",
            file=sys.stderr,
        )
        return 1

    try:
        res = pair_with_phone(base_url, client_name=client_name)
    except Exception as e:
        print(f"[tarkh-bridge] Pairing failed: {e}", file=sys.stderr)
        return 1

    api_url = f"{base_url}/v1"
    if mode == "opencode":
        written = write_opencode_config(
            config_path=opencode_config,
            base_url=api_url,
            token=res["token"],
            model_id=res["model_id"],
            model_name=res["model_label"],
        )
        masked = res["token"][:7] + "..." + res["token"][-4:] if len(res["token"]) > 12 else "***"
        print(f"[tarkh-bridge] Paired! Token ({masked}) written to {written} (chmod 600)", flush=True)
        print(f"[tarkh-bridge]   Model   : tarkh-phone/{res['model_id']} ({res['model_label']})", flush=True)
        print(f"[tarkh-bridge]   BaseURL : {api_url}", flush=True)
        print("[tarkh-bridge] Ready! Launch OpenCode with: opencode", flush=True)
        return 0

    if mode == "pi":
        models_written, settings_written = write_pi_config(
            agent_dir=pi_agent_dir,
            base_url=api_url,
            token=res["token"],
            model_id=res["model_id"],
            model_name=res["model_label"],
        )
        masked = res["token"][:7] + "..." + res["token"][-4:] if len(res["token"]) > 12 else "***"
        print(f"[tarkh-bridge] Paired! Token ({masked}) written to {models_written} (chmod 600)", flush=True)
        print(f"[tarkh-bridge]   Settings: {settings_written} (defaultProvider=tarkh-phone, thinking=off)", flush=True)
        print(f"[tarkh-bridge]   Model   : tarkh-phone/{res['model_id']} ({res['model_label']})", flush=True)
        print(f"[tarkh-bridge]   BaseURL : {api_url}", flush=True)
        print("[tarkh-bridge] Ready! Launch ultra-light Pi coding agent with: pi --offline", flush=True)
        return 0

    print(f'export OPENAI_BASE_URL="{api_url}"')
    print(f'export OPENAI_API_KEY="{res["token"]}"')
    print(f'export OPENAI_MODEL="{res["model_id"]}"')
    return 0


def _serve_mux_loop(
    connect_fn: Any,
    label: str,
    host: str,
    port: int,
    no_reconnect: bool,
) -> int:
    while True:
        try:
            print(f"[tarkh-bridge] Connecting via {label} ...", flush=True)
            transport, peer_label, detail = connect_fn()
            mux = TkbtClientMux(transport, host, port)
            bound = mux.start()
            web_url, api_url = _format_bind_urls(host, bound)
            print(f"[tarkh-bridge] Connected to {peer_label} ({detail})", flush=True)
            print(f"[tarkh-bridge]   Web UI     : {web_url}", flush=True)
            print(f"[tarkh-bridge]   OpenAI API : {api_url}", flush=True)
            print("[tarkh-bridge] USB-C port is free for fast charging. Press Ctrl+C to stop.", flush=True)
            user_stopped = mux.wait()
            if user_stopped or no_reconnect:
                return 0
            print("[tarkh-bridge] Link dropped — reconnecting in 2s...", flush=True)
            time.sleep(2.0)
        except KeyboardInterrupt:
            return 0
        except Exception as e:
            if no_reconnect:
                print(f"[tarkh-bridge] ERROR: {e}", file=sys.stderr)
                return 1
            print(f"[tarkh-bridge] {e} — retrying in 3s...", flush=True)
            time.sleep(3.0)


def run_pi_launcher(
    *,
    phone_port: int,
    local_port: int,
    pi_agent_dir: str = "~/.pi/agent",
    extra_pi_args: list[str] | None = None,
) -> int:
    """1-command Pi launcher with automatic self-healing USB-C proxy & auto-pairing."""
    import shutil

    pi_bin = shutil.which("pi")
    if not pi_bin:
        print(
            "[tarkh-bridge] ERROR: 'pi' CLI not found in PATH.\n"
            "  Install once with: npm install -g @earendil-works/pi-coding-agent",
            file=sys.stderr,
        )
        return 1

    # Clear any stale one-shot adb forward on local_port so AutoHealingUsbProxy can bind cleanly
    subprocess.run(
        ["adb", "forward", "--remove", f"tcp:{local_port}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )

    proxy: AutoHealingUsbProxy | None = None
    code, _ = _probe_http(f"http://127.0.0.1:{local_port}/health", timeout=0.8)
    if code not in (200, 401):
        proxy = AutoHealingUsbProxy(phone_port, local_port, "127.0.0.1", quiet=True)
        try:
            proxy.start()
        except OSError:
            proxy = None
        else:
            # Give watchdog up to 2.5s to bring up ADB forward and verify /health
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline:
                c, _ = _probe_http(f"http://127.0.0.1:{local_port}/health", timeout=0.8)
                if c in (200, 401):
                    break
                time.sleep(0.2)

    # Check if Pi is already paired with tarkh-phone; if not, trigger 1-tap/QR pairing seamlessly
    models_path = os.path.join(os.path.expanduser(pi_agent_dir), "models.json")
    has_provider = False
    if os.path.isfile(models_path):
        try:
            with open(models_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            has_provider = isinstance(cfg.get("providers", {}).get("tarkh-phone"), dict)
        except Exception:
            has_provider = False

    if not has_provider:
        print("[tarkh-bridge] First run: pairing Pi with your Tarkh phone...", flush=True)
        host_tag = socket.gethostname().split(".")[0] or "PC"
        rc = run_pair_command(
            use_usb=(proxy is None),
            phone_port=phone_port,
            local_port=local_port,
            mode="pi",
            client_name=f"Pi ({host_tag})",
            opencode_config="~/.config/opencode/opencode.json",
            pi_agent_dir=pi_agent_dir,
        )
        if rc != 0:
            if proxy is not None:
                proxy.stop()
            return rc

    c, _ = _probe_http(f"http://127.0.0.1:{local_port}/health", timeout=1.5)
    if c in (200, 401):
        print(f"[tarkh-bridge] USB-C auto-healing proxy ready on http://127.0.0.1:{local_port} — launching Pi...", flush=True)
    else:
        print(
            f"[tarkh-bridge] USB-C auto-healing proxy listening on http://127.0.0.1:{local_port} "
            "(waiting for phone/model — it will auto-connect as soon as Tarkh is ready).",
            flush=True,
        )

    cmd = [pi_bin, "--offline", *(extra_pi_args or [])]
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 130
    finally:
        if proxy is not None:
            proxy.stop()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Tarkh Compute Bridge (Bluetooth Classic SPP + Cross-Platform Serial + USB-C + Wi-Fi LAN Discovery)"
    )
    ap.add_argument("--usb", action="store_true", help="Auto-reconnecting USB-C ADB forward watchdog (or combine with --pi / --pair-pi / --pair-opencode)")
    ap.add_argument(
        "--pi",
        action="store_true",
        help="1-command Pi coding launcher: starts auto-healing USB-C proxy, auto-pairs if needed, and runs `pi --offline`",
    )
    ap.add_argument("--phone-port", type=int, default=8080, help="Phone proxy port for --usb (default: 8080)")
    ap.add_argument(
        "--pair-pi",
        action="store_true",
        help="1-tap pair with Tarkh phone and automatically configure ~/.pi/agent/models.json + settings.json (fastest <1K-token CLI)",
    )
    ap.add_argument(
        "--pair-opencode",
        action="store_true",
        help="1-tap pair with Tarkh phone and automatically configure ~/.config/opencode/opencode.json",
    )
    ap.add_argument(
        "--pair-env",
        action="store_true",
        help="1-tap pair with Tarkh phone and print shell OPENAI_BASE_URL / OPENAI_API_KEY exports",
    )
    ap.add_argument(
        "--client-name",
        default=None,
        help="Custom client display name shown on phone pairing prompt (default: Pi / OpenCode (<hostname>))",
    )
    ap.add_argument(
        "--pi-agent-dir",
        default="~/.pi/agent",
        help="Target Pi agent config directory for --pair-pi (default: ~/.pi/agent)",
    )
    ap.add_argument(
        "--opencode-config",
        default="~/.config/opencode/opencode.json",
        help="Target OpenCode config path for --pair-opencode (default: ~/.config/opencode/opencode.json)",
    )
    ap.add_argument("--bt", metavar="MAC|auto", help="Linux Bluetooth Classic SPP via BlueZ 5 D-Bus ('auto' or MAC)")
    ap.add_argument(
        "--serial",
        metavar="COMx|/dev/cu.*|auto",
        help="Cross-platform Bluetooth SPP serial port (Windows COMx, macOS /dev/cu.*, Linux /dev/rfcomm*, or 'auto')",
    )
    ap.add_argument("--wifi-discover", action="store_true", help="Discover opt-in Wi-Fi LAN Tarkh hosts via mDNS")
    ap.add_argument("--channel", type=int, default=None, help="Explicit Linux RFCOMM channel (optional)")
    ap.add_argument("--host", default="127.0.0.1", help="Local bind host for Web UI & OpenAI API (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Local bind port for Web UI & OpenAI API (default: 8080)")
    ap.add_argument("--no-reconnect", action="store_true", help="Do not auto-reconnect if Bluetooth link drops")
    ap.add_argument("--self-test", action="store_true", help="Run loopback TKBT + keepalive + mDNS self-test")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()

    if args.pi:
        return run_pi_launcher(
            phone_port=args.phone_port,
            local_port=args.port,
            pi_agent_dir=args.pi_agent_dir,
        )

    if args.pair_pi or args.pair_opencode or args.pair_env:
        host_tag = socket.gethostname().split(".")[0] or "PC"
        if args.pair_pi:
            mode = "pi"
            default_name = f"Pi ({host_tag})"
        elif args.pair_opencode:
            mode = "opencode"
            default_name = f"OpenCode ({host_tag})"
        else:
            mode = "env"
            default_name = f"Tarkh CLI ({host_tag})"
        return run_pair_command(
            use_usb=args.usb,
            phone_port=args.phone_port,
            local_port=args.port,
            mode=mode,
            client_name=(args.client_name or default_name).strip(),
            opencode_config=args.opencode_config,
            pi_agent_dir=args.pi_agent_dir,
        )

    if args.wifi_discover:
        peers = discover_wifi_peers(timeout=3.0)
        if not peers:
            print("No Tarkh Wi-Fi LAN servers found on this router/box.")
            print("Tip: Enable Models -> Share -> Wi-Fi LAN (opt-in) on your Tarkh phone first.")
            return 0
        for p in peers:
            model_note = f"  [model: {p['model']}]" if p["model"] else ""
            print(f"Found {p['name']}{model_note}")
            print(f"  Web UI     : {p['web_url']}")
            print(f"  OpenAI API : {p['api_url']}")
        return 0

    if args.usb:
        return run_usb_watchdog(args.phone_port, args.port, args.host)

    if args.serial:
        return _serve_mux_loop(
            lambda: (*connect_serial(args.serial), "Bluetooth Serial SPP"),
            f"Bluetooth Serial SPP ({args.serial})",
            args.host,
            args.port,
            args.no_reconnect,
        )

    if args.bt:
        return _serve_mux_loop(
            lambda: connect_bluetooth(args.bt, args.channel),
            f"Bluetooth Classic SPP ({args.bt})",
            args.host,
            args.port,
            args.no_reconnect,
        )

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
