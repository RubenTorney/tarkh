#!/usr/bin/env python3
"""Losslessly re-compress an Android APK using Zopfli (pigz -11) DEFLATE,
preserving STORED (uncompressed) entries (resources.arsc, *.tflite, etc.),
then run zipalign -p 4 and apksigner sign + verify.
"""
import os, sys, struct, zlib, zipfile, shutil, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor

def find_build_tool(name):
    sdk = os.environ.get("ANDROID_SDK_ROOT") or os.environ.get("ANDROID_HOME") or os.path.expanduser("~/Android/Sdk")
    bt_dir = os.path.join(sdk, "build-tools")
    if os.path.isdir(bt_dir):
        versions = sorted(os.listdir(bt_dir), reverse=True)
        for v in versions:
            cand = os.path.join(bt_dir, v, name)
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
    return shutil.which(name)

def zopfli_deflate_raw(data: bytes) -> bytes:
    if len(data) < 64:
        co = zlib.compressobj(9, zlib.DEFLATED, -15)
        return co.compress(data) + co.flush()
    # pigz -11 -z produces Zlib stream (2-byte header + raw DEFLATE + 4-byte Adler32)
    p = subprocess.run(["pigz", "-11", "-z", "-c"], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    zstream = p.stdout
    raw = zstream[2:-4]
    # Verify round-trip integrity!
    if zlib.decompress(raw, -15) != data:
        raise RuntimeError("Zopfli raw deflate verification failed!")
    return raw

def write_recompressed_apk(src_apk: str, dst_raw_apk: str):
    entries = []
    with zipfile.ZipFile(src_apk, "r") as zin:
        for info in zin.infolist():
            # Strip old v1 META-INF signature files; apksigner re-signs cleanly.
            if info.filename.startswith("META-INF/") and (
                info.filename.endswith(".SF")
                or info.filename.endswith(".RSA")
                or info.filename.endswith(".DSA")
                or info.filename.endswith(".EC")
                or info.filename == "META-INF/MANIFEST.MF"
            ):
                continue
            data = zin.read(info.filename)
            entries.append((info, data))

    def compress_one(item):
        info, data = item
        if info.compress_type == zipfile.ZIP_STORED or len(data) == 0:
            return (info, data, data, zipfile.ZIP_STORED)
        raw = zopfli_deflate_raw(data)
        if len(raw) >= len(data):
            return (info, data, data, zipfile.ZIP_STORED)
        return (info, data, raw, zipfile.ZIP_DEFLATED)

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        results = list(ex.map(compress_one, entries))

    # Build clean standard ZIP directly with exact raw DEFLATE bytes
    with open(dst_raw_apk, "wb") as out:
        central = []
        for info, orig_data, comp_data, ctype in results:
            fname = info.filename.encode("utf-8")
            crc = zlib.crc32(orig_data) & 0xFFFFFFFF
            local_off = out.tell()
            dos_time = (info.date_time[3] << 11) | (info.date_time[4] << 5) | (info.date_time[5] // 2)
            dos_date = ((max(1980, info.date_time[0]) - 1980) << 9) | (info.date_time[1] << 5) | info.date_time[2]
            flags = 0x0800  # UTF-8
            local_hdr = struct.pack(
                "<4sHHHHHIIIHH",
                b"PK\x03\x04", 20, flags, ctype, dos_time, dos_date,
                crc, len(comp_data), len(orig_data), len(fname), 0,
            )
            out.write(local_hdr)
            out.write(fname)
            out.write(comp_data)
            cd_hdr = struct.pack(
                "<4sHHHHHHIIIHHHHHII",
                b"PK\x01\x02", 20, 20, flags, ctype, dos_time, dos_date,
                crc, len(comp_data), len(orig_data), len(fname), 0, 0,
                0, 0, info.external_attr, local_off,
            )
            central.append(cd_hdr + fname)
        cd_off = out.tell()
        cd_blob = b"".join(central)
        out.write(cd_blob)
        eocd = struct.pack(
            "<4sHHHHIIH",
            b"PK\x05\x06", 0, 0, len(central), len(central),
            len(cd_blob), cd_off, 0,
        )
        out.write(eocd)

def main():
    if len(sys.argv) < 2:
        print("Usage: compress-apk.py <apk_path> [out_apk_path]")
        sys.exit(1)
    src = os.path.abspath(sys.argv[1])
    dst = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else src
    zipalign = find_build_tool("zipalign")
    apksigner = find_build_tool("apksigner")
    if not zipalign or not apksigner:
        raise RuntimeError(f"Missing Android build-tools: zipalign={zipalign} apksigner={apksigner}")
    keystore = os.environ.get("TARKH_KEYSTORE", os.path.expanduser("~/.android/debug.keystore"))
    ks_pass = os.environ.get("TARKH_KS_PASS", "pass:android")
    key_alias = os.environ.get("TARKH_KEY_ALIAS", "androiddebugkey")
    key_pass = os.environ.get("TARKH_KEY_PASS", "pass:android")

    orig_sz = os.path.getsize(src)
    with tempfile.TemporaryDirectory() as td:
        raw_apk = os.path.join(td, "zopfli.apk")
        aligned_apk = os.path.join(td, "aligned.apk")
        signed_apk = os.path.join(td, "signed.apk")
        write_recompressed_apk(src, raw_apk)
        subprocess.run([zipalign, "-f", "-p", "4", raw_apk, aligned_apk], check=True)
        subprocess.run([
            apksigner, "sign",
            "--ks", keystore,
            "--ks-pass", ks_pass,
            "--ks-key-alias", key_alias,
            "--key-pass", key_pass,
            "--out", signed_apk,
            aligned_apk,
        ], check=True)
        subprocess.run([apksigner, "verify", "--verbose", signed_apk], check=True, stdout=subprocess.DEVNULL)
        shutil.move(signed_apk, dst)
    new_sz = os.path.getsize(dst)
    print(f"APK Zopfli+zipalign+apksigner OK: {orig_sz/1e6:.2f} MB -> {new_sz/1e6:.2f} MB ({(new_sz-orig_sz)/1e6:+.2f} MB, {100*(orig_sz-new_sz)/orig_sz:.1f}% saved)")

if __name__ == "__main__":
    main()
