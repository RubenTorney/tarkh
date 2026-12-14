#!/usr/bin/env python3
"""Stamp official Tarkh monochrome icons & display branding into Flutter iOS & macOS scaffolds.

Designed for zero-dependency execution on macOS CI runners (via built-in `sips`),
with automatic Pillow / ImageMagick fallback on Linux so `--self-test` runs in Fast Linux CI.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile

IOS_APPICON_SPECS = [
    ("20x20", "iphone", "2x", 40, "Icon-App-20x20@2x.png"),
    ("20x20", "iphone", "3x", 60, "Icon-App-20x20@3x.png"),
    ("29x29", "iphone", "1x", 29, "Icon-App-29x29@1x.png"),
    ("29x29", "iphone", "2x", 58, "Icon-App-29x29@2x.png"),
    ("29x29", "iphone", "3x", 87, "Icon-App-29x29@3x.png"),
    ("40x40", "iphone", "2x", 80, "Icon-App-40x40@2x.png"),
    ("40x40", "iphone", "3x", 120, "Icon-App-40x40@3x.png"),
    ("60x60", "iphone", "2x", 120, "Icon-App-60x60@2x.png"),
    ("60x60", "iphone", "3x", 180, "Icon-App-60x60@3x.png"),
    ("20x20", "ipad", "1x", 20, "Icon-App-20x20@1x.png"),
    ("20x20", "ipad", "2x", 40, "Icon-App-20x20@2x.png"),
    ("29x29", "ipad", "1x", 29, "Icon-App-29x29@1x.png"),
    ("29x29", "ipad", "2x", 58, "Icon-App-29x29@2x.png"),
    ("40x40", "ipad", "1x", 40, "Icon-App-40x40@1x.png"),
    ("40x40", "ipad", "2x", 80, "Icon-App-40x40@2x.png"),
    ("76x76", "ipad", "1x", 76, "Icon-App-76x76@1x.png"),
    ("76x76", "ipad", "2x", 152, "Icon-App-76x76@2x.png"),
    ("83.5x83.5", "ipad", "2x", 167, "Icon-App-83.5x83.5@2x.png"),
    ("1024x1024", "ios-marketing", "1x", 1024, "Icon-App-1024x1024@1x.png"),
]

MACOS_APPICON_SPECS = [
    ("16x16", "1x", 16, "app_icon_16.png"),
    ("16x16", "2x", 32, "app_icon_32.png"),
    ("32x32", "1x", 32, "app_icon_32.png"),
    ("32x32", "2x", 64, "app_icon_64.png"),
    ("128x128", "1x", 128, "app_icon_128.png"),
    ("128x128", "2x", 256, "app_icon_256.png"),
    ("256x256", "1x", 256, "app_icon_256.png"),
    ("256x256", "2x", 512, "app_icon_512.png"),
    ("512x512", "1x", 512, "app_icon_512.png"),
    ("512x512", "2x", 1024, "app_icon_1024.png"),
]

IOS_LAUNCH_SPECS = [
    ("1x", 144, "LaunchImage.png"),
    ("2x", 288, "LaunchImage@2x.png"),
    ("3x", 432, "LaunchImage@3x.png"),
]


def read_png_ihdr(path: pathlib.Path) -> tuple[int, int, int]:
    """Return (width, height, color_type) from a PNG IHDR chunk using stdlib only."""
    data = path.read_bytes()
    if len(data) < 26 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError(f"Not a valid PNG file: {path}")
    width, height, _bit_depth, color_type = struct.unpack(">IIBB", data[16:26])
    return width, height, color_type


def resize_png(src: pathlib.Path, dst: pathlib.Path, px: int, opaque_rgb: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_w, src_h, src_ct = read_png_ihdr(src)
    if src_w == px and src_h == px and (not opaque_rgb or src_ct == 2):
        shutil.copyfile(src, dst)
        return

    if shutil.which("sips"):
        cmd = ["sips", "-z", str(px), str(px), "-s", "format", "png", str(src), "--out", str(dst)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return

    try:
        from PIL import Image  # type: ignore

        with Image.open(src) as im:
            im_r = im.resize((px, px), Image.Resampling.LANCZOS)
            if opaque_rgb:
                if im_r.mode != "RGB":
                    bg = Image.new("RGB", (px, px), (14, 14, 17))
                    if im_r.mode == "RGBA":
                        bg.paste(im_r, mask=im_r.split()[3])
                    else:
                        bg.paste(im_r)
                    im_r = bg
            im_r.save(dst, "PNG", optimize=True)
        return
    except ImportError:
        pass

    for tool in ("magick", "convert"):
        if shutil.which(tool):
            cmd = [tool, str(src), "-resize", f"{px}x{px}!"]
            if opaque_rgb:
                cmd += ["-background", "#0E0E11", "-alpha", "remove", "-alpha", "off", "PNG24:" + str(dst)]
            else:
                cmd += [str(dst)]
            subprocess.run(cmd, check=True)
            return

    raise RuntimeError("No image resizer available (expected macOS sips, Python Pillow, or ImageMagick).")


def stamp_ios_icons(quanta_app: pathlib.Path, ios_master: pathlib.Path, macos_master: pathlib.Path) -> int:
    appicon_dir = quanta_app / "ios" / "Runner" / "Assets.xcassets" / "AppIcon.appiconset"
    appicon_dir.mkdir(parents=True, exist_ok=True)
    for old_png in appicon_dir.glob("*.png"):
        old_png.unlink()

    written: dict[str, int] = {}
    images_json = []
    for size_str, idiom, scale, px, filename in IOS_APPICON_SPECS:
        if filename not in written:
            out = appicon_dir / filename
            resize_png(ios_master, out, px, opaque_rgb=True)
            w, h, ct = read_png_ihdr(out)
            if (w, h) != (px, px):
                raise RuntimeError(f"iOS icon {filename} expected {px}x{px}, got {w}x{h}")
            if ct not in (2, 3):  # 2 = RGB opaque (Apple App Store compliant), 3 = indexed
                raise RuntimeError(f"iOS icon {filename} must be opaque RGB (color_type=2), got {ct}")
            written[filename] = px
        images_json.append({
            "size": size_str,
            "idiom": idiom,
            "filename": filename,
            "scale": scale,
        })

    (appicon_dir / "Contents.json").write_text(
        json.dumps({"images": images_json, "info": {"version": 1, "author": "tarkh"}}, indent=2) + "\n",
        encoding="utf-8",
    )

    launch_dir = quanta_app / "ios" / "Runner" / "Assets.xcassets" / "LaunchImage.imageset"
    launch_dir.mkdir(parents=True, exist_ok=True)
    for old_png in launch_dir.glob("*.png"):
        old_png.unlink()
    launch_images = []
    for scale, px, filename in IOS_LAUNCH_SPECS:
        out = launch_dir / filename
        resize_png(macos_master, out, px, opaque_rgb=False)
        w, h, _ = read_png_ihdr(out)
        if (w, h) != (px, px):
            raise RuntimeError(f"iOS launch image {filename} expected {px}x{px}, got {w}x{h}")
        launch_images.append({"idiom": "universal", "filename": filename, "scale": scale})
    (launch_dir / "Contents.json").write_text(
        json.dumps({"images": launch_images, "info": {"version": 1, "author": "tarkh"}}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Align iOS LaunchScreen background to Tarkh obsidian (#0E0E11) if generated by flutter create
    storyboard = quanta_app / "ios" / "Runner" / "Base.lproj" / "LaunchScreen.storyboard"
    if storyboard.exists():
        sb = storyboard.read_text(encoding="utf-8")
        sb_updated = re.sub(
            r'<color key="backgroundColor"[^>]*/>',
            '<color key="backgroundColor" red="0.05490196078" green="0.05490196078" blue="0.06666666667" alpha="1" colorSpace="custom" customColorSpace="sRGB"/>',
            sb,
        )
        storyboard.write_text(sb_updated, encoding="utf-8")

    return len(written) + len(IOS_LAUNCH_SPECS)


def stamp_macos_icons_and_branding(quanta_app: pathlib.Path, macos_master: pathlib.Path) -> int:
    appicon_dir = quanta_app / "macos" / "Runner" / "Assets.xcassets" / "AppIcon.appiconset"
    appicon_dir.mkdir(parents=True, exist_ok=True)
    for old_png in appicon_dir.glob("*.png"):
        old_png.unlink()

    written: dict[str, int] = {}
    images_json = []
    for size_str, scale, px, filename in MACOS_APPICON_SPECS:
        if filename not in written:
            out = appicon_dir / filename
            resize_png(macos_master, out, px, opaque_rgb=False)
            w, h, _ = read_png_ihdr(out)
            if (w, h) != (px, px):
                raise RuntimeError(f"macOS icon {filename} expected {px}x{px}, got {w}x{h}")
            written[filename] = px
        images_json.append({
            "size": size_str,
            "idiom": "mac",
            "filename": filename,
            "scale": scale,
        })

    (appicon_dir / "Contents.json").write_text(
        json.dumps({"images": images_json, "info": {"version": 1, "author": "tarkh"}}, indent=2) + "\n",
        encoding="utf-8",
    )

    xcconfig = quanta_app / "macos" / "Runner" / "Configs" / "AppInfo.xcconfig"
    if xcconfig.exists():
        txt = xcconfig.read_text(encoding="utf-8")
        txt = re.sub(r"^PRODUCT_NAME\s*=.*$", "PRODUCT_NAME = Tarkh", txt, flags=re.M)
        txt = re.sub(
            r"^PRODUCT_COPYRIGHT\s*=.*$",
            "PRODUCT_COPYRIGHT = Copyright © 2026 Ruben Torney. All rights reserved.",
            txt,
            flags=re.M,
        )
        xcconfig.write_text(txt, encoding="utf-8")

    return len(written)


def run_stamp(quanta_app: pathlib.Path) -> tuple[int, int]:
    ios_master = quanta_app / "apple" / "ios" / "tarkh_ios_icon_1024.png"
    macos_master = quanta_app / "apple" / "macos" / "tarkh_macos_icon_1024.png"
    if not ios_master.exists():
        raise FileNotFoundError(f"Missing iOS master icon: {ios_master}")
    if not macos_master.exists():
        raise FileNotFoundError(f"Missing macOS master icon: {macos_master}")

    iw, ih, ict = read_png_ihdr(ios_master)
    mw, mh, mct = read_png_ihdr(macos_master)
    if (iw, ih) != (1024, 1024) or ict != 2:
        raise RuntimeError(f"iOS master icon must be 1024x1024 opaque RGB (color_type=2), got {iw}x{ih} ct={ict}")
    if (mw, mh) != (1024, 1024) or mct != 6:
        raise RuntimeError(f"macOS master icon must be 1024x1024 RGBA (color_type=6), got {mw}x{mh} ct={mct}")

    ios_n = stamp_ios_icons(quanta_app, ios_master, macos_master)
    mac_n = stamp_macos_icons_and_branding(quanta_app, macos_master)
    return ios_n, mac_n


def run_self_test(repo_root: pathlib.Path) -> None:
    src_app = repo_root / "quanta_app"
    with tempfile.TemporaryDirectory(prefix="tarkh-apple-icons-test-") as td:
        fake_app = pathlib.Path(td) / "quanta_app"
        shutil.copytree(src_app / "apple", fake_app / "apple")
        (fake_app / "ios" / "Runner" / "Base.lproj").mkdir(parents=True)
        (fake_app / "ios" / "Runner" / "Base.lproj" / "LaunchScreen.storyboard").write_text(
            '<color key="backgroundColor" red="1" green="1" blue="1" alpha="1" colorSpace="custom" customColorSpace="sRGB"/>\n',
            encoding="utf-8",
        )
        (fake_app / "macos" / "Runner" / "Configs").mkdir(parents=True)
        (fake_app / "macos" / "Runner" / "Configs" / "AppInfo.xcconfig").write_text(
            "PRODUCT_NAME = quanta_app\nPRODUCT_COPYRIGHT = Copyright © 2026 example.\n",
            encoding="utf-8",
        )
        ios_n, mac_n = run_stamp(fake_app)
        expected_ios = len({s[4] for s in IOS_APPICON_SPECS}) + len(IOS_LAUNCH_SPECS)
        expected_mac = len({s[3] for s in MACOS_APPICON_SPECS})
        assert ios_n == expected_ios, f"Expected {expected_ios} iOS icon+launch files, got {ios_n}"
        assert mac_n == expected_mac, f"Expected {expected_mac} macOS icon files, got {mac_n}"
        xcconfig = (fake_app / "macos" / "Runner" / "Configs" / "AppInfo.xcconfig").read_text(encoding="utf-8")
        assert "PRODUCT_NAME = Tarkh" in xcconfig
        assert "Ruben Torney" in xcconfig
        sb = (fake_app / "ios" / "Runner" / "Base.lproj" / "LaunchScreen.storyboard").read_text(encoding="utf-8")
        assert 'red="0.05490196078"' in sb
        ios_contents = json.loads(
            (fake_app / "ios" / "Runner" / "Assets.xcassets" / "AppIcon.appiconset" / "Contents.json").read_text(encoding="utf-8")
        )
        assert len(ios_contents["images"]) == len(IOS_APPICON_SPECS)
        mac_contents = json.loads(
            (fake_app / "macos" / "Runner" / "Assets.xcassets" / "AppIcon.appiconset" / "Contents.json").read_text(encoding="utf-8")
        )
        assert len(mac_contents["images"]) == len(MACOS_APPICON_SPECS)
    print(f"PASS: stamp_apple_icons self-test verified ({ios_n} iOS assets + {mac_n} macOS icons + Tarkh display branding)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stamp official Tarkh monochrome icons into iOS & macOS Flutter scaffolds.")
    parser.add_argument("--quanta-app", type=pathlib.Path, default=None, help="Path to quanta_app directory")
    parser.add_argument("--self-test", action="store_true", help="Run isolated verification self-test")
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    if args.self_test:
        run_self_test(repo_root)
        return 0

    quanta_app = (args.quanta_app or (repo_root / "quanta_app")).resolve()
    ios_n, mac_n = run_stamp(quanta_app)
    print(f"PASS: Stamped official Tarkh icons ({ios_n} iOS AppIcon/Launch assets + {mac_n} macOS AppIcon assets, PRODUCT_NAME=Tarkh)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
