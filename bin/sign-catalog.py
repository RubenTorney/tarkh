#!/usr/bin/env python3
"""Sign and verify Tarkh zero-backend Ed25519 dynamic model catalog (Schema v2).

Private key stays strictly machine-local at ~/.config/tarkh/catalog_ed25519.key
(NEVER commit private keys into git!).

Usage:
  ./bin/sign-catalog.py                # signs catalog/tarkh-catalog-v2.json -> .sig
  ./bin/sign-catalog.py --verify       # verifies catalog/tarkh-catalog-v2.json + .sig against .pub
  ./bin/sign-catalog.py --catalog PATH --sig PATH --pub PATH --key PATH
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

ALLOWED_URL_PREFIXES = (
    "https://huggingface.co/RTorney/",
    "https://huggingface.co/Qwen/",
    "https://huggingface.co/unsloth/",
    "https://huggingface.co/bartowski/",
    "https://huggingface.co/OpenBMB/",
)


def is_allowed_url(url: str) -> bool:
    if not isinstance(url, str) or not url:
        return False
    if ".." in url or "\\" in url:
        return False
    if not any(url.startswith(prefix) for prefix in ALLOWED_URL_PREFIXES):
        return False
    parsed = urlparse(url)
    return parsed.scheme == "https" and parsed.netloc == "huggingface.co"


def validate_catalog_bytes(raw: bytes) -> dict:
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid UTF-8 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Catalog root must be a JSON object")
    if data.get("schemaVersion") != 2:
        raise ValueError(f"Expected schemaVersion == 2, got {data.get('schemaVersion')!r}")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("Catalog 'models' must be a non-empty list")
    seen_ids: set[str] = set()
    for idx, m in enumerate(models):
        if not isinstance(m, dict):
            raise ValueError(f"models[{idx}] must be an object")
        mid = m.get("id", "")
        if not mid or mid in seen_ids:
            raise ValueError(f"Duplicate or empty model id at index {idx}: {mid!r}")
        seen_ids.add(mid)
        url = m.get("downloadUrl", "")
        if not is_allowed_url(url):
            raise ValueError(f"Disallowed downloadUrl for {mid}: {url!r}")
        for comp in m.get("companions") or []:
            curl = comp.get("downloadUrl", "")
            if not is_allowed_url(curl):
                raise ValueError(f"Disallowed companion URL for {mid}: {curl!r}")
        opt_vis = m.get("optionalVisionCompanion")
        if isinstance(opt_vis, dict):
            vurl = opt_vis.get("downloadUrl", "")
            if not is_allowed_url(vurl):
                raise ValueError(f"Disallowed optionalVisionCompanion URL for {mid}: {vurl!r}")
    return data


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Sign or verify Tarkh catalog v2 (Ed25519)")
    parser.add_argument("--catalog", type=Path, default=repo / "catalog" / "tarkh-catalog-v2.json")
    parser.add_argument("--sig", type=Path, default=repo / "catalog" / "tarkh-catalog-v2.sig")
    parser.add_argument("--pub", type=Path, default=repo / "catalog" / "tarkh-catalog-v2.pub")
    parser.add_argument(
        "--key",
        type=Path,
        default=Path.home() / ".config" / "tarkh" / "catalog_ed25519.key",
    )
    parser.add_argument("--verify", action="store_true", help="Verify signature instead of signing")
    args = parser.parse_args()

    raw = args.catalog.read_bytes()
    data = validate_catalog_bytes(raw)

    if args.verify:
        pub_hex = args.pub.read_text(encoding="utf-8").strip()
        sig_hex = args.sig.read_text(encoding="utf-8").strip()
        pub_bytes = bytes.fromhex(pub_hex)
        sig_bytes = bytes.fromhex(sig_hex)
        if len(pub_bytes) != 32:
            print(f"ERROR: public key must be 32 bytes, got {len(pub_bytes)}", file=sys.stderr)
            return 1
        if len(sig_bytes) != 64:
            print(f"ERROR: signature must be 64 bytes, got {len(sig_bytes)}", file=sys.stderr)
            return 1
        pub = Ed25519PublicKey.from_public_bytes(pub_bytes)
        try:
            pub.verify(sig_bytes, raw)
        except InvalidSignature:
            print("FAIL: Ed25519 signature verification failed!", file=sys.stderr)
            return 1
        print(
            f"OK: verified {args.catalog.name} ({len(raw)} bytes, {len(data['models'])} models) "
            f"against {pub_hex[:16]}..."
        )
        return 0

    if not args.key.exists():
        print(f"ERROR: private key not found at {args.key}", file=sys.stderr)
        return 1
    priv = serialization.load_pem_private_key(args.key.read_bytes(), password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        print("ERROR: key is not an Ed25519 private key", file=sys.stderr)
        return 1
    sig = priv.sign(raw)
    sig_hex = sig.hex()
    args.sig.write_text(sig_hex + "\n", encoding="utf-8")

    # Sanity-check exported pubkey matches signing key
    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    pub_hex = pub_raw.hex()
    if args.pub.exists():
        existing = args.pub.read_text(encoding="utf-8").strip().lower()
        if existing != pub_hex:
            print(
                f"ERROR: {args.pub} ({existing}) does not match private key pubkey ({pub_hex})!",
                file=sys.stderr,
            )
            return 1
    else:
        args.pub.write_text(pub_hex + "\n", encoding="utf-8")

    print(
        f"SIGNED: {args.catalog.name} ({len(raw)} bytes, {len(data['models'])} models) -> "
        f"{args.sig.name} (sig={sig_hex[:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
