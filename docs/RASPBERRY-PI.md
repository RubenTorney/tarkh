# Running Tarkh (`quanta_core`) on Raspberry Pi (Pi 5 & Pi 4 — Linux ARM64)

**Tarkh**’s zero-dependency C++20 + ARM64 NEON (`vdotq_s32`) engine (`quanta_core`) uses **zero `i8mm` instructions** and compiles natively at full speed on **Raspberry Pi 5 (BCM2712 Cortex-A76, ARMv8.2-A + DotProd + FP16)** — with Linux HugePages (`MADV_HUGEPAGE`), `--mlock`, and **Two-Stage Hot-16k `lm_head`** enabled out of the box!

## Quick Start on Raspberry Pi 5 (8 GB or 16 GB)

```bash
git clone https://github.com/RubenTorney/tarkh.git
cd tarkh

# 1. Compile natively for Cortex-A76 (armv8.2-a+dotprod+fp16)
chmod +x bin/build-linux-arm64.sh
./bin/build-linux-arm64.sh

# 2. Auto-calibrate your Raspberry Pi's LPDDR4X bandwidth & threads
./quanta_core_arm64 --calibrate

# 3. Download our mobile & edge GGUF models + Hot-16k shortlist from Hugging Face
#    https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile

# 4. Launch OpenAI-compatible server with Hot-16k lm_head, --mlock (on 16 GB Pi 5), and paged KV up to 128k!
./quanta_core_arm64 --server --host 127.0.0.1 --port 8080 \
  --model Inkling-2-Mini-Tarkh-Apex-Speed-K6.gguf \
  --no-spec --hot-head tarkh-hot16k-inkling2.q4_0.bin --hot-head-tau 1.5 \
  --mlock --threads 4 --ctx 131072 --kv-ram-hot 8192 --kv-spill-dir /tmp/kvspill
```

## Hardware Notes

- **Raspberry Pi 5 (8 GB RAM)**: Uses `mmap` demand-paging + lazy paged `Q8_0` KV (`--kv-ram-hot 4096` recommended on 8 GB Pi, spilling cold pages cleanly to NVMe HAT / USB3 SSD via `--kv-spill-dir`, omit `--mlock`).
- **Raspberry Pi 5 (16 GB RAM)**: Entire `6.39–7.23 GiB` model + full `128k` KV cache (`2.2 GiB`) stay **100% resident in LPDDR4X RAM** via `--mlock` + Linux `MADV_HUGEPAGE` with **zero page faults (`majflt = 0`)**!
- **Two-Stage Hot-16k `lm_head`**: Passing `--hot-head <eagle.bin> --hot-head-tau 1.5` cuts vocabulary projection latency by **3×–5.5×** while saving **228 MiB RAM** (100% lossless output).
- **Raspberry Pi 4 (Cortex-A72, no `dotprod`)**: Compiles cleanly via `./bin/build-linux-arm64.sh` using the portable fallback path (`-march=native`), though Pi 5's `vdotq_s32` + faster LPDDR4X is dramatically faster.
- **Zero Vulkan required**: On Linux ARM64 without Vulkan headers, `AdrenoVk` compiles out cleanly to CPU-only mode with zero dependencies.
