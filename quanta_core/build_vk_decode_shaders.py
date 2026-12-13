#!/usr/bin/env python3
import glob, os, re, shutil, subprocess, struct

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NDK = os.environ.get("ANDROID_NDK_HOME", "")
GLSLC = shutil.which("glslc") or (f"{NDK}/shader-tools/linux-x86_64/glslc" if NDK else "glslc")
SPIRV_VAL = shutil.which("spirv-val") or (f"{NDK}/shader-tools/linux-x86_64/spirv-val" if NDK else "spirv-val")
SDIR = os.path.join(SCRIPT_DIR, "shaders")
OUT_H = os.path.join(SCRIPT_DIR, "qwen4_vk_decode_spv.h")

# (src_stem, spv_stem, c_symbol, extra_defines)
# Compile-time -D variants => ZERO OpSpecConstantOp (100% Adreno 750 safe!)
SHADERS = [
    ("vk_tvq2_gemv",          "vk_tvq2_gemv",                 "kSpvVkTvq2Gemv",               ["-DMAX_B=8", "-DK512=0", "-DWAVE64=0"]),
    ("vk_tvq2_gemv",          "vk_tvq2_gemv_b1",              "kSpvVkTvq2GemvB1",             ["-DMAX_B=1", "-DK512=0", "-DWAVE64=0"]),
    ("vk_tvq2_gemv",          "vk_tvq2_gemv_b5",              "kSpvVkTvq2GemvB5",             ["-DMAX_B=5", "-DK512=0", "-DWAVE64=0"]),
    ("vk_tvq2_gemv",          "vk_tvq2_gemv_w64",             "kSpvVkTvq2GemvW64",            ["-DMAX_B=8", "-DK512=0", "-DWAVE64=1"]),
    ("vk_tvq2_gemv",          "vk_tvq2_gemv_b1_w64",          "kSpvVkTvq2GemvB1W64",          ["-DMAX_B=1", "-DK512=0", "-DWAVE64=1"]),
    ("vk_tvq2_gemv",          "vk_tvq2_gemv_b5_w64",          "kSpvVkTvq2GemvB5W64",          ["-DMAX_B=5", "-DK512=0", "-DWAVE64=1"]),
    ("vk_tvq2_gemv",          "vk_tvq2_gemv_k512_b1",         "kSpvVkTvq2GemvK512B1",         ["-DMAX_B=1", "-DK512=1"]),
    ("vk_tvq2_gemv",          "vk_tvq2_gemv_k512_b5",         "kSpvVkTvq2GemvK512B5",         ["-DMAX_B=5", "-DK512=1"]),
    ("vk_tvq2_gemv",          "vk_tvq2_gemv_k512_b8",         "kSpvVkTvq2GemvK512B8",         ["-DMAX_B=8", "-DK512=1"]),

    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv",               "kSpvVkTvq2p5Gemv",             ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv_b1",            "kSpvVkTvq2p5GemvB1",           ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv_b5",            "kSpvVkTvq2p5GemvB5",           ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv_w64",           "kSpvVkTvq2p5GemvW64",          ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv_b1_w64",        "kSpvVkTvq2p5GemvB1W64",        ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv_b5_w64",        "kSpvVkTvq2p5GemvB5W64",        ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv_k512_b1",       "kSpvVkTvq2p5GemvK512B1",       ["-DMAX_B=1", "-DK512=1", "-DK256=0"]),
    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv_k512_b5",       "kSpvVkTvq2p5GemvK512B5",       ["-DMAX_B=5", "-DK512=1", "-DK256=0"]),
    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv_k512_b8",       "kSpvVkTvq2p5GemvK512B8",       ["-DMAX_B=8", "-DK512=1", "-DK256=0"]),
    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv_k256_b1",       "kSpvVkTvq2p5GemvK256B1",       ["-DMAX_B=1", "-DK512=0", "-DK256=1"]),
    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv_k256_b5",       "kSpvVkTvq2p5GemvK256B5",       ["-DMAX_B=5", "-DK512=0", "-DK256=1"]),
    ("vk_tvq2p5_gemv",        "vk_tvq2p5_gemv_k256_b8",       "kSpvVkTvq2p5GemvK256B8",       ["-DMAX_B=8", "-DK512=0", "-DK256=1"]),

    ("vk_tvq3_gemv",          "vk_tvq3_gemv",                 "kSpvVkTvq3Gemv",               ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq3_gemv",          "vk_tvq3_gemv_b1",              "kSpvVkTvq3GemvB1",             ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq3_gemv",          "vk_tvq3_gemv_b5",              "kSpvVkTvq3GemvB5",             ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq3_gemv",          "vk_tvq3_gemv_w64",             "kSpvVkTvq3GemvW64",            ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq3_gemv",          "vk_tvq3_gemv_b1_w64",          "kSpvVkTvq3GemvB1W64",          ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq3_gemv",          "vk_tvq3_gemv_b5_w64",          "kSpvVkTvq3GemvB5W64",          ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq3_gemv",          "vk_tvq3_gemv_k512_b1",         "kSpvVkTvq3GemvK512B1",         ["-DMAX_B=1", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq3_gemv",          "vk_tvq3_gemv_k512_b5",         "kSpvVkTvq3GemvK512B5",         ["-DMAX_B=5", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq3_gemv",          "vk_tvq3_gemv_k512_b8",         "kSpvVkTvq3GemvK512B8",         ["-DMAX_B=8", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq3_gemv",          "vk_tvq3_gemv_k256_b1",         "kSpvVkTvq3GemvK256B1",         ["-DMAX_B=1", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_tvq3_gemv",          "vk_tvq3_gemv_k256_b5",         "kSpvVkTvq3GemvK256B5",         ["-DMAX_B=5", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_tvq3_gemv",          "vk_tvq3_gemv_k256_b8",         "kSpvVkTvq3GemvK256B8",         ["-DMAX_B=8", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),

    ("vk_tvq4_gemv",          "vk_tvq4_gemv",                 "kSpvVkTvq4Gemv",               ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq4_gemv",          "vk_tvq4_gemv_b1",              "kSpvVkTvq4GemvB1",             ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq4_gemv",          "vk_tvq4_gemv_b5",              "kSpvVkTvq4GemvB5",             ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq4_gemv",          "vk_tvq4_gemv_w64",             "kSpvVkTvq4GemvW64",            ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq4_gemv",          "vk_tvq4_gemv_b1_w64",          "kSpvVkTvq4GemvB1W64",          ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq4_gemv",          "vk_tvq4_gemv_b5_w64",          "kSpvVkTvq4GemvB5W64",          ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq4_gemv",          "vk_tvq4_gemv_k512_b1",         "kSpvVkTvq4GemvK512B1",         ["-DMAX_B=1", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq4_gemv",          "vk_tvq4_gemv_k512_b5",         "kSpvVkTvq4GemvK512B5",         ["-DMAX_B=5", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq4_gemv",          "vk_tvq4_gemv_k512_b8",         "kSpvVkTvq4GemvK512B8",         ["-DMAX_B=8", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq4_gemv",          "vk_tvq4_gemv_k256_b1",         "kSpvVkTvq4GemvK256B1",         ["-DMAX_B=1", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_tvq4_gemv",          "vk_tvq4_gemv_k256_b5",         "kSpvVkTvq4GemvK256B5",         ["-DMAX_B=5", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_tvq4_gemv",          "vk_tvq4_gemv_k256_b8",         "kSpvVkTvq4GemvK256B8",         ["-DMAX_B=8", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),

    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv",             "kSpvVkStvq24dGemv",            ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv_b1",          "kSpvVkStvq24dGemvB1",          ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv_b5",          "kSpvVkStvq24dGemvB5",          ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv_w64",         "kSpvVkStvq24dGemvW64",         ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv_b1_w64",      "kSpvVkStvq24dGemvB1W64",       ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv_b5_w64",      "kSpvVkStvq24dGemvB5W64",       ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv_k512_b1",     "kSpvVkStvq24dGemvK512B1",      ["-DMAX_B=1", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv_k512_b5",     "kSpvVkStvq24dGemvK512B5",      ["-DMAX_B=5", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv_k512_b8",     "kSpvVkStvq24dGemvK512B8",      ["-DMAX_B=8", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv_k256_b1",     "kSpvVkStvq24dGemvK256B1",      ["-DMAX_B=1", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv_k256_b5",     "kSpvVkStvq24dGemvK256B5",      ["-DMAX_B=5", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_stvq2_4d_gemv",      "vk_stvq2_4d_gemv_k256_b8",     "kSpvVkStvq24dGemvK256B8",      ["-DMAX_B=8", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),

    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv",           "kSpvVkStvq1754dGemv",          ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv_b1",        "kSpvVkStvq1754dGemvB1",        ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv_b5",        "kSpvVkStvq1754dGemvB5",        ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv_w64",       "kSpvVkStvq1754dGemvW64",       ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv_b1_w64",    "kSpvVkStvq1754dGemvB1W64",     ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv_b5_w64",    "kSpvVkStvq1754dGemvB5W64",     ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv_k512_b1",   "kSpvVkStvq1754dGemvK512B1",    ["-DMAX_B=1", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv_k512_b5",   "kSpvVkStvq1754dGemvK512B5",    ["-DMAX_B=5", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv_k512_b8",   "kSpvVkStvq1754dGemvK512B8",    ["-DMAX_B=8", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv_k256_b1",   "kSpvVkStvq1754dGemvK256B1",    ["-DMAX_B=1", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv_k256_b5",   "kSpvVkStvq1754dGemvK256B5",    ["-DMAX_B=5", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_stvq175_4d_gemv",    "vk_stvq175_4d_gemv_k256_b8",   "kSpvVkStvq1754dGemvK256B8",    ["-DMAX_B=8", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),

    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv",             "kSpvVkTvq154dGemv",            ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv_b1",          "kSpvVkTvq154dGemvB1",          ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv_b5",          "kSpvVkTvq154dGemvB5",          ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv_w64",         "kSpvVkTvq154dGemvW64",         ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv_b1_w64",      "kSpvVkTvq154dGemvB1W64",       ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv_b5_w64",      "kSpvVkTvq154dGemvB5W64",       ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv_k512_b1",     "kSpvVkTvq154dGemvK512B1",      ["-DMAX_B=1", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv_k512_b5",     "kSpvVkTvq154dGemvK512B5",      ["-DMAX_B=5", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv_k512_b8",     "kSpvVkTvq154dGemvK512B8",      ["-DMAX_B=8", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv_k256_b1",     "kSpvVkTvq154dGemvK256B1",      ["-DMAX_B=1", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv_k256_b5",     "kSpvVkTvq154dGemvK256B5",      ["-DMAX_B=5", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_tvq15_4d_gemv",      "vk_tvq15_4d_gemv_k256_b8",     "kSpvVkTvq154dGemvK256B8",      ["-DMAX_B=8", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),

    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv",             "kSpvVkTvq152dGemv",            ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv_b1",          "kSpvVkTvq152dGemvB1",          ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv_b5",          "kSpvVkTvq152dGemvB5",          ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv_w64",         "kSpvVkTvq152dGemvW64",         ["-DMAX_B=8", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv_b1_w64",      "kSpvVkTvq152dGemvB1W64",       ["-DMAX_B=1", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv_b5_w64",      "kSpvVkTvq152dGemvB5W64",       ["-DMAX_B=5", "-DK512=0", "-DK256=0", "-DWAVE64=1"]),
    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv_k512_b1",     "kSpvVkTvq152dGemvK512B1",      ["-DMAX_B=1", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv_k512_b5",     "kSpvVkTvq152dGemvK512B5",      ["-DMAX_B=5", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv_k512_b8",     "kSpvVkTvq152dGemvK512B8",      ["-DMAX_B=8", "-DK512=1", "-DK256=0", "-DWAVE64=0"]),
    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv_k256_b1",     "kSpvVkTvq152dGemvK256B1",      ["-DMAX_B=1", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv_k256_b5",     "kSpvVkTvq152dGemvK256B5",      ["-DMAX_B=5", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),
    ("vk_tvq15_2d_gemv",      "vk_tvq15_2d_gemv_k256_b8",     "kSpvVkTvq152dGemvK256B8",      ["-DMAX_B=8", "-DK512=0", "-DK256=1", "-DWAVE64=0"]),

    ("vk_exact_gemv",         "vk_exact_gemv",                "kSpvVkExactGemv",              ["-DMAX_B=8"]),
    ("vk_exact_gemv",         "vk_exact_gemv_b1",             "kSpvVkExactGemvB1",            ["-DMAX_B=1"]),
    ("vk_exact_gemv",         "vk_exact_gemv_b5",             "kSpvVkExactGemvB5",            ["-DMAX_B=5"]),

    ("vk_quant_a8",           "vk_quant_a8",                  "kSpvVkQuantA8",                ["-DWAVE64=0"]),
    ("vk_quant_a8",           "vk_quant_a8_w64",              "kSpvVkQuantA8W64",             ["-DWAVE64=1"]),
    ("vk_hc_ops",             "vk_hc_ops",                    "kSpvVkHcOps",                  []),
    ("vk_ple_ops",            "vk_ple_ops",                   "kSpvVkPleOps",                 []),
    ("vk_deltanet_conv_norm", "vk_deltanet_conv_norm",        "kSpvVkDeltanetConvNorm",       []),

    ("vk_deltanet_chunk_wy",  "vk_deltanet_chunk_wy",         "kSpvVkDeltanetChunkWy",        ["-DSPEC_B=0", "-DSPEC_UPD=2", "-DSPEC_MODE=0"]),
    ("vk_deltanet_chunk_wy",  "vk_deltanet_chunk_wy_b1_u1",   "kSpvVkDeltanetChunkWyB1U1",    ["-DSPEC_B=1", "-DSPEC_UPD=1", "-DSPEC_MODE=0"]),
    ("vk_deltanet_chunk_wy",  "vk_deltanet_chunk_wy_b1_u0",   "kSpvVkDeltanetChunkWyB1U0",    ["-DSPEC_B=1", "-DSPEC_UPD=0", "-DSPEC_MODE=0"]),
    ("vk_deltanet_chunk_wy",  "vk_deltanet_chunk_wy_b5_u0",   "kSpvVkDeltanetChunkWyB5U0",    ["-DSPEC_B=5", "-DSPEC_UPD=0", "-DSPEC_MODE=0"]),
    ("vk_deltanet_chunk_wy",  "vk_deltanet_chunk_wy_b6_u0",   "kSpvVkDeltanetChunkWyB6U0",    ["-DSPEC_B=6", "-DSPEC_UPD=0", "-DSPEC_MODE=0"]),
    ("vk_deltanet_chunk_wy",  "vk_deltanet_chunk_wy_commit",  "kSpvVkDeltanetChunkWyCommit",  ["-DSPEC_B=0", "-DSPEC_UPD=1", "-DSPEC_MODE=1"]),

    ("vk_gqa_prep_kv",        "vk_gqa_prep_kv",               "kSpvVkGqaPrepKv",              []),
    ("vk_gqa_attn",           "vk_gqa_attn",                  "kSpvVkGqaAttn",                []),
    ("vk_moe_router_topk",    "vk_moe_router_topk",           "kSpvVkMoeRouterTopk",          ["-DWAVE64=0"]),
    ("vk_moe_router_topk",    "vk_moe_router_topk_w64",       "kSpvVkMoeRouterTopkW64",       ["-DWAVE64=1"]),
    ("vk_moe_swiglu_a8",      "vk_moe_swiglu_a8",             "kSpvVkMoeSwigluA8",            ["-DWAVE64=0"]),
    ("vk_moe_swiglu_a8",      "vk_moe_swiglu_a8_w64",         "kSpvVkMoeSwigluA8W64",         ["-DWAVE64=1"]),
    ("vk_moe_reduce",         "vk_moe_reduce",                "kSpvVkMoeReduce",              []),

    ("vk_df2_q40_gemv",       "vk_df2_q40_gemv",              "kSpvVkDf2Q40Gemv",             ["-DMAX_B=8"]),
    ("vk_df2_q40_gemv",       "vk_df2_q40_gemv_b5",           "kSpvVkDf2Q40GemvB5",           ["-DMAX_B=5"]),
    ("vk_df2_q40_gemv",       "vk_df2_q40_gemv_b6",           "kSpvVkDf2Q40GemvB6",           ["-DMAX_B=6"]),
    ("vk_df2_quant_q8",       "vk_df2_quant_q8",              "kSpvVkDf2QuantQ8",             []),
    ("vk_df2_conv2",          "vk_df2_conv2",                 "kSpvVkDf2Conv2",               []),
    ("vk_df2_qk_rope",        "vk_df2_qk_rope",               "kSpvVkDf2QkRope",              []),
    ("vk_df2_attn",           "vk_df2_attn",                  "kSpvVkDf2Attn",                []),
    ("vk_df2_topk",           "vk_df2_topk",                  "kSpvVkDf2Topk",                []),
]

# Permanent Adreno 750 Static GLSL Hygiene Gate (Laws #1-#5) across ALL .comp shaders:
#   - 0 hits for gl_NumSubgroups / subgroupShuffle( / subgroupElect(
#   - 0 uint64_t declarations inside layout(push_constant) blocks (Adreno 750 Driver Law #5: use uvec2!)
_FORBIDDEN_SUBGROUP_RE = re.compile(r'gl_NumSubgroups|subgroupShuffle\(|subgroupElect\(')
_all_comp = sorted(glob.glob(f"{SDIR}/*.comp"))
assert len(_all_comp) > 0, f"No .comp files in {SDIR}"
for _cf in _all_comp:
    _txt = open(_cf, "r", encoding="utf-8").read()
    _m_bad = _FORBIDDEN_SUBGROUP_RE.search(_txt)
    assert not _m_bad, f"ADRENO HYGIENE FAIL in {os.path.basename(_cf)}: forbidden token '{_m_bad.group(0)}'!"
    _m_pc = re.search(r'layout\s*\([^)]*push_constant[^)]*\)\s*uniform\s+\w+\s*\{', _txt)
    if _m_pc:
        _i, _depth = _m_pc.end(), 1
        while _i < len(_txt) and _depth > 0:
            if _txt[_i:_i+2] == "//":
                _nl = _txt.find("\n", _i)
                _i = len(_txt) if _nl < 0 else _nl + 1
                continue
            if _txt[_i] == "{": _depth += 1
            elif _txt[_i] == "}": _depth -= 1
            _i += 1
        _pc_body = re.sub(r"//.*", "", _txt[_m_pc.end():_i-1])
        assert not re.search(r"\buint64_t\b", _pc_body), (
            f"ADRENO LAW #5 FAIL in {os.path.basename(_cf)}: uint64_t inside layout(push_constant)! Use uvec2."
        )
print(f"GLSL AUDIT PASS: {len(_all_comp)}/{len(_all_comp)} .comp shaders (0 forbidden subgroup ops, 0 push_constant uint64_t)")

lines = [
    "// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial",
    "// Auto-generated Vulkan 1.2 (SPIR-V 1.5) BDA + OpSDot Shaders for Real-Weight Qwen4-35B-A3B Decode (Sprint-5B).",
    "// Compiled with NDK glslc --target-env=vulkan1.2 -O and validated with spirv-val --target-env vulkan1.2.",
    "// ZERO OpSpecConstantOp, ZERO gl_NumSubgroups, ZERO dynamic subgroupShuffle, ZERO subgroupElect, ZERO push_constant uint64_t!",
    "#pragma once",
    "#include <cstdint>",
    "#include <cstddef>",
    "",
    "namespace qc::vk_qwen4_spv {",
    "",
]

for src_stem, spv_stem, sym, defs in SHADERS:
    src = f"{SDIR}/{src_stem}.comp"
    spv = f"{SDIR}/{spv_stem}.spv"
    cmd = [GLSLC, "-fshader-stage=compute", "--target-env=vulkan1.2", "-O"] + defs + [src, "-o", spv]
    subprocess.run(cmd, check=True)
    subprocess.run([SPIRV_VAL, "--target-env", "vulkan1.2", spv], check=True)
    data = open(spv, "rb").read()
    assert len(data) % 4 == 0
    words = struct.unpack(f"<{len(data)//4}I", data)
    # Audit SPIR-V binary:
    #   1) 0 OpSpecConstantOp (opcode 52)
    #   2) 0 64-bit integer members inside PushConstant OpTypeStruct (storage class 9)
    op_spec_const_op = 0
    int64_types = set()
    struct_members = {}
    ptr_pc_types = set()
    i = 5
    while i < len(words):
        w = words[i]
        wc = w >> 16
        op = w & 0xFFFF
        assert wc > 0
        if op == 52:  # OpSpecConstantOp
            op_spec_const_op += 1
        elif op == 21 and wc >= 4 and words[i + 2] == 64:  # OpTypeInt <id> 64 <signed>
            int64_types.add(words[i + 1])
        elif op == 30 and wc >= 2:  # OpTypeStruct <id> <m0> ...
            struct_members[words[i + 1]] = list(words[i + 2 : i + wc])
        elif op == 32 and wc >= 4 and words[i + 2] == 9:  # OpTypePointer <id> PushConstant(9) <type>
            ptr_pc_types.add(words[i + 3])
        i += wc
    assert op_spec_const_op == 0, f"FORBIDDEN OpSpecConstantOp found in {spv_stem}!"
    for st_id in ptr_pc_types:
        for m_id in struct_members.get(st_id, []):
            assert m_id not in int64_types, f"ADRENO LAW #5 FAIL in {spv_stem}: 64-bit int inside PushConstant struct!"
    print(f"PASS: {spv_stem:30s} -> {len(data):6d} B ({len(words):5d} words) {' '.join(defs)}")
    lines.append(f"static constexpr uint32_t {sym}[{len(words)}] = {{")
    for j in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[j:j+8])
        lines.append(f"    {chunk},")
    lines.append("};")
    lines.append(f"static constexpr size_t {sym}Size = sizeof({sym});")
    lines.append("")

lines.append("} // namespace qc::vk_qwen4_spv")
lines.append("")

with open(OUT_H, "w") as f:
    f.write("\n".join(lines))
print(f"Wrote {OUT_H} ({os.path.getsize(OUT_H)} bytes) | {len(SHADERS)} validated SPIR-V variants, 0 OpSpecConstantOp, 0 PushConstant uint64_t!")
