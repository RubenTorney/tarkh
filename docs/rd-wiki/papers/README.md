# Tarkh Research Papers Knowledge Base (`docs/rd-wiki/papers`)

Queryable, version-controlled library of frontier LLM inference, sparse attention, KV offloading, quantization, MoE routing, and speculative decoding papers — each mapped directly to **`quanta_core` ARM64 / Adreno Vulkan / UFS 4.0** engineering opportunities.

## Architecture
- **Human & Agent-Readable Cards (`cards/*.md`)**: Structured YAML frontmatter + exact equations/numbers + direct `quanta_core` engineering translation + concrete Go/No-Go experiment proposals (versioned in git on `exp/v1.3-rd`).
- **Local Full-Text Extracts (`.fulltext/*.txt`, gitignored)**: Extracted full PDF texts via `pdftotext` so queries can inspect exact tables, equations, and appendices without bloating git.
- **Zero-Dependency FTS5 Search Engine (`bin/tarkh-papers.py`)**: SQLite FTS5 + BM25 + Porter stemmer with field weighting (`title` 5×, `tags`/`quanta_targets` 4×, `tarkh_translation` 3.5×, `experiment` 3×).

## Quickstart CLI
```bash
# 1. Rebuild local FTS5 index (takes ~20 ms)
python3 bin/tarkh-papers.py index

# 2. Ask natural-language or keyword questions (cards + full PDF passages!)
python3 bin/tarkh-papers.py query "KV cache offload 2-layer lookahead 4KB page" --fulltext
python3 bin/tarkh-papers.py query "exp-free top-k selection" --target sparse-attn
python3 bin/tarkh-papers.py query "softmax bottleneck special function" --feasibility training-free

# 3. Rank all actionable `quanta_core` ideas by impact × mobile feasibility
python3 bin/tarkh-papers.py ideas
python3 bin/tarkh-papers.py ideas --feasibility training-free

# 4. Ingest ANY new paper from arXiv ID, URL, or t.co link in 5 seconds
python3 bin/tarkh-papers.py ingest https://t.co/911suqsApe --id 2026-minimax-msa2
```

## `quanta_core` Target Subsystem Taxonomy
- `kv-offload`: UFS 4.0 / tiered KV offloading & async prefetching (`minicpm5.hpp`, `qwen4exp.hpp`, `inkling2.hpp`)
- `sparse-attn`: Training-free & native block-sparse attention (`minicpm5.hpp`, `qwen4exp.hpp`, `inkling2.hpp`)
- `lookahead`: Cross-layer predictive prefetching (`h=2` experts + KV blocks)
- `moe-routing`: Expert LRU slab caching, routing Top-k, Zipf mixed-bit quantization
- `quant-lut`: T-MAC LUT kernels, Hadamard rotation, Q2/IQ4_XS/K8V4/K4V4 formats
- `spec-decode`: Stripped MTP, EAGLE-3, DFlash2, Suffix burst, mobile DRAM-BW roofline
- `prefill-kernel`: ARM64 NEON `i8mm`/`sdot`, fast `exp2`, Adreno Vulkan compute shaders
- `ram-lock`: Unrooted Vulkan KGSL `HOST_CACHED` UMA locking, ZRAM/lmkd avoidance
