#!/usr/bin/env python3
"""
Tarkh R&D Research Paper Knowledge Base CLI (`bin/tarkh-papers.py`)

Zero-dependency SQLite FTS5 (BM25 + Porter stemmer) engine over:
  1. Structured Markdown paper cards in `docs/rd-wiki/papers/cards/*.md`
  2. Optional full-text extracted papers in `docs/rd-wiki/papers/.fulltext/*.txt` (gitignored)

Subcommands:
  index                              Rebuild local FTS5 SQLite index from cards + fulltexts
  query "<terms>" [filters]          BM25 search across cards & full-text paper sections
  ingest <arxiv_id_or_url>           Resolve redirect (incl. t.co), fetch arXiv metadata + PDF -> txt, scaffold card & index
  list [--tag X] [--target Y]        List all papers in the knowledge base
  ideas [--target Y] [--feasibility] Rank concrete `quanta_core` engineering ideas by impact x mobile feasibility
"""
import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import textwrap
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = REPO_ROOT / "docs" / "rd-wiki" / "papers"
CARDS_DIR = PAPERS_DIR / "cards"
FULLTEXT_DIR = PAPERS_DIR / ".fulltext"
DB_PATH = PAPERS_DIR / ".papers_fts.sqlite"


def parse_frontmatter(md_text: str) -> tuple[dict, str]:
    """Parse simple YAML frontmatter (key: value / list) without PyYAML dependency."""
    meta: dict = {}
    body = md_text
    if md_text.startswith("---\n"):
        end = md_text.find("\n---\n", 4)
        if end != -1:
            raw_fm = md_text[4:end]
            body = md_text[end + 5 :]
            for line in raw_fm.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or ":" not in line:
                    continue
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip()
                if v.startswith("[") and v.endswith("]"):
                    items = [x.strip().strip("\"'") for x in v[1:-1].split(",") if x.strip()]
                    meta[k] = items
                elif v.isdigit():
                    meta[k] = int(v)
                else:
                    meta[k] = v.strip("\"'")
    return meta, body


def extract_section(body: str, heading_prefix: str) -> str:
    """Extract markdown section body matching a `## <heading_prefix>` prefix."""
    pat = re.compile(rf"^##\s+{re.escape(heading_prefix)}[^\n]*\n(.*?)(?=^##\s+|\Z)", re.M | re.S | re.I)
    m = pat.search(body)
    return m.group(1).strip() if m else ""


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP TABLE IF EXISTS papers;
        DROP TABLE IF EXISTS papers_fts;
        DROP TABLE IF EXISTS chunks_fts;

        CREATE TABLE papers (
            id TEXT PRIMARY KEY,
            title TEXT,
            authors TEXT,
            date TEXT,
            venue TEXT,
            arxiv_id TEXT,
            url TEXT,
            tags TEXT,
            quanta_targets TEXT,
            impact_score INTEGER,
            feasibility_mobile TEXT,
            status TEXT,
            card_path TEXT,
            tldr TEXT,
            tarkh_translation TEXT,
            experiment TEXT,
            body TEXT
        );

        CREATE VIRTUAL TABLE papers_fts USING fts5(
            id UNINDEXED,
            title,
            tags,
            quanta_targets,
            tldr,
            tarkh_translation,
            experiment,
            body,
            tokenize = 'porter unicode61'
        );

        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            paper_id UNINDEXED,
            chunk_idx UNINDEXED,
            heading,
            content,
            tokenize = 'porter unicode61'
        );
        """
    )


def chunk_fulltext(txt: str, chunk_chars: int = 2400, overlap: int = 250) -> list[tuple[str, str]]:
    """Split extracted PDF text into overlapping searchable passages with inferred section headings."""
    lines = txt.splitlines()
    chunks: list[tuple[str, str]] = []
    cur_heading = "Abstract / Opening"
    buf: list[str] = []
    buf_len = 0
    sec_re = re.compile(r"^([1-9]\d?(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}|[A-Z]\.\s+[A-Z][^\n]{2,80}|Abstract|Introduction|Conclusion|Appendix.*)$")
    for line in lines:
        s = line.strip()
        if sec_re.match(s) and len(s) < 90:
            cur_heading = s
        buf.append(line)
        buf_len += len(line) + 1
        if buf_len >= chunk_chars:
            joined = "\n".join(buf).strip()
            if joined:
                chunks.append((cur_heading, joined))
            tail = joined[-overlap:] if overlap > 0 else ""
            buf = [tail] if tail else []
            buf_len = len(tail)
    if buf:
        joined = "\n".join(buf).strip()
        if joined:
            chunks.append((cur_heading, joined))
    return chunks


def cmd_index(_args: argparse.Namespace) -> None:
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    FULLTEXT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    init_db(conn)

    cards = sorted(CARDS_DIR.glob("*.md"))
    n_cards = 0
    n_chunks = 0

    for card in cards:
        raw = card.read_text(encoding="utf-8", errors="replace")
        meta, body = parse_frontmatter(raw)
        pid = str(meta.get("id") or card.stem)
        title = str(meta.get("title") or pid)
        authors = str(meta.get("authors") or "")
        date = str(meta.get("date") or "")
        venue = str(meta.get("venue") or "")
        arxiv_id = str(meta.get("arxiv_id") or "")
        url = str(meta.get("url") or "")
        tags = ", ".join(meta["tags"]) if isinstance(meta.get("tags"), list) else str(meta.get("tags") or "")
        targets = (
            ", ".join(meta["quanta_targets"])
            if isinstance(meta.get("quanta_targets"), list)
            else str(meta.get("quanta_targets") or "")
        )
        impact = int(meta.get("impact_score") or 3)
        feas = str(meta.get("feasibility_mobile") or "research")
        status = str(meta.get("status") or "analyzed")

        tldr = extract_section(body, "TL;DR") or extract_section(body, "Core")
        tarkh = extract_section(body, "Direct Translation to Tarkh") or extract_section(body, "Translation")
        exp = extract_section(body, "Concrete Experiment") or extract_section(body, "Experiment")

        conn.execute(
            """INSERT OR REPLACE INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                pid, title, authors, date, venue, arxiv_id, url,
                tags, targets, impact, feas, status,
                str(card.relative_to(REPO_ROOT)),
                tldr, tarkh, exp, body,
            ),
        )
        conn.execute(
            """INSERT INTO papers_fts VALUES (?,?,?,?,?,?,?,?)""",
            (pid, title, tags, targets, tldr, tarkh, exp, body),
        )
        n_cards += 1

        # Index matching full-text if present in `.fulltext/`
        ft_candidates = [FULLTEXT_DIR / f"{pid}.txt"]
        if arxiv_id:
            ft_candidates.append(FULLTEXT_DIR / f"arxiv_{arxiv_id.split('v')[0]}.txt")
        for ft in ft_candidates:
            if ft.is_file():
                chunks = chunk_fulltext(ft.read_text(encoding="utf-8", errors="replace"))
                for idx, (hd, content) in enumerate(chunks):
                    conn.execute(
                        "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                        (pid, idx, hd, content),
                    )
                    n_chunks += 1
                break

    conn.commit()
    conn.close()
    print(f"Indexed {n_cards} paper cards + {n_chunks} full-text chunks -> {DB_PATH.relative_to(REPO_ROOT)}")


def sanitize_fts_query(raw_q: str) -> str:
    """Turn natural-language question into safe FTS5 OR/AND BM25 query."""
    # Preserve explicit FTS operators if user used quotes or AND/OR
    if any(op in raw_q for op in ['"', " AND ", " OR ", " NOT ", "*"]):
        return raw_q
    stop = {
        "the", "a", "an", "for", "to", "of", "in", "on", "with", "how", "can", "we",
        "le", "la", "les", "de", "du", "des", "un", "une", "pour", "sur", "avec", "et", "ou", "comment",
    }
    toks = [t for t in re.findall(r"[A-Za-z0-9_]+", raw_q) if t.lower() not in stop and len(t) >= 2]
    if not toks:
        return raw_q
    return " OR ".join(toks)


def ensure_indexed() -> sqlite3.Connection:
    if not DB_PATH.is_file():
        cmd_index(argparse.Namespace())
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def cmd_query(args: argparse.Namespace) -> None:
    conn = ensure_indexed()
    fts_q = sanitize_fts_query(args.query)

    where_extra = []
    params: list = [fts_q]
    if args.target:
        where_extra.append("p.quanta_targets LIKE ?")
        params.append(f"%{args.target}%")
    if args.tag:
        where_extra.append("p.tags LIKE ?")
        params.append(f"%{args.tag}%")
    if args.feasibility:
        where_extra.append("p.feasibility_mobile = ?")
        params.append(args.feasibility)
    extra_sql = (" AND " + " AND ".join(where_extra)) if where_extra else ""
    params.append(args.top)

    # BM25 column weights: id(0), title(5), tags(4), quanta_targets(4), tldr(2.5), tarkh_translation(3.5), experiment(3), body(1)
    rows = conn.execute(
        f"""
        SELECT p.*,
               bm25(papers_fts, 0.0, 5.0, 4.0, 4.0, 2.5, 3.5, 3.0, 1.0) AS score,
               snippet(papers_fts, 5, '[', ']', ' ... ', 26) AS snip_tarkh,
               snippet(papers_fts, 7, '[', ']', ' ... ', 26) AS snip_body
        FROM papers_fts
        JOIN papers p ON p.id = papers_fts.id
        WHERE papers_fts MATCH ? {extra_sql}
        ORDER BY score
        LIMIT ?
        """,
        params,
    ).fetchall()

    print(f"=== Paper Cards Matching: {args.query!r} (FTS: {fts_q}) ===\n")
    if not rows:
        print("  No matching paper cards found.\n")
    for rank, r in enumerate(rows, 1):
        print(f"{rank}. [{r['id']}] {r['title']} ({r['date']})")
        print(f"   arXiv: {r['arxiv_id'] or '-'} | Impact: {r['impact_score']}/5 | Mobile: {r['feasibility_mobile']} | Status: {r['status']}")
        print(f"   Targets: {r['quanta_targets']}")
        print(f"   Tags:    {r['tags']}")
        print(f"   Card:    {r['card_path']}")
        snip = (r["snip_tarkh"] or r["snip_body"] or "").replace("\n", " ")
        if snip:
            print("   Match:   " + textwrap.shorten(snip, width=220, placeholder="..."))
        print()

    if args.fulltext:
        crows = conn.execute(
            """
            SELECT paper_id, chunk_idx, heading,
                   bm25(chunks_fts, 0.0, 0.0, 2.0, 1.0) AS score,
                   snippet(chunks_fts, 3, '[', ']', ' ... ', 36) AS snip
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (fts_q, args.top),
        ).fetchall()
        print(f"=== Full-Text PDF Passages Matching: {args.query!r} ===\n")
        if not crows:
            print("  No full-text PDF passages indexed for this query.\n")
        for rank, c in enumerate(crows, 1):
            print(f"{rank}. [{c['paper_id']} § {c['heading']}] (chunk #{c['chunk_idx']})")
            print("   " + c["snip"].replace("\n", " "))
            print()

    conn.close()


def cmd_list(args: argparse.Namespace) -> None:
    conn = ensure_indexed()
    where = []
    params: list = []
    if args.tag:
        where.append("tags LIKE ?")
        params.append(f"%{args.tag}%")
    if args.target:
        where.append("quanta_targets LIKE ?")
        params.append(f"%{args.target}%")
    if args.status:
        where.append("status = ?")
        params.append(args.status)
    wsql = ("WHERE " + " AND ".join(where)) if where else ""
    rows = conn.execute(
        f"SELECT id, date, impact_score, feasibility_mobile, status, title, quanta_targets FROM papers {wsql} ORDER BY impact_score DESC, date DESC",
        params,
    ).fetchall()
    print(f"{'ID':26s} {'DATE':10s} {'IMP':3s} {'MOBILE':15s} {'STATUS':10s} TITLE")
    print("-" * 115)
    for r in rows:
        print(f"{r['id'][:26]:26s} {r['date'][:10]:10s} {r['impact_score']}/5 {r['feasibility_mobile'][:15]:15s} {r['status'][:10]:10s} {r['title']}")
    conn.close()


def cmd_ideas(args: argparse.Namespace) -> None:
    conn = ensure_indexed()
    where = []
    params: list = []
    if args.target:
        where.append("quanta_targets LIKE ?")
        params.append(f"%{args.target}%")
    if args.feasibility:
        where.append("feasibility_mobile = ?")
        params.append(args.feasibility)
    wsql = ("WHERE " + " AND ".join(where)) if where else ""
    rows = conn.execute(
        f"SELECT * FROM papers {wsql} ORDER BY impact_score DESC, CASE feasibility_mobile WHEN 'training-free' THEN 0 WHEN 'post-train' THEN 1 ELSE 2 END, date DESC",
        params,
    ).fetchall()
    print("=== Ranked Actionable Engine Ideas for Tarkh (`quanta_core`) ===\n")
    for r in rows:
        print(f"[{r['impact_score']}/5 · {r['feasibility_mobile']} · {r['status']}] {r['id']} — {r['title']}")
        print(f"  Targets: {r['quanta_targets']}")
        exp = (r["experiment"] or r["tarkh_translation"] or "").strip()
        for line in exp.splitlines()[:6]:
            if line.strip():
                print(f"    {line.strip()}")
        print()
    conn.close()


def resolve_arxiv_id(src: str) -> tuple[str, str]:
    """Resolve t.co / URL / arXiv ID into (arxiv_id, canonical_url)."""
    url = src.strip()
    if re.match(r"^\d{4}\.\d{4,5}(v\d+)?$", url):
        return url.split("v")[0], f"https://arxiv.org/abs/{url.split('v')[0]}"
    if url.startswith("http"):
        req = urllib.request.Request(url, headers={"User-Agent": "TarkhPapers/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            final_url = resp.geturl()
        m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", final_url)
        if m:
            aid = m.group(1)
            return aid, f"https://arxiv.org/abs/{aid}"
        return "", final_url
    return "", url


def cmd_ingest(args: argparse.Namespace) -> None:
    aid, canonical = resolve_arxiv_id(args.source)
    if not aid:
        print(f"Could not extract arXiv ID from {args.source} (resolved: {canonical})", file=sys.stderr)
        sys.exit(1)

    print(f"Fetching arXiv metadata for {aid}...")
    api_url = f"http://export.arxiv.org/api/query?id_list={aid}"
    root = ET.fromstring(urllib.request.urlopen(api_url, timeout=20).read())
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entry = root.find("a:entry", ns)
    if entry is None:
        print(f"arXiv entry not found for {aid}", file=sys.stderr)
        sys.exit(1)

    title = " ".join(entry.find("a:title", ns).text.split())
    pub = entry.find("a:published", ns).text[:10]
    summary = " ".join(entry.find("a:summary", ns).text.split())
    authors = [a.find("a:name", ns).text for a in entry.findall("a:author", ns)]
    author_str = ", ".join(authors[:5]) + (" et al." if len(authors) > 5 else "")

    FULLTEXT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FULLTEXT_DIR / f"arxiv_{aid}.pdf"
    txt_path = FULLTEXT_DIR / f"arxiv_{aid}.txt"
    print(f"Downloading PDF https://arxiv.org/pdf/{aid} -> {pdf_path.name} ...")
    req = urllib.request.Request(f"https://arxiv.org/pdf/{aid}", headers={"User-Agent": "TarkhPapers/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(pdf_path, "wb") as f:
        shutil.copyfileobj(r, f)
    if shutil.which("pdftotext"):
        subprocess.run(["pdftotext", str(pdf_path), str(txt_path)], check=False)
        pdf_path.unlink(missing_ok=True)
        print(f"Extracted full text -> {txt_path.name} ({txt_path.stat().st_size // 1024} KiB)")

    slug = args.id or re.sub(r"[^a-z0-9]+", "-", f"{pub[:4]}-{title.lower()[:36]}").strip("-")
    card_path = CARDS_DIR / f"{slug}.md"
    if not card_path.exists() or args.force:
        CARDS_DIR.mkdir(parents=True, exist_ok=True)
        card = f"""---
id: {slug}
title: "{title.replace('"', "'")}"
authors: "{author_str}"
date: {pub}
venue: arXiv
arxiv_id: "{aid}"
url: "{canonical}"
tags: [{args.tags or 'needs-triage'}]
quanta_targets: [{args.targets or 'quanta_core'}]
impact_score: {args.impact}
feasibility_mobile: {args.feasibility}
status: ingested
---

# {title}

## TL;DR & Core Mechanism
{summary}

## Key Equations & Measured Numbers
- *(Run `python3 bin/tarkh-papers.py query "{slug} ..."` with `--fulltext` to inspect extracted equations & tables.)*

## Direct Translation to Tarkh (`quanta_core` ARM64 / Adreno / UFS 4.0)
- *(Pending deep engineering review.)*

## Concrete Experiment Proposal
- *(Define files, hypothesis, and Go/No-Go criterion.)*
"""
        card_path.write_text(card, encoding="utf-8")
        print(f"Created paper card -> {card_path.relative_to(REPO_ROOT)}")
    else:
        print(f"Card already exists -> {card_path.relative_to(REPO_ROOT)} (use --force to overwrite)")

    cmd_index(argparse.Namespace())


def main() -> None:
    p = argparse.ArgumentParser(description="Tarkh R&D Research Paper Knowledge Base (SQLite FTS5 + BM25)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("index", help="Rebuild FTS5 index from cards and full-text extracts")

    pq = sub.add_parser("query", help="BM25 search over paper cards and optional full-text PDF passages")
    pq.add_argument("query", help="Natural language question or FTS5 query")
    pq.add_argument("--target", help="Filter by quanta_core target (e.g. kv-offload, sparse-attn, moe-routing)")
    pq.add_argument("--tag", help="Filter by tag")
    pq.add_argument("--feasibility", choices=["training-free", "post-train", "architecture-next"])
    pq.add_argument("--fulltext", action="store_true", help="Also search extracted PDF full-text passages")
    pq.add_argument("--top", type=int, default=6)

    pl = sub.add_parser("list", help="List indexed papers")
    pl.add_argument("--tag")
    pl.add_argument("--target")
    pl.add_argument("--status")

    pi = sub.add_parser("ideas", help="Rank actionable quanta_core improvement ideas")
    pi.add_argument("--target")
    pi.add_argument("--feasibility", choices=["training-free", "post-train", "architecture-next"])

    ping = sub.add_parser("ingest", help="Resolve URL/t.co/arXiv ID, download + extract PDF, create card & index")
    ping.add_argument("source", help="arXiv ID (e.g. 2612.07395) or URL (incl. t.co)")
    ping.add_argument("--id", help="Custom card slug")
    ping.add_argument("--tags", help="Comma-separated tags")
    ping.add_argument("--targets", help="Comma-separated quanta_core targets")
    ping.add_argument("--impact", type=int, default=3)
    ping.add_argument("--feasibility", default="training-free", choices=["training-free", "post-train", "architecture-next"])
    ping.add_argument("--force", action="store_true")

    args = p.parse_args()
    {"index": cmd_index, "query": cmd_query, "list": cmd_list, "ideas": cmd_ideas, "ingest": cmd_ingest}[args.cmd](args)


if __name__ == "__main__":
    main()
