#!/usr/bin/env python3
"""
Build transcript retrieval artifacts from transcript_segments.jsonl.

Artifacts:
  data/derived/processed/transcript_search/
    transcript_windows.jsonl
    transcript_fts.sqlite
    transcript_index.meta.json
    transcript_e5.npy          (optional --embed)
    transcript_e5.meta.json    (optional --embed)

Design:
- Preserve raw transcript unchanged.
- Build conservative search normalization (NFKC, zero-width cleanup,
  Cyrillic homoglyph repair inside Latin-like tokens, accentless form).
- Build overlapping 30s contextual windows with 15s stride.
- Persistent SQLite FTS5 lexical index.
- Optional multilingual E5 semantic embeddings (L2-normalized float16).
"""

from __future__ import annotations
import argparse
import json
import math
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_processing.text import accentless, search_normalize
from source.pipeline.paths import PipelinePaths

def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except Exception as e:
                raise RuntimeError(f"{path}:{n}: {e}") from e


def build_windows(rows: List[Dict[str, Any]], window_sec: float, stride_sec: float) -> List[Dict[str, Any]]:
    by_video: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_video[str(r["video_id"])].append(r)

    out = []
    doc_id = 0

    for video_id in sorted(by_video):
        segs = sorted(by_video[video_id], key=lambda r: (float(r["start_time"]), float(r["end_time"])))
        if not segs:
            continue
        min_t = min(float(x["start_time"]) for x in segs)
        max_t = max(float(x["end_time"]) for x in segs)
        first = math.floor(min_t / stride_sec) * stride_sec
        starts = []
        t = first
        while t <= max_t:
            starts.append(t)
            t += stride_sec

        prev_sig = None
        for ws in starts:
            we = ws + window_sec
            picked = [
                s for s in segs
                if float(s["end_time"]) > ws and float(s["start_time"]) < we
            ]
            if not picked:
                continue

            raw_text = " ".join(str(s.get("text", "")).strip() for s in picked if str(s.get("text", "")).strip()).strip()
            if not raw_text:
                continue

            normalized = search_normalize(raw_text)
            accent = accentless(raw_text)
            sig = (normalized, round(float(picked[0]["start_time"]), 2), round(float(picked[-1]["end_time"]), 2))

            # Avoid exact adjacent duplicate windows that add no retrieval value.
            if prev_sig is not None and normalized == prev_sig[0] and sig[1:] == prev_sig[1:]:
                continue
            prev_sig = sig

            out.append({
                "doc_id": doc_id,
                "video_id": video_id,
                "window_start": round(ws, 3),
                "window_end": round(we, 3),
                "evidence_start": round(float(picked[0]["start_time"]), 3),
                "evidence_end": round(float(picked[-1]["end_time"]), 3),
                "segment_ids": [s.get("segment_id", s.get("id")) for s in picked],
                "text": raw_text,
                "search_text": normalized,
                "accentless_text": accent,
                "source": "legacy_transcript_context_window",
            })
            doc_id += 1
    return out

def write_fts(db_path: Path, docs: List[Dict[str, Any]]) -> None:
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("PRAGMA journal_mode=OFF")
        con.execute("PRAGMA synchronous=OFF")
        con.execute("""
            CREATE TABLE docs(
                doc_id INTEGER PRIMARY KEY,
                video_id TEXT NOT NULL,
                window_start REAL NOT NULL,
                window_end REAL NOT NULL,
                evidence_start REAL NOT NULL,
                evidence_end REAL NOT NULL,
                text TEXT NOT NULL,
                search_text TEXT NOT NULL,
                accentless_text TEXT NOT NULL
            )
        """)
        con.execute("""
            CREATE VIRTUAL TABLE docs_fts USING fts5(
                search_text,
                accentless_text,
                content='docs',
                content_rowid='doc_id',
                tokenize='unicode61 remove_diacritics 2'
            )
        """)
        con.executemany(
            """INSERT INTO docs(doc_id,video_id,window_start,window_end,evidence_start,evidence_end,text,search_text,accentless_text)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            [
                (
                    d["doc_id"], d["video_id"], d["window_start"], d["window_end"],
                    d["evidence_start"], d["evidence_end"], d["text"],
                    d["search_text"], d["accentless_text"],
                )
                for d in docs
            ]
        )
        con.execute("INSERT INTO docs_fts(docs_fts) VALUES('rebuild')")
        con.execute("CREATE INDEX idx_docs_video_time ON docs(video_id, window_start)")
        con.commit()
    finally:
        con.close()

def mean_pool(last_hidden, attention_mask):
    import torch
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = (last_hidden * mask).sum(1)
    denom = mask.sum(1).clamp(min=1e-9)
    return summed / denom

def build_embeddings(
    docs: List[Dict[str, Any]],
    out_path: Path,
    meta_path: Path,
    model_id: str,
    batch_size: int,
    max_length: int,
    device: str,
) -> None:
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModel

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nLoading semantic model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval().to(device)

    use_fp16 = device == "cuda"
    if use_fp16:
        model.half()

    dim = int(getattr(model.config, "hidden_size"))
    arr = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float16, shape=(len(docs), dim)
    )

    t0 = time.time()
    done = 0
    with torch.inference_mode():
        for start in range(0, len(docs), batch_size):
            batch_docs = docs[start:start+batch_size]
            texts = ["passage: " + d["search_text"] for d in batch_docs]
            tok = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            tok = {k: v.to(device) for k, v in tok.items()}
            outputs = model(**tok)
            emb = mean_pool(outputs.last_hidden_state, tok["attention_mask"])
            emb = torch.nn.functional.normalize(emb.float(), p=2, dim=1)
            arr[start:start+len(batch_docs)] = emb.cpu().numpy().astype("float16")
            done += len(batch_docs)

            if done == len(docs) or done % max(batch_size * 50, 1000) < batch_size:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (len(docs) - done) / max(rate, 1e-6)
                print(f"embed {done}/{len(docs)} rate={rate:.1f} docs/s eta={eta/60:.1f}m")

    arr.flush()
    meta = {
        "model_id": model_id,
        "shape": [len(docs), dim],
        "dtype": "float16",
        "normalization": "L2",
        "row_identity": "row i == transcript window doc_id i",
        "pooling": "attention-mask mean pooling",
        "prefix": "passage: ",
        "max_length": max_length,
        "device_used": device,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--window-sec", type=float, default=30.0)
    ap.add_argument("--stride-sec", type=float, default=15.0)
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=192)
    ap.add_argument("--device", choices=["auto","cuda","cpu"], default="auto")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    processed = PipelinePaths(root).processed
    inp = processed / "transcript_segments.jsonl"
    out_dir = processed / "transcript_search"
    out_dir.mkdir(parents=True, exist_ok=True)

    windows_path = out_dir / "transcript_windows.jsonl"
    db_path = out_dir / "transcript_fts.sqlite"
    meta_path = out_dir / "transcript_index.meta.json"
    emb_path = out_dir / "transcript_e5.npy"
    emb_meta = out_dir / "transcript_e5.meta.json"

    if not inp.exists():
        raise FileNotFoundError(inp)

    rows = list(read_jsonl(inp))
    print("="*76)
    print("TRANSCRIPT SEARCH INDEX BUILD")
    print("="*76)
    print("segments:", len(rows))
    print("window  :", args.window_sec, "sec")
    print("stride  :", args.stride_sec, "sec")

    docs = build_windows(rows, args.window_sec, args.stride_sec)
    print("windows :", len(docs))

    with windows_path.open("w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n")

    print("building SQLite FTS5...")
    write_fts(db_path, docs)

    meta = {
        "schema_version": 1,
        "source": str(inp),
        "segments": len(rows),
        "windows": len(docs),
        "window_sec": args.window_sec,
        "stride_sec": args.stride_sec,
        "normalization": [
            "NFKC",
            "zero-width removal",
            "conservative Cyrillic homoglyph repair inside Latin-like tokens",
            "lowercase",
            "whitespace collapse",
            "accentless Vietnamese form",
        ],
        "fts": "SQLite FTS5 unicode61 remove_diacritics=2",
        "semantic_model": args.model if args.embed else None,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.embed:
        build_embeddings(
            docs, emb_path, emb_meta, args.model,
            args.batch_size, args.max_length, args.device,
        )

    print("\nBUILD PASS")
    print("windows:", windows_path)
    print("fts    :", db_path)
    print("meta   :", meta_path)
    if args.embed:
        print("e5     :", emb_path)
        print("e5meta :", emb_meta)

if __name__ == "__main__":
    main()
