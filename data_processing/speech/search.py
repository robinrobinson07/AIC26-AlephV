#!/usr/bin/env python3
"""
Search transcript index.

Uses:
- SQLite FTS5 lexical retrieval over normalized + accentless text
- lightweight character trigram similarity on lexical candidates
- optional multilingual-E5 global semantic retrieval when transcript_e5.npy exists

Fusion is local to the transcript modality; output is timestamped transcript evidence.
"""

from __future__ import annotations
import argparse
import re
import sqlite3
from pathlib import Path
from typing import List, Tuple

from data_processing.text import accentless, search_normalize
from source.pipeline.paths import PipelinePaths

TOKEN_RE = re.compile(r"[\wÀ-ỹ]+", re.UNICODE)


def trigrams(s: str):
    s = " " + accentless(s) + " "
    if len(s) < 3:
        return {s}
    return {s[i:i+3] for i in range(len(s)-2)}

def dice(a: str, b: str) -> float:
    A, B = trigrams(a), trigrams(b)
    if not A or not B:
        return 0.0
    return 2.0 * len(A & B) / (len(A) + len(B))

def fts_query(q: str) -> str:
    toks = [t for t in TOKEN_RE.findall(accentless(q)) if len(t) >= 2]
    if not toks:
        toks = TOKEN_RE.findall(accentless(q))
    # OR is deliberate: ASR typos may destroy one or two exact terms.
    return " OR ".join('"' + t.replace('"','""') + '"' for t in toks[:32])

def fetch_doc(con, doc_id: int):
    row = con.execute(
        """SELECT doc_id,video_id,window_start,window_end,evidence_start,evidence_end,text,search_text,accentless_text
           FROM docs WHERE doc_id=?""", (doc_id,)
    ).fetchone()
    if row is None:
        return None
    keys = ["doc_id","video_id","window_start","window_end","evidence_start","evidence_end","text","search_text","accentless_text"]
    return dict(zip(keys,row))

def lexical(con, query: str, limit: int) -> List[Tuple[int,float]]:
    fq = fts_query(query)
    if not fq:
        return []
    rows = con.execute(
        """SELECT rowid, bm25(docs_fts, 1.0, 0.8) AS b
           FROM docs_fts WHERE docs_fts MATCH ?
           ORDER BY b LIMIT ?""",
        (fq, limit)
    ).fetchall()
    # SQLite bm25: lower (more negative) is better. Convert to positive monotonically.
    return [(int(doc_id), float(-b)) for doc_id,b in rows]

def semantic(root: Path, query: str, topk: int, model_id: str, device: str):
    emb_path = PipelinePaths(root).processed / "transcript_search" / "transcript_e5.npy"
    if not emb_path.exists():
        return []

    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModel

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).eval().to(device)
    tok = tokenizer(
        ["query: " + search_normalize(query)],
        padding=True, truncation=True, max_length=192, return_tensors="pt"
    )
    tok = {k:v.to(device) for k,v in tok.items()}
    with torch.inference_mode():
        out = model(**tok).last_hidden_state
        mask = tok["attention_mask"].unsqueeze(-1).expand(out.size()).float()
        q = (out.float()*mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        q = torch.nn.functional.normalize(q, p=2, dim=1)[0].cpu().numpy().astype("float32")

    E = np.load(emb_path, mmap_mode="r")
    scores = E.astype("float32") @ q
    k = min(topk, len(scores))
    idx = np.argpartition(scores, -k)[-k:]
    idx = idx[np.argsort(scores[idx])[::-1]]
    return [(int(i), float(scores[i])) for i in idx]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--lexical-candidates", type=int, default=300)
    ap.add_argument("--semantic-candidates", type=int, default=100)
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--device", choices=["auto","cuda","cpu"], default="auto")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    idx_dir = PipelinePaths(root).processed / "transcript_search"
    db = idx_dir / "transcript_fts.sqlite"
    if not db.exists():
        raise FileNotFoundError(db)

    con = sqlite3.connect(str(db))
    try:
        lex = lexical(con, args.query, args.lexical_candidates)
        sem = semantic(root, args.query, args.semantic_candidates, args.model, args.device)

        lex_rank = {doc:i+1 for i,(doc,_) in enumerate(lex)}
        sem_rank = {doc:i+1 for i,(doc,_) in enumerate(sem)}
        candidates = set(lex_rank) | set(sem_rank)

        scored = []
        for doc_id in candidates:
            d = fetch_doc(con, doc_id)
            if d is None:
                continue
            fuzz = dice(args.query, d["accentless_text"])
            # RRF within transcript sub-signals only; fuzzy is a bounded quality bonus.
            score = 0.0
            if doc_id in lex_rank:
                score += 1.0 / (40 + lex_rank[doc_id])
            if doc_id in sem_rank:
                score += 1.25 / (40 + sem_rank[doc_id])
            score += 0.015 * fuzz
            d["score"] = score
            d["fuzzy"] = fuzz
            d["lex_rank"] = lex_rank.get(doc_id)
            d["sem_rank"] = sem_rank.get(doc_id)
            scored.append(d)

        scored.sort(key=lambda x:x["score"], reverse=True)

        print("="*100)
        print("QUERY:", args.query)
        print("semantic:", "ON" if sem else "OFF (no transcript_e5.npy)")
        print("="*100)
        for i,d in enumerate(scored[:args.topk],1):
            print(
                f"[{i:02d}] {d['video_id']} "
                f"{d['evidence_start']:.1f}-{d['evidence_end']:.1f}s "
                f"score={d['score']:.5f} fuzz={d['fuzzy']:.3f} "
                f"lex={d['lex_rank']} sem={d['sem_rank']}"
            )
            txt = d["text"].replace("\n"," ")
            print("    ", txt[:500])
    finally:
        con.close()

if __name__ == "__main__":
    main()
