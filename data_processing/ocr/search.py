from __future__ import annotations

import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def normalize_ocr_text(text: str) -> str:
    """
    Canonical lexical normalization for OCR.

    - Unicode NFKC
    - casefold
    - punctuation/symbol/control -> spaces
    - collapse whitespace
    - PRESERVE Vietnamese diacritics
    """
    s = unicodedata.normalize("NFKC", str(text)).casefold()
    out: list[str] = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in {"L", "N", "M"}:
            out.append(ch)
        else:
            out.append(" ")
    return " ".join("".join(out).split())


def strip_vietnamese_diacritics(text: str) -> str:
    """
    Accent-insensitive companion field.

    Vietnamese đ/Đ needs explicit handling because it does not decompose
    into ASCII d under NFD.
    """
    s = str(text).replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFKC", s)


def normalize_ascii_text(text: str) -> str:
    return normalize_ocr_text(strip_vietnamese_diacritics(text))


def _fts_terms(text: str, *, min_len: int = 1) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for token in _WORD_RE.findall(text):
        if len(token) < min_len:
            continue
        if token not in seen:
            seen.add(token)
            terms.append(token)
    return terms


def _quote_fts(text: str) -> str:
    return '"' + text.replace('"', '""') + '"'


def _fts_or_query(terms: Iterable[str]) -> str:
    return " OR ".join(_quote_fts(term) for term in terms)


def _column_phrase(column: str, phrase: str) -> str:
    return f"{column}:{_quote_fts(phrase)}"


def _column_all_terms(column: str, terms: list[str]) -> str:
    return " AND ".join(f"{column}:{_quote_fts(t)}" for t in terms)


def _char_trigrams(text: str) -> set[str]:
    """
    Character 3-grams for fuzzy OCR matching.

    Trigrams are generated per token rather than across spaces so extra words
    around a query phrase do not destroy similarity.
    """
    grams: set[str] = set()
    for token in _fts_terms(text):
        if len(token) < 3:
            continue
        for i in range(len(token) - 2):
            grams.add(token[i : i + 3])
    return grams


def _token_trigrams(token: str) -> set[str]:
    if len(token) < 3:
        return {token} if token else set()
    return {token[i : i + 3] for i in range(len(token) - 2)}


def _dice(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 2.0 * len(a & b) / (len(a) + len(b))


def _token_coverage(query_terms: list[str], candidate_terms: set[str]) -> float:
    if not query_terms:
        return 0.0
    return sum(1 for t in query_terms if t in candidate_terms) / len(query_terms)


def _fuzzy_token_similarity(query_text: str, candidate_text: str) -> float:
    """
    Average best per-query-token similarity.

    This is intentionally asymmetric: every query token asks whether there is a
    plausible OCR token in the candidate. Extra candidate words are not
    penalized heavily, which is desirable for signs/tickers containing context.
    """
    q_terms = _fts_terms(query_text)
    c_terms = _fts_terms(candidate_text)
    if not q_terms or not c_terms:
        return 0.0

    c_grams = [(c, _token_trigrams(c)) for c in c_terms]
    sims: list[float] = []
    for q in q_terms:
        qg = _token_trigrams(q)
        best = 0.0
        for c, cg in c_grams:
            if q == c:
                best = 1.0
                break
            if len(q) < 3 or len(c) < 3:
                sim = 0.0
            else:
                sim = _dice(qg, cg)
            if sim > best:
                best = sim
        sims.append(best)
    return sum(sims) / len(sims)


@dataclass(frozen=True)
class OCRSearchHit:
    span_id: int
    video_id: str
    scene_id_start: str
    scene_id_end: str
    scene_order_start: int
    scene_order_end: int
    start_gid: int
    end_gid: int
    best_gid: int
    start_time: float
    end_time: float
    text: str
    normalized_text: str
    ascii_text: str
    best_rec_score: float
    best_det_score: float
    occurrences: int

    # Final OCR-only ranking score in [0,1] (up to tiny floating error).
    search_score: float

    # Broad candidate-source diagnostics.
    lexical_rank: int | None
    trigram_rank: int | None
    retrieval_score: float

    # Query/candidate quality diagnostics.
    match_kind: str
    token_coverage: float
    fuzzy_similarity: float
    phrase_match: bool


class OCRSearchIndex:
    """
    Thin read-only wrapper over the OCR SQLite index.

    Search is intentionally two-stage:
      1. broad candidate generation with FTS lexical + character trigram
      2. query-aware reranking emphasizing phrase/all-token/fuzzy coverage

    This is still an OCR sub-retriever. It does not perform cross-modality
    fusion; KIS consumes these hits later.
    """

    def __init__(self, path: str | Path, *, readonly: bool = True):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        if readonly:
            uri = self.path.resolve().as_uri() + "?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True)
        else:
            self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self._meta_cache: dict[str, str] | None = None

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "OCRSearchIndex":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def metadata(self) -> dict[str, str]:
        if self._meta_cache is None:
            self._meta_cache = {
                str(r["key"]): str(r["value"])
                for r in self.conn.execute("SELECT key, value FROM metadata")
            }
        return dict(self._meta_cache)

    def _fts_rows(self, table: str, match: str, limit: int) -> list[sqlite3.Row]:
        if not match or limit <= 0:
            return []
        # Table names are internal constants, never user input.
        if table not in {"ocr_fts", "ocr_trigram"}:
            raise ValueError(f"unsupported FTS table: {table}")
        weights = "1.0, 0.70" if table == "ocr_fts" else "1.0, 0.75"
        sql = f"""
            SELECT s.*, bm25({table}, {weights}) AS bm25_score
            FROM {table}
            JOIN ocr_spans AS s ON s.id = {table}.rowid
            WHERE {table} MATCH ?
            ORDER BY bm25_score ASC, s.best_rec_score DESC, s.id ASC
            LIMIT ?
        """
        return list(self.conn.execute(sql, (match, int(limit))))


    def _fts_rows_in_videos(
        self,
        table: str,
        match: str,
        video_ids: list[str],
        limit: int,
    ) -> list[sqlite3.Row]:
        if not match or not video_ids or limit <= 0:
            return []
        if table not in {"ocr_fts", "ocr_trigram"}:
            raise ValueError(f"unsupported FTS table: {table}")
        weights = "1.0, 0.70" if table == "ocr_fts" else "1.0, 0.75"
        placeholders = ",".join("?" for _ in video_ids)
        sql = f"""
            SELECT s.*, bm25({table}, {weights}) AS bm25_score
            FROM {table}
            JOIN ocr_spans AS s ON s.id = {table}.rowid
            WHERE {table} MATCH ?
              AND s.video_id IN ({placeholders})
            ORDER BY bm25_score ASC, s.best_rec_score DESC, s.id ASC
            LIMIT ?
        """
        return list(
            self.conn.execute(
                sql,
                [match, *video_ids, int(limit)],
            )
        )

    def search_in_videos(
        self,
        query: str,
        video_ids: list[str],
        *,
        limit: int = 100,
        rrf_k: float = 60.0,
    ) -> list[OCRSearchHit]:
        video_ids = list(
            dict.fromkeys(
                str(x)
                for x in video_ids
                if str(x)
            )
        )
        if not video_ids or limit < 1:
            return []

        nq = normalize_ocr_text(query)
        aq = normalize_ascii_text(query)
        if not nq and not aq:
            return []

        phrase_groups = []
        if nq:
            phrase_groups.append(
                _column_phrase("normalized_text", nq)
            )
        if aq and aq != nq:
            phrase_groups.append(
                _column_phrase("ascii_text", aq)
            )

        terms = []
        for token in _fts_terms(nq) + _fts_terms(aq):
            if token not in terms:
                terms.append(token)

        matches = []
        if phrase_groups:
            matches.append(
                " OR ".join(
                    f"({x})"
                    for x in phrase_groups
                )
            )
        if terms:
            matches.append(
                _fts_or_query(terms)
            )

        lex = []
        seen = set()
        for match in matches:
            for row in self._fts_rows_in_videos(
                "ocr_fts",
                match,
                video_ids,
                max(250, limit * 5),
            ):
                sid = int(row["id"])
                if sid not in seen:
                    seen.add(sid)
                    lex.append(row)

        grams = sorted(
            _char_trigrams(nq)
            | _char_trigrams(aq)
        )
        tri = []
        if (
            grams
            and self.metadata().get(
                "trigram_enabled"
            )
            == "1"
        ):
            tri = self._fts_rows_in_videos(
                "ocr_trigram",
                _fts_or_query(grams),
                video_ids,
                max(350, limit * 7),
            )

        lex_rank = {
            int(row["id"]): rank
            for rank, row
            in enumerate(lex, 1)
        }
        tri_rank = {
            int(row["id"]): rank
            for rank, row
            in enumerate(tri, 1)
        }
        row_by_id = {
            int(row["id"]): row
            for row in [*lex, *tri]
        }

        prepared = {}
        for sid, row in row_by_id.items():
            lr = lex_rank.get(sid)
            tr = tri_rank.get(sid)
            lex_rr = (
                0.0
                if lr is None
                else rrf_k / (rrf_k + lr)
            )
            tri_rr = (
                0.0
                if tr is None
                else rrf_k / (rrf_k + tr)
            )
            retrieval_score = (
                lex_rr + 0.70 * tri_rr
            ) / 1.70
            prepared[sid] = (
                *self._quality(
                    query_norm=nq,
                    query_ascii=aq,
                    row=row,
                    retrieval_score=retrieval_score,
                ),
                retrieval_score,
            )

        priority = {
            "phrase": 3,
            "all_terms": 2,
            "fuzzy": 1,
            "partial": 0,
        }
        ordered = sorted(
            prepared,
            key=lambda sid: (
                -priority[
                    prepared[sid][1]
                ],
                -prepared[sid][0],
                -prepared[sid][2],
                -prepared[sid][3],
                -float(
                    row_by_id[sid][
                        "best_rec_score"
                    ]
                ),
            ),
        )[:limit]

        hits = []
        for sid in ordered:
            row = row_by_id[sid]
            (
                score,
                kind,
                coverage,
                fuzzy,
                phrase,
                retrieval_score,
            ) = prepared[sid]
            hits.append(
                OCRSearchHit(
                    span_id=sid,
                    video_id=str(
                        row["video_id"]
                    ),
                    scene_id_start=str(
                        row["scene_id_start"]
                    ),
                    scene_id_end=str(
                        row["scene_id_end"]
                    ),
                    scene_order_start=int(
                        row["scene_order_start"]
                    ),
                    scene_order_end=int(
                        row["scene_order_end"]
                    ),
                    start_gid=int(
                        row["start_gid"]
                    ),
                    end_gid=int(
                        row["end_gid"]
                    ),
                    best_gid=int(
                        row["best_gid"]
                    ),
                    start_time=float(
                        row["start_time"]
                    ),
                    end_time=float(
                        row["end_time"]
                    ),
                    text=str(row["text"]),
                    normalized_text=str(
                        row["normalized_text"]
                    ),
                    ascii_text=str(
                        row["ascii_text"]
                    ),
                    best_rec_score=float(
                        row["best_rec_score"]
                    ),
                    best_det_score=float(
                        row["best_det_score"]
                    ),
                    occurrences=int(
                        row["occurrences"]
                    ),
                    search_score=float(
                        score
                    ),
                    lexical_rank=(
                        lex_rank.get(sid)
                    ),
                    trigram_rank=(
                        tri_rank.get(sid)
                    ),
                    retrieval_score=float(
                        retrieval_score
                    ),
                    match_kind=kind,
                    token_coverage=float(
                        coverage
                    ),
                    fuzzy_similarity=float(
                        fuzzy
                    ),
                    phrase_match=bool(
                        phrase
                    ),
                )
            )
        return hits


    def _lexical(self, query: str, limit: int) -> list[sqlite3.Row]:
        """
        Candidate generation with explicit tiers:
          phrase -> all terms -> broad OR fallback.

        The returned order preserves tier priority and removes duplicates.
        """
        nq = normalize_ocr_text(query)
        aq = normalize_ascii_text(query)
        nterms = _fts_terms(nq)
        aterms = _fts_terms(aq)
        if not nterms and not aterms:
            return []

        matches: list[str] = []

        # Phrase tier.
        phrase_groups: list[str] = []
        if nq:
            phrase_groups.append(_column_phrase("normalized_text", nq))
        if aq and aq != nq:
            phrase_groups.append(_column_phrase("ascii_text", aq))
        if phrase_groups:
            matches.append(" OR ".join(f"({x})" for x in phrase_groups))

        # All-token tier.
        all_groups: list[str] = []
        if nterms:
            all_groups.append(_column_all_terms("normalized_text", nterms))
        if aterms and aterms != nterms:
            all_groups.append(_column_all_terms("ascii_text", aterms))
        if all_groups:
            matches.append(" OR ".join(f"({x})" for x in all_groups))

        # Broad OR fallback guarantees recall when OCR loses one word.
        merged_terms: list[str] = []
        seen: set[str] = set()
        for t in nterms + aterms:
            if t not in seen:
                seen.add(t)
                merged_terms.append(t)
        if merged_terms:
            matches.append(_fts_or_query(merged_terms))

        out: list[sqlite3.Row] = []
        seen_ids: set[int] = set()
        tier_limit = max(limit, 100)
        for match in matches:
            for row in self._fts_rows("ocr_fts", match, tier_limit):
                sid = int(row["id"])
                if sid in seen_ids:
                    continue
                seen_ids.add(sid)
                out.append(row)
                if len(out) >= limit:
                    return out
        return out

    def _trigram(self, query: str, limit: int) -> list[sqlite3.Row]:
        """
        Character-overlap candidate generation.

        Important: query FTS with explicit 3-character grams, not whole typo
        words. This allows `nguyrn` to still share `ngu`, `guy`, ... with
        OCR/canonical variants such as `nguyen`.
        """
        if self.metadata().get("trigram_enabled") != "1":
            return []

        nq = normalize_ocr_text(query)
        aq = normalize_ascii_text(query)
        grams = sorted(_char_trigrams(nq) | _char_trigrams(aq))
        if not grams:
            return []

        match = _fts_or_query(grams)
        return self._fts_rows("ocr_trigram", match, limit)

    @staticmethod
    def _quality(
        *,
        query_norm: str,
        query_ascii: str,
        row: sqlite3.Row,
        retrieval_score: float,
    ) -> tuple[float, str, float, float, bool]:
        cand_norm = str(row["normalized_text"])
        cand_ascii = str(row["ascii_text"])

        phrase_match = bool(
            (query_norm and query_norm in cand_norm)
            or (query_ascii and query_ascii in cand_ascii)
        )

        qn_terms = _fts_terms(query_norm)
        qa_terms = _fts_terms(query_ascii)
        cn_terms = set(_fts_terms(cand_norm))
        ca_terms = set(_fts_terms(cand_ascii))

        coverage = max(
            _token_coverage(qn_terms, cn_terms),
            _token_coverage(qa_terms, ca_terms),
        )

        fuzzy = max(
            _fuzzy_token_similarity(query_norm, cand_norm),
            _fuzzy_token_similarity(query_ascii, cand_ascii),
        )

        if phrase_match:
            kind = "phrase"
        elif coverage >= 0.999999:
            kind = "all_terms"
        elif fuzzy >= 0.60:
            kind = "fuzzy"
        else:
            kind = "partial"

        # OCR-only confidence is a weak tie-break signal; query agreement must
        # dominate. Geometric mean avoids a single high detector/recognizer score
        # masking a weak partner.
        rec = max(0.0, min(1.0, float(row["best_rec_score"])))
        det = max(0.0, min(1.0, float(row["best_det_score"])))
        ocr_conf = (rec * det) ** 0.5

        # Calibrated diagnostic score. Phrase/all-token agreement dominates broad
        # FTS rank, preventing one-word matches from outranking full phrases.
        score = (
            0.38 * coverage
            + 0.27 * fuzzy
            + 0.18 * retrieval_score
            + 0.10 * ocr_conf
            + 0.07 * (1.0 if phrase_match else 0.0)
        )
        score = max(0.0, min(1.0, score))
        return score, kind, coverage, fuzzy, phrase_match

    def search(
        self,
        query: str,
        *,
        limit: int = 100,
        lexical_limit: int | None = None,
        trigram_limit: int | None = None,
        rrf_k: float = 60.0,
        lexical_weight: float = 1.0,
        trigram_weight: float = 0.70,
    ) -> list[OCRSearchHit]:
        """
        OCR sub-signal retrieval.

        Stage 1:
          phrase/all-token/broad lexical candidates
          + fuzzy character-trigram candidates

        Stage 2:
          query-aware rerank by phrase, token coverage, fuzzy similarity,
          retrieval rank, and OCR confidence.
        """
        if limit < 1:
            return []

        query_norm = normalize_ocr_text(query)
        query_ascii = normalize_ascii_text(query)
        if not query_norm and not query_ascii:
            return []

        lexical_limit = int(lexical_limit or max(300, limit * 5))
        trigram_limit = int(trigram_limit or max(500, limit * 8))

        lex = self._lexical(query, lexical_limit)
        tri = self._trigram(query, trigram_limit)

        lex_rank: dict[int, int] = {}
        tri_rank: dict[int, int] = {}
        row_by_id: dict[int, sqlite3.Row] = {}

        for rank, row in enumerate(lex, 1):
            sid = int(row["id"])
            row_by_id[sid] = row
            lex_rank[sid] = rank

        for rank, row in enumerate(tri, 1):
            sid = int(row["id"])
            row_by_id[sid] = row
            tri_rank[sid] = rank

        denom = lexical_weight + trigram_weight
        if denom <= 0:
            denom = 1.0

        prepared: dict[int, tuple[float, str, float, float, bool, float]] = {}
        for sid, row in row_by_id.items():
            lr = lex_rank.get(sid)
            tr = tri_rank.get(sid)

            # Normalize reciprocal-rank contributions to roughly [0,1].
            lex_rr = 0.0 if lr is None else rrf_k / (rrf_k + lr)
            tri_rr = 0.0 if tr is None else rrf_k / (rrf_k + tr)
            retrieval_score = (
                lexical_weight * lex_rr + trigram_weight * tri_rr
            ) / denom

            final_score, kind, coverage, fuzzy, phrase = self._quality(
                query_norm=query_norm,
                query_ascii=query_ascii,
                row=row,
                retrieval_score=retrieval_score,
            )
            prepared[sid] = (
                final_score,
                kind,
                coverage,
                fuzzy,
                phrase,
                retrieval_score,
            )

        kind_priority = {
            "phrase": 3,
            "all_terms": 2,
            "fuzzy": 1,
            "partial": 0,
        }

        ordered = sorted(
            prepared,
            key=lambda sid: (
                -kind_priority[prepared[sid][1]],
                -prepared[sid][0],
                -prepared[sid][2],
                -prepared[sid][3],
                -float(row_by_id[sid]["best_rec_score"]),
                int(row_by_id[sid]["best_gid"]),
                sid,
            ),
        )[:limit]

        hits: list[OCRSearchHit] = []
        for sid in ordered:
            r = row_by_id[sid]
            final_score, kind, coverage, fuzzy, phrase, retrieval_score = prepared[sid]
            hits.append(
                OCRSearchHit(
                    span_id=sid,
                    video_id=str(r["video_id"]),
                    scene_id_start=str(r["scene_id_start"]),
                    scene_id_end=str(r["scene_id_end"]),
                    scene_order_start=int(r["scene_order_start"]),
                    scene_order_end=int(r["scene_order_end"]),
                    start_gid=int(r["start_gid"]),
                    end_gid=int(r["end_gid"]),
                    best_gid=int(r["best_gid"]),
                    start_time=float(r["start_time"]),
                    end_time=float(r["end_time"]),
                    text=str(r["text"]),
                    normalized_text=str(r["normalized_text"]),
                    ascii_text=str(r["ascii_text"]),
                    best_rec_score=float(r["best_rec_score"]),
                    best_det_score=float(r["best_det_score"]),
                    occurrences=int(r["occurrences"]),
                    search_score=float(final_score),
                    lexical_rank=lex_rank.get(sid),
                    trigram_rank=tri_rank.get(sid),
                    retrieval_score=float(retrieval_score),
                    match_kind=kind,
                    token_coverage=float(coverage),
                    fuzzy_similarity=float(fuzzy),
                    phrase_match=bool(phrase),
                )
            )
        return hits
