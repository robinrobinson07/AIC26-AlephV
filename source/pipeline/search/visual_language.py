from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Sequence

from source.pipeline import pipeline_env


logger = logging.getLogger("aic_visual_language")

_VI_CHARS = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯàáạảãèéẹẻẽìíịỉĩòóọỏõùúụủũỳýỵỷỹ]",
    re.I,
)

# Visual-only aliases. OCR/ASR always keep the original Vietnamese strings.
# This is intentionally conservative and ports the useful legacy behavior.
_VI_VISUAL_ALIASES = [
    (re.compile(r"\bmúa\s+lân\b", re.I),
     "traditional lion dance performance with performers inside a colorful lion costume"),
    (re.compile(r"\b(?:con|chú)\s+lân\b", re.I),
     "traditional lion dance creature or colorful lion dance costume"),
    (re.compile(r"\bsư\s+tử\b", re.I), "real lion animal"),
    (re.compile(r"\bmúa\s+rồng\b", re.I),
     "traditional dragon dance performance with performers carrying a long dragon costume"),
    (re.compile(r"\bxe\s+cứu\s+hỏa\b", re.I), "fire truck"),
    (re.compile(r"\bcảnh\s+sát\s+giao\s+thông\b", re.I), "traffic police officer"),
    (re.compile(r"\bbóng\s+bàn\b", re.I), "table tennis"),
    (re.compile(r"\bdâu\s+bòn\s+bon\b|\bbòn\s+bon\b", re.I),
     "langsat lanzones longkong bon bon tropical fruit"),
    (re.compile(r"\bmăng\s+cụt\b", re.I), "mangosteen fruit"),
    (re.compile(r"\bsầu\s+riêng\b", re.I), "durian fruit"),
    (re.compile(r"\bmì\s+tôm\b", re.I), "instant noodle cartons or packages"),
    (re.compile(r"\bbông\s+hẹ\b", re.I), "long green garlic chives or flowering chives"),
    (re.compile(r"\bdồi\s+trường\b", re.I), "white tubular pork intestine offal"),
    (re.compile(r"\bván\s+ngựa\b", re.I), "traditional raised wooden platform bed"),
    (re.compile(r"\bthớt\s+gỗ\b", re.I), "wooden chopping boards"),
    (re.compile(r"\bbăng[-\s]?rôn\b", re.I), "large printed banner"),
    (re.compile(r"\bhạt\s+sen\b", re.I), "lotus seed"),
    (re.compile(r"\bđua\s+xe\s+đạp\b", re.I), "road cycling race"),
]

_EN_VISUAL_ALIASES = [
    (re.compile(r"\blion\s+dance\b", re.I),
     "traditional lion dance performance with performers inside a colorful lion costume"),
    (re.compile(r"\bdragon\s+dance\b", re.I),
     "traditional dragon dance performance with performers carrying a long dragon costume"),
]


def looks_vietnamese(text: str) -> bool:
    text = str(text or "")
    if _VI_CHARS.search(text):
        return True
    words = set(re.findall(r"\w+", text.casefold()))
    markers = {
        "một", "người", "đang", "trong", "và", "có", "cảnh", "chiếc", "màu",
        "sau", "trước", "đội", "nón", "đeo", "kính", "đoạn", "video", "khung",
        "phía", "bên", "nhóm", "hai", "ba", "bốn", "năm",
    }
    return len(words & markers) >= 2





class GeminiTextTranslator:
    """VI -> EN query translation via Gemini Developer API / AI Studio key."""

    endpoint_template = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "{model}:generateContent"
    )

    def __init__(
        self,
        api_key: str | None = None,
        *,
        api_key_path: str | Path | None = None,
        timeout_s: float = 15.0,
        model: str = "gemini-3.5-flash-lite",
    ):
        self.model = str(model or "gemini-3.5-flash-lite").strip()
        self.timeout_s = max(1.0, float(timeout_s))
        self.api_key_path = Path(
            api_key_path
            or os.environ.get(
                "AIC_GEMINI_API_KEY_PATH",
                "config/gemini_api_key.txt",
            )
        )

        self.api_key = str(
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()

        if not self.api_key and self.api_key_path.exists():
            self.api_key = self.api_key_path.read_text(
                encoding="utf-8"
            ).strip()

    @staticmethod
    def _build_prompt(texts: Sequence[str]) -> str:
        return (
            "Translate each Vietnamese string in the JSON array below into "
            "natural, literal English for image/video semantic retrieval. "
            "Preserve every concrete object, count, color, action, named entity, "
            "spatial relation, and temporal relation. Do not summarize, infer, "
            "explain, or add information. Return ONLY a JSON array of English "
            "strings in exactly the same order and with exactly the same number "
            "of elements.\n\n"
            + json.dumps(list(texts), ensure_ascii=False)
        )

    @staticmethod
    def _parse_json_array(text: str, expected: int) -> List[str]:
        raw = str(text or "").strip()

        # Defensive cleanup in case the model wraps JSON in a markdown fence.
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
            raw = re.sub(r"\s*```$", "", raw)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Last-resort extraction of the outer JSON array.
            left = raw.find("[")
            right = raw.rfind("]")
            if left < 0 or right <= left:
                raise RuntimeError(
                    "Gemini translation did not return a JSON array."
                )
            data = json.loads(raw[left:right + 1])

        if not isinstance(data, list) or len(data) != expected:
            raise RuntimeError(
                "Gemini translation returned an unexpected result count "
                f"({len(data) if isinstance(data, list) else 'non-list'} "
                f"for {expected} inputs)."
            )

        rows = [str(x).strip() for x in data]
        if any(not x for x in rows):
            raise RuntimeError(
                "Gemini translation returned at least one empty translation."
            )
        return rows

    def _translate_chunk(self, texts: Sequence[str]) -> List[str]:
        if not self.api_key:
            raise RuntimeError(
                "Gemini translation is enabled but no API key was found. "
                "Expected config/gemini_api_key.txt, GEMINI_API_KEY, "
                "or GOOGLE_API_KEY."
            )

        import urllib.error
        import urllib.request

        endpoint = self.endpoint_template.format(model=self.model)
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": self._build_prompt(texts)}],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "maxOutputTokens": 4096,
            },
        }

        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "x-goog-api-key": self.api_key,
            },
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout_s,
            ) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode(
                    "utf-8",
                    errors="replace",
                )[:1200]
            except Exception:
                pass
            raise RuntimeError(
                f"Gemini Translation HTTP {exc.code}: "
                f"{detail or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Gemini Translation network error: {exc.reason}"
            ) from exc

        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback")
            raise RuntimeError(
                "Gemini Translation returned no candidates"
                + (f": {feedback}" if feedback else ".")
            )

        parts = candidates[0].get("content", {}).get("parts", [])
        text = "\n".join(
            str(part.get("text", ""))
            for part in parts
            if part.get("text")
        ).strip()

        if not text:
            raise RuntimeError(
                "Gemini Translation returned a candidate with no text."
            )

        return self._parse_json_array(text, len(texts))

    def translate_many(self, texts: Sequence[str]) -> List[str]:
        texts = [str(x) for x in texts]
        if not texts:
            return []

        # One batched request for normal QuerySpec/event expansion; split only
        # unusually large batches.
        out: List[str] = []
        chunk_size = 16
        for start in range(0, len(texts), chunk_size):
            out.extend(
                self._translate_chunk(texts[start:start + chunk_size])
            )
        return out


class GoogleCloudTranslator:
    """Google Cloud Translation Basic v2: Vietnamese -> English.

    Uses the official REST API with an API key sent via X-goog-api-key.
    No Google client library is required.
    """

    endpoint = "https://translation.googleapis.com/language/translate/v2"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout_s: float = 10.0,
        model: str = "nmt",
    ):
        self.api_key = str(
            api_key
            or os.environ.get("AIC_GOOGLE_TRANSLATE_API_KEY")
            or os.environ.get("GOOGLE_TRANSLATE_API_KEY")
            or ""
        ).strip()
        self.timeout_s = max(1.0, float(timeout_s))
        self.model = str(model or "nmt").strip() or "nmt"

    def _translate_chunk(self, texts: Sequence[str]) -> List[str]:
        if not self.api_key:
            raise RuntimeError(
                "Google translation is enabled but no API key is configured. "
                "Set AIC_GOOGLE_TRANSLATE_API_KEY or GOOGLE_TRANSLATE_API_KEY."
            )

        import html
        import urllib.error
        import urllib.request

        body = json.dumps(
            {
                "q": list(texts),
                "source": "vi",
                "target": "en",
                "format": "text",
                "model": self.model,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        req = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "X-goog-api-key": self.api_key,
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Read only the server error text; never include the API key.
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:800]
            except Exception:
                pass
            raise RuntimeError(
                f"Google Translation HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Google Translation network error: {exc.reason}"
            ) from exc

        rows = payload.get("data", {}).get("translations", [])
        if len(rows) != len(texts):
            raise RuntimeError(
                "Google Translation returned an unexpected number of results "
                f"({len(rows)} for {len(texts)} inputs)."
            )

        return [
            html.unescape(str(row.get("translatedText", "")).strip())
            for row in rows
        ]

    def translate_many(self, texts: Sequence[str]) -> List[str]:
        texts = [str(x) for x in texts]
        if not texts:
            return []

        # Basic v2 accepts arrays; keep well below the documented 128-string
        # request limit to make retries/failures cheap.
        out: List[str] = []
        chunk_size = 64
        for start in range(0, len(texts), chunk_size):
            out.extend(self._translate_chunk(texts[start:start + chunk_size]))
        return out


class NLLBTranslator:
    """Lazy, batched Vietnamese -> English NLLB translation."""

    def __init__(
        self,
        model_name: str = "facebook/nllb-200-distilled-600M",
        device: str | None = None,
        *,
        num_beams: int = 1,
        revision: str | None = None,
    ):
        self.model_name = str(model_name)
        self.device = str(device or "cpu")
        self.num_beams = max(1, int(num_beams))
        # Pin a revision that contains model.safetensors.  This avoids the
        # torch.load() code path that is rejected by newer Transformers when
        # torch<2.6 because of CVE-2025-32434.  The revision remains
        # configurable for offline mirrors / future model updates.
        self.revision = str(
            revision
            or pipeline_env(
                "TRANSLATION_REVISION",
                "38bd1c6a0f58097b26ef7c7cd73a0dcac034350a",
            )
        )
        self._model = None
        self._tok = None
        self._torch = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import gc
            import torch
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file as load_safetensors_file
            from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer
        except Exception as exc:
            raise RuntimeError("NLLB translation requires torch + transformers") from exc

        self._torch = torch
        device = self.device
        if device.lower() == "auto":
            # Keep 4GB-class GPUs free for exact SigLIP search unless explicitly
            # overridden with AIC_TRANSLATION_DEVICE=cuda.
            device = "cpu"
        self.device = device

        self._tok = AutoTokenizer.from_pretrained(
            self.model_name,
            src_lang="vie_Latn",
            revision=self.revision,
            use_fast=True,
        )
        dtype = torch.float16 if device.startswith("cuda") else torch.float32

        # Bypass Transformers' checkpoint loader completely.
        #
        # On the user's Windows + Transformers 4.57.x environment,
        # `from_pretrained()` leaves NLLB's tied embedding group on the meta
        # device even with eager loading.  Instead we:
        #   1) instantiate a real CPU model from config,
        #   2) read model.safetensors directly,
        #   3) load the raw state_dict,
        #   4) re-assert tied weights,
        #   5) verify there are zero meta parameters.
        #
        # This uses the already cached 2.46 GB safetensors file and therefore
        # does not require the blocked torch.load() path.

        config = AutoConfig.from_pretrained(
            self.model_name,
            revision=self.revision,
        )
        self._model = AutoModelForSeq2SeqLM.from_config(config)
        try:
            self._model.tie_weights()
        except Exception as exc:
            logger.debug("NLLB initial tie_weights() warning: %s", exc)

        try:
            safetensors_path = hf_hub_download(
                repo_id=self.model_name,
                filename="model.safetensors",
                revision=self.revision,
                local_files_only=True,
            )
        except Exception:
            safetensors_path = hf_hub_download(
                repo_id=self.model_name,
                filename="model.safetensors",
                revision=self.revision,
            )

        state = load_safetensors_file(safetensors_path, device="cpu")

        tied_names = {
            "model.shared.weight",
            "model.encoder.embed_tokens.weight",
            "model.decoder.embed_tokens.weight",
            "lm_head.weight",
        }
        present_tied = sorted(tied_names.intersection(state.keys()))
        if not present_tied:
            raise RuntimeError(
                "NLLB safetensors contains none of the expected tied embedding "
                "tensors; refusing to use randomly initialized embeddings."
            )

        incompatible = self._model.load_state_dict(state, strict=False)

        bad_missing = [
            name
            for name in incompatible.missing_keys
            if name not in tied_names
        ]
        if bad_missing:
            sample = ", ".join(bad_missing[:10])
            raise RuntimeError(
                "NLLB manual safetensors load is missing non-tied parameters "
                f"({len(bad_missing)} tensors; e.g. {sample})."
            )

        if incompatible.unexpected_keys:
            logger.warning(
                "NLLB manual load ignored %d unexpected keys: %s",
                len(incompatible.unexpected_keys),
                ", ".join(incompatible.unexpected_keys[:8]),
            )

        self._model.tie_weights()

        # Free the temporary checkpoint tensor dictionary before inference.
        del state
        gc.collect()

        meta_names = [
            name
            for name, param in self._model.named_parameters()
            if getattr(param, "is_meta", False)
        ]
        if meta_names:
            sample = ", ".join(meta_names[:8])
            raise RuntimeError(
                "NLLB manual loader unexpectedly produced meta parameters "
                f"({len(meta_names)} tensors; e.g. {sample})."
            )

        if device != "cpu":
            self._model = self._model.to(device=device, dtype=dtype)

        self._model.eval()
        logger.info(
            "NLLB manual safetensors load ready: revision=%s tied_source=%s device=%s",
            self.revision,
            present_tied[0],
            device,
        )

    def translate_many(self, texts: Sequence[str]) -> List[str]:
        texts = [str(x) for x in texts]
        if not texts:
            return []
        self._load()
        tok = self._tok
        batch = tok(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=384,
        ).to(self.device)
        bos = tok.convert_tokens_to_ids("eng_Latn")
        with self._torch.inference_mode():
            out = self._model.generate(
                **batch,
                forced_bos_token_id=bos,
                max_new_tokens=256,
                num_beams=self.num_beams,
            )
        return [x.strip() for x in tok.batch_decode(out, skip_special_tokens=True)]


class VisualLanguageCompiler:
    """Build an English companion branch for visual retrieval.

    Legacy lesson:
      visual semantics -> translated/canonical English
      OCR/ASR semantics -> original language

    V9 improves on legacy by KEEPING the Vietnamese visual branch too. VI and EN
    later fuse by rank, so either language can rescue the other.
    """

    def __init__(
        self,
        *,
        cache_path: str | Path | None = None,
        enabled: bool | None = None,
        model_name: str | None = None,
        device: str | None = None,
        num_beams: int | None = None,
        revision: str | None = None,
        translator: Any | None = None,
        provider: str | None = None,
        google_api_key: str | None = None,
        gemini_api_key: str | None = None,
        gemini_api_key_path: str | Path | None = None,
    ):
        if enabled is None:
            enabled = str(pipeline_env("TRANSLATE_VISUAL", "1")).strip().lower() not in {
                "0", "false", "no", "off",
            }
        self.enabled = bool(enabled)
        self.provider = str(
            provider
            or pipeline_env("TRANSLATION_PROVIDER", "gemini")
        ).strip().lower()
        if self.provider not in {"gemini", "google", "nllb"}:
            raise ValueError(
                f"Unsupported translation provider: {self.provider!r}; "
                "expected 'gemini', 'google', or 'nllb'."
            )
        self.google_api_key = str(
            google_api_key
            or os.environ.get("AIC_GOOGLE_TRANSLATE_API_KEY")
            or os.environ.get("GOOGLE_TRANSLATE_API_KEY")
            or ""
        ).strip()
        self.google_timeout_s = float(
            os.environ.get("AIC_GOOGLE_TRANSLATE_TIMEOUT_S", "10")
        )
        self.google_model = str(
            os.environ.get("AIC_GOOGLE_TRANSLATE_MODEL", "nmt")
        ).strip() or "nmt"

        self.gemini_api_key = str(
            gemini_api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        self.gemini_api_key_path = Path(
            gemini_api_key_path
            or os.environ.get(
                "AIC_GEMINI_API_KEY_PATH",
                "config/gemini_api_key.txt",
            )
        )
        self.gemini_timeout_s = float(
            os.environ.get(
                "AIC_GEMINI_TRANSLATE_TIMEOUT_S",
                "15",
            )
        )
        self.gemini_model = str(
            os.environ.get(
                "AIC_GEMINI_TRANSLATE_MODEL",
                "gemini-3.5-flash-lite",
            )
        ).strip() or "gemini-3.5-flash-lite"

        self.model_name = str(
            model_name
            or pipeline_env("TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M")
        )
        self.device = str(device or pipeline_env("TRANSLATION_DEVICE", "cpu"))
        self.num_beams = max(
            1,
            int(num_beams or int(pipeline_env("TRANSLATION_BEAMS", "1"))),
        )
        self.revision = str(
            revision
            or pipeline_env(
                "TRANSLATION_REVISION",
                "38bd1c6a0f58097b26ef7c7cd73a0dcac034350a",
            )
        )
        self.cache_path = Path(cache_path) if cache_path else None
        self._translator = translator
        self._cache: Dict[str, str] = {}
        self._lock = threading.Lock()
        self.last_trace: Dict[str, Any] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_path or not self.cache_path.exists():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._cache = {
                    str(k): str(v)
                    for k, v in data.items()
                    if str(k).strip() and str(v).strip()
                }
        except Exception as exc:
            logger.warning("Could not load translation cache: %s", exc)

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(self._cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.cache_path)

    def _get_translator(self):
        if self._translator is None:
            if self.provider == "gemini":
                self._translator = GeminiTextTranslator(
                    self.gemini_api_key,
                    api_key_path=self.gemini_api_key_path,
                    timeout_s=self.gemini_timeout_s,
                    model=self.gemini_model,
                )
            elif self.provider == "google":
                self._translator = GoogleCloudTranslator(
                    self.google_api_key,
                    timeout_s=self.google_timeout_s,
                    model=self.google_model,
                )
            else:
                self._translator = NLLBTranslator(
                    self.model_name,
                    device=self.device,
                    num_beams=self.num_beams,
                    revision=self.revision,
                )
        return self._translator

    @staticmethod
    def canonicalize_visual(raw: str, translated: str) -> str:
        raw_clean = re.sub(r"\s+", " ", str(raw)).strip()
        eng = re.sub(r"\s+", " ", str(translated)).strip()

        for pat, replacement in _VI_VISUAL_ALIASES:
            if not pat.search(raw_clean):
                continue
            if pat.fullmatch(raw_clean):
                return replacement
            if replacement.casefold() not in eng.casefold():
                eng = f"{eng}; {replacement}" if eng else replacement

        # Do not turn a canonical lion-dance string into another nested alias.
        if (
            "traditional lion dance performance" not in eng.casefold()
            and "traditional dragon dance performance" not in eng.casefold()
        ):
            for pat, replacement in _EN_VISUAL_ALIASES:
                if pat.search(eng):
                    eng = pat.sub(replacement, eng)

        if re.fullmatch(r"\s*(?:a\s+)?lion\s*", eng, flags=re.I):
            return "real lion animal in wildlife, a living lion with a mane"

        return re.sub(r"\s+", " ", eng).strip()

    def compile_many(self, texts: Sequence[str]) -> List[Dict[str, Any]]:
        raws = [re.sub(r"\s+", " ", str(x or "")).strip() for x in texts]
        if not raws:
            self.last_trace = {
                "enabled": self.enabled,
                "translated": 0,
                "cache_hits": 0,
                "failed": 0,
                "rows": [],
            }
            return []

        translated: List[str | None] = [None] * len(raws)
        pending: List[str] = []
        pending_idx: List[int] = []
        cache_hits = 0

        with self._lock:
            for i, raw in enumerate(raws):
                if not raw:
                    translated[i] = ""
                elif not self.enabled or not looks_vietnamese(raw):
                    translated[i] = raw
                elif f"{self.provider}:{raw}" in self._cache:
                    translated[i] = self._cache[f"{self.provider}:{raw}"]
                    cache_hits += 1
                else:
                    pending.append(raw)
                    pending_idx.append(i)

            error = ""
            failed = 0
            if pending:
                try:
                    outputs = self._get_translator().translate_many(pending)
                    for idx, raw, eng in zip(pending_idx, pending, outputs):
                        eng = re.sub(r"\s+", " ", str(eng or "")).strip()
                        if eng:
                            translated[idx] = eng
                            self._cache[f"{self.provider}:{raw}"] = eng
                        else:
                            translated[idx] = raw
                            failed += 1
                    self._save_cache()
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "Visual translation failed; VI branch remains active: %s",
                        error,
                    )
                    for idx, raw in zip(pending_idx, pending):
                        translated[idx] = raw
                        failed += 1

        rows: List[Dict[str, Any]] = []
        translated_count = 0
        for raw, eng in zip(raws, translated):
            eng = str(eng or raw)
            canonical = self.canonicalize_visual(raw, eng)
            used = bool(
                looks_vietnamese(raw)
                and eng.strip()
                and eng.casefold() != raw.casefold()
            )
            translated_count += int(used)
            rows.append({
                "raw": raw,
                "translated": eng,
                "canonical": canonical,
                "is_vietnamese": looks_vietnamese(raw),
                "used_translation": used,
            })

        self.last_trace = {
            "enabled": self.enabled,
            "provider": self.provider,
            "model": (
                self.gemini_model
                if self.provider == "gemini"
                else self.google_model
                if self.provider == "google"
                else self.model_name
            ),
            "device": (
                "remote-api"
                if self.provider in {"gemini", "google"}
                else self.device
            ),
            "revision": (
                ""
                if self.provider in {"gemini", "google"}
                else self.revision
            ),
            "translated": translated_count,
            "cache_hits": cache_hits,
            "failed": failed,
            "error": error,
            "rows": rows,
        }
        return rows
