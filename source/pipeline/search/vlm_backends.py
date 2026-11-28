from __future__ import annotations

import base64
import json
import logging
import os
import time
import threading
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

# Process-wide Gemini request throttle. Submission mode can raise this without
# changing interactive defaults. All Gemini backend instances (QA, KIS planner,
# KIS verifier) share the same clock so a burst across modules cannot exceed the
# configured request cadence.
_GEMINI_RATE_LOCK = threading.Lock()
_GEMINI_LAST_REQUEST_TS = 0.0
_GEMINI_MIN_INTERVAL_S = 0.0

# Hard rolling 60-second request caps per actual Gemini model.
# Defaults match the AI Studio quota panel supplied for this project.
DEFAULT_GEMINI_MODEL_RPM_LIMITS: Dict[str, int] = {
    "gemini-3.5-flash-lite": 15,
    "gemini-3.1-flash-lite": 15,
    "gemini-2.5-flash-lite": 10,
    "gemini-3.8-flash": 5,
    "gemini-3.7-flash": 5,
    "gemini-3.6-flash": 5,
    "gemini-3.5-flash": 5,
    "gemini-3-flash-preview": 5,
    "gemini-3-flash": 5,
    "gemini-2.5-flash": 5,
}
_GEMINI_MODEL_RPM_LOCK = threading.Lock()
_GEMINI_MODEL_REQUEST_TS: Dict[str, deque] = {}
_GEMINI_MODEL_RATE_WAIT_S: Dict[str, float] = {}
_GEMINI_MODEL_RATE_CALLS: Dict[str, int] = {}


def _model_rpm_limit(model: str) -> int:
    limits = dict(DEFAULT_GEMINI_MODEL_RPM_LIMITS)
    raw = os.environ.get("AIC_GEMINI_MODEL_RPM_LIMITS", "").strip()
    if raw:
        try:
            custom = json.loads(raw)
            if isinstance(custom, dict):
                for key, value in custom.items():
                    limits[str(key)] = max(1, int(value))
        except Exception:
            logger.warning(
                "[VLM/gemini] invalid AIC_GEMINI_MODEL_RPM_LIMITS; using defaults"
            )
    return max(1, int(limits.get(str(model or "").strip(), 5)))


def _throttle_gemini_model(model: str) -> float:
    model = str(model or "").strip()
    limit = _model_rpm_limit(model)
    waited = 0.0

    while True:
        with _GEMINI_MODEL_RPM_LOCK:
            now = time.monotonic()
            q = _GEMINI_MODEL_REQUEST_TS.setdefault(model, deque())
            while q and now - float(q[0]) >= 60.0:
                q.popleft()

            if len(q) < limit:
                q.append(now)
                _GEMINI_MODEL_RATE_CALLS[model] = (
                    int(_GEMINI_MODEL_RATE_CALLS.get(model, 0)) + 1
                )
                _GEMINI_MODEL_RATE_WAIT_S[model] = (
                    float(_GEMINI_MODEL_RATE_WAIT_S.get(model, 0.0))
                    + waited
                )
                return waited

            # Slight cushion keeps us away from the exact provider boundary.
            sleep_s = max(
                0.05,
                60.0 - (now - float(q[0])) + 0.20,
            )

        time.sleep(sleep_s)
        waited += float(sleep_s)


def reset_gemini_model_rate_state() -> None:
    with _GEMINI_MODEL_RPM_LOCK:
        _GEMINI_MODEL_REQUEST_TS.clear()
        _GEMINI_MODEL_RATE_WAIT_S.clear()
        _GEMINI_MODEL_RATE_CALLS.clear()


def get_gemini_model_rate_report() -> Dict[str, Any]:
    with _GEMINI_MODEL_RPM_LOCK:
        return {
            "rpm_limits": dict(DEFAULT_GEMINI_MODEL_RPM_LIMITS),
            "reserved_calls": dict(_GEMINI_MODEL_RATE_CALLS),
            "wait_seconds": {
                key: round(float(value), 3)
                for key, value in _GEMINI_MODEL_RATE_WAIT_S.items()
            },
        }


def set_gemini_min_interval(seconds: float) -> float:
    """Set process-wide minimum seconds between hosted Gemini requests.

    Returns the previous value so callers can restore it after a batch.
    Interactive mode leaves this at 0 unless explicitly changed.
    """
    global _GEMINI_MIN_INTERVAL_S
    previous = float(_GEMINI_MIN_INTERVAL_S)
    try:
        _GEMINI_MIN_INTERVAL_S = max(0.0, float(seconds))
    except Exception:
        _GEMINI_MIN_INTERVAL_S = 0.0
    return previous


def _throttle_gemini_request() -> float:
    global _GEMINI_LAST_REQUEST_TS
    with _GEMINI_RATE_LOCK:
        interval = max(0.0, float(_GEMINI_MIN_INTERVAL_S))
        now = time.monotonic()
        wait_s = max(0.0, interval - (now - float(_GEMINI_LAST_REQUEST_TS)))
        if wait_s > 0.0:
            time.sleep(wait_s)
        _GEMINI_LAST_REQUEST_TS = time.monotonic()
        return wait_s


@dataclass(frozen=True)
class VLMModelSpec:
    id: str
    label: str
    provider: str
    model_name: str
    family: str
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Three local Qwen presets + three Gemini presets.  The aliases qwen1/qwen2/qwen3
# are intentionally stable so the UI does not depend on a long Hugging Face id.
MODEL_SPECS: Dict[str, VLMModelSpec] = {
    "qwen1": VLMModelSpec(
        id="qwen1",
        label="Qwen 1 — Qwen2-VL-2B (local, smallest)",
        provider="local",
        model_name="Qwen/Qwen2-VL-2B-Instruct",
        family="qwen2_vl",
        note="~4.4 GB weights; best first local speed test on 4 GB VRAM.",
    ),
    "qwen2": VLMModelSpec(
        id="qwen2",
        label="Qwen 2 — Qwen2.5-VL-3B (local, current)",
        provider="local",
        model_name="Qwen/Qwen2.5-VL-3B-Instruct",
        family="qwen2_5_vl",
        note="Current baseline; known to CPU-offload heavily on RTX 3050 4 GB.",
    ),
    "qwen3": VLMModelSpec(
        id="qwen3",
        label="Qwen 3 — Qwen3-VL-2B (local, newest 2B)",
        provider="local",
        model_name="Qwen/Qwen3-VL-2B-Instruct",
        family="qwen3_vl",
        note="Requires a transformers build with Qwen3VLForConditionalGeneration (>= 4.57-era support).",
    ),
    "gemini-lite": VLMModelSpec(
        id="gemini-lite",
        label="Gemini 3.5 Flash-Lite (API, fastest)",
        provider="gemini",
        model_name="gemini-3.5-flash-lite",
        family="gemini",
        note="Current low-latency multimodal baseline. Uses the Gemini Interactions API.",
    ),
    "gemini-flash": VLMModelSpec(
        id="gemini-flash",
        label="Gemini 3.7 Flash (API, strong/fast)",
        provider="gemini",
        model_name="gemini-3.7-flash",
        family="gemini",
        note="Current strongest stable Flash preset for multimodal QA. Uses low thinking by default.",
    ),
    "gemini-pro": VLMModelSpec(
        id="gemini-pro",
        label="Gemini 3.1 Pro Preview (API, strongest/slower)",
        provider="gemini",
        model_name="gemini-3.1-pro-preview",
        family="gemini",
        note="Use only for difficult QA/cross-frame reasoning; preview model and usually slower/costlier.",
    ),
}


# Submission-only hosted Gemini model failover. Interactive mode keeps this disabled
# unless a caller explicitly enables it. The pool is ordered from cheapest/highest
# quota to stronger/lower-quota models based on the models exposed in the user's
# Google AI Studio quota panel. Invalid/unavailable models are skipped on a
# retryable model/quota error rather than aborting the whole batch.
DEFAULT_GEMINI_FAILOVER_MODELS: List[str] = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
]
_GEMINI_FAILOVER_LOCK = threading.Lock()
_GEMINI_FAILOVER_ENABLED = True
_GEMINI_FAILOVER_POOL: List[str] = list(DEFAULT_GEMINI_FAILOVER_MODELS)
_GEMINI_FAILOVER_DISABLED: Dict[str, str] = {}
_GEMINI_FAILOVER_SUCCESS: Dict[str, int] = {}
_GEMINI_FAILOVER_FAILURES: Dict[str, int] = {}
_GEMINI_FAILOVER_SWITCHES: List[Dict[str, str]] = []


def _normalize_gemini_pool(models: Optional[List[str]]) -> List[str]:
    values = models or list(DEFAULT_GEMINI_FAILOVER_MODELS)
    out: List[str] = []
    seen = set()
    for raw in values:
        item = str(raw or "").strip()
        if not item:
            continue
        spec = MODEL_SPECS.get(item)
        if spec is not None:
            if spec.provider != "gemini":
                continue
            item = spec.model_name
        if not item.lower().startswith("gemini-"):
            continue
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out or list(DEFAULT_GEMINI_FAILOVER_MODELS)


def configure_gemini_model_failover(enabled: bool, models: Optional[List[str]] = None) -> Dict[str, Any]:
    """Enable/disable submission-scoped Gemini model fallback.

    Returns a snapshot that can be passed to ``restore_gemini_model_failover``.
    Enabling starts a fresh batch health state: once a model returns a retryable
    quota/rate/availability error, it is skipped for the rest of that batch.
    """
    global _GEMINI_FAILOVER_ENABLED, _GEMINI_FAILOVER_POOL
    global _GEMINI_FAILOVER_DISABLED, _GEMINI_FAILOVER_SUCCESS
    global _GEMINI_FAILOVER_FAILURES, _GEMINI_FAILOVER_SWITCHES
    with _GEMINI_FAILOVER_LOCK:
        previous = {
            "enabled": bool(_GEMINI_FAILOVER_ENABLED),
            "pool": list(_GEMINI_FAILOVER_POOL),
            "disabled": dict(_GEMINI_FAILOVER_DISABLED),
            "success": dict(_GEMINI_FAILOVER_SUCCESS),
            "failures": dict(_GEMINI_FAILOVER_FAILURES),
            "switches": list(_GEMINI_FAILOVER_SWITCHES),
        }
        _GEMINI_FAILOVER_ENABLED = bool(enabled)
        _GEMINI_FAILOVER_POOL = _normalize_gemini_pool(models)
        _GEMINI_FAILOVER_DISABLED = {}
        _GEMINI_FAILOVER_SUCCESS = {}
        _GEMINI_FAILOVER_FAILURES = {}
        _GEMINI_FAILOVER_SWITCHES = []
        return previous


def restore_gemini_model_failover(snapshot: Dict[str, Any]) -> None:
    global _GEMINI_FAILOVER_ENABLED, _GEMINI_FAILOVER_POOL
    global _GEMINI_FAILOVER_DISABLED, _GEMINI_FAILOVER_SUCCESS
    global _GEMINI_FAILOVER_FAILURES, _GEMINI_FAILOVER_SWITCHES
    snap = snapshot or {}
    with _GEMINI_FAILOVER_LOCK:
        _GEMINI_FAILOVER_ENABLED = bool(snap.get("enabled", False))
        _GEMINI_FAILOVER_POOL = _normalize_gemini_pool(list(snap.get("pool") or DEFAULT_GEMINI_FAILOVER_MODELS))
        _GEMINI_FAILOVER_DISABLED = dict(snap.get("disabled") or {})
        _GEMINI_FAILOVER_SUCCESS = {str(k): int(v) for k, v in dict(snap.get("success") or {}).items()}
        _GEMINI_FAILOVER_FAILURES = {str(k): int(v) for k, v in dict(snap.get("failures") or {}).items()}
        _GEMINI_FAILOVER_SWITCHES = list(snap.get("switches") or [])


def get_gemini_model_failover_report() -> Dict[str, Any]:
    with _GEMINI_FAILOVER_LOCK:
        return {
            "enabled": bool(_GEMINI_FAILOVER_ENABLED),
            "pool": list(_GEMINI_FAILOVER_POOL),
            "disabled_models": dict(_GEMINI_FAILOVER_DISABLED),
            "success_counts": dict(_GEMINI_FAILOVER_SUCCESS),
            "failure_counts": dict(_GEMINI_FAILOVER_FAILURES),
            "switches": list(_GEMINI_FAILOVER_SWITCHES),
            "rate": get_gemini_model_rate_report(),
        }


def _gemini_failover_is_enabled() -> bool:
    with _GEMINI_FAILOVER_LOCK:
        return bool(_GEMINI_FAILOVER_ENABLED)


def _gemini_candidates(primary: str) -> List[str]:
    primary = str(primary or "").strip()
    with _GEMINI_FAILOVER_LOCK:
        if not _GEMINI_FAILOVER_ENABLED:
            return [primary]
        pool = [primary] + [m for m in _GEMINI_FAILOVER_POOL if m != primary]
        disabled = set(_GEMINI_FAILOVER_DISABLED)
    return [m for m in pool if m and m not in disabled]


def _gemini_retryable_model_error(exc: Exception) -> bool:
    """True only for errors where another Gemini model may plausibly succeed."""
    parts = [type(exc).__name__, str(exc)]
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if val is not None:
            parts.append(str(val))
    text = " ".join(parts).lower()
    hard_auth = ("401", "unauthenticated", "invalid api key", "api key not valid", "permission_denied")
    if any(x in text for x in hard_auth):
        return False
    retryable = (
        "429", "resource_exhausted", "resource exhausted", "quota",
        "rate limit", "too many requests",
        "500", "502", "503", "504", "internal", "unavailable",
        "overloaded", "capacity", "temporarily unavailable",
        "deadline exceeded", "timeout", "timed out",
        "404", "not found", "model is not found", "model not found",
        "unsupported model",
    )
    return any(x in text for x in retryable)


def _gemini_thinking_level(model: str) -> str:
    low = str(model or "").lower()
    # 3.7 Flash rejects `minimal`; Gemini 2.5 families use low/medium/high.
    if "3.7-flash" in low or "2.5-flash" in low or "pro" in low:
        return "low"
    return "minimal"


def _record_gemini_failure(model: str, exc: Exception) -> None:
    reason = f"{type(exc).__name__}: {exc}"[:500]
    with _GEMINI_FAILOVER_LOCK:
        _GEMINI_FAILOVER_FAILURES[model] = int(_GEMINI_FAILOVER_FAILURES.get(model, 0)) + 1
        _GEMINI_FAILOVER_DISABLED[model] = reason


def _record_gemini_success(primary: str, used: str) -> None:
    with _GEMINI_FAILOVER_LOCK:
        _GEMINI_FAILOVER_SUCCESS[used] = int(_GEMINI_FAILOVER_SUCCESS.get(used, 0)) + 1
        if used != primary:
            event = {"from": primary, "to": used}
            if not _GEMINI_FAILOVER_SWITCHES or _GEMINI_FAILOVER_SWITCHES[-1] != event:
                _GEMINI_FAILOVER_SWITCHES.append(event)


def list_vlm_models() -> list[Dict[str, Any]]:
    return [MODEL_SPECS[k].to_dict() for k in ("qwen1", "qwen2", "qwen3", "gemini-lite", "gemini-flash", "gemini-pro")]


def resolve_model_spec(model_id_or_name: str, provider: Optional[str] = None) -> VLMModelSpec:
    raw = str(model_id_or_name or "qwen2").strip()
    if raw in MODEL_SPECS:
        spec = MODEL_SPECS[raw]
        if provider and provider not in {"auto", spec.provider}:
            # Explicit provider wins only for raw model names, not named presets.
            raise ValueError(f"Preset {raw!r} belongs to provider {spec.provider!r}, not {provider!r}.")
        return spec

    p = str(provider or "auto").strip().lower()
    if p == "auto":
        p = "gemini" if raw.lower().startswith("gemini-") else "local"
    if p == "gemini":
        return VLMModelSpec(raw, raw, "gemini", raw, "gemini", "Custom Gemini model id")

    family = "qwen2_5_vl"
    low = raw.lower()
    if "qwen3-vl" in low:
        family = "qwen3_vl"
    elif "qwen2-vl" in low and "2.5" not in low:
        family = "qwen2_vl"
    return VLMModelSpec(raw, raw, "local", raw, family, "Custom local model id")


class LocalQwenVLMBackend:
    """Local Qwen-VL backend supporting Qwen2-VL, Qwen2.5-VL and Qwen3-VL."""

    def __init__(self, model_name: str, family: str, device_map: str = "auto"):
        self.model_name = model_name
        self.family = family
        self.device_map = device_map
        self.model = None
        self.processor = None
        self._torch = None
        self.load_seconds: Optional[float] = None
        self.device_summary: Dict[str, Any] = {}

    def _load(self) -> None:
        if self.model is not None:
            return
        try:
            import torch
            import transformers
            from transformers import AutoProcessor
        except Exception as exc:
            raise RuntimeError("Local Qwen VLM cần torch + transformers.") from exc

        if self.device_map == "auto":
            try:
                import accelerate  # noqa: F401
            except Exception as exc:
                raise RuntimeError(
                    "Local Qwen với device_map='auto' cần accelerate. Cài: python -m pip install accelerate"
                ) from exc

        try:
            if self.family == "qwen2_vl":
                from transformers import Qwen2VLForConditionalGeneration as ModelClass
            elif self.family == "qwen3_vl":
                from transformers import Qwen3VLForConditionalGeneration as ModelClass
            else:
                from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
        except Exception as exc:
            if self.family == "qwen3_vl":
                raise RuntimeError(
                    "Qwen3-VL chưa được transformers hiện tại hỗ trợ. "
                    "Nâng transformers lên bản có Qwen3VLForConditionalGeneration (Qwen khuyến nghị >=4.57-era)."
                ) from exc
            raise RuntimeError(f"Transformers hiện tại không load được {self.family}: {exc}") from exc

        t0 = time.perf_counter()
        logger.info("[VLM/local] Loading %s (family=%s, device_map=%s)", self.model_name, self.family, self.device_map)
        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(self.model_name)

        kwargs: Dict[str, Any] = {"device_map": self.device_map}
        # Newer Qwen3 uses dtype=; older models use torch_dtype=.  Try the family-native spelling first.
        if self.family == "qwen3_vl":
            kwargs["dtype"] = "auto"
        else:
            kwargs["torch_dtype"] = "auto"
        try:
            self.model = ModelClass.from_pretrained(self.model_name, **kwargs)
        except TypeError:
            kwargs.pop("dtype", None)
            kwargs["torch_dtype"] = "auto"
            self.model = ModelClass.from_pretrained(self.model_name, **kwargs)
        self.model.eval()
        self.load_seconds = time.perf_counter() - t0

        device_map = getattr(self.model, "hf_device_map", None)
        gpu_parts = 0
        cpu_parts = 0
        disk_parts = 0
        if isinstance(device_map, dict):
            for dev in device_map.values():
                if dev == "cpu":
                    cpu_parts += 1
                elif dev == "disk":
                    disk_parts += 1
                elif isinstance(dev, int) or (isinstance(dev, str) and dev.startswith("cuda")):
                    gpu_parts += 1
        self.device_summary = {
            "device_map": device_map,
            "gpu_parts": gpu_parts,
            "cpu_parts": cpu_parts,
            "disk_parts": disk_parts,
            "cuda_available": bool(torch.cuda.is_available()),
            "transformers_version": getattr(transformers, "__version__", "unknown"),
        }
        logger.info(
            "[VLM/local] Loaded in %.2fs | GPU=%d CPU=%d disk=%d",
            self.load_seconds,
            gpu_parts,
            cpu_parts,
            disk_parts,
        )

    def _input_device(self):
        try:
            return self.model.get_input_embeddings().weight.device
        except Exception:
            try:
                return self.model.device
            except Exception:
                return "cuda" if self._torch.cuda.is_available() else "cpu"

    def answer(self, image_path: Path, prompt: str, max_new_tokens: int = 24) -> Tuple[str, Dict[str, Any]]:
        self._load()
        image_path = Path(image_path)
        image = Image.open(image_path).convert("RGB")
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": prompt},
            ],
        }]

        if self.family == "qwen3_vl":
            # Qwen3-VL processor can consume the interleaved message directly.
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        else:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt")
        inputs = inputs.to(self._input_device())

        t0 = time.perf_counter()
        logger.info("[VLM/local] Inference start %s tokens=%d", self.model_name, max_new_tokens)
        with self._torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max(4, int(max_new_tokens)),
                do_sample=False,
                use_cache=True,
            )
        infer_s = time.perf_counter() - t0
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
        decoded = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
        return decoded, {
            "provider": "local",
            "model_name": self.model_name,
            "load_s": round(float(self.load_seconds or 0.0), 3),
            "inference_s": round(float(infer_s), 3),
            "max_new_tokens": int(max_new_tokens),
            "device_summary": self.device_summary,
        }


class GeminiVLMBackend:
    """Hosted Gemini backend using the current Interactions API.

    The API key is read from config/gemini_api_key.txt by default.  Interactions
    are stateless (store=False) because AIC QA/KIS calls are independent.
    """

    def __init__(self, project_root: Path, model_name: str, api_key_path: Optional[Path] = None):
        self.root = Path(project_root)
        self.model_name = model_name
        self.api_key_path = Path(api_key_path) if api_key_path else self.root / "config" / "gemini_api_key.txt"
        # google-genai HttpOptions.timeout is milliseconds. 120s is long enough
        # for normal Flash-Lite image calls but prevents an accepted connection
        # from hanging a submission indefinitely.
        self.request_timeout_ms = max(
            15_000,
            int(
                os.environ.get(
                    "AIC_GEMINI_REQUEST_TIMEOUT_MS",
                    "120000",
                )
            ),
        )
        self._client = None
        self._sdk_version = "unknown"
        self.load_seconds: Optional[float] = 0.0
        self.device_summary = {"remote": True, "provider": "gemini", "api": "interactions"}

    def _read_key(self) -> str:
        key = ""
        if self.api_key_path.exists():
            key = self.api_key_path.read_text(encoding="utf-8").strip()
        if not key:
            key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key or "PASTE_" in key.upper() or key.upper().startswith("YOUR_"):
            raise RuntimeError(
                f"Chưa có Gemini API key. Dán key vào: {self.api_key_path} "
                "(một dòng, không dấu ngoặc)."
            )
        return key

    def _load(self) -> None:
        if self._client is not None:
            return
        try:
            from google import genai
            try:
                from importlib.metadata import version
                self._sdk_version = version("google-genai")
            except Exception:
                self._sdk_version = "unknown"
        except Exception as exc:
            raise RuntimeError(
                "Gemini backend cần SDK mới: python -m pip install -U 'google-genai>=2.3.0'"
            ) from exc

        key = self._read_key()
        t0 = time.perf_counter()
        self._client = genai.Client(
            api_key=key,
            http_options={"timeout": int(self.request_timeout_ms)},
        )
        self.device_summary["request_timeout_ms"] = int(
            self.request_timeout_ms
        )
        if not hasattr(self._client, "interactions"):
            raise RuntimeError(
                f"google-genai {self._sdk_version} chưa có Interactions API. "
                "Nâng cấp: python -m pip install -U 'google-genai>=2.3.0'"
            )
        self.load_seconds = time.perf_counter() - t0
        self.device_summary["google_genai_version"] = self._sdk_version

    @staticmethod
    def _mime_type(path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix in {".png"}:
            return "image/png"
        if suffix in {".webp"}:
            return "image/webp"
        return "image/jpeg"

    def _create_interaction_with_failover(self, kwargs: Dict[str, Any]) -> Tuple[Any, str, float, List[Dict[str, str]], str]:
        """Create one interaction, failing over across Gemini models when safe.

        The selected model is sticky only through the shared batch health state:
        a model that hits quota/rate/availability failure is disabled for the
        remainder of the submission run. Authentication or malformed-request
        failures are never hidden by switching models.
        """
        primary = self.model_name
        candidates = _gemini_candidates(primary)
        if not candidates:
            report = get_gemini_model_failover_report()
            raise RuntimeError(f"No healthy Gemini model remains in failover pool: {report.get('disabled_models', {})}")
        attempts: List[Dict[str, str]] = []
        last_exc: Optional[Exception] = None
        total_wait_s = 0.0
        for model in candidates:
            local_kwargs = dict(kwargs)
            local_kwargs["model"] = model
            generation_config = dict(local_kwargs.get("generation_config") or {})
            thinking_level = _gemini_thinking_level(model)
            generation_config["thinking_level"] = thinking_level
            local_kwargs["generation_config"] = generation_config
            wait_s = _throttle_gemini_request()
            model_wait_s = _throttle_gemini_model(model)
            total_wait_s += float(wait_s) + float(model_wait_s)
            try:
                try:
                    interaction = self._client.interactions.create(**local_kwargs)
                except TypeError:
                    # SDK compatibility fallback for response_format only.
                    local_kwargs.pop("response_format", None)
                    interaction = self._client.interactions.create(**local_kwargs)
                _record_gemini_success(primary, model)
                if model != primary:
                    logger.warning("[VLM/gemini] model failover %s -> %s", primary, model)
                return interaction, model, total_wait_s, attempts, thinking_level
            except Exception as exc:
                last_exc = exc
                # Interactive/default behavior remains unchanged when failover
                # is disabled: surface the original exception immediately.
                if not _gemini_failover_is_enabled() or not _gemini_retryable_model_error(exc):
                    raise
                _record_gemini_failure(model, exc)
                attempts.append({"model": model, "error": f"{type(exc).__name__}: {exc}"[:500]})
                logger.warning("[VLM/gemini] disabling model for current batch: %s (%s)", model, exc)
                continue
        if last_exc is not None:
            raise RuntimeError(
                "All Gemini models in the submission failover pool failed. "
                f"Last error: {type(last_exc).__name__}: {last_exc}"
            ) from last_exc
        raise RuntimeError("Gemini failover pool produced no candidate model.")

    def answer_text(self, prompt: str, max_new_tokens: int = 128) -> Tuple[str, Dict[str, Any]]:
        """Text-only Interactions call used by query refinement/planning.

        This deliberately shares the same stateless Gemini backend as VQA but
        sends no image.  It keeps query expansion optional and avoids creating a
        separate SDK/client path.
        """
        self._load()
        thinking_level = "low" if "pro" in self.model_name else "minimal"
        generation_config: Dict[str, Any] = {
            "max_output_tokens": max(16, int(max_new_tokens)),
            "thinking_level": thinking_level,
        }
        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "input": [{"type": "text", "text": prompt}],
            "generation_config": generation_config,
            "store": False,
        }
        plow = prompt.lower()
        if "json" in plow and ("output" in plow or "return" in plow):
            kwargs["response_format"] = {"type": "text", "mime_type": "application/json"}
        t0 = time.perf_counter()
        interaction, model_used, throttle_wait_s, failover_attempts, actual_thinking_level = self._create_interaction_with_failover(kwargs)
        infer_s = time.perf_counter() - t0
        text = str(getattr(interaction, "output_text", "") or "").strip()
        return text, {
            "provider": "gemini",
            "api": "interactions",
            "model_name": model_used,
            "requested_model_name": self.model_name,
            "load_s": round(float(self.load_seconds or 0.0), 3),
            "inference_s": round(float(infer_s), 3),
            "max_new_tokens": int(max_new_tokens),
            "thinking_level": actual_thinking_level,
            "device_summary": self.device_summary,
            "throttle_wait_s": round(float(throttle_wait_s), 3),
            "request_timeout_ms": int(self.request_timeout_ms),
            "failover_attempts": failover_attempts,
        }

    def answer(self, image_path: Path, prompt: str, max_new_tokens: int = 24) -> Tuple[str, Dict[str, Any]]:
        self._load()
        image_path = Path(image_path)
        image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")

        # Gemini 3.x models use thinking levels rather than the old 2.5 thinking budget.
        # Keep it minimal/low for AIC latency; the Pro preset gets low rather than minimal.
        thinking_level = "low" if "pro" in self.model_name else "minimal"
        generation_config: Dict[str, Any] = {
            "max_output_tokens": max(8, int(max_new_tokens)),
            "thinking_level": thinking_level,
        }
        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "input": [
                {"type": "text", "text": prompt},
                {"type": "image", "data": image_b64, "mime_type": self._mime_type(image_path)},
            ],
            "generation_config": generation_config,
            "store": False,
        }
        plow = prompt.lower()
        if "json" in plow and ("return" in plow or "exactly this shape" in plow):
            # QA/KIS prompts phrase this as either "Return JSON" or
            # "Return one line of JSON". Enable JSON MIME consistently.
            kwargs["response_format"] = {"type": "text", "mime_type": "application/json"}

        t0 = time.perf_counter()
        logger.info(
            "[VLM/gemini] Interactions request start preferred_model=%s "
            "tokens=%d timeout_ms=%d",
            self.model_name,
            max_new_tokens,
            int(self.request_timeout_ms),
        )
        interaction, model_used, throttle_wait_s, failover_attempts, actual_thinking_level = self._create_interaction_with_failover(kwargs)
        infer_s = time.perf_counter() - t0

        text = str(getattr(interaction, "output_text", "") or "").strip()
        usage = getattr(interaction, "usage", None)
        usage_dict: Dict[str, Any] = {}
        if usage is not None:
            for attr in (
                "total_input_tokens", "total_output_tokens", "total_thought_tokens",
                "total_cached_tokens", "total_tool_use_tokens", "total_tokens",
            ):
                val = getattr(usage, attr, None)
                if val is None and isinstance(usage, dict):
                    val = usage.get(attr)
                if val is not None:
                    usage_dict[attr] = val

        return text, {
            "provider": "gemini",
            "api": "interactions",
            "model_name": model_used,
            "requested_model_name": self.model_name,
            "load_s": round(float(self.load_seconds or 0.0), 3),
            "inference_s": round(float(infer_s), 3),
            "max_new_tokens": int(max_new_tokens),
            "thinking_level": actual_thinking_level,
            "device_summary": self.device_summary,
            "usage": usage_dict,
            "throttle_wait_s": round(float(throttle_wait_s), 3),
            "request_timeout_ms": int(self.request_timeout_ms),
            "failover_attempts": failover_attempts,
        }


def create_vlm_backend(
    project_root: Path,
    model_id_or_name: str = "qwen2",
    *,
    provider: Optional[str] = None,
    device_map: str = "auto",
    gemini_api_key_path: Optional[Path] = None,
):
    spec = resolve_model_spec(model_id_or_name, provider=provider)
    if spec.provider == "gemini":
        backend = GeminiVLMBackend(project_root, spec.model_name, api_key_path=gemini_api_key_path)
    else:
        backend = LocalQwenVLMBackend(spec.model_name, spec.family, device_map=device_map)
    backend.spec = spec
    return backend
