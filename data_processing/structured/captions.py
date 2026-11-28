from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from data_processing.ocr.paddle import PaddleOCRBackend
from data_processing.visual.captions import Florence2LocalBackend, normalize_caption


SCHEMA_VERSION = "caption_ocr_v1"
WORKLIST_KIND = "caption_ocr_work_item"
OUTPUT_KIND = "caption_ocr_generated_item"


@dataclass(slots=True)
class CaptionOCRWorkItem:
    schema_version: str = SCHEMA_VERSION
    record_kind: str = WORKLIST_KIND
    global_frame_id: int = -1
    video_id: str = ""
    frame_idx: int = -1
    pts_time: float = 0.0
    frame_path: str = ""
    segment_id: int = 0
    segment_size: int = 1
    segment_start_pts_time: float = 0.0
    segment_end_pts_time: float = 0.0
    object_count: int = 0
    visible_objects: List[str] = field(default_factory=list)
    object_richness_score: float = 0.0
    ocr_priority: bool = False
    ocr_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CaptionOCRGeneratedItem:
    schema_version: str = SCHEMA_VERSION
    record_kind: str = OUTPUT_KIND
    global_frame_id: int = -1
    video_id: str = ""
    frame_idx: int = -1
    pts_time: float = 0.0
    frame_path: str = ""
    segment_id: int = 0
    segment_size: int = 1
    caption_short: str = ""
    caption_long: str = ""
    caption_retrieval_text: str = ""
    ocr_texts: List[str] = field(default_factory=list)
    ocr_scores: List[float] = field(default_factory=list)
    ocr_boxes: List[List[float]] = field(default_factory=list)
    raw_ocr_text: str = ""
    caption_model: str = ""
    ocr_model: str = ""
    visible_objects: List[str] = field(default_factory=list)
    object_richness_score: float = 0.0
    ocr_priority: bool = False
    ocr_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def work_item_from_dict(data: Dict[str, Any]) -> CaptionOCRWorkItem:
    return CaptionOCRWorkItem(
        schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
        record_kind=str(data.get("record_kind", WORKLIST_KIND)),
        global_frame_id=int(data.get("global_frame_id", -1)),
        video_id=str(data.get("video_id", "")),
        frame_idx=int(data.get("frame_idx", -1)),
        pts_time=float(data.get("pts_time", 0.0)),
        frame_path=str(data.get("frame_path", "")),
        segment_id=int(data.get("segment_id", 0)),
        segment_size=int(data.get("segment_size", 1)),
        segment_start_pts_time=float(data.get("segment_start_pts_time", data.get("pts_time", 0.0))),
        segment_end_pts_time=float(data.get("segment_end_pts_time", data.get("pts_time", 0.0))),
        object_count=int(data.get("object_count", 0)),
        visible_objects=list(data.get("visible_objects", [])),
        object_richness_score=float(data.get("object_richness_score", 0.0)),
        ocr_priority=bool(data.get("ocr_priority", False)),
        ocr_reason=str(data.get("ocr_reason", "")),
    )


def generated_item_from_dict(data: Dict[str, Any]) -> CaptionOCRGeneratedItem:
    return CaptionOCRGeneratedItem(
        schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
        record_kind=str(data.get("record_kind", OUTPUT_KIND)),
        global_frame_id=int(data.get("global_frame_id", -1)),
        video_id=str(data.get("video_id", "")),
        frame_idx=int(data.get("frame_idx", -1)),
        pts_time=float(data.get("pts_time", 0.0)),
        frame_path=str(data.get("frame_path", "")),
        segment_id=int(data.get("segment_id", 0)),
        segment_size=int(data.get("segment_size", 1)),
        caption_short=str(data.get("caption_short", "")),
        caption_long=str(data.get("caption_long", "")),
        caption_retrieval_text=str(data.get("caption_retrieval_text", "")),
        ocr_texts=[str(x) for x in data.get("ocr_texts", [])],
        ocr_scores=[float(x) for x in data.get("ocr_scores", [])],
        ocr_boxes=[list(map(float, box)) for box in data.get("ocr_boxes", [])],
        raw_ocr_text=str(data.get("raw_ocr_text", "")),
        caption_model=str(data.get("caption_model", "")),
        ocr_model=str(data.get("ocr_model", "")),
        visible_objects=list(data.get("visible_objects", [])),
        object_richness_score=float(data.get("object_richness_score", 0.0)),
        ocr_priority=bool(data.get("ocr_priority", False)),
        ocr_reason=str(data.get("ocr_reason", "")),
    )


TEXT_HINT_OBJECTS = {
    "sign", "banner", "poster", "screen", "display", "monitor", "tv",
    "whiteboard", "board", "slide", "subtitle", "logo", "menu", "label",
    "book", "laptop", "phone", "tablet", "newspaper", "screen door",
}


def _load_objects_master(objects_master: Union[Path, str, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(objects_master, (str, Path)):
        return json.loads(Path(objects_master).read_text(encoding="utf-8"))
    return objects_master


def _object_name(obj: Sequence[Any]) -> str:
    # Legacy object tuple: [score, entity_name, entity_mid, bbox, class_id]
    return str(obj[1]).strip().lower() if len(obj) > 1 and obj[1] is not None else ""


def _object_score(obj: Sequence[Any]) -> float:
    try:
        return float(obj[0])
    except Exception:
        return 0.0


def _summarize_objects(frame_objects: List[Sequence[Any]], top_n: int = 6) -> Tuple[List[str], float, bool, str]:
    ranked = sorted(frame_objects, key=_object_score, reverse=True)
    names: List[str] = []
    richness = 0.0
    has_text_hint = False
    for obj in ranked:
        name = _object_name(obj)
        if not name:
            continue
        richness += _object_score(obj)
        if name not in names:
            names.append(name)
        if any(h in name for h in TEXT_HINT_OBJECTS):
            has_text_hint = True
    reason = "object hint suggests text-bearing content" if has_text_hint else "no direct text-bearing object hint"
    return names[:top_n], richness, has_text_hint, reason


def _load_scenes(scene_manifest_path: Path) -> List[Dict[str, Any]]:
    rows = []
    if scene_manifest_path.exists():
        for line in scene_manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_caption_ocr_worklist(
    ordered_frames: List[Dict[str, Any]],
    objects_master: Union[Path, str, Dict[str, Any]],
    output_path: Path,
    min_gap_seconds: float = 1.5,  # legacy argument retained for API compatibility
    *,
    scene_manifest_path: Path | None = None,
    clip_matrix_path: Path | None = None,
) -> List[Dict[str, Any]]:
    """Prepare representative frames for captioning without breaking v1 schema.

    New behavior prefers CLIP-derived scenes and a semantic medoid representative.
    The old time-gap-only segmentation is intentionally no longer used because
    regular keyframe sampling can collapse an entire video into one segment.
    """
    master = _load_objects_master(objects_master)
    frame_by_gid = {int(f["global_frame_id"]): f for f in ordered_frames}
    clip = np.load(clip_matrix_path) if clip_matrix_path and Path(clip_matrix_path).exists() else None

    scenes = _load_scenes(scene_manifest_path) if scene_manifest_path else []
    if not scenes:
        # Safe fallback: each keyframe is its own unit rather than silently merging an entire video.
        scenes = [
            {
                "scene_id": f"{f['video_id']}:S{int(f['global_frame_id']):06d}",
                "video_id": f["video_id"],
                "global_frame_ids": [int(f["global_frame_id"])],
                "representative_global_frame_id": int(f["global_frame_id"]),
                "start_time": float(f["pts_time"]),
                "end_time": float(f["pts_time"]),
            }
            for f in ordered_frames
        ]

    worklist: List[Dict[str, Any]] = []
    video_scene_counter: Dict[str, int] = {}
    for scene in scenes:
        video_id = scene["video_id"]
        scene_num = video_scene_counter.get(video_id, 0)
        video_scene_counter[video_id] = scene_num + 1
        gids = [int(x) for x in scene["global_frame_ids"] if int(x) in frame_by_gid]
        if not gids:
            continue

        rep_gid = int(scene.get("representative_global_frame_id", gids[0]))
        if clip is not None and len(gids) > 1:
            feat = clip[np.asarray(gids)]
            mean = feat.mean(axis=0)
            mean /= max(float(np.linalg.norm(mean)), 1e-12)
            rep_gid = gids[int(np.argmax(feat @ mean))]

        representative = frame_by_gid[rep_gid]
        frame_objects = master.get(str(rep_gid), [])
        visible, richness, has_hint, reason = _summarize_objects(frame_objects)
        worklist.append(
            CaptionOCRWorkItem(
                global_frame_id=rep_gid,
                video_id=video_id,
                frame_idx=int(representative.get("frame_idx", -1)),
                pts_time=float(representative.get("pts_time", 0.0)),
                frame_path=representative["frame_path"],
                segment_id=scene_num,
                segment_size=len(gids),
                segment_start_pts_time=float(scene.get("start_time", representative["pts_time"])),
                segment_end_pts_time=float(scene.get("end_time", representative["pts_time"])),
                object_count=len(frame_objects),
                visible_objects=visible,
                object_richness_score=round(float(richness), 4),
                ocr_priority=bool(has_hint),
                ocr_reason=reason,
            ).to_dict()
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for row in worklist:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return worklist


LOGGER = logging.getLogger(__name__)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_ocr_lookup(path: Path | None) -> Dict[int, Dict[str, Any]]:
    """Load OCR sidecar once and index it by global_frame_id.

    The standalone OCR artifact is deliberately kept separate from the legacy
    caption/OCR artifact.  Caption generation can therefore reuse OCR without
    invoking PaddleOCR a second time on the scene representatives.
    """
    if path is None or not path.exists():
        return {}
    lookup: Dict[int, Dict[str, Any]] = {}
    for row in _load_jsonl(path):
        try:
            lookup[int(row["global_frame_id"])] = row
        except (KeyError, TypeError, ValueError):
            continue
    return lookup


def _context_text(item, ocr_texts: List[str]) -> str:
    parts = []
    if item.visible_objects:
        parts.append("visible objects: " + ", ".join(item.visible_objects))
    if ocr_texts:
        parts.append("ocr text: " + "; ".join(ocr_texts))
    return " | ".join(parts)


def generate_caption_ocr_artifacts(
    worklist_path: Path,
    output_path: Path,
    model_name: str = "microsoft/Florence-2-base-ft",
    ocr_version: str = "PP-OCRv5",
    ocr_priority_only: bool = False,
    *,
    collection_root: Path | None = None,
    ocr_lang: str = "vi",
    resume: bool = True,
    generate_long: bool = True,
    ocr_lookup_path: Path | None = None,
    run_ocr_if_missing: bool = True,
    caption_device: Optional[str] = None,
    progress_every: int = 50,
) -> List[Dict[str, Any]]:
    """Generate legacy-compatible combined caption/OCR JSONL.

    New behavior:
    - If ``ocr_lookup_path`` points at ``ocr_generated.jsonl``, OCR is reused by
      ``global_frame_id`` instead of recomputing it.
    - ``run_ocr_if_missing=False`` makes this a true caption-only pass: missing
      OCR rows are left empty rather than invoking PaddleOCR.
    - Existing callers remain compatible because the default still falls back
      to OCR when no reusable sidecar row exists.
    """
    from PIL import Image
    import numpy as np

    project_root = Path(collection_root) if collection_root is not None else Path(__file__).resolve().parents[2]
    work_items = _load_jsonl(worklist_path)
    if not work_items:
        raise FileNotFoundError(
            f"Caption worklist missing/empty: {worklist_path}. "
            "Run the core preprocess once to create caption_ocr_worklist.jsonl."
        )

    backend = Florence2LocalBackend(model_name=model_name, device=caption_device)
    ocr_lookup = _load_ocr_lookup(ocr_lookup_path)
    if ocr_lookup_path is not None:
        LOGGER.info("Caption OCR reuse: loaded %d OCR rows from %s", len(ocr_lookup), ocr_lookup_path)

    # PaddleOCR is intentionally lazy: if every representative already has OCR,
    # caption generation never loads the OCR model.
    ocr_backend: PaddleOCRBackend | None = None

    existing = _load_jsonl(output_path) if resume else []
    done = {int(x["global_frame_id"]) for x in existing if "global_frame_id" in x}
    results = list(existing)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pending_total = sum(1 for raw in work_items if int(raw.get("global_frame_id", -1)) not in done)
    LOGGER.info(
        "Caption generation: %d work items, %d already done, %d pending",
        len(work_items),
        len(done),
        pending_total,
    )

    processed_now = 0
    reused_ocr = 0
    generated_ocr = 0
    missing_ocr = 0

    mode = "a" if resume and output_path.exists() else "w"
    with open(output_path, mode, encoding="utf-8") as out:
        for raw in work_items:
            item = work_item_from_dict(raw)
            if item.global_frame_id in done:
                continue
            frame_path = project_root / item.frame_path
            if not frame_path.exists():
                raise FileNotFoundError(frame_path)

            image = Image.open(frame_path).convert("RGB")
            short = backend.caption_short(image)
            long = backend.caption_long(image) if generate_long else ""

            ocr_row = ocr_lookup.get(item.global_frame_id)
            if ocr_row is not None:
                ocr_texts = [str(x) for x in ocr_row.get("ocr_texts", [])]
                ocr_scores = [float(x) for x in ocr_row.get("ocr_scores", [])]
                ocr_boxes = [list(map(float, box)) for box in ocr_row.get("ocr_boxes", [])]
                raw_ocr = str(ocr_row.get("raw_ocr_text", ""))
                ocr_model_used = str(ocr_row.get("ocr_model", ocr_version))
                reused_ocr += 1
            elif ocr_priority_only and not item.ocr_priority:
                ocr_texts, ocr_scores, ocr_boxes, raw_ocr = [], [], [], ""
                ocr_model_used = ocr_version
            elif run_ocr_if_missing:
                if ocr_backend is None:
                    LOGGER.info("Loading PaddleOCR only for worklist rows missing reusable OCR")
                    ocr_backend = PaddleOCRBackend(
                        lang=ocr_lang,
                        ocr_version=ocr_version,
                        robust_passes=True,
                    )
                ocr_texts, ocr_scores, ocr_boxes, raw_ocr = ocr_backend.recognize(np.asarray(image))
                ocr_model_used = ocr_version
                generated_ocr += 1
            else:
                ocr_texts, ocr_scores, ocr_boxes, raw_ocr = [], [], [], ""
                ocr_model_used = ""
                missing_ocr += 1

            context = _context_text(item, ocr_texts)
            retrieval_text = normalize_caption(" ".join(x for x in [short, long, context] if x))
            generated = CaptionOCRGeneratedItem(
                global_frame_id=item.global_frame_id,
                video_id=item.video_id,
                frame_idx=item.frame_idx,
                pts_time=item.pts_time,
                frame_path=item.frame_path,
                segment_id=item.segment_id,
                segment_size=item.segment_size,
                caption_short=short,
                caption_long=long,
                caption_retrieval_text=retrieval_text,
                ocr_texts=ocr_texts,
                ocr_scores=ocr_scores,
                ocr_boxes=ocr_boxes,
                raw_ocr_text=raw_ocr,
                caption_model=model_name,
                ocr_model=ocr_model_used,
                visible_objects=item.visible_objects,
                object_richness_score=item.object_richness_score,
                ocr_priority=item.ocr_priority,
                ocr_reason=item.ocr_reason,
            ).to_dict()
            results.append(generated)
            out.write(json.dumps(generated, ensure_ascii=False) + "\n")
            out.flush()

            processed_now += 1
            if progress_every > 0 and (
                processed_now % progress_every == 0 or processed_now == pending_total
            ):
                LOGGER.info(
                    "Caption progress: %d/%d | OCR reused=%d generated=%d missing=%d",
                    processed_now,
                    pending_total,
                    reused_ocr,
                    generated_ocr,
                    missing_ocr,
                )

    LOGGER.info(
        "Caption complete: generated=%d | OCR reused=%d generated=%d missing=%d",
        processed_now,
        reused_ocr,
        generated_ocr,
        missing_ocr,
    )
    return results
