from __future__ import annotations

import logging
import queue
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


from data_processing.video.keyframes import load_scenes
from .paths import PipelinePaths
from source.pipeline.search.qa import QAEngine
from source.pipeline.search.query import EventSpec, build_query_spec
from source.pipeline.search.visual_language import VisualLanguageCompiler
from source.pipeline.search.index import RetrievalIndex
from source.pipeline.search.kis_refine import KISRawFrameRefiner
from source.pipeline.search.trake_refine import TrakeRawFrameRefiner
from source.pipeline.search.temporal import align_event_specs

logger = logging.getLogger(__name__)


class BackendManager:
    """Coordinate interactive and batch KIS, TRAKE and QA retrieval."""

    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = Path(project_root or Path.cwd()).resolve()
        self.paths = PipelinePaths(self.project_root)
        self.processed_dir = self.paths.processed
        self.data_dir = self.project_root / "data"
        self._log_clients: List[queue.Queue] = []
        self._qa_engines: Dict[Tuple[str, str], QAEngine] = {}
        self._kis_refiner: Optional[KISRawFrameRefiner] = None
        self._trake_refiner: Optional[TrakeRawFrameRefiner] = None

        self._log("SYS", "INFO", "Initializing video retrieval")
        self._require_core()
        self.visual_language = VisualLanguageCompiler(
            cache_path=self.processed_dir / "query_translation_cache.json",
        )
        self.scenes = {
            (str(s.video_id), str(s.scene_id)): s
            for s in load_scenes(self.paths.scene_manifest)
        }
        self.index = RetrievalIndex(
            self.paths.keyframe_manifest,
            self.paths.siglip_embeddings,
            context_embeddings_path=self.paths.siglip_context_embeddings if self.paths.siglip_context_embeddings.exists() else None,
            objects_path=self.paths.objects if self.paths.objects.exists() else None,
            ocr_search_path=self.paths.ocr_search if self.paths.ocr_search.exists() else None,
            ocr_path=self.paths.ocr if self.paths.ocr.exists() else None,
            transcripts_path=self.paths.transcripts if self.paths.transcripts.exists() else None,
            encoder_device="cpu",
            search_device="auto",
        )
        self.artifacts_status = self.check_data_status()
        self._log(
            "SYS",
            "SUCCESS",
            f"Retrieval ready: {len(self.index.frames):,} canonical keyframes; "
            f"search_device={self.index.search_device}.",
        )

    def _require_core(self) -> None:
        missing = [
            p for p in (
                self.paths.keyframe_manifest,
                self.paths.scene_manifest,
                self.paths.siglip_embeddings,
            )
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError("core artifacts missing: " + ", ".join(str(x) for x in missing))

    @staticmethod
    def _new_run_id() -> str:
        return f"{time.time_ns():x}"

    def register_log_client(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        self._log_clients.append(q)
        return q

    def unregister_log_client(self, q: queue.Queue) -> None:
        if q in self._log_clients:
            self._log_clients.remove(q)

    def _log(self, category: str, level: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        entry = {
            "timestamp": time.strftime("%H:%M:%S"),
            "category": category,
            "level": level,
            "message": message,
            "details": details or {},
        }
        logger.info("[%s][%s] %s", category, level, message)
        dead = []
        for q in self._log_clients:
            try:
                q.put_nowait(entry)
            except Exception:
                dead.append(q)
        for q in dead:
            self.unregister_log_client(q)

    @staticmethod
    def _count_jsonl(path: Path) -> Optional[int]:
        if not path.exists():
            return None
        with path.open("rb") as f:
            return sum(1 for line in f if line.strip())

    def check_data_status(self) -> Dict[str, Any]:
        specs = {
            "keyframes.jsonl": (self.paths.keyframe_manifest, True, len(self.index.frames) if hasattr(self, "index") else None),
            "scenes.jsonl": (self.paths.scene_manifest, True, len(self.scenes) if hasattr(self, "scenes") else None),
            "siglip2.npy": (self.paths.siglip_embeddings, True, len(self.index.frames) if hasattr(self, "index") else None),
            "siglip2.meta.json": (self.paths.siglip_meta, False, None),
            "siglip2.completed_videos.json": (self.paths.siglip_completed_videos, False, None),
            "objects_yolo11x.jsonl": (self.paths.objects, False, None),
            self.paths.ocr_full.name: (self.paths.ocr_full, False, None),
            "ocr_search.sqlite": (self.paths.ocr_search, False, None),
            "ocr.jsonl": (self.paths.ocr, False, None),
            "transcript_segments.jsonl": (self.paths.transcripts, False, None),
            "captions.jsonl": (self.paths.captions, False, None),
        }
        artifacts: Dict[str, Any] = {}
        for name, (path, required, known_count) in specs.items():
            path = Path(path)
            exists = path.exists()
            count = known_count
            if count is None and exists and path.suffix == ".jsonl":
                count = self._count_jsonl(path)
            size = path.stat().st_size if exists else 0
            artifacts[name] = {
                "name": name,
                "path": str(path),
                "exists": exists,
                "required": required,
                "size_bytes": size,
                "size_human": f"{size / 1024**3:.2f} GiB" if size >= 1024**3 else (f"{size / 1024**2:.2f} MB" if size >= 1024**2 else f"{size / 1024:.1f} KB"),
                "count": count,
            }
        channels = {
            "visual": artifacts["siglip2.npy"]["exists"],
            "siglip2": artifacts["siglip2.npy"]["exists"],
            "scenes": artifacts["scenes.jsonl"]["exists"],
            "objects": artifacts["objects_yolo11x.jsonl"]["exists"],
            "ocr": artifacts["ocr_search.sqlite"]["exists"],
            "asr": artifacts["transcript_segments.jsonl"]["exists"],
            "caption": artifacts["captions.jsonl"]["exists"],
            "dense_raw": artifacts["keyframes.jsonl"]["exists"],
            "metadata": artifacts["keyframes.jsonl"]["exists"],
        }
        return {
            "artifacts": artifacts,
            "channels": channels,
            "counts": {
                "frames": len(self.index.frames) if hasattr(self, "index") else artifacts["keyframes.jsonl"]["count"],
                "scenes": len(self.scenes) if hasattr(self, "scenes") else artifacts["scenes.jsonl"]["count"],
                "asr_segments": artifacts["transcript_segments.jsonl"]["count"],
                "ocr_records": artifacts[self.paths.ocr_full.name]["count"],
                "caption_records": artifacts["captions.jsonl"]["count"],
            },
        }

    def vlm_models(self) -> List[Dict[str, Any]]:
        from source.pipeline.search.vlm_backends import list_vlm_models
        return list_vlm_models()

    def _scene_info(self, video_id: str, scene_id: str, timestamp: float) -> Tuple[float, float]:
        s = self.scenes.get((str(video_id), str(scene_id)))
        if s is None:
            return float(timestamp), float(timestamp)
        return float(s.start_time), float(s.end_time)

    @staticmethod
    def _channel_rank(rows: List[Dict[str, Any]], key: str) -> Dict[int, int]:
        active = [(int(r["global_frame_id"]), float(r.get(key, 0.0) or 0.0)) for r in rows if float(r.get(key, 0.0) or 0.0) > 0]
        active.sort(key=lambda x: x[1], reverse=True)
        return {gid: i + 1 for i, (gid, _s) in enumerate(active)}

    @staticmethod
    def _translated_debug_text(spec, fallback: str) -> str:
        trace = dict(getattr(spec, "visual_language_trace", {}) or {})
        rows = list(trace.get("rows") or [])
        target = str(fallback or "").strip()
        for row in rows:
            if str(row.get("raw", "")).strip() != target:
                continue
            translated = str(row.get("translated", "") or "").strip()
            if bool(row.get("used_translation")) and translated:
                return translated
        if str(trace.get("error", "") or "").strip():
            return "[NLLB translation failed; VI fallback active] " + target
        if trace.get("enabled") is False:
            return "[NLLB translation disabled] " + target
        return target

    def _compile_event_specs(self, events: List[str]) -> tuple[List[EventSpec], Dict[str, Any]]:
        """Compile TRAKE events through the shared routed Gemini planner.

        Event boundaries come from the TRAKE query and are NEVER replaced.
        Gemini is used only to obtain one English companion per ordered event.
        One combined planner request covers the whole event list, so it shares
        model failover and per-model RPM accounting with KIS/QA.
        """
        clean = [
            str(item).strip()
            for item in events
            if str(item).strip()
        ]
        if not clean:
            return [], {
                "enabled": True,
                "provider": "gemini-query-planner",
                "rows": [],
            }

        try:
            from source.pipeline.search.query_planner import PaperGroundedQueryPlanner

            synthetic_query = (
                "TRAKE ordered events:\n"
                + "\n".join(
                    f"{idx + 1}. {text}"
                    for idx, text in enumerate(clean)
                )
            )
            analysis = {
                "query_mode": "temporal_multi",
                "events": [
                    {
                        "text": text,
                        "search_text": text,
                    }
                    for text in clean
                ],
            }
            plan = PaperGroundedQueryPlanner(
                self.project_root
            ).plan(
                synthetic_query,
                analysis,
            )
            planned_events = list(
                plan.get("events") or []
            )

            if (
                plan.get("used")
                and len(planned_events) == len(clean)
            ):
                specs = [
                    EventSpec(
                        text_vi=raw,
                        # Preserve TRAKE's original VI event boundary and pair
                        # the English output positionally.
                        text_en=str(
                            planned_events[idx].get(
                                "text_en",
                                "",
                            )
                        ).strip(),
                    )
                    for idx, raw in enumerate(clean)
                ]
                metrics = dict(
                    plan.get("metrics") or {}
                )
                return specs, {
                    "enabled": True,
                    "provider": "gemini-query-planner",
                    "model": str(
                        metrics.get(
                            "model_name",
                            "",
                        )
                    ),
                    "requested_model": str(
                        metrics.get(
                            "requested_model_name",
                            "",
                        )
                    ),
                    "cache_hit": bool(
                        plan.get(
                            "cache_hit",
                            False,
                        )
                    ),
                    "event_count": len(specs),
                    "failed": 0,
                }

            # Do not spend another untracked API call on a second translator.
            return [
                EventSpec(
                    text_vi=raw,
                    text_en="",
                )
                for raw in clean
            ], {
                "enabled": True,
                "provider": "gemini-query-planner",
                "failed": len(clean),
                "reason": str(
                    plan.get(
                        "reason",
                        "planner event count mismatch",
                    )
                ),
            }

        except Exception as exc:
            return [
                EventSpec(
                    text_vi=raw,
                    text_en="",
                )
                for raw in clean
            ], {
                "enabled": True,
                "provider": "gemini-query-planner",
                "failed": len(clean),
                "error": (
                    f"{type(exc).__name__}: "
                    f"{exc}"
                ),
            }

    def get_kis_refiner(self) -> KISRawFrameRefiner:
        if self._kis_refiner is None:
            self._kis_refiner = KISRawFrameRefiner(
                self.project_root,
                self.index,
                video_catalog_path=self.paths.videos_catalog,
                output_dir=self.processed_dir / "kis_refined",
            )
            self._log(
                "SEARCH",
                "INFO",
                f"KIS raw refiner ready: encoder={self._kis_refiner.encoder_mode}",
            )
        return self._kis_refiner

    def get_trake_refiner(self) -> TrakeRawFrameRefiner:
        if self._trake_refiner is None:
            self._trake_refiner = TrakeRawFrameRefiner(
                self.project_root,
                self.index,
                video_catalog_path=self.paths.videos_catalog,
                output_dir=self.processed_dir / "trake_refined",
                model_name="gemini-lite",
                provider="auto",
            )
            self._log(
                "TRAKE",
                "INFO",
                "TRAKE raw boundary refiner ready: Gemini Flash-Lite",
            )
        return self._trake_refiner

    def _refine_trake_rows(
        self,
        rows: List[Dict[str, Any]],
        events: List[str],
        *,
        top_videos: int,
        window_s: float,
        log_category: str = "TRAKE",
        log_prefix: str = "",
    ) -> tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
        """Refine complete temporal paths for the top distinct videos."""
        if not rows or not events:
            return {}, {"refined_rows": 0, "videos": []}
        seen = set()
        target_indices: List[int] = []
        for idx, row in enumerate(rows):
            vid = str(row.get("video_id", ""))
            if not vid or vid in seen:
                continue
            seen.add(vid)
            target_indices.append(idx)
            if len(seen) >= max(1, int(top_videos)):
                break

        by_row: Dict[int, Dict[str, Any]] = {}
        traces = []
        refiner = self.get_trake_refiner()
        for idx in target_indices:
            row = rows[idx]
            vid = str(row["video_id"])
            gids = [int(x) for x in list(row.get("global_frame_ids") or [])]
            if len(gids) != len(events):
                continue
            self._log(
                log_category,
                "STEP",
                f"{log_prefix}[REFINE] {vid}: {len(events)} event boundary/boundaries",
            )
            refined, trace = refiner.refine_path(
                video_id=vid,
                events=events,
                coarse_gids=gids,
                window_s=max(0.5, float(window_s)),
                progress_callback=lambda level, stage, message, _cat=log_category, _prefix=log_prefix: self._log(
                    _cat,
                    level,
                    f"{_prefix}[{stage}] {message}",
                ),
            )
            by_row[idx] = {
                "events": [x.to_dict() for x in refined],
                "trace": trace,
            }
            traces.append(trace)
        return by_row, {
            "refined_rows": len(by_row),
            "top_videos": max(1, int(top_videos)),
            "window_s": float(window_s),
            "videos": traces,
        }

    def _kis_retrieve_rows(
        self,
        spec,
        *,
        top_k: int,
        legacy_kis: bool = False,
        force_event_mode: bool = False,
        kis_top_videos: int = 300,
        kis_per_event_top: int = 10000,
        kis_frames_per_video: int = 3,
        w_obj: float = 0.12,
        kis_vlm_verify: bool = False,
    ):
        """Single source of truth for KIS retrieval.

        Both the interactive KIS interface and Submission Screen MUST call this
        helper so batch CSV ranking cannot silently drift from what the user
        tested interactively.
        """
        event_ready = len(getattr(spec, "event_specs", []) or []) >= 2
        use_event_aware = bool(not legacy_kis and event_ready)

        # Historical control is retained only for API compatibility.  The main
        # KIS UI never forces a fake temporal decomposition; submission must
        # preserve the same behavior.
        if force_event_mode and not event_ready:
            self._log(
                "SEARCH",
                "WARN",
                "Force Event Mode requested, but planner/parser found fewer "
                "than 2 reliable events; keeping the visual backbone.",
            )

        if kis_vlm_verify:
            self._log(
                "SEARCH",
                "WARN",
                "KIS VLM verify is intentionally not wired in the frozen KIS "
                "path; the toggle is ignored rather than simulated.",
            )

        if use_event_aware:
            rows = self.index.search_event_aware(
                spec,
                raw_pool_k=max(1200, int(top_k) * 40),
                candidate_k=max(400, int(top_k) * 10),
                output_k=max(1, int(top_k)),
                event_top_k=max(1000, int(kis_per_event_top)),
                temporal_top_videos=max(20, int(kis_top_videos)),
                per_event_video_cap=max(
                    8,
                    int(kis_frames_per_video) * 4,
                ),
                global_weight=0.35,
                temporal_weight=0.65,
                object_weight=(
                    float(w_obj)
                    if self.paths.objects.exists()
                    else None
                ),
            )
        else:
            rows = self.index.search(
                spec,
                raw_pool_k=max(500, int(top_k) * 20),
                candidate_k=max(200, int(top_k) * 5),
                output_k=max(1, int(top_k)),
                max_per_scene=1,
                max_per_video=4,
                object_weight=(
                    float(w_obj)
                    if self.paths.objects.exists()
                    else None
                ),
            )
        return rows, use_event_aware

    def run_search(
        self,
        query_text: str,
        top_k: int = 20,
        refine: bool = False,
        refine_top: int = 3,
        legacy_kis: bool = False,
        force_event_mode: bool = False,
        kis_top_videos: int = 300,
        kis_per_event_top: int = 10000,
        kis_frames_per_video: int = 3,
        w_clip: float = 0.78,
        w_obj: float = 0.12,
        kis_vlm_verify: bool = False,
        kis_vlm_model: str = "qwen2",
        kis_vlm_provider: str = "auto",
        kis_vlm_top: int = 3,
    ) -> Dict[str, Any]:
        del w_clip, kis_vlm_model, kis_vlm_provider, kis_vlm_top
        run_id = self._new_run_id()
        t0 = time.perf_counter()
        self._log("SEARCH", "INFO", f"KIS query: {query_text[:100]}")

        spec = build_query_spec(
            self.project_root,
            query_text,
            use_llm=not legacy_kis,
            visual_language=self.visual_language,
        )
        t1 = time.perf_counter()
        rows, use_event_aware = self._kis_retrieve_rows(
            spec,
            top_k=top_k,
            legacy_kis=legacy_kis,
            force_event_mode=force_event_mode,
            kis_top_videos=kis_top_videos,
            kis_per_event_top=kis_per_event_top,
            kis_frames_per_video=kis_frames_per_video,
            w_obj=w_obj,
            kis_vlm_verify=kis_vlm_verify,
        )
        t2 = time.perf_counter()

        refinement_by_gid: Dict[int, Any] = {}
        refinement_trace: Dict[str, Any] = {
            "enabled": bool(refine),
            "requested": int(refine_top),
            "refined": 0,
        }
        if refine and rows:
            self._log(
                "SEARCH",
                "INFO",
                f"Refining raw frames for top {min(int(refine_top), len(rows))} KIS candidates...",
            )
            refinement_by_gid, refinement_trace = self.get_kis_refiner().refine_rows(
                spec,
                rows,
                top_n=max(1, int(refine_top)),
                scene_lookup=self._scene_info,
            )
            self._log(
                "SEARCH",
                "SUCCESS" if refinement_trace.get("refined", 0) else "WARN",
                f"KIS raw refinement: {refinement_trace.get('refined', 0)} refined, "
                f"{refinement_trace.get('failed', 0)} failed.",
                refinement_trace,
            )
        t3 = time.perf_counter()

        for _row in rows:
            _row["asr_display_score"] = max(
                float(_row.get("asr_score", 0.0) or 0.0),
                float(_row.get("asr_weak_score", 0.0) or 0.0),
            )

        rank_maps = {
            "visual": self._channel_rank(rows, "visual_score"),
            "ocr": self._channel_rank(rows, "ocr_score"),
            "asr": self._channel_rank(rows, "asr_display_score"),
            "object": self._channel_rank(rows, "object_score"),
            "yoloe": self._channel_rank(rows, "yoloe_score"),
        }
        formatted: List[Dict[str, Any]] = []
        for rank, r in enumerate(rows, start=1):
            start, end = self._scene_info(r["video_id"], r["scene_id"], r["timestamp"])
            gid = int(r["global_frame_id"])
            refined = refinement_by_gid.get(gid)
            if refined is not None:
                refined_dict = refined.to_dict()
                display_frame_idx = int(refined.refined_frame_idx)
                display_pts = float(refined.refined_timestamp)
                display_path = str(refined.refined_frame_path)
            else:
                refined_dict = None
                display_frame_idx = int(r["raw_frame_idx"])
                display_pts = float(r["timestamp"])
                display_path = str(r["frame_path"])

            formatted.append({
                "rank": rank,
                "global_frame_id": gid,
                "video_id": str(r["video_id"]),
                # `frame_idx` is the actual frame we would submit. Preserve the
                # canonical anchor separately for diagnostics.
                "frame_idx": display_frame_idx,
                "canonical_frame_idx": int(r["raw_frame_idx"]),
                "refined_frame_idx": int(refined.refined_frame_idx) if refined is not None else None,
                "pts_time": display_pts,
                "canonical_pts_time": float(r["timestamp"]),
                "scene_id": str(r["scene_id"]),
                "scene_start_time": start,
                "scene_end_time": end,
                "score": float(r["score"]),
                "s_clip": float(r.get("visual_score", 0.0)),  # legacy UI compatibility: SigLIP2 visual score
                "s_obj": float(r.get("object_score", 0.0)),
                # Existing UI slot repurposed for detail/facet agreement.
                "rrf_score": float(r.get("detail_score", 0.0)),
                "object_active": bool(spec.object_constraints),
                "detail_active": bool(spec.visual_facets),
                "ocr_active": bool(
                    (
                        spec.ocr_terms
                        or getattr(
                            spec,
                            "ocr_local_terms",
                            [],
                        )
                    )
                    and float(
                        spec.channel_weights.get(
                            "ocr",
                            0.0,
                        )
                        or 0.0
                    )
                    > 0
                ),
                "asr_active": bool(
                    (spec.asr_terms and float(spec.channel_weights.get("asr", 0.0) or 0.0) > 0)
                    or (getattr(spec, "asr_weak_terms", []) and float(spec.channel_weights.get("asr_weak", 0.0) or 0.0) > 0)
                ),
                "yoloe_active": bool(getattr(spec, "open_vocab_objects", [])),
                "channel_ranks": {
                    "visual": rank_maps["visual"].get(gid),
                    "asr": rank_maps["asr"].get(gid),
                    "ocr": rank_maps["ocr"].get(gid),
                    "caption": None,
                    "yoloe": rank_maps["yoloe"].get(gid),
                },
                "frame_path": display_path,
                "canonical_frame_path": str(r["frame_path"]),
                "refinement": refined_dict,
                "kis_mode": (
                    f"event-aware-{spec.query_mode}" if use_event_aware
                    else f"backbone-{spec.query_mode}"
                ),
                "kis_prompt_agreement": None,
                "kis_structured_object_score": float(r.get("object_score", 0.0)),
                "kis_structured_object_diag": r.get("object_detail", {}),
                # diagnostics. Existing UI clients can ignore unknown keys;
                # newer UI panels can show them without another backend change.
                "candidate_source": str(r.get("candidate_source", "visual")),
                "visual_score": float(r.get("visual_score", 0.0)),
                "ocr_score": float(r.get("ocr_score", 0.0)),
                "ocr_evidence": r.get("ocr_evidence", {}),
                "asr_score": float(r.get("asr_score", 0.0)),
                "asr_local_evidence": r.get("asr_local_evidence", {}),
                "asr_weak_score": float(r.get("asr_weak_score", 0.0)),
                "asr_weak_bonus": float(r.get("asr_weak_bonus", 0.0)),
                "asr_weak_evidence": r.get("asr_weak_evidence", {}),
                "asr_video_evidence": r.get("asr_video_evidence", {}),
                "object_score": float(r.get("object_score", 0.0)),
                "detail_score": float(r.get("detail_score", 0.0)),
                "detail_weight": float(r.get("detail_weight", 0.0)),
                "detail_info": r.get("detail_info", {}),
                "yoloe_score": float(r.get("yoloe_score", 0.0)),
                "yoloe_bonus": float(r.get("yoloe_bonus", 0.0)),
                "yoloe_detail": r.get("yoloe_detail", {}),
                "video_prior_score": float(r.get("video_prior_score", 0.0)),
                "video_rescan_score": float(r.get("video_rescan_score", 0.0)),
                "video_rescan_raw_score": float(r.get("video_rescan_raw_score", 0.0)),
                "local_ocr_score": float(r.get("local_ocr_score", 0.0)),
                "cycling_context_score": float(r.get("cycling_context_score", 0.0)),
                "role_colour_score": float(r.get("role_colour_score", 0.0)),
                "role_colour_bonus": float(r.get("role_colour_bonus", 0.0)),
                "role_colour_detail": r.get("role_colour_detail", {}),
                "portfolio_checkpoint": int(r.get("portfolio_checkpoint", 0) or 0),
                "portfolio_relaxation": str(r.get("portfolio_relaxation", "")),
                "backbone_rank": int(r.get("backbone_rank", 0) or 0),
                "detail_bonus": float(r.get("detail_bonus", 0.0)),
                "recall_guard": bool(r.get("recall_guard", False)),
                "global_rank_before_temporal": r.get("global_rank_before_temporal"),
                "temporal_video_rank": r.get("temporal_video_rank"),
                "event_fusion_support": float(r.get("event_fusion_support", 0.0) or 0.0),
                "event_coverage_count": int(r.get("event_coverage_count", 0) or 0),
                "event_coverage_fraction": float(r.get("event_coverage_fraction", 0.0) or 0.0),
                "event_alignment_complete": bool(r.get("event_alignment_complete", False)),
                "event_alignment_score": r.get("event_alignment_score"),
            })

        analysis = spec.to_dict()
        translated = self._translated_debug_text(spec, query_text)
        query_debug = {
            "raw_text": query_text,
            "translated_text": translated,
            "visual_text": spec.visual_prompts[0] if spec.visual_prompts else query_text,
            "search_text": query_text,
            "lexical_queries": {
                "ocr": spec.ocr_terms,
                "ocr_local": getattr(spec, "ocr_local_terms", []),
                "asr": spec.asr_terms,
                "asr_weak": getattr(spec, "asr_weak_terms", []),
                "policy": "source-language routing; local OCR is candidate-video-only; weak ASR is corroboration-only",
            },
            "translation_batched": True,
            "prompts": spec.visual_prompts,
            "prompt_weights": spec.visual_prompt_weights,
            "visual_facets": spec.visual_facets,
            "visual_facet_weights": spec.visual_facet_weights,
            "entities": [x.name for x in spec.object_constraints],
            "vector_dim": int(self.index.emb.shape[1]),
            "visual_encoder_backend": "transformers/AutoModel",
            "visual_encoder_model": self.index.encoder.model_name,
            "visual_embedding_source": self.paths.siglip_embeddings.relative_to(self.project_root).as_posix(),
            "visual_embedding_path": str(self.paths.siglip_embeddings),
            "analysis": analysis,
            "visual_language": dict(getattr(spec, "visual_language_trace", {}) or {}),
            "visual_prompts_vi": list(spec.visual_prompts),
            "visual_prompts_en": list(getattr(spec, "visual_prompts_en", []) or []),
            "events": [x.to_dict() for x in (getattr(spec, "event_specs", []) or [])],
            "open_vocab_objects": list(getattr(spec, "open_vocab_objects", []) or []),
            "channel_state": {
                "available": dict(self.artifacts_status["channels"]),
                "active": {
                    "visual": True,
                    "ocr": bool(
                        (
                            spec.ocr_terms
                            or getattr(
                                spec,
                                "ocr_local_terms",
                                [],
                            )
                        )
                        and float(
                            spec.channel_weights.get(
                                "ocr",
                                0.0,
                            )
                            or 0.0
                        )
                        > 0
                    ),
                    "asr": bool(
                        (spec.asr_terms and float(spec.channel_weights.get("asr", 0.0) or 0.0) > 0)
                        or (getattr(spec, "asr_weak_terms", []) and float(spec.channel_weights.get("asr_weak", 0.0) or 0.0) > 0)
                    ),
                    "objects": bool(spec.object_constraints),
                    "detail": bool(spec.visual_facets),
                    "yoloe": bool(getattr(spec, "open_vocab_objects", [])),
                    "caption": False,
                },
                "routed_weights": dict(spec.channel_weights),
            },
            "event_aware_enabled": bool(use_event_aware),
            "legacy_single_vector": bool(legacy_kis),
            "force_event_mode_requested": bool(force_event_mode),
            "raw_frame_refinement": refinement_trace,
            "submission_metric": {
                "type": "AIC preliminary R@k portfolio",
                "checkpoints": [1, 5, 20, 50, 100],
                "final_diversification": (
                    rows[0].get("trace", {}).get("final_diversification", {})
                    if rows else {}
                ),
            },
        }
        latency = {
            "query_processing_s": round(t1 - t0, 4),
            "retrieval_s": round(t2 - t1, 4),
            "refinement_s": round(t3 - t2, 4),
            "total_s": round(t3 - t0, 4),
        }
        self._log("SEARCH", "SUCCESS", f"KIS returned {len(formatted)} rows in {latency['total_s']}s")
        self.artifacts_status = self.check_data_status()
        return {
            "run_id": run_id,
            "query": query_debug,
            "results": formatted,
            "count": len(formatted),
            "latency": latency,
            "channels": query_debug["channel_state"]["active"],
            "available_channels": self.artifacts_status["channels"],
            "runtime_marker": (
                "event-aware VI/EN retrieval -> coverage-first temporal rerank -> optional raw refine -> Top-k portfolio"
                if use_event_aware else
                "bilingual SigLIP2 backbone -> optional raw refine -> Top-k portfolio"
            ),
        }

    def get_qa_engine(self, model_name: str = "gemini-lite", provider: str = "auto") -> QAEngine:
        key = (str(provider), str(model_name))
        if key not in self._qa_engines:
            self._qa_engines[key] = QAEngine(
                self.project_root,
                self.index,
                video_catalog_path=self.paths.videos_catalog,
                vlm_model=model_name,
                provider=provider,
                visual_language=self.visual_language,
            )
        return self._qa_engines[key]

    @staticmethod
    def _qa_event_text_key(text: str) -> str:
        return re.sub(
            r"[^0-9a-zà-ỹ]+",
            " ",
            str(text or "").casefold(),
        ).strip()

    def _qa_enrich_scout_events(
        self,
        spec,
        anchors: List[str],
    ) -> Dict[str, Any]:
        """QA-only event enrichment; frozen KIS paths never call this."""
        current = list(getattr(spec, "event_specs", []) or [])
        before = len(current)
        if len(anchors) < 2:
            return {"added": 0, "before": before, "after": before}

        def tokens(text: str) -> set[str]:
            return {
                x
                for x in self._qa_event_text_key(text).split()
                if len(x) >= 3
            }

        existing_token_sets = []
        for ev in current:
            if isinstance(ev, dict):
                txt = str(ev.get("text_vi", "") or "")
            else:
                txt = str(getattr(ev, "text_vi", "") or "")
            existing_token_sets.append(tokens(txt))

        added = 0
        for anchor_text in anchors:
            if len(current) >= 5:
                break
            at = tokens(anchor_text)
            if not at:
                continue

            duplicate = False
            for et in existing_token_sets:
                if not et:
                    continue
                overlap = len(at & et) / max(1, min(len(at), len(et)))
                if overlap >= 0.58:
                    duplicate = True
                    break
            if duplicate:
                continue

            current.append(
                EventSpec(
                    text_vi=str(anchor_text).strip(),
                    text_en="",
                    weight=1.0,
                )
            )
            existing_token_sets.append(at)
            added += 1

        if added:
            spec.event_specs = current
            spec.events = [
                str(
                    ev.get("text_vi", "")
                    if isinstance(ev, dict)
                    else getattr(ev, "text_vi", "")
                )
                for ev in current
            ]
            spec.temporal = len(current) >= 2
            spec.strict_temporal = len(current) >= 2

        return {
            "added": int(added),
            "before": int(before),
            "after": int(len(current)),
        }

    def _qa_scout_top_videos(
        self,
        scout_rows: List[Dict[str, Any]],
        *,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen = set()
        for row in scout_rows:
            video_id = str(row.get("video_id", ""))
            if not video_id or video_id in seen:
                continue
            seen.add(video_id)

            gid = int(row.get("global_frame_id", -1) or -1)
            frame_path = ""
            raw_frame_idx = int(row.get("raw_frame_idx", 0) or 0)
            timestamp = float(row.get("timestamp", 0.0) or 0.0)
            if 0 <= gid < len(self.index.frames):
                frame = self.index.frames[gid]
                frame_path = str(frame.image_path)
                raw_frame_idx = int(frame.raw_frame_idx)
                timestamp = float(frame.timestamp)

            out.append(
                {
                    "rank": len(out) + 1,
                    "video_id": video_id,
                    "gid": gid,
                    "frame_idx": raw_frame_idx,
                    "timestamp": timestamp,
                    "frame_path": frame_path,
                    "backbone_score": float(
                        row.get("score", 0.0) or 0.0
                    ),
                    "fusion": float(
                        row.get("event_fusion_support", 0.0) or 0.0
                    ),
                    "temporal_score": float(
                        row.get("event_temporal_score", 0.0) or 0.0
                    ),
                    "event_supports": [
                        float(x)
                        for x in list(
                            row.get("event_supports", []) or []
                        )
                    ],
                    "event_gids": [
                        int(x)
                        for x in list(
                            row.get(
                                "event_global_frame_ids",
                                [],
                            )
                            or []
                        )
                    ],
                    "candidate_source": str(
                        row.get("candidate_source", "") or ""
                    ),
                }
            )
            if len(out) >= max(1, int(limit)):
                break
        return out


    def run_qa(
        self,
        query_text: str,
        top_candidates: int = 2,
        model_name: str = "gemini-lite",
        provider: str = "auto",
        grid_profile: str = "auto",
        max_frames: int = 0,
        context_margin_s: float = 0.0,
        max_new_tokens: int = 0,
    ) -> Dict[str, Any]:
        run_id = self._new_run_id()
        t0 = time.perf_counter()
        self._log(
            "QA",
            "INFO",
            f"[START] run={run_id} query={query_text[:180]}",
        )

        qa = self.get_qa_engine(
            model_name=model_name,
            provider=provider,
        )
        localization = qa.analyzer.localization_text(query_text)
        anchors = qa.analyzer.localization_anchors(query_text)
        plan = qa.analyzer.analyze(query_text)

        # KIS QA Scout: compile once, then reuse the proven KIS
        # localization stack and its event-path metadata for QA.
        scout_t0 = time.perf_counter()
        scout_spec = build_query_spec(
            self.project_root,
            localization,
            use_llm=True,
            visual_language=self.visual_language,
        )
        event_enrichment = self._qa_enrich_scout_events(
            scout_spec,
            anchors,
        )
        if int(event_enrichment.get("added", 0) or 0) > 0:
            self._log(
                "QA",
                "SUCCESS",
                (
                    "[SCOUT] QA-only event enrichment preserved "
                    f"{event_enrichment['added']} omitted visual anchor(s): "
                    f"{event_enrichment['before']} -> "
                    f"{event_enrichment['after']} events"
                ),
            )

        scout_rows, scout_event_aware = self._kis_retrieve_rows(
            scout_spec,
            top_k=max(40, int(top_candidates) * 16),
            legacy_kis=False,
            kis_top_videos=120,
            kis_per_event_top=3000,
            kis_frames_per_video=3,
            w_obj=0.12,
            kis_vlm_verify=False,
        )
        scout_s = time.perf_counter() - scout_t0
        scout_video_count = len(
            {
                str(row.get("video_id", ""))
                for row in scout_rows
                if str(row.get("video_id", ""))
            }
        )
        scout_top_videos = self._qa_scout_top_videos(
            list(scout_rows),
            limit=5,
        )
        self._log(
            "QA",
            "SUCCESS",
            (
                f"[SCOUT] KIS localization produced {len(scout_rows)} frame "
                f"candidate(s) / {scout_video_count} video(s) "
                f"in {scout_s:.2f}s; event_aware={scout_event_aware}"
            ),
        )

        rows = qa.answer(
            query_text,
            use_llm_plan=True,
            candidate_tries=max(1, min(2, int(top_candidates))),
            adaptive_max_tries=4,
            video_pool_k=max(
                5,
                min(8, max(4, int(top_candidates) * 3)),
            ),
            return_attempted=True,
            dense_rescan=True,
            prebuilt_spec=scout_spec,
            scout_rows=scout_rows,
            grid_profile=grid_profile,
            max_frames=max_frames,
            context_margin_s=context_margin_s,
            max_new_tokens=max_new_tokens,
            progress_callback=lambda level, stage, message: self._log(
                "QA",
                level,
                f"[{stage}] {message}",
            ),
        )

        cards = []
        total_vlm_s = 0.0

        for rank, row in enumerate(rows, start=1):
            start_s, end_s = self._scene_info(
                row["video_id"],
                row["scene_id"],
                row["timestamp"],
            )
            metrics = dict(row.get("qa_metrics", {}) or {})
            total_vlm_s += float(
                metrics.get("inference_s", 0.0) or 0.0
            )

            evidence = Path(
                str(
                    row.get(
                        "qa_evidence_path",
                        row["frame_path"],
                    )
                )
            )
            try:
                rel = str(
                    evidence.resolve().relative_to(
                        self.project_root
                    )
                ).replace("\\", "/")
            except Exception:
                rel = str(evidence)

            nearby_asr = [
                (
                    f"[{float(x.get('start_time',0)):.2f}-"
                    f"{float(x.get('end_time',0)):.2f}] "
                    f"{str(x.get('text',''))}"
                )
                for x in row.get("qa_asr_evidence", [])
            ]
            nearby_ocr = [
                (
                    f"[t={float(x.get('timestamp',0)):.2f}] "
                    f"{str(x.get('text',''))}"
                )
                for x in row.get("qa_ocr_evidence", [])
            ]

            cards.append({
                "rank": int(row.get("qa_attempt_rank", rank) or rank),
                "qa_attempt_rank": int(
                    row.get("qa_attempt_rank", rank) or rank
                ),
                "qa_selected": bool(row.get("qa_selected", False)),
                "qa_adaptive_attempt": bool(
                    row.get("qa_adaptive_attempt", False)
                ),
                "video_id": row["video_id"],
                "frame_idx": int(row["raw_frame_idx"]),
                "scene_id": row["scene_id"],
                "scene_start_time": start_s,
                "scene_end_time": end_s,
                "score": float(row["score"]),
                "qa_relevant": bool(row.get("qa_relevant", False)),
                "qa_confidence": float(row.get("qa_confidence", 0.0)),
                "qa_model_confidence": float(row.get("qa_confidence", 0.0)),
                "answer": str(row.get("answer", "")),
                "qa_answer_source": str(row.get("qa_answer_source", "none")),
                "qa_evidence_cell": str(row.get("qa_evidence_cell", "")),
                "qa_reason": str(row.get("qa_reason", "")),
                "qa_evidence_frames": [
                    int(x.get("raw_frame_idx", -1))
                    for x in row.get("qa_grid_cells", [])
                    if int(x.get("raw_frame_idx", -1)) >= 0
                ],
                "qa_evidence_sources": [
                    str(x.get("source", ""))
                    for x in row.get("qa_grid_cells", [])
                ],
                "qa_grid_cells": row.get("qa_grid_cells", []),
                "qa_asr_matched_hits": row.get("qa_asr_matched_hits", []),
                "qa_ocr_matched_hits": row.get("qa_ocr_matched_hits", []),
                "qa_raw": str(row.get("qa_raw", "")),
                "qa_retry_raw": str(row.get("qa_retry_raw", "")),
                "qa_retry_used": bool(row.get("qa_retry_used", False)),
                "qa_retry_metrics": dict(row.get("qa_retry_metrics", {}) or {}),
                "qa_event_anchors": row.get("qa_event_anchors", []),
                "qa_grid_expanded": bool(row.get("qa_grid_expanded", False)),
                "qa_forced_fallback": bool(row.get("qa_forced_fallback", False)),
                "qa_consensus_state": "evidence-first-single-pass",
                "qa_critic_metrics": {},
                "qa_arbiter_metrics": {},
                "qa_engine_version": str(
                    row.get(
                        "qa_engine_version",
                        "qa-evidence-grid-stage-ab",
                    )
                ),
                "qa_plan": dict(row.get("qa_plan", plan.to_dict())),
                "qa_evidence_plan": dict(row.get("qa_evidence_plan", {}) or {}),
                "qa_controller_status": str(row.get("qa_controller_status", "")),
                "qa_controller_request": str(row.get("qa_controller_request", "")),
                "qa_verify_supported": bool(row.get("qa_verify_supported", False)),
                "qa_verify_confidence": float(row.get("qa_verify_confidence", 0.0)),
                "qa_verify_reason": str(row.get("qa_verify_reason", "")),
                "qa_verify_metrics": dict(row.get("qa_verify_metrics", {}) or {}),
                "qa_vlm_metrics": metrics,
                "qa_vlm_provider": provider,
                "qa_vlm_model": model_name,
                "qa_localization_text": str(
                    row.get("qa_localization_text", localization)
                ),
                "qa_localization_anchors": row.get(
                    "qa_localization_anchors",
                    anchors,
                ),
                "qa_grid_profile": str(
                    row.get("qa_grid_profile", plan.grid_profile)
                ),
                "qa_grid_frames": len(row.get("qa_grid_cells", [])),
                "nearby_asr": nearby_asr,
                "nearby_ocr": nearby_ocr,
                "grid_rel_path": rel,
                "frame_path": row["frame_path"],
                # Legacy diagnostics slots remain present.
                "qa_anchor_rank": None,
                "qa_anchor_video_ranks": [],
                "qa_anchor_clip_scores": [],
                "qa_anchor_gids": [],
                "qa_anchor_top_gids": [],
                "qa_anchor_times": [],
                "qa_selector_rank": None,
                "qa_selector_score": None,
                "qa_selector_used": False,
                "qa_selector_pool_size": 0,
                "qa_selector_grid_cells": 0,
                "qa_selector_raw": "",
                "qa_anchor_order_ok": None,
                "qa_anchor_span_s": None,
                "qa_anchor_conjunction": None,
                "qa_direct_rank": None,
                "qa_rescue_rank": None,
                "qa_adaptive_rank": None,
                "qa_candidate_rrf": None,
            })

        latency = round(time.perf_counter() - t0, 4)
        qa_spec = getattr(qa, "last_query_spec", None)
        translated_text = (
            self._translated_debug_text(qa_spec, localization)
            if qa_spec is not None
            else localization
        )

        best_card = None
        for card in cards:
            if (
                card.get("qa_selected")
                and card.get("qa_relevant")
                and str(card.get("answer", "")).strip()
            ):
                best_card = card
                break
        if best_card is None:
            for card in cards:
                if (
                    card.get("qa_selected")
                    and str(card.get("answer", "")).strip()
                ):
                    best_card = card
                    break
        if best_card is None:
            for card in cards:
                if (
                    card.get("qa_relevant")
                    and str(card.get("answer", "")).strip()
                ):
                    best_card = card
                    break
        if best_card is None:
            for card in cards:
                if str(card.get("answer", "")).strip():
                    best_card = card
                    break

        self._log(
            "QA",
            "SUCCESS",
            (
                f"[DONE] run={run_id} answer="
                f"{(str(best_card.get('answer','')).strip() if best_card else 'không xác định')!r} "
                f"latency={latency:.2f}s"
            ),
        )

        return {
            "run_id": run_id,
            "query_text": query_text,
            "translated_text": translated_text,
            "localization_text": localization,
            "localization_anchors": anchors,
            "qa_plan": plan.to_dict(),
            "qa_scout": {
                "enabled": True,
                "latency_s": float(scout_s),
                "frame_candidates": len(scout_rows),
                "video_candidates": int(scout_video_count),
                "event_aware": bool(scout_event_aware),
                "event_enrichment": dict(event_enrichment),
                "top_videos": scout_top_videos,
            },
            "qa_evidence_plan": dict(
                getattr(qa, "last_qa_trace", {}).get("evidence_plan", {}) or {}
            ),
            "cards": cards,
            "best_answer": (
                str(best_card.get("answer", "")).strip()
                if best_card
                else "không xác định"
            ) or "không xác định",
            "best_answer_source": (
                str(best_card.get("qa_answer_source", "none"))
                if best_card
                else "none"
            ),
            "best_answer_confidence": (
                float(best_card.get("qa_confidence", 0.0))
                if best_card
                else 0.0
            ),
            "latency_s": latency,
            "vlm_inference_total_s": round(total_vlm_s, 3),
            "qa_selector_used": False,
            "qa_selector_pool_size": 0,
            "qa_selector_inference_s": 0.0,
            "model_name": model_name,
            "model_choice": model_name,
            "provider": provider,
            "visual_language": (
                dict(
                    getattr(
                        qa_spec,
                        "visual_language_trace",
                        {},
                    )
                    or {}
                )
                if qa_spec is not None
                else {}
            ),
            "event_aware_localization": bool(
                qa_spec is not None
                and len(
                    getattr(
                        qa_spec,
                        "event_specs",
                        [],
                    )
                    or []
                )
                >= 2
            ),
            "qa_trace": dict(
                getattr(
                    qa,
                    "last_qa_trace",
                    {},
                )
                or {}
            ),
        }

    def parse_trake_query(self, query_text: str) -> Dict[str, Any]:
        from source.pipeline.search.temporal import parse_trake_query
        return parse_trake_query(query_text)

    def parse_trake_events(self, query_text: str) -> List[str]:
        return self.parse_trake_query(query_text)["events"]

    def _trake_core_rows(
        self,
        events: List[str],
        *,
        video_description: str = "",
        top_videos: int = 20,
        per_event_top: int = 3000,
        description_weight: float = 1.0,
        event_weight: float = 0.80,
        alignment_weight: float = 0.55,
        temporal_gap_penalty: float = 0.002,
        paths_per_video: int = 1,
        path_nms_seconds: float = 2.0,
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        event_specs, event_translation = self._compile_event_specs(events)
        if len(event_specs) < 2:
            raise ValueError("TRAKE needs at least two ordered events")

        # Coverage-first shortlist, but final TRAKE paths are complete only.
        temporal_rows, temporal_trace = align_event_specs(
            self.index,
            event_specs,
            event_top_k=max(1000, int(per_event_top)),
            top_videos=max(30, int(top_videos) * 4),
            per_video_cap=12,
            gap_penalty=float(temporal_gap_penalty),
            paths_per_video=max(1, int(paths_per_video)),
            ban_window_s=max(0.0, float(path_nms_seconds)),
            min_coverage_ratio=0.66,
            include_partial=False,
            return_trace=True,
        )

        # The leading description is a separate video prior, rather than being
        # appended to every event (which can wash out event-specific semantics).
        description_rank: Dict[str, int] = {}
        description_trace: Dict[str, Any] = {}
        if str(video_description).strip():
            desc_spec = build_query_spec(
                self.project_root,
                str(video_description).strip(),
                use_llm=True,
                visual_language=self.visual_language,
            )
            desc_rows = self.index.search(
                desc_spec,
                raw_pool_k=max(1200, int(top_videos) * 80),
                candidate_k=max(300, int(top_videos) * 12),
                output_k=max(100, int(top_videos) * 5),
                max_per_scene=1,
                max_per_video=1,
                submission_portfolio=False,
            )
            seen = set()
            for rank, row in enumerate(desc_rows, start=1):
                vid = str(row.get("video_id", ""))
                if vid and vid not in seen:
                    seen.add(vid)
                    description_rank[vid] = rank
            description_trace = {
                "translated_text": self._translated_debug_text(desc_spec, video_description),
                "visual_language": dict(getattr(desc_spec, "visual_language_trace", {}) or {}),
                "video_count": len(description_rank),
            }

        temporal_video_rank: Dict[str, int] = {}
        for row in temporal_rows:
            vid = str(row.get("video_id", ""))
            if vid and vid not in temporal_video_rank:
                temporal_video_rank[vid] = len(temporal_video_rank) + 1

        dw = max(0.0, float(description_weight)) if description_rank else 0.0
        ew = max(0.0, float(event_weight))
        aw = max(0.0, float(alignment_weight))
        denom = max(dw + ew + aw, 1e-9)
        fused: List[Dict[str, Any]] = []
        for row in temporal_rows:
            copied = dict(row)
            vid = str(copied["video_id"])
            trank = temporal_video_rank.get(vid)
            drank = description_rank.get(vid)
            temporal_rrf = self.index._language_rank_support(trank, rrf_k=60.0)
            description_rrf = self.index._language_rank_support(drank, rrf_k=60.0)
            alignment = max(0.0, min(1.0, float(copied.get("alignment_score", 0.0) or 0.0)))
            fused_score = (
                dw * description_rrf
                + ew * temporal_rrf
                + aw * alignment
            ) / denom
            copied["score"] = float(fused_score)
            copied["description_rank"] = int(drank) if drank is not None else None
            copied["event_consensus_rank"] = int(trank) if trank is not None else None
            copied["description_rrf_support"] = float(description_rrf)
            copied["event_rrf_support"] = float(temporal_rrf)
            fused.append(copied)

        fused.sort(
            key=lambda r: (
                float(r.get("score", 0.0)),
                float(r.get("alignment_score", 0.0) or 0.0),
            ),
            reverse=True,
        )
        limit = max(1, int(top_videos)) * max(1, int(paths_per_video))
        trace = {
            "mode": "bilingual-coverage-first-trake",
            "event_translation": event_translation,
            "description": description_trace,
            "temporal": temporal_trace,
            "weights": {
                "description": float(dw),
                "event_rank": float(ew),
                "alignment": float(aw),
            },
        }
        return fused[:limit], trace

    def run_trake_alignment(
        self,
        query_text: str,
        events: Optional[List[str]] = None,
        video_description: str = "",
        top_videos: int = 20,
        per_event_top: int = 3000,
        description_weight: float = 1.0,
        event_weight: float = 0.80,
        alignment_weight: float = 0.55,
        temporal_gap_penalty: float = 0.002,
        paths_per_video: int = 1,
        path_nms_seconds: float = 2.0,
        localize: bool = True,
        localize_top_videos: int = 1,
        localize_window_s: float = 4.0,
    ) -> Dict[str, Any]:
        run_id = self._new_run_id()
        parsed = (
            self.parse_trake_query(query_text)
            if query_text
            else {"video_description": "", "events": []}
        )
        events = list(events or parsed.get("events") or [])
        video_description = str(
            video_description or parsed.get("video_description") or ""
        ).strip()
        if len(events) < 2:
            raise ValueError("TRAKE needs at least two ordered events")

        self._log(
            "TRAKE",
            "INFO",
            f"[START] run={run_id}; events={len(events)}; raw_refine={bool(localize)}",
        )
        t0 = time.perf_counter()
        self._log(
            "TRAKE",
            "STEP",
            f"[RETRIEVE] temporal DP over {len(events)} events; top_videos={top_videos}",
        )
        rows, trace = self._trake_core_rows(
            events,
            video_description=video_description,
            top_videos=top_videos,
            per_event_top=per_event_top,
            description_weight=description_weight,
            event_weight=event_weight,
            alignment_weight=alignment_weight,
            temporal_gap_penalty=temporal_gap_penalty,
            paths_per_video=paths_per_video,
            path_nms_seconds=path_nms_seconds,
        )
        self._log(
            "TRAKE",
            "SUCCESS",
            f"[RETRIEVE] {len(rows)} complete aligned path(s)",
        )

        refined_map: Dict[int, Dict[str, Any]] = {}
        refine_trace: Dict[str, Any] = {
            "enabled": bool(localize),
            "refined_rows": 0,
        }
        if localize and rows:
            refined_map, refine_trace = self._refine_trake_rows(
                rows,
                events,
                top_videos=max(1, int(localize_top_videos)),
                window_s=max(0.5, float(localize_window_s)),
                log_category="TRAKE",
            )

        formatted = []
        for rank, row in enumerate(rows, start=1):
            refined_row = refined_map.get(rank - 1)
            refined_events = list((refined_row or {}).get("events") or [])
            evs = []
            for i, (text, gid) in enumerate(
                zip(events, row.get("global_frame_ids") or []),
                start=1,
            ):
                f = self.index.frames[int(gid)]
                rr = refined_events[i - 1] if i - 1 < len(refined_events) else None
                evs.append({
                    "event_index": i,
                    "event_text": text,
                    "frame_idx": int(rr["refined_frame_idx"]) if rr else int(f.raw_frame_idx),
                    "coarse_frame_idx": int(f.raw_frame_idx),
                    "pts_time": float(rr["refined_timestamp"]) if rr else float(f.timestamp),
                    "frame_path": str(rr["frame_path"]) if rr else str(f.image_path),
                    "boundary_mode": str(rr.get("boundary_mode", "")) if rr else "",
                    "refine_confidence": float(rr.get("confidence", 0.0)) if rr else 0.0,
                    "refine_stage": str(rr.get("stage", "canonical")) if rr else "canonical",
                    "refine_fallback": bool(rr.get("fallback", False)) if rr else True,
                })
            timestamps = [float(x["pts_time"]) for x in evs]
            formatted.append({
                "video_id": row["video_id"],
                "score": float(row["score"]),
                "alignment_score": float(row.get("alignment_score", 0.0) or 0.0),
                "alignment_rank": rank,
                "video_rank": rank,
                "description_rank": row.get("description_rank"),
                "event_consensus_rank": row.get("event_consensus_rank"),
                "event_coverage_count": int(row.get("event_coverage_count", len(events)) or 0),
                "event_coverage_fraction": float(row.get("event_coverage_fraction", 1.0) or 0.0),
                "event_ranks": [],
                "span_s": (max(timestamps) - min(timestamps)) if timestamps else None,
                "weakest_event_score": min(row.get("event_supports") or [0.0]),
                "path_rank_in_video": int(row.get("path_index", 0)) + 1,
                "trake_localization": (
                    "raw-boundary-refined"
                    if refined_events
                    else "canonical-keyframes"
                ),
                "trake_engine_version": "bilingual-dp-plus-raw-boundary",
                "events": evs,
            })

        latency = round(time.perf_counter() - t0, 4)
        trace = dict(trace or {})
        trace["raw_refine"] = refine_trace
        self._log(
            "TRAKE",
            "SUCCESS",
            f"[DONE] run={run_id}; latency={latency:.2f}s; refined={int(refine_trace.get('refined_rows',0) or 0)}",
        )
        return {
            "run_id": run_id,
            "query_text": query_text,
            "video_description": video_description,
            "parsed_events": events,
            "results": formatted,
            "latency_s": latency,
            "trace": trace,
        }


    def _submission_review_frame_path(
        self,
        video_id: str,
        frame_idx: int,
    ) -> str:
        """Best-effort preview image for a submission row.

        For raw/refined frames that are not canonical keyframes, use the nearest
        canonical frame only for UI inspection. The CSV frame id is never changed.
        """
        gids = list(self.index.by_video.get(str(video_id), []) or [])
        if not gids:
            return ""
        target = int(frame_idx)
        best_gid = min(
            gids,
            key=lambda gid: abs(
                int(self.index.frames[int(gid)].raw_frame_idx) - target
            ),
        )
        return str(self.index.frames[int(best_gid)].image_path)

    def _submission_review_from_csv(
        self,
        path: Path,
        kind: str,
        *,
        query_name: str,
        query_text: str,
        expected_events: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Load a cached canonical CSV into the human-review schema."""
        import csv
        import io

        raw = Path(path).read_text(encoding="utf-8")
        rows = [
            row
            for row in csv.reader(
                io.StringIO(raw),
                skipinitialspace=True,
            )
            if any(str(x).strip() for x in row)
        ]
        review_rows: List[Dict[str, Any]] = []
        for rank, row in enumerate(rows, start=1):
            if kind == "kis" and len(row) >= 2:
                video_id = str(row[0]).strip()
                frame_idx = int(str(row[1]).strip())
                review_rows.append(
                    {
                        "rank": rank,
                        "video_id": video_id,
                        "frame_idx": frame_idx,
                        "frame_path": self._submission_review_frame_path(
                            video_id,
                            frame_idx,
                        ),
                    }
                )
            elif kind == "qa" and len(row) >= 3:
                video_id = str(row[0]).strip()
                frame_idx = int(str(row[1]).strip())
                review_rows.append(
                    {
                        "rank": rank,
                        "video_id": video_id,
                        "frame_idx": frame_idx,
                        "answer": str(row[2]).strip(),
                        "frame_path": self._submission_review_frame_path(
                            video_id,
                            frame_idx,
                        ),
                    }
                )
            elif kind == "trake" and len(row) >= 2:
                video_id = str(row[0]).strip()
                frame_idxs = [
                    int(str(x).strip())
                    for x in row[1:]
                ]
                review_rows.append(
                    {
                        "rank": rank,
                        "video_id": video_id,
                        "frame_idxs": frame_idxs,
                        "event_frames": [
                            {
                                "event_index": i + 1,
                                "frame_idx": int(frame_idx),
                                "frame_path": self._submission_review_frame_path(
                                    video_id,
                                    frame_idx,
                                ),
                            }
                            for i, frame_idx in enumerate(frame_idxs)
                        ],
                    }
                )

        return {
            "filename": str(query_name),
            "csv_name": Path(path).name,
            "type": str(kind),
            "query_text": str(query_text),
            "expected_events": (
                int(expected_events)
                if expected_events is not None
                else None
            ),
            "rows": review_rows,
            "reused": True,
        }

    def discover_submission_queries(self, query_dir: str) -> Dict[str, Any]:
        from .submission import infer_query_type
        path = Path(query_dir)
        if not path.is_absolute():
            path = self.project_root / path
        if not path.exists():
            return {"error": f"Directory does not exist: {path}", "queries": []}
        rows = []
        for p in sorted(path.glob("*.txt")):
            try:
                kind = infer_query_type(p)
                text = p.read_text(encoding="utf-8").strip()
                rows.append({"filename": p.name, "path": str(p), "type": kind, "text_preview": text[:120] + ("..." if len(text) > 120 else "")})
            except Exception as exc:
                rows.append({"filename": p.name, "path": str(p), "type": "unknown", "error": str(exc)})
        return {"query_dir": str(path), "queries": rows, "count": len(rows)}

    def run_submission(
        self,
        query_dir: str,
        output_dir: str = "outputs",
        zip_name: str = "submission.zip",
        selected_queries: Optional[List[str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Native batch runner synchronized with interactive retrieval.

        Important invariants:
        - KIS uses `_kis_retrieve_rows`, the same core as `/api/search`.
        - ZIP is strictly packaged as `submission/*.csv`.
        - Final ZIP is validated before the UI says it is valid.
        - Resume cache is query-hash aware, so edited questions are not silently
          reused.
        """
        from .submission import (
            cached_csv_is_valid,
            infer_query_type,
            load_submission_cache_manifest,
            package_submission,
            query_text_sha256,
            repair_cached_csv_format,
            save_submission_cache_manifest,
            validate_submission_zip,
            write_kis_csv as strict_write_kis_csv,
            write_qa_csv as strict_write_qa_csv,
            write_trake_csv as strict_write_trake_csv,
        )
        from source.pipeline.search.vlm_backends import (
            configure_gemini_model_failover,
            get_gemini_model_failover_report,
            reset_gemini_model_rate_state,
            set_gemini_min_interval,
        )

        raw_pool = kwargs.get("gemini_model_pool")
        if isinstance(raw_pool, str):
            model_pool = [
                item.strip()
                for item in re.split(r"[\n,;]+", raw_pool)
                if item.strip()
            ]
        elif raw_pool:
            model_pool = [
                str(item).strip()
                for item in raw_pool
                if str(item).strip()
            ]
        else:
            model_pool = None

        adaptive_gemini = bool(kwargs.get("adaptive_gemini", True))
        requested_interval = (
            float(kwargs.get("gemini_min_interval_s", 4.2))
            if adaptive_gemini
            else 0.0
        )

        reset_gemini_model_rate_state()
        configure_gemini_model_failover(
            bool(kwargs.get("gemini_auto_model_switch", True)),
            model_pool,
        )
        previous_interval = set_gemini_min_interval(requested_interval)

        qdir = Path(query_dir)
        if not qdir.is_absolute():
            qdir = self.project_root / qdir
        if not qdir.exists():
            raise FileNotFoundError(f"Query directory does not exist: {qdir}")

        out = Path(output_dir)
        if not out.is_absolute():
            out = self.project_root / out
        out.mkdir(parents=True, exist_ok=True)

        # Official/strict package layout.
        submission_dir = out / "submission"
        submission_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out / "submission_cache_manifest.json"
        manifest = load_submission_cache_manifest(manifest_path)

        selected = set(selected_queries or [])
        files = [
            p
            for p in sorted(qdir.glob("*.txt"))
            if not selected or p.name in selected
        ]

        previews: Dict[str, List[str]] = {}
        processed: List[str] = []
        reused: List[str] = []
        packaged_names: List[str] = []
        gemini_routes: Dict[str, Dict[str, Any]] = {}
        review_queries: List[Dict[str, Any]] = []
        resume_existing = bool(kwargs.get("resume_existing", True))
        prepare_only = bool(kwargs.get("prepare_only", False))

        self._log(
            "SUBMISSION",
            "INFO",
            f"Batch start: {len(files)} query file(s), output={submission_dir}",
        )

        try:
            for query_index, p in enumerate(files, start=1):
                kind = infer_query_type(p)
                text = p.read_text(encoding="utf-8").strip()
                target = submission_dir / f"{p.stem}.csv"
                package_name = target.name
                packaged_names.append(package_name)

                query_hash = query_text_sha256(text)
                entry = dict(
                    (manifest.get("queries") or {}).get(p.name)
                    or {}
                )
                hash_ok = (
                    str(entry.get("sha256", ""))
                    == str(query_hash)
                    and str(entry.get("kind", "")) == str(kind)
                )

                expected_events_for_cache = None
                if kind == "trake":
                    parsed_for_cache = self.parse_trake_query(text)
                    expected_events_for_cache = len(
                        list(parsed_for_cache.get("events") or [])
                    )

                if (
                    resume_existing
                    and hash_ok
                    and target.exists()
                    and not cached_csv_is_valid(
                        target,
                        kind,
                        expected_events_for_cache,
                    )
                ):
                    repair_cached_csv_format(
                        target,
                        kind,
                        expected_events_for_cache,
                    )

                if (
                    resume_existing
                    and hash_ok
                    and cached_csv_is_valid(
                        target,
                        kind,
                        expected_events_for_cache,
                    )
                ):
                    reused.append(p.name)
                    previews[target.name] = (
                        target.read_text(encoding="utf-8")
                        .splitlines()[:5]
                    )
                    review_queries.append(
                        self._submission_review_from_csv(
                            target,
                            kind,
                            query_name=p.name,
                            query_text=text,
                            expected_events=expected_events_for_cache,
                        )
                    )
                    self._log(
                        "SUBMISSION",
                        "INFO",
                        f"[{query_index}/{len(files)}] reuse {p.name}",
                    )
                    continue

                self._log(
                    "SUBMISSION",
                    "INFO",
                    f"[{query_index}/{len(files)}] solve {p.name} ({kind})",
                )

                if kind == "kis":
                    legacy = bool(kwargs.get("legacy_kis", False))
                    spec = build_query_spec(
                        self.project_root,
                        text,
                        use_llm=not legacy,
                        visual_language=self.visual_language,
                    )
                    top_k = max(
                        1,
                        min(100, int(kwargs.get("kis_top_k", 100))),
                    )
                    rows, use_event_aware = self._kis_retrieve_rows(
                        spec,
                        top_k=top_k,
                        legacy_kis=legacy,
                        force_event_mode=bool(
                            kwargs.get("force_event_mode", False)
                        ),
                        kis_top_videos=int(
                            kwargs.get("kis_top_videos", 300)
                        ),
                        kis_per_event_top=int(
                            kwargs.get("kis_per_event_top", 10000)
                        ),
                        kis_frames_per_video=int(
                            kwargs.get("kis_frames_per_video", 3)
                        ),
                        w_obj=float(kwargs.get("w_obj", 0.12)),
                        kis_vlm_verify=bool(
                            kwargs.get("kis_vlm_verify", False)
                        ),
                    )

                    refined_by_gid: Dict[int, Any] = {}
                    if bool(kwargs.get("refine", False)) and rows:
                        refined_by_gid, refine_trace = (
                            self.get_kis_refiner().refine_rows(
                                spec,
                                rows,
                                top_n=max(
                                    1,
                                    int(kwargs.get("refine_top", 3)),
                                ),
                                scene_lookup=self._scene_info,
                            )
                        )
                        self._log(
                            "SUBMISSION",
                            "INFO",
                            (
                                f"{p.name}: raw refine "
                                f"{int(refine_trace.get('refined', 0) or 0)} "
                                f"frame(s)"
                            ),
                        )

                    submit_rows = []
                    for row in rows[:100]:
                        gid = int(row["global_frame_id"])
                        rr = refined_by_gid.get(gid)
                        frame_idx = (
                            int(rr.refined_frame_idx)
                            if rr is not None
                            else int(row["raw_frame_idx"])
                        )
                        frame_path = (
                            str(rr.refined_frame_path)
                            if rr is not None
                            else str(
                                row.get("frame_path")
                                or self.index.frames[gid].image_path
                            )
                        )
                        submit_rows.append(
                            {
                                "video_id": str(row["video_id"]),
                                "frame_idx": frame_idx,
                                "frame_path": frame_path,
                                "score": float(row.get("score", 0.0) or 0.0),
                                "global_frame_id": gid,
                            }
                        )
                    strict_write_kis_csv(target, submit_rows)
                    review_queries.append(
                        {
                            "filename": p.name,
                            "csv_name": target.name,
                            "type": "kis",
                            "query_text": text,
                            "expected_events": None,
                            "reused": False,
                            "rows": [
                                {
                                    **dict(r),
                                    "rank": i + 1,
                                }
                                for i, r in enumerate(submit_rows[:100])
                            ],
                        }
                    )

                    planner_trace = dict(
                        getattr(spec, "planner_trace", {}) or {}
                    )
                    planner_metrics = dict(
                        planner_trace.get("metrics", {}) or {}
                    )
                    gemini_routes[p.name] = {
                        "kind": "kis",
                        "query_mode": str(
                            getattr(spec, "query_mode", "")
                        ),
                        "event_aware": bool(use_event_aware),
                        "planner_used": bool(
                            getattr(spec, "planner_used", False)
                        ),
                        "planner_model": str(
                            planner_metrics.get("model_name", "")
                            or "cache/deterministic"
                        ),
                        "planner_cache_hit": bool(
                            planner_trace.get("cache_hit", False)
                        ),
                        "failover_attempts": list(
                            planner_metrics.get(
                                "failover_attempts",
                                [],
                            )
                            or []
                        ),
                    }

                elif kind == "qa":
                    qa = self.get_qa_engine(
                        str(kwargs.get("qa_model", "gemini-lite")),
                        str(kwargs.get("qa_provider", "auto")),
                    )

                    # Submission must use the same QA Scout architecture as the
                    # interactive QA screen. Previous builds only enabled Scout
                    # in run_qa(), so batch submission silently fell back to
                    # the older duplicate planner/retrieval path.
                    qa_localization = qa.analyzer.localization_text(text)
                    qa_anchors = qa.analyzer.localization_anchors(text)

                    qa_scout_t0 = time.perf_counter()
                    qa_scout_spec = build_query_spec(
                        self.project_root,
                        qa_localization,
                        use_llm=True,
                        visual_language=self.visual_language,
                    )
                    qa_event_enrichment = self._qa_enrich_scout_events(
                        qa_scout_spec,
                        qa_anchors,
                    )
                    qa_scout_rows, qa_scout_event_aware = (
                        self._kis_retrieve_rows(
                            qa_scout_spec,
                            top_k=max(
                                40,
                                int(kwargs.get("qa_candidates", 2)) * 16,
                            ),
                            legacy_kis=False,
                            kis_top_videos=120,
                            kis_per_event_top=3000,
                            kis_frames_per_video=3,
                            w_obj=0.12,
                            kis_vlm_verify=False,
                        )
                    )
                    qa_scout_s = time.perf_counter() - qa_scout_t0
                    qa_scout_video_count = len(
                        {
                            str(row.get("video_id", ""))
                            for row in qa_scout_rows
                            if str(row.get("video_id", ""))
                        }
                    )
                    self._log(
                        "SUBMISSION",
                        "SUCCESS",
                        (
                            f"{p.name} [SCOUT] {len(qa_scout_rows)} frame "
                            f"candidate(s) / {qa_scout_video_count} video(s) "
                            f"in {qa_scout_s:.2f}s; "
                            f"event_aware={qa_scout_event_aware}; "
                            f"enriched_events="
                            f"{int(qa_event_enrichment.get('added', 0) or 0)}"
                        ),
                    )

                    rows = qa.answer(
                        text,
                        use_llm_plan=True,
                        candidate_tries=max(
                            1,
                            min(
                                2,
                                int(kwargs.get("qa_candidates", 2)),
                            ),
                        ),
                        adaptive_max_tries=4,
                        video_pool_k=8,
                        prebuilt_spec=qa_scout_spec,
                        scout_rows=qa_scout_rows,
                        grid_profile=str(
                            kwargs.get("qa_grid_profile", "auto")
                        ),
                        max_frames=int(
                            kwargs.get("qa_max_frames", 0)
                        ),
                        context_margin_s=float(
                            kwargs.get("qa_context_margin_s", 0.0)
                        ),
                        max_new_tokens=int(
                            kwargs.get("qa_max_new_tokens", 0)
                        ),
                        progress_callback=(
                            lambda level, stage, message, _name=p.name:
                            self._log(
                                "SUBMISSION",
                                level,
                                f"{_name} [{stage}] {message}",
                            )
                        ),
                    )
                    submit_rows = []
                    for row in rows:
                        if not str(row.get("video_id", "")).strip():
                            continue
                        gid = int(row.get("global_frame_id", -1) or -1)
                        frame_idx = int(row["raw_frame_idx"])
                        preview_path = str(
                            row.get("qa_evidence_path", "")
                            or row.get("frame_path", "")
                            or (
                                self.index.frames[gid].image_path
                                if gid >= 0 and gid < len(self.index.frames)
                                else self._submission_review_frame_path(
                                    str(row["video_id"]),
                                    frame_idx,
                                )
                            )
                        )
                        submit_rows.append(
                            {
                                "video_id": str(row["video_id"]),
                                "frame_idx": frame_idx,
                                "answer": str(
                                    row.get("answer", "")
                                    or "không xác định"
                                ),
                                "frame_path": preview_path,
                                "confidence": float(
                                    row.get("qa_confidence", 0.0) or 0.0
                                ),
                                "answer_source": str(
                                    row.get("qa_answer_source", "") or ""
                                ),
                                "evidence_cell": str(
                                    row.get("qa_evidence_cell", "") or ""
                                ),
                            }
                        )
                    strict_write_qa_csv(target, submit_rows)
                    review_queries.append(
                        {
                            "filename": p.name,
                            "csv_name": target.name,
                            "type": "qa",
                            "query_text": text,
                            "expected_events": None,
                            "reused": False,
                            "rows": [
                                {
                                    **dict(r),
                                    "rank": i + 1,
                                }
                                for i, r in enumerate(submit_rows[:100])
                            ],
                        }
                    )
                    gemini_routes[p.name] = {
                        "kind": "qa",
                        "model": str(kwargs.get("qa_model", "gemini-lite")),
                        "scout": {
                            "latency_s": float(qa_scout_s),
                            "frame_candidates": len(qa_scout_rows),
                            "video_candidates": int(
                                qa_scout_video_count
                            ),
                            "event_aware": bool(
                                qa_scout_event_aware
                            ),
                            "event_enrichment": dict(
                                qa_event_enrichment
                            ),
                        },
                        "trace": dict(
                            getattr(qa, "last_qa_trace", {}) or {}
                        ),
                    }

                elif kind == "trake":
                    parsed = self.parse_trake_query(text)
                    events = list(parsed["events"])
                    rows, trace = self._trake_core_rows(
                        events,
                        video_description=str(
                            parsed.get("video_description", "") or ""
                        ),
                        top_videos=max(
                            1,
                            int(kwargs.get("trake_videos", 20)),
                        ),
                        per_event_top=max(
                            1000,
                            int(kwargs.get("trake_per_event_top", 3000)),
                        ),
                        description_weight=float(
                            kwargs.get("trake_description_weight", 1.0)
                        ),
                        event_weight=float(
                            kwargs.get("trake_event_weight", 0.80)
                        ),
                        alignment_weight=float(
                            kwargs.get("trake_alignment_weight", 0.55)
                        ),
                        temporal_gap_penalty=float(
                            kwargs.get("trake_gap_penalty", 0.002)
                        ),
                        paths_per_video=max(
                            1,
                            int(kwargs.get("trake_paths_per_video", 1)),
                        ),
                        path_nms_seconds=float(
                            kwargs.get("trake_path_nms_s", 2.0)
                        ),
                    )
                    refined_map: Dict[int, Dict[str, Any]] = {}
                    trake_refine_trace: Dict[str, Any] = {"enabled": False}
                    if bool(kwargs.get("trake_localize", True)) and rows:
                        refined_map, trake_refine_trace = self._refine_trake_rows(
                            rows,
                            events,
                            top_videos=max(
                                1,
                                int(kwargs.get("trake_localize_top_videos", 1)),
                            ),
                            window_s=max(
                                0.5,
                                float(kwargs.get("trake_localize_window_s", 4.0)),
                            ),
                            log_category="SUBMISSION",
                            log_prefix=f"{p.name} ",
                        )

                    submit_rows = []
                    for row_index, row in enumerate(rows):
                        refined = list(
                            (refined_map.get(row_index) or {}).get("events") or []
                        )
                        frame_idxs = []
                        for event_index, gid in enumerate(
                            list(row.get("global_frame_ids") or [])
                        ):
                            if event_index < len(refined):
                                frame_idxs.append(
                                    int(refined[event_index]["refined_frame_idx"])
                                )
                            else:
                                frame_idxs.append(
                                    int(
                                        self.index.frames[
                                            int(gid)
                                        ].raw_frame_idx
                                    )
                                )
                        event_frames = []
                        for event_index, frame_idx in enumerate(frame_idxs):
                            rr = (
                                refined[event_index]
                                if event_index < len(refined)
                                else None
                            )
                            event_frames.append(
                                {
                                    "event_index": event_index + 1,
                                    "event_text": (
                                        str(events[event_index])
                                        if event_index < len(events)
                                        else ""
                                    ),
                                    "frame_idx": int(frame_idx),
                                    "frame_path": (
                                        str(rr.get("frame_path", ""))
                                        if rr
                                        else self._submission_review_frame_path(
                                            str(row["video_id"]),
                                            int(frame_idx),
                                        )
                                    ),
                                    "boundary_mode": (
                                        str(rr.get("boundary_mode", ""))
                                        if rr
                                        else ""
                                    ),
                                    "confidence": (
                                        float(rr.get("confidence", 0.0) or 0.0)
                                        if rr
                                        else 0.0
                                    ),
                                }
                            )
                        submit_rows.append(
                            {
                                "video_id": str(row["video_id"]),
                                "frame_idxs": frame_idxs,
                                "event_frames": event_frames,
                                "score": float(row.get("score", 0.0) or 0.0),
                                "alignment_score": float(
                                    row.get("alignment_score", 0.0) or 0.0
                                ),
                            }
                        )
                    strict_write_trake_csv(
                        target,
                        submit_rows,
                        expected_events=len(events),
                    )
                    review_queries.append(
                        {
                            "filename": p.name,
                            "csv_name": target.name,
                            "type": "trake",
                            "query_text": text,
                            "expected_events": len(events),
                            "reused": False,
                            "rows": [
                                {
                                    **dict(r),
                                    "rank": i + 1,
                                }
                                for i, r in enumerate(submit_rows[:100])
                            ],
                        }
                    )
                    gemini_routes[p.name] = {
                        "kind": "trake",
                        "trace": trace,
                        "raw_refine": trake_refine_trace,
                    }
                else:
                    continue

                processed.append(p.name)
                previews[target.name] = (
                    target.read_text(encoding="utf-8").splitlines()[:5]
                )
                manifest.setdefault("queries", {})[p.name] = {
                    "sha256": query_hash,
                    "kind": kind,
                    "csv": target.name,
                }
                save_submission_cache_manifest(
                    manifest_path,
                    manifest,
                )

            zip_path = out / zip_name
            validation_errors: List[str] = []
            if not prepare_only:
                zip_path.parent.mkdir(parents=True, exist_ok=True)
                package_submission(
                    submission_dir,
                    zip_path,
                    include_names=packaged_names,
                )
                validation_errors = validate_submission_zip(zip_path)

        finally:
            set_gemini_min_interval(previous_interval)

        gemini_report = get_gemini_model_failover_report()
        attempts_total = (
            sum(
                int(value)
                for value in dict(
                    gemini_report.get("success_counts") or {}
                ).values()
            )
            + sum(
                int(value)
                for value in dict(
                    gemini_report.get("failure_counts") or {}
                ).values()
            )
        )

        valid = (
            not validation_errors
            and bool(packaged_names)
            and not prepare_only
        )
        prepared = bool(packaged_names) and prepare_only
        self._log(
            "SUBMISSION",
            "SUCCESS" if (valid or prepared) else "ERROR",
            (
                f"Batch done: processed={len(processed)}, "
                f"reused={len(reused)}, prepared={prepared}, "
                f"valid={valid}, zip={zip_path if not prepare_only else '(not yet packaged)'}"
            ),
            {"validation_errors": validation_errors},
        )

        return {
            "zip_path": str(zip_path) if not prepare_only else "",
            "prepared": bool(prepared),
            "review_queries": review_queries,
            "output_dir": str(out),
            "zip_name": str(zip_name),
            "query_count": len(packaged_names),
            "processed_count": len(processed),
            "reused_count": len(reused),
            "reused_queries": reused,
            "valid": bool(valid),
            "validation_errors": validation_errors,
            "previews": previews,
            "gemini_request_estimate": int(attempts_total),
            "gemini_attempts_total": int(attempts_total),
            "gemini_routes": gemini_routes,
            "adaptive_gemini": bool(adaptive_gemini),
            "gemini_min_interval_s": float(requested_interval),
            "gemini_auto_model_switch": bool(
                kwargs.get("gemini_auto_model_switch", True)
            ),
            "resume_existing": bool(resume_existing),
            "prepare_only": bool(prepare_only),
            "gemini_model_failover": gemini_report,
            "gemini_per_model_rate": dict(
                gemini_report.get("rate") or {}
            ),
        }

    def finalize_submission_review(
        self,
        *,
        output_dir: str,
        zip_name: str,
        review_queries: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Write human-reviewed row order/QA answers, then strictly package ZIP."""
        from .submission import (
            package_submission,
            validate_submission_zip,
            write_kis_csv as strict_write_kis_csv,
            write_qa_csv as strict_write_qa_csv,
            write_trake_csv as strict_write_trake_csv,
        )

        out = Path(output_dir)
        if not out.is_absolute():
            out = self.project_root / out
        out.mkdir(parents=True, exist_ok=True)
        submission_dir = out / "submission"
        submission_dir.mkdir(parents=True, exist_ok=True)

        include_names: List[str] = []
        previews: Dict[str, List[str]] = []
        finalized: List[str] = []

        for item in list(review_queries or []):
            csv_name = Path(
                str(item.get("csv_name") or item.get("filename") or "")
            ).name
            if not csv_name:
                raise ValueError("Review item missing csv_name")
            if not csv_name.lower().endswith(".csv"):
                csv_name = Path(csv_name).with_suffix(".csv").name

            kind = str(item.get("type", "")).strip().lower()
            rows = list(item.get("rows") or [])[:100]
            target = submission_dir / csv_name

            if kind == "kis":
                normalized = []
                for row in rows:
                    normalized.append(
                        {
                            "video_id": str(row.get("video_id", "")).strip(),
                            "frame_idx": int(row.get("frame_idx")),
                        }
                    )
                strict_write_kis_csv(target, normalized)

            elif kind == "qa":
                normalized = []
                for row in rows:
                    answer = str(row.get("answer", "")).strip()
                    if not answer:
                        raise ValueError(
                            f"{csv_name}: QA answer cannot be blank"
                        )
                    normalized.append(
                        {
                            "video_id": str(row.get("video_id", "")).strip(),
                            "frame_idx": int(row.get("frame_idx")),
                            "answer": answer,
                        }
                    )
                strict_write_qa_csv(target, normalized)

            elif kind == "trake":
                expected_events = int(
                    item.get("expected_events")
                    or (
                        len(rows[0].get("frame_idxs") or [])
                        if rows
                        else 0
                    )
                )
                if expected_events < 1:
                    raise ValueError(
                        f"{csv_name}: invalid TRAKE expected_events"
                    )
                normalized = []
                for row in rows:
                    normalized.append(
                        {
                            "video_id": str(row.get("video_id", "")).strip(),
                            "frame_idxs": [
                                int(x)
                                for x in list(row.get("frame_idxs") or [])
                            ],
                        }
                    )
                strict_write_trake_csv(
                    target,
                    normalized,
                    expected_events=expected_events,
                )
            else:
                raise ValueError(
                    f"{csv_name}: unsupported review type {kind!r}"
                )

            include_names.append(csv_name)
            finalized.append(csv_name)
            previews[csv_name] = (
                target.read_text(encoding="utf-8").splitlines()[:8]
            )

        if not include_names:
            raise ValueError("No reviewed queries to package")

        zip_path = out / str(zip_name or "submission.zip")
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        package_submission(
            submission_dir,
            zip_path,
            include_names=include_names,
        )
        validation_errors = validate_submission_zip(zip_path)
        valid = not validation_errors

        self._log(
            "SUBMISSION",
            "SUCCESS" if valid else "ERROR",
            (
                f"Human-reviewed package finalized: "
                f"{len(finalized)} query(s), valid={valid}, zip={zip_path}"
            ),
            {"validation_errors": validation_errors},
        )

        return {
            "zip_path": str(zip_path),
            "valid": bool(valid),
            "validation_errors": validation_errors,
            "query_count": len(finalized),
            "finalized_queries": finalized,
            "previews": previews,
        }
