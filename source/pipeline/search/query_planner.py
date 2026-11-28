from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

from source.pipeline.paths import PipelinePaths


PLANNER_VERSION = "v11.0.10h-multichannel-lexical-router"


class PaperGroundedQueryPlanner:
    """One-call additive LLM planner for AIC retrieval.

    The original Vietnamese query and deterministic analyzer always remain
    active. The planner contributes a faithful English translation, a small set
    of orthogonal variants, and optional ordered event decomposition.
    """

    def __init__(self, project_root: Path):
        self.root = Path(project_root)
        self._backend = None
        self.cache_path = (
            PipelinePaths(self.root).processed
            / "query_plan_cache.json"
        )
        self._cache = self._load_cache()

    def _enabled(self) -> bool:
        mode = str(
            os.environ.get("AIC_KIS_LLM_QUERY_PLAN", "auto")
        ).strip().lower()
        if mode in {"0", "false", "off", "no", "disabled"}:
            return False
        if mode in {"1", "true", "on", "yes", "enabled"}:
            return True
        key_path = self.root / "config" / "gemini_api_key.txt"
        return key_path.exists() or bool(
            os.environ.get("GEMINI_API_KEY", "").strip()
        )

    def _load_cache(self) -> Dict[str, Any]:
        try:
            if self.cache_path.exists():
                value = json.loads(
                    self.cache_path.read_text(encoding="utf-8")
                )
                return value if isinstance(value, dict) else {}
        except Exception:
            pass
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                self._cache,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp.replace(self.cache_path)

    @staticmethod
    def _cache_key(query_text: str) -> str:
        normalized = re.sub(r"\s+", " ", str(query_text)).strip()
        return hashlib.sha256(
            (PLANNER_VERSION + "\0" + normalized).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _jsonish(text: str) -> Dict[str, Any]:
        raw = str(text or "").strip()
        try:
            value = json.loads(raw)
            return value if isinstance(value, dict) else {}
        except Exception:
            pass
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            return {}
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _clean_text(value: Any, max_chars: int = 500) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip(
            " \t\r\n-•\""
        )[:max_chars]

    @classmethod
    def _clean_list(
        cls,
        value: Any,
        *,
        max_items: int,
        max_chars: int,
    ) -> List[str]:
        if not isinstance(value, list):
            return []
        out: List[str] = []
        seen = set()
        for item in value:
            text = cls._clean_text(item, max_chars)
            if not text:
                continue
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            out.append(text)
            if len(out) >= max_items:
                break
        return out

    @classmethod
    def _clean_events(cls, value: Any) -> List[Dict[str, str]]:
        if not isinstance(value, list):
            return []
        out: List[Dict[str, str]] = []
        for row in value:
            if not isinstance(row, dict):
                continue
            vi = cls._clean_text(row.get("text_vi"), 260)
            en = cls._clean_text(row.get("text_en"), 260)
            if vi and en:
                out.append({
                    "text_vi": vi,
                    "text_en": en,
                    "ocr_terms": cls._clean_list(row.get("ocr_terms"), max_items=3, max_chars=80),
                    "asr_terms": [x for x in cls._clean_list(row.get("asr_terms"), max_items=3, max_chars=100) if 1 < len(x.split()) <= 8],
                    "object_terms": cls._clean_list(row.get("object_terms"), max_items=4, max_chars=40),
                })
            if len(out) >= 5:
                break
        return out

    def _backend_instance(self):
        if self._backend is None:
            from source.pipeline.search.vlm_backends import create_vlm_backend
            self._backend = create_vlm_backend(
                self.root,
                "gemini-3.1-flash-lite",
                provider="gemini",
            )
        return self._backend

    def plan(
        self,
        query_text: str,
        analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self._enabled():
            return {
                "used": False,
                "partial": False,
                "reason": "disabled/no Gemini key",
                "translation_en": "",
                "visual_prompts_en": [],
                "structured_facets_en": [],
                "open_vocab_objects": [],
                "role_slots": [],
                "events": [],
                "ocr_terms": [],
                "asr_terms": [],
                "object_terms": [],
                "discriminative_details": [],
            }

        cache_key = self._cache_key(query_text)
        cached = self._cache.get(cache_key)
        if (
            isinstance(cached, dict)
            and cached.get("planner_version") == PLANNER_VERSION
        ):
            result = dict(cached)
            result["used"] = True
            result["cache_hit"] = True
            result["metrics"] = {
                **dict(result.get("metrics") or {}),
                "cache_hit": True,
            }
            return result

        mode = str(
            analysis.get("query_mode", "simple_single")
        )
        detected_events = [
            str(
                event.get("search_text")
                or event.get("text")
                or ""
            ).strip()
            for event in analysis.get("events", [])
            if str(
                event.get("search_text")
                or event.get("text")
                or ""
            ).strip()
        ]

        prompt = f"""You are the QUERY PLANNER for an AIC video retrieval system.

The original Vietnamese query is ALWAYS searched separately. Your output is
additive and must remain strictly grounded in the original query.

ORIGINAL QUERY:
<<<{query_text}>>>

DETERMINISTIC QUERY MODE:
{mode}

DETERMINISTIC EVENT CANDIDATES:
{json.dumps(detected_events, ensure_ascii=False)}

PRIORITY ORDER
==============
1. FIRST translate the COMPLETE visual description faithfully into English.
2. THEN create a small set of grounded English visual variants.
3. THEN decide query type / temporal structure.
4. THEN extract OCR, ASR, object, role and detail cues.

The translation is the highest-priority field. Do not summarize it.

Return JSON ONLY with exactly these fields:
{{
  "query_type": "single_event" | "structured_single" | "multi_event",
  "translation_en": "complete faithful English translation of the full query",
  "visual_prompts_en": ["grounded variant 1", "grounded variant 2", "grounded variant 3"],
  "structured_facets_en": ["exact visual/layout facet 1", "facet 2"],
  "open_vocab_objects": ["named tangible object category 1", "object 2"],
  "role_slots": [
    {{
      "role_vi": "short Vietnamese role grounded in the query",
      "torso_color_vi": "Vietnamese color literally stated for shirt/jersey, or empty",
      "head_color_vi": "Vietnamese color literally stated for hat/helmet, or empty",
      "bottom_color_vi": "Vietnamese color literally stated for pants/shorts, or empty",
      "action_vi": "short Vietnamese action literally grounded in the query, or empty"
    }}
  ],
  "events": [
    {{
      "text_vi": "short Vietnamese event grounded in the original query",
      "text_en": "faithful English visual description of that event",
      "ocr_terms": ["literal visible source-language text tied to this event"],
      "asr_terms": ["compact source-language spoken clue tied to this event"],
      "object_terms": ["COCO-friendly object noun tied to this event"]
    }}
  ],
  "ocr_terms": ["literal ORIGINAL-LANGUAGE visible text/title/label/number"],
  "asr_terms": ["compact ORIGINAL-LANGUAGE distinctive spoken clue"],
  "object_terms": ["COCO-friendly object noun such as person, bicycle, car, cup"],
  "discriminative_details": ["important rare/detail cue"],
  "notes": "short routing note"
}}

TRANSLATION RULES
=================
- translation_en is REQUIRED for Vietnamese input and should never be empty.
- Translate the WHOLE description. Do not summarize, simplify, or drop details.
- Preserve every explicitly stated visually observable property:
  people/roles, clothing, colors, counts, objects, actions, posture, direction,
  spatial positions, relative order, and scene composition.
- Preserve nested composition. If a teacher is beside a slide containing a
  photograph/illustration of another person, explicitly say that the second
  person is depicted INSIDE the slide/photo rather than physically beside the
  teacher.
- Preserve ambiguity when the Vietnamese query is ambiguous.
- Never invent camera framing, facial expression, object identity, placement,
  actions, ingredients, dish names, or chronology not stated by the user.

VISUAL VARIANT RULES
====================
- Produce 2-3 useful English variants for a complex visual query.
- Each variant must remain fully grounded in the original query.
- Variants should emphasize DIFFERENT discriminative combinations, not cosmetic
  paraphrases.
- Preserve role/object bindings. Never detach a color, helmet, clothing item,
  tool, ingredient, action, or relative position from the person/object it
  belongs to.
- If multiple people share one attribute but differ by another attribute, keep
  them distinct. Example: "two blue cyclists, one with a red helmet and one with
  a white helmet" must NOT collapse into one generic "blue cyclist" role.
- At least ONE variant should be a compact CONJUNCTIVE anchor containing the
  rarest 2-4 grounded details together in the same scene/frame.
- Another variant may emphasize the dominant action/formation. A third may
  emphasize a rare object/detail relation.
- Do not reduce a long compositional scene to generic concepts such as
  "educational presentation", "cycling race", or "person cooking".
- Do NOT invent camera framing. Words such as "close-up", "wide shot",
  "overhead view", "camera behind", or "zoomed-in" may be used only when that
  framing is explicitly stated in the source query.
- Do NOT replace a specific source object with a visually similar synonym when
  object type matters. Examples: string != ribbon, rope != cable, cup != bowl.
- Do NOT add a dish/category label such as "stir-fry" unless the source query
  explicitly names that dish/category.

FAMILY-SPECIFIC GUIDANCE
========================
CYCLING / SPORTS:
- Preserve rider-to-color binding, helmet-to-rider binding, lead/follow order,
  formation, motion direction, and distinctive actions.
- Preserve exact participant count when it is explicitly stated.
- If two riders have the same jersey color but different helmet colors, create
  separate grounded roles for them when possible.
- Good: "two blue-jersey cyclists riding together, one with a red helmet and
  one with a white helmet, beside one yellow-jersey cyclist".
- Good: "blue lead cyclist raising both arms while yellow and orange riders
  follow immediately behind".
- Bad: separate prompts "blue jersey", "yellow cyclist", "red helmet",
  "arms raised".

COOKING:
- Preserve ingredient-to-action and utensil-to-action binding.
- Preserve ordered steps as separate events only when the query genuinely
  describes multiple visually separable moments.
- Split events by VISUAL STATE CHANGE, not merely by grammar. Example:
  stirring ingredients -> adding lemon zest/juice -> transferring food to plate
  can be three events if all three moments are described.
- Do not create an event for a state that is unlikely to be visually observable
  by itself (for example "turning off the heat") unless the query explicitly
  describes a visible cue for it.
- NEVER infer an ingredient or dish name from appearance. Use ingredient names
  only when explicitly stated.
- Never add "stir-fry", "salad", "soup", or another dish/category label unless
  the user explicitly used that label.

LECTURE / SCREEN / SLIDE COMPOSITION:
- Preserve nested composition: presenter location + what is shown inside the
  slide/photo/screen.
- IMPORTANT: if the query is mainly about semantic content DEPICTED inside a
  slide (people, cartoon characters, a photograph, a tug-of-war scene, a woman
  on a sofa, objects/actions inside an illustration), use query_type=single_event.
- Use structured_single for lecture slides only when the requested evidence is
  predominantly layout/structure itself: table, chart, diagram, map, box tiers,
  arrows, rows/columns, border/header arrangement.
- The mere words "slide" or "bài giảng" are NEVER sufficient to choose
  structured_single.

STRUCTURED DOCUMENT / LAYOUT:
- Use query_type=structured_single only when matching the LAYOUT itself is the
  dominant difficulty: table, chart, diagram, map, multi-tier schematic, or a
  banner/poster with a specific graphic arrangement.
- For structured_single, keep 1-2 conservative grounded visual variants; do NOT
  return zero variants.
- Do not classify an ordinary complex photographic composition as
  structured_single merely because it appears in a lecture slide.

TEMPORAL RULES
==============
- Return 2-5 events ONLY when there are at least two visually separable moments.
- Preserve order.
- Never split one complex static scene into fake events.

ASR RULES
=========
- ASR terms MUST preserve the ORIGINAL language/script of the query.
- Vietnamese query => Vietnamese ASR clues. Never translate Vietnamese ASR clues into English.
- Prefer proper nouns, named places, organizations, distinctive topics, or rare
  phrases likely to be spoken: e.g. "Hồ Tùng Mậu", "Quảng Nam", "Estonia".
- Generic activity/category phrases such as "giảng bài", "bài giảng",
  "về đích", "đua xe đạp", "tay đua", "giáo viên" are NOT discriminative ASR
  anchors and should normally be omitted.
- Never use purely visual/spatial phrases such as "phía trước", "áo xanh",
  "cô gái", or long fragments copied from the visual description as ASR terms.
- ASR terms must be compact and directly grounded in the source query.
- Never invent charity, volunteering, support-program, diagram-analysis, or
  other inferred intent.

CROSS-CHANNEL LEXICAL POLICY
============================
A compact lexical clue may support more than one modality, but the modalities
are ASYMMETRIC. Do not give the same clue equal rescue power in both.

- Explicitly VISIBLE short number/state (e.g. a traffic-light countdown "13"):
  OCR-local evidence. Do not create an ASR clue from the number.
- Explicitly VISIBLE title/name/text (e.g. "SẮC CỔ" written on a stage):
  OCR is primary. The deterministic compiler may also use it as WEAK ASR
  corroboration because a title/name may be spoken, but it must not become an
  ASR-only video rescue unless speech is explicitly described.
- A compact lexical keyword explicitly DISCUSSED in a lecture (e.g. the verb
  "remember"):
  ASR is primary. The deterministic compiler may also use it as LOCAL OCR
  corroboration inside already plausible lecture videos because the keyword may
  be shown on screen.
- Generic visual descriptions never become lexical cross-channel cues.

The deterministic compiler enforces these strengths. Do not invent visibility
or speech merely to populate both channels.

OCR RULES
=========
- OCR terms MUST preserve the ORIGINAL language/script.
- Only literal visible text, numbers, titles, road signs, labels, or names.
- If the query explicitly says that quoted text is written/shown/printed on the
  frame, slide, banner, stage, sign, table, or screen, include that exact quoted
  text as an OCR term.
- Preserve exact punctuation/diacritics when practical.
- Never translate OCR terms to English.
- A word merely DISCUSSED by a presenter is not automatically visible OCR text.
  Do not invent screen text from the topic of speech.
- Never put visual descriptions such as yellow arrow, globe motif, pink border,
  mountain, road, or shirt color into OCR terms.

OTHER RULES
===========
- Never invent people, objects, places, colors, numbers, actions, relations,
  written text, or chronology.
- object_terms must be COCO-friendly nouns only.
- If unsure whether a noun is a COCO class, OMIT it from object_terms and put it
  in open_vocab_objects instead.
- Examples that are safe COCO object_terms when grounded: person, bicycle, car,
  motorcycle, bus, truck, traffic light, stop sign, bottle, cup, fork, knife,
  spoon, bowl, chair, couch, dining table, tv, laptop, cell phone, book, clock,
  scissors.
- Examples that should NOT be emitted as COCO object_terms: pan, plate, chicken,
  grape, helmet, jersey, rope, string, shallot, chili. These may belong in
  open_vocab_objects instead.
- open_vocab_objects: max 6 tangible objects physically present in the camera
  scene. Do NOT include objects that are only depicted/printed/drawn on a
  banner, slide, screen, wall, poster, or photograph.
- role_slots are only for multi-person appearance/action binding. Use Vietnamese
  color words exactly as stated. Never infer an unstated color. Max 4 roles.
- Do not merge two visually distinct people into one role merely because they
  share a torso color. When the query distinguishes them by helmet/head color,
  position, or action, emit separate role slots.
- structured_facets_en and discriminative_details should prefer counts, colors,
  unusual objects, actions, spatial relations, and named entities explicitly
  stated by the user.
"""
        try:
            raw, metrics = self._backend_instance().answer_text(
                prompt,
                max_new_tokens=760,
            )
            data = self._jsonish(raw)

            query_type = str(
                data.get("query_type", "single_event")
            ).strip().lower()
            if query_type not in {"single_event", "structured_single", "multi_event"}:
                query_type = "single_event"

            events = self._clean_events(data.get("events"))
            if query_type == "multi_event" and len(events) < 2:
                query_type = "single_event"
                events = []
            if query_type != "multi_event":
                events = []

            visual_variants = self._clean_list(
                data.get("visual_prompts_en"), max_items=3, max_chars=420
            )

            result = {
                "used": True,
                "cache_hit": False,
                "planner_version": PLANNER_VERSION,
                "query_type": query_type,
                "translation_en": self._clean_text(
                    data.get("translation_en")
                    or data.get("translated_en")
                    or data.get("translation")
                    or data.get("english_translation")
                    or data.get("translated_text"),
                    1200,
                ),
                "visual_prompts_en": visual_variants,
                "structured_facets_en": self._clean_list(
                    data.get("structured_facets_en"), max_items=8, max_chars=260
                ),
                "open_vocab_objects": self._clean_list(
                    data.get("open_vocab_objects"), max_items=6, max_chars=80
                ),
                "role_slots": [
                    {
                        "role_vi": self._clean_text(row.get("role_vi"), 180),
                        "torso_color_vi": self._clean_text(row.get("torso_color_vi"), 40),
                        "head_color_vi": self._clean_text(row.get("head_color_vi"), 40),
                        "bottom_color_vi": self._clean_text(row.get("bottom_color_vi"), 40),
                        "action_vi": self._clean_text(row.get("action_vi"), 160),
                    }
                    for row in list(data.get("role_slots") or [])
                    if isinstance(row, dict)
                ][:4],
                "events": events,
                "ocr_terms": self._clean_list(
                    data.get("ocr_terms"),
                    max_items=5,
                    max_chars=120,
                ),
                "asr_terms": self._clean_list(
                    data.get("asr_terms"),
                    max_items=5,
                    max_chars=180,
                ),
                "object_terms": self._clean_list(
                    data.get("object_terms"),
                    max_items=8,
                    max_chars=80,
                ),
                "discriminative_details": self._clean_list(
                    data.get("discriminative_details"),
                    max_items=8,
                    max_chars=180,
                ),
                "notes": self._clean_text(
                    data.get("notes"),
                    500,
                ),
                "metrics": metrics,
                "raw": str(raw or "")[:5000],
            }

            if not result["translation_en"]:
                # Do NOT discard an otherwise useful plan just because the
                # model omitted one field. The query compiler can obtain a
                # faithful EN translation from the dedicated visual-language
                # translator while preserving this plan's facets, role slots,
                # events, OCR/ASR cues, and object terms.
                result["partial"] = True
                result["reason"] = (
                    "partial planner result: missing translation_en; "
                    "compiler translation fallback required"
                )
            else:
                result["partial"] = False
                result["reason"] = ""

            self._cache[cache_key] = dict(result)
            self._save_cache()
            return result

        except Exception as exc:
            return {
                "used": False,
                "partial": False,
                "reason": (
                    f"planner failed: "
                    f"{type(exc).__name__}: {exc}"
                ),
                "translation_en": "",
                "visual_prompts_en": [],
                "structured_facets_en": [],
                "open_vocab_objects": [],
                "role_slots": [],
                "events": [],
                "ocr_terms": [],
                "asr_terms": [],
                "object_terms": [],
                "discriminative_details": [],
            }
