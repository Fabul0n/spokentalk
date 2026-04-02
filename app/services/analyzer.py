from __future__ import annotations

import statistics
import tempfile
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

from app.schemas import AnalyzeDebug, AnalyzeItem, DebugWordScore, ItemType, WordLanguage
from app.services.text_utils import detect_token_language, normalize_text


class SpeechAnalyzer:
    def __init__(
        self,
        model_size: str,
        device: str,
        compute_type: str,
        asr_initial_prompt: str,
        pause_threshold_sec: float,
        filler_quantile: float,
        filler_min_score: float,
        filler_max_ratio: float,
    ) -> None:
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.asr_initial_prompt = asr_initial_prompt
        self.pause_threshold_sec = pause_threshold_sec
        self.filler_quantile = filler_quantile
        self.filler_min_score = filler_min_score
        self.filler_max_ratio = filler_max_ratio

    def analyze(
        self,
        audio_bytes: bytes,
        filename: str,
        debug: bool = False,
    ) -> tuple[list[AnalyzeItem], AnalyzeDebug | None]:
        suffix = Path(filename).suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as temp:
            temp.write(audio_bytes)
            temp.flush()
            segments, _ = self.model.transcribe(
                temp.name,
                language=None,
                word_timestamps=True,
                vad_filter=True,
                initial_prompt=self.asr_initial_prompt,
            )

            words = self._extract_words(segments)
            return self._build_events(words, debug=debug)

    def _extract_words(self, segments: Any) -> list[dict[str, Any]]:
        words: list[dict[str, Any]] = []
        for segment in segments:
            for w in segment.words or []:
                if w.start is None or w.end is None:
                    continue
                text = (w.word or "").strip()
                if not text:
                    continue
                words.append(
                    {
                        "start": float(w.start),
                        "end": float(w.end),
                        "raw": text,
                        "normalized": normalize_text(text),
                        "lang": detect_token_language(text),
                        "confidence": float(getattr(w, "probability", 0.6) or 0.6),
                    }
                )
        return words

    def _span_language(self, words: list[dict[str, Any]], start: int, end: int) -> WordLanguage:
        langs = {words[idx]["lang"] for idx in range(start, end + 1)}
        if len(langs) == 1:
            return WordLanguage(next(iter(langs)))
        if "ru" in langs and "en" in langs:
            return WordLanguage.mixed
        if "ru" in langs:
            return WordLanguage.ru
        if "en" in langs:
            return WordLanguage.en
        if "mixed" in langs:
            return WordLanguage.mixed
        return WordLanguage.other

    def _positive_zscore(self, value: float, baseline: list[float]) -> float:
        if not baseline:
            return 0.0
        mean = statistics.fmean(baseline)
        stdev = statistics.pstdev(baseline)
        if stdev <= 1e-6:
            return 0.0
        return max(0.0, (value - mean) / stdev)

    def _quantile(self, values: list[float], quantile: float) -> float:
        if not values:
            return 0.0
        sorted_values = sorted(values)
        idx = int((len(sorted_values) - 1) * quantile)
        return sorted_values[idx]

    def _detect_word_parasite_mask(
        self, words: list[dict[str, Any]]
    ) -> tuple[list[bool], list[float], float, list[list[str]]]:
        n = len(words)
        if n == 0:
            return [], [], self.filler_min_score, []

        durations = [max(0.0, w["end"] - w["start"]) for w in words]
        pause_befores = [
            max(0.0, words[i]["start"] - words[i - 1]["end"]) if i > 0 else 0.0
            for i in range(n)
        ]
        pause_afters = [
            max(0.0, words[i + 1]["start"] - words[i]["end"]) if i + 1 < n else 0.0
            for i in range(n)
        ]
        uncertainties = [max(0.0, 1.0 - w["confidence"]) for w in words]
        lengths = [len(w["normalized"]) for w in words]

        scores: list[float] = []
        reasons_per_word: list[list[str]] = []
        for i in range(n):
            repeated_prev = 1.0 if i > 0 and words[i]["normalized"] == words[i - 1]["normalized"] else 0.0
            repeated_next = (
                1.0 if i + 1 < n and words[i]["normalized"] == words[i + 1]["normalized"] else 0.0
            )
            pause_score = self._positive_zscore(pause_befores[i], pause_befores)
            pause_after_score = self._positive_zscore(pause_afters[i], pause_afters)
            duration_score = self._positive_zscore(durations[i], durations)
            uncertain_score = self._positive_zscore(uncertainties[i], uncertainties)
            short_token = 1.0 if 0 < lengths[i] <= 2 else 0.0
            hesitation_context = (
                1.0
                if short_token > 0 and (pause_befores[i] > 0.25 or pause_afters[i] > 0.25)
                else 0.0
            )

            reasons: list[str] = []
            if repeated_prev > 0 or repeated_next > 0:
                reasons.append("repeated-token")
            if pause_score >= 1.0:
                reasons.append("long-pause-before")
            if pause_after_score >= 1.0:
                reasons.append("long-pause-after")
            if duration_score >= 1.0:
                reasons.append("long-token-duration")
            if uncertain_score >= 1.0:
                reasons.append("low-asr-confidence")
            if short_token > 0:
                reasons.append("short-token")
            if hesitation_context > 0:
                reasons.append("hesitation-context")

            score = (
                0.28 * repeated_prev
                + 0.14 * repeated_next
                + 0.20 * pause_score
                + 0.12 * pause_after_score
                + 0.14 * duration_score
                + 0.10 * uncertain_score
                + 0.07 * short_token
                + 0.10 * hesitation_context
            )
            scores.append(score)
            reasons_per_word.append(reasons)

        dynamic_threshold = max(
            self.filler_min_score,
            self._quantile(scores, self.filler_quantile),
        )
        mask = [score >= dynamic_threshold for score in scores]

        # Avoid over-predicting fillers on clean speech.
        max_filler_count = max(1, int(self.filler_max_ratio * n))
        if sum(mask) > max_filler_count:
            ranked = sorted(range(n), key=lambda idx: scores[idx], reverse=True)
            allowed = set(ranked[:max_filler_count])
            mask = [idx in allowed and mask[idx] for idx in range(n)]

        return mask, scores, dynamic_threshold, reasons_per_word

    def _mask_to_spans(self, mask: list[bool], words: list[dict[str, Any]]) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        i = 0
        while i < len(mask):
            if not mask[i]:
                i += 1
                continue
            start = i
            end = i
            while end + 1 < len(mask):
                if not mask[end + 1]:
                    break
                if words[end + 1]["start"] - words[end]["end"] > 0.35:
                    break
                end += 1
            spans.append((start, end))
            i = end + 1
        return spans

    def _build_events(
        self, words: list[dict[str, Any]], debug: bool = False
    ) -> tuple[list[AnalyzeItem], AnalyzeDebug | None]:
        if not words:
            return [], None

        events: list[AnalyzeItem] = []
        filler_mask, filler_scores, dynamic_threshold, reasons_per_word = self._detect_word_parasite_mask(words)
        filler_spans = self._mask_to_spans(filler_mask, words)
        span_starts = {start: end for start, end in filler_spans}
        i = 0
        n = len(words)

        while i < n:
            current = words[i]
            if i > 0:
                prev = words[i - 1]
                gap = current["start"] - prev["end"]
                if gap >= self.pause_threshold_sec:
                    events.append(
                        AnalyzeItem(
                            start=round(prev["end"], 3),
                            end=round(current["start"], 3),
                            type=ItemType.long_pause,
                        )
                    )

            if i in span_starts:
                end = span_starts[i]
                content = " ".join(words[idx]["raw"] for idx in range(i, end + 1)).strip()
                events.append(
                    AnalyzeItem(
                        start=round(words[i]["start"], 3),
                        end=round(words[end]["end"], 3),
                        type=ItemType.word_parasite,
                        content=content,
                        lang=self._span_language(words, i, end),
                    )
                )
                i = end + 1
                continue

            events.append(
                AnalyzeItem(
                    start=round(current["start"], 3),
                    end=round(current["end"], 3),
                    type=ItemType.word,
                    content=current["raw"],
                    lang=WordLanguage(current["lang"]),
                )
            )
            i += 1

        debug_payload: AnalyzeDebug | None = None
        if debug:
            debug_words: list[DebugWordScore] = []
            for idx, word in enumerate(words):
                debug_words.append(
                    DebugWordScore(
                        index=idx,
                        start=round(word["start"], 3),
                        end=round(word["end"], 3),
                        content=word["raw"],
                        lang=WordLanguage(word["lang"]),
                        confidence=round(word["confidence"], 4),
                        filler_score=round(filler_scores[idx], 4),
                        is_word_parasite=filler_mask[idx],
                        reasons=reasons_per_word[idx],
                    )
                )
            debug_payload = AnalyzeDebug(
                filler_threshold=round(dynamic_threshold, 4),
                filler_quantile=self.filler_quantile,
                words=debug_words,
            )

        return events, debug_payload
