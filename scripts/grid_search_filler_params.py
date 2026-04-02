from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Metrics:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p = self.precision
        r = self.recall
        denom = p + r
        return 2 * p * r / denom if denom else 0.0

    @property
    def fpr(self) -> float:
        denom = self.fp + self.tn
        return self.fp / denom if denom else 0.0


def parse_range(value: str) -> list[float]:
    start, stop, step = value.split(":")
    start_f = float(start)
    stop_f = float(stop)
    step_f = float(step)
    out: list[float] = []
    cur = start_f
    while cur <= stop_f + 1e-9:
        out.append(round(cur, 6))
        cur += step_f
    return out


def quantile(values: list[float], q: float) -> float:
    sorted_values = sorted(values)
    idx = int((len(sorted_values) - 1) * q)
    return sorted_values[idx]


def apply_predictions(
    scores: list[float],
    q: float,
    min_score: float,
    max_ratio: float,
) -> list[bool]:
    if not scores:
        return []

    threshold = max(min_score, quantile(scores, q))
    mask = [score >= threshold for score in scores]

    max_count = max(1, int(max_ratio * len(scores)))
    selected_count = sum(mask)
    if selected_count <= max_count:
        return mask

    ranked = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
    allowed = set(ranked[:max_count])
    return [idx in allowed and mask[idx] for idx in range(len(scores))]


def load_dataset(path: Path) -> list[tuple[list[float], list[bool]]]:
    def to_sample(obj: dict, line_ref: str) -> tuple[list[float], list[bool]] | None:
        words = obj.get("words", [])
        scores: list[float] = []
        labels: list[bool] = []
        for w in words:
            score = w.get("filler_score")
            label = w.get("target_is_word_parasite")
            if score is None or label is None:
                continue
            scores.append(float(score))
            labels.append(bool(label))
        if scores:
            return (scores, labels)
        print(f"skip {line_ref}: no valid labeled words")
        return None

    samples: list[tuple[list[float], list[bool]]] = []
    suffix = path.suffix.lower()

    if suffix == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(
                f"Invalid JSON in {path}: {exc.msg} at line {exc.lineno}, column {exc.colno}"
            ) from exc

        if isinstance(payload, dict):
            sample = to_sample(payload, f"{path}")
            if sample:
                samples.append(sample)
            return samples

        if isinstance(payload, list):
            for idx, item in enumerate(payload, start=1):
                if not isinstance(item, dict):
                    print(f"skip {path}[{idx}]: entry is not object")
                    continue
                sample = to_sample(item, f"{path}[{idx}]")
                if sample:
                    samples.append(sample)
            return samples

        raise SystemExit(f"Unsupported JSON structure in {path}. Expected object or array.")

    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(
                    f"Invalid JSONL in {path} at line {line_idx}: {exc.msg} "
                    f"(column {exc.colno})"
                ) from exc
            if not isinstance(obj, dict):
                print(f"skip line {line_idx}: not an object")
                continue
            sample = to_sample(obj, f"line {line_idx}")
            if sample:
                samples.append(sample)
    return samples


def evaluate(
    samples: list[tuple[list[float], list[bool]]],
    q: float,
    min_score: float,
    max_ratio: float,
) -> Metrics:
    metrics = Metrics()
    for scores, labels in samples:
        preds = apply_predictions(scores, q=q, min_score=min_score, max_ratio=max_ratio)
        for pred, label in zip(preds, labels, strict=False):
            if pred and label:
                metrics.tp += 1
            elif pred and not label:
                metrics.fp += 1
            elif (not pred) and label:
                metrics.fn += 1
            else:
                metrics.tn += 1
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid search for filler detector thresholds.")
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to labeled dataset (.json or .jsonl).",
    )
    parser.add_argument("--quantiles", default="0.55:0.95:0.02", help="Range start:stop:step")
    parser.add_argument("--min-scores", default="0.2:1.2:0.02", help="Range start:stop:step")
    parser.add_argument("--max-ratios", default="0.15:0.5:0.05", help="Range start:stop:step")
    parser.add_argument("--min-recall", type=float, default=0.55, help="Recall floor for filtering.")
    parser.add_argument("--top-k", type=int, default=10, help="Number of best results to print.")
    args = parser.parse_args()

    samples = load_dataset(Path(args.dataset))
    if not samples:
        raise SystemExit("No labeled samples found in dataset.")

    quantiles = parse_range(args.quantiles)
    min_scores = parse_range(args.min_scores)
    max_ratios = parse_range(args.max_ratios)

    all_results: list[tuple[float, float, float, Metrics]] = []
    for q in quantiles:
        for min_score in min_scores:
            for max_ratio in max_ratios:
                metrics = evaluate(samples, q=q, min_score=min_score, max_ratio=max_ratio)
                all_results.append((q, min_score, max_ratio, metrics))

    filtered = [row for row in all_results if row[3].recall >= args.min_recall]
    if not filtered:
        filtered = all_results

    filtered.sort(
        key=lambda row: (
            row[3].f1,
            -row[3].fpr,
            row[3].precision,
        ),
        reverse=True,
    )

    print("Top parameter sets:")
    for q, min_score, max_ratio, metrics in filtered[: args.top_k]:
        print(
            f"q={q:.3f} min_score={min_score:.3f} max_ratio={max_ratio:.3f} "
            f"f1={metrics.f1:.4f} precision={metrics.precision:.4f} "
            f"recall={metrics.recall:.4f} fpr={metrics.fpr:.4f}"
        )

    best_q, best_min_score, best_max_ratio, best_metrics = filtered[0]
    print("\nRecommended env:")
    print(f"APP_FILLER_QUANTILE={best_q:.3f}")
    print(f"APP_FILLER_MIN_SCORE={best_min_score:.3f}")
    print(f"APP_FILLER_MAX_RATIO={best_max_ratio:.3f}")
    print(
        "best_metrics: "
        f"f1={best_metrics.f1:.4f} precision={best_metrics.precision:.4f} "
        f"recall={best_metrics.recall:.4f} fpr={best_metrics.fpr:.4f}"
    )


if __name__ == "__main__":
    main()
