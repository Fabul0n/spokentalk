from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


def load_any_json(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    return []


def extract_features(sample: dict[str, Any]) -> tuple[list[list[float]], list[int]]:
    words = sample.get("words", [])
    if not words:
        return [], []

    def f_num(v: Any, default: float = 0.0) -> float:
        try:
            return float(v)
        except Exception:
            return default

    xs: list[list[float]] = []
    ys: list[int] = []
    n = len(words)
    for i, w in enumerate(words):
        label = w.get("target_is_word_parasite")
        if label is None:
            continue
        start = f_num(w.get("start"))
        end = f_num(w.get("end"))
        duration = max(0.0, end - start)

        prev_end = f_num(words[i - 1].get("end")) if i > 0 else start
        next_start = f_num(words[i + 1].get("start")) if i + 1 < n else end
        pause_before = max(0.0, start - prev_end)
        pause_after = max(0.0, next_start - end)

        content = str(w.get("content", "") or "")
        lang = str(w.get("lang", "other") or "other")
        confidence = f_num(w.get("confidence"), default=0.6)
        token_len = float(len(content))
        short_token = 1.0 if 0 < token_len <= 2 else 0.0

        repeated_prev = (
            1.0
            if i > 0 and str(words[i - 1].get("content", "")).strip().lower() == content.strip().lower()
            else 0.0
        )
        repeated_next = (
            1.0
            if i + 1 < n and str(words[i + 1].get("content", "")).strip().lower() == content.strip().lower()
            else 0.0
        )

        x = [
            duration,
            pause_before,
            pause_after,
            confidence,
            1.0 - confidence,
            token_len,
            short_token,
            repeated_prev,
            repeated_next,
            1.0 if lang == "ru" else 0.0,
            1.0 if lang == "en" else 0.0,
            1.0 if lang == "mixed" else 0.0,
            1.0 if lang == "other" else 0.0,
        ]
        xs.append(x)
        ys.append(1 if bool(label) else 0)
    return xs, ys


def pick_threshold_by_fpr(y_true: np.ndarray, probs: np.ndarray, target_fpr: float) -> float:
    thresholds = np.linspace(0.05, 0.95, 181)
    best_threshold = 0.5
    best_f1 = -1.0
    for thr in thresholds:
        pred = probs >= thr
        tn = int(np.sum((pred == 0) & (y_true == 0)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        if fpr > target_fpr:
            continue
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(thr)
    return best_threshold


def main() -> None:
    parser = argparse.ArgumentParser(description="Train word-parasite classifier.")
    parser.add_argument("--dataset", required=True, help="Path to labeled .json or .jsonl dataset.")
    parser.add_argument("--output", default="models/filler_classifier.joblib", help="Output model path.")
    parser.add_argument("--target-fpr", type=float, default=0.12, help="Target FPR for threshold search.")
    parser.add_argument("--test-size", type=float, default=0.25, help="Validation split size.")
    args = parser.parse_args()

    rows = load_any_json(Path(args.dataset))
    x_all: list[list[float]] = []
    y_all: list[int] = []
    for row in rows:
        x, y = extract_features(row)
        x_all.extend(x)
        y_all.extend(y)

    if len(x_all) < 50:
        raise SystemExit("Not enough labeled words. Need at least 50 labeled tokens.")

    X = np.array(x_all, dtype=float)
    y = np.array(y_all, dtype=int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    val_probs = clf.predict_proba(X_val)[:, 1]
    threshold = pick_threshold_by_fpr(y_val, val_probs, target_fpr=args.target_fpr)
    val_pred = val_probs >= threshold

    precision = precision_score(y_val, val_pred, zero_division=0)
    recall = recall_score(y_val, val_pred, zero_division=0)
    f1 = f1_score(y_val, val_pred, zero_division=0)
    tn = int(np.sum((val_pred == 0) & (y_val == 0)))
    fp = int(np.sum((val_pred == 1) & (y_val == 0)))
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    feature_names = [
        "duration",
        "pause_before",
        "pause_after",
        "confidence",
        "uncertainty",
        "token_len",
        "short_token",
        "repeated_prev",
        "repeated_next",
        "lang_ru",
        "lang_en",
        "lang_mixed",
        "lang_other",
    ]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifier": clf,
            "feature_names": feature_names,
            "threshold": threshold,
            "metrics": {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "fpr": float(fpr),
                "target_fpr": float(args.target_fpr),
            },
        },
        out_path,
    )

    print(f"model saved: {out_path}")
    print(f"threshold={threshold:.4f} precision={precision:.4f} recall={recall:.4f} f1={f1:.4f} fpr={fpr:.4f}")


if __name__ == "__main__":
    main()
