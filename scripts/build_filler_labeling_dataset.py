from __future__ import annotations

import argparse
import json
from pathlib import Path


def collect_json_files(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_file() and p.suffix.lower() == ".json":
            files.append(p)
            continue
        if p.is_dir():
            files.extend(sorted(p.rglob("*.json")))
            continue
        print(f"skip: {item} (not a .json file or directory)")
    return files


def convert_response(
    source: Path,
    data: dict,
    prefill_model_labels: bool,
) -> dict | None:
    debug = data.get("debug")
    if not debug or "words" not in debug:
        return None

    words = []
    for word in debug.get("words", []):
        predicted = bool(word.get("is_word_parasite", False))
        words.append(
            {
                "index": word.get("index"),
                "start": word.get("start"),
                "end": word.get("end"),
                "content": word.get("content"),
                "lang": word.get("lang"),
                "filler_score": word.get("filler_score"),
                "predicted_is_word_parasite": predicted,
                "reasons": word.get("reasons", []),
                "target_is_word_parasite": predicted if prefill_model_labels else None,
            }
        )

    return {
        "sample_id": source.stem,
        "source_path": str(source),
        "filler_threshold": debug.get("filler_threshold"),
        "filler_quantile": debug.get("filler_quantile"),
        "words": words,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build JSONL template for filler-word manual labeling.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more JSON files or directories with saved /analyze responses.",
    )
    parser.add_argument("--output", required=True, help="Path to output JSONL.")
    parser.add_argument(
        "--prefill-model-labels",
        action="store_true",
        help="Prefill target labels with model predictions instead of null.",
    )
    args = parser.parse_args()

    json_files = collect_json_files(args.inputs)
    if not json_files:
        raise SystemExit("No input JSON files found.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    written = 0
    with output_path.open("w", encoding="utf-8") as out:
        for file_path in json_files:
            total += 1
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"skip {file_path}: invalid json ({exc})")
                continue

            row = convert_response(
                source=file_path,
                data=data,
                prefill_model_labels=args.prefill_model_labels,
            )
            if row is None:
                print(f"skip {file_path}: no debug.words in response")
                continue

            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    print(f"done: wrote {written} samples to {output_path} (from {total} files)")


if __name__ == "__main__":
    main()
