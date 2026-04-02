import json
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse

from app.schemas import AnalyzeResponse
from app.services.analyzer import SpeechAnalyzer
from app.settings import settings

app = FastAPI(title="Speech Analyzer API", version="0.1.0", debug=settings.debug)
analyzer = SpeechAnalyzer(
    model_size=settings.model_size,
    device=settings.device,
    compute_type=settings.compute_type,
    asr_initial_prompt=settings.asr_initial_prompt,
    pause_threshold_sec=settings.pause_threshold_sec,
    filler_quantile=settings.filler_quantile,
    filler_min_score=settings.filler_min_score,
    filler_max_ratio=settings.filler_max_ratio,
    filler_model_path=settings.filler_model_path,
    filler_model_threshold=settings.filler_model_threshold,
)
labeling_source_dir = Path(settings.labeling_source_dir)
labeling_output_dir = Path(settings.labeling_output_dir)
labeling_output_dir.mkdir(parents=True, exist_ok=True)
labeling_html = Path(__file__).parent / "web" / "labeling.html"


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse, response_model_exclude_none=True)
async def analyze_audio(file: UploadFile = File(...)) -> AnalyzeResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="File must have a filename.")

    content_type = file.content_type or ""
    if content_type and not content_type.startswith("audio/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type: {content_type}. Expected audio/*.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    events, debug_payload = analyzer.analyze(
        audio_bytes=raw_bytes,
        filename=file.filename,
        debug=settings.debug,
    )
    return AnalyzeResponse(items=events, debug=debug_payload)


def _safe_sample_path(base_dir: Path, filename: str) -> Path:
    if "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Filename must not contain path separators.")
    if not filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="Only .json files are supported.")
    return base_dir / filename


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON in {path.name}: {exc}") from exc


@app.get("/labeling", response_class=HTMLResponse)
async def labeling_page() -> str:
    if not labeling_html.exists():
        raise HTTPException(status_code=500, detail="Labeling UI template not found.")
    return labeling_html.read_text(encoding="utf-8")


@app.get("/labeling/api/samples")
async def list_labeling_samples() -> dict:
    if not labeling_source_dir.exists():
        return {"items": []}

    items: list[dict] = []
    for src_file in sorted(labeling_source_dir.glob("*.json")):
        out_file = labeling_output_dir / src_file.name
        active_file = out_file if out_file.exists() else src_file
        payload = _read_json(active_file)
        words = payload.get("words") or payload.get("debug", {}).get("words") or []
        labeled = 0
        for w in words:
            if w.get("target_is_word_parasite") is not None:
                labeled += 1
        items.append(
            {
                "filename": src_file.name,
                "word_count": len(words),
                "labeled_count": labeled,
            }
        )
    return {"items": items}


@app.get("/labeling/api/sample")
async def get_labeling_sample(filename: str = Query(...)) -> dict:
    src_file = _safe_sample_path(labeling_source_dir, filename)
    out_file = _safe_sample_path(labeling_output_dir, filename)
    if not src_file.exists() and not out_file.exists():
        raise HTTPException(status_code=404, detail=f"Sample not found: {filename}")

    active_file = out_file if out_file.exists() else src_file
    payload = _read_json(active_file)

    if "debug" in payload and "words" in payload["debug"]:
        payload = {
            "sample_id": active_file.stem,
            "source_path": str(active_file),
            "filler_threshold": payload["debug"].get("filler_threshold"),
            "filler_quantile": payload["debug"].get("filler_quantile"),
            "words": [
                {
                    "index": w.get("index"),
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "content": w.get("content"),
                    "lang": w.get("lang"),
                    "filler_score": w.get("filler_score"),
                    "predicted_is_word_parasite": w.get("is_word_parasite"),
                    "reasons": w.get("reasons", []),
                    "target_is_word_parasite": w.get("target_is_word_parasite"),
                }
                for w in payload["debug"]["words"]
            ],
        }

    return payload


@app.post("/labeling/api/sample/save")
async def save_labeling_sample(
    filename: str = Query(...),
    words: list[dict] = Body(...),
) -> dict:
    src_file = _safe_sample_path(labeling_source_dir, filename)
    out_file = _safe_sample_path(labeling_output_dir, filename)
    if not src_file.exists() and not out_file.exists():
        raise HTTPException(status_code=404, detail=f"Sample not found: {filename}")

    active_file = out_file if out_file.exists() else src_file
    payload = _read_json(active_file)
    payload["words"] = words
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"status": "ok", "saved_to": str(out_file)}
