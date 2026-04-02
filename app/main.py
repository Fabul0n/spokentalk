from fastapi import FastAPI, File, HTTPException, UploadFile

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
)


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
