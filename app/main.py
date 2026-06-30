import mimetypes
import logging
from urllib.parse import urlparse

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, File, HTTPException, UploadFile

from app.schemas import AnalyzeByKeyRequest, AnalyzeResponse
from app.services.analyzer import SpeechAnalyzer
from app.settings import settings

logger = logging.getLogger("uvicorn.error")
logger.setLevel(logging.INFO)

app = FastAPI(title="Speech Analyzer API", version="0.1.0", debug=settings.debug)
analyzer = SpeechAnalyzer(
    model_size=settings.model_size,
    device=settings.device,
    compute_type=settings.compute_type,
    asr_language=settings.asr_language,
    asr_initial_prompt=settings.asr_initial_prompt,
    asr_beam_size=settings.asr_beam_size,
    asr_best_of=settings.asr_best_of,
    asr_patience=settings.asr_patience,
    asr_condition_on_previous_text=settings.asr_condition_on_previous_text,
    asr_vad_filter=settings.asr_vad_filter,
    pause_threshold_sec=settings.pause_threshold_sec,
    filler_quantile=settings.filler_quantile,
    filler_min_score=settings.filler_min_score,
    filler_max_ratio=settings.filler_max_ratio,
)
b2_client = None
b2_init_error: str | None = None


def _normalize_endpoint(endpoint: str) -> str:
    value = endpoint.strip()
    if not value:
        return value
    if "://" not in value:
        value = f"https://{value}"
    parsed = urlparse(value)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"Invalid endpoint: {endpoint}")
    return value


if (
    settings.b2_key_id
    and settings.b2_application_key
    and settings.b2_bucket_name
    and settings.b2_endpoint
):
    try:
        b2_client = boto3.client(
            "s3",
            endpoint_url=_normalize_endpoint(settings.b2_endpoint),
            region_name=settings.b2_region or "us-east-1",
            aws_access_key_id=settings.b2_key_id,
            aws_secret_access_key=settings.b2_application_key,
        )
    except Exception as exc:  # Avoid failing app startup on B2 misconfig
        b2_client = None
        b2_init_error = str(exc)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


def _run_analysis(file_name: str, raw_bytes: bytes) -> AnalyzeResponse:
    events, debug_payload = analyzer.analyze(
        audio_bytes=raw_bytes,
        filename=file_name,
        debug=settings.debug,
    )
    return AnalyzeResponse(items=events, debug=debug_payload if settings.debug else None)


@app.post("/analyze_test", response_model=AnalyzeResponse, response_model_exclude_none=True)
async def analyze_audio_test(file: UploadFile = File(...)) -> AnalyzeResponse:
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

    return _run_analysis(file_name=file.filename, raw_bytes=raw_bytes)


@app.post("/analyze", response_model=AnalyzeResponse, response_model_exclude_none=True)
async def analyze_audio_by_key(payload: AnalyzeByKeyRequest) -> AnalyzeResponse:
    if not b2_client or not settings.b2_bucket_name:
        raise HTTPException(
            status_code=500,
            detail=(
                "B2 is not configured. Set B2_REGION, B2_KEY_ID, B2_APPLICATION_KEY, "
                f"B2_BUCKET_NAME, B2_ENDPOINT. {f'Init error: {b2_init_error}' if b2_init_error else ''}"
            ).strip(),
        )

    file_key = payload.file_key.strip()
    if not file_key:
        raise HTTPException(status_code=400, detail="file_key must not be empty.")
    logger.info("analyze request received: file_key=%s", file_key)

    try:
        obj = b2_client.get_object(Bucket=settings.b2_bucket_name, Key=file_key)
        raw_bytes = obj["Body"].read()
        logger.info(
            "B2 file fetched: key=%s bytes=%s content_type=%s e_tag=%s",
            file_key,
            len(raw_bytes),
            obj.get("ContentType"),
            obj.get("ETag"),
        )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        logger.exception("B2 get_object failed: key=%s code=%s", file_key, code)
        if code in {"NoSuchKey", "404", "NotFound"}:
            raise HTTPException(status_code=404, detail=f"File not found in B2: {file_key}") from exc
        raise HTTPException(status_code=502, detail=f"B2 get_object failed: {code or 'unknown'}") from exc
    except (BotoCoreError, Exception) as exc:
        logger.exception("B2 read failed: key=%s", file_key)
        raise HTTPException(status_code=502, detail=f"B2 read failed: {exc}") from exc

    if not raw_bytes:
        logger.warning("B2 file is empty: key=%s", file_key)
        raise HTTPException(status_code=400, detail=f"B2 file is empty: {file_key}")

    guessed_name = file_key.split("/")[-1] or file_key
    if "." not in guessed_name:
        guessed_type, _ = mimetypes.guess_type(guessed_name)
        if guessed_type and guessed_type.startswith("audio/"):
            ext = mimetypes.guess_extension(guessed_type) or ".wav"
            guessed_name = f"{guessed_name}{ext}"
        else:
            guessed_name = f"{guessed_name}.wav"

    return _run_analysis(file_name=guessed_name, raw_bytes=raw_bytes)
