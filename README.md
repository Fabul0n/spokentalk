# Speech Analyzer API

Чистый FastAPI-бэкенд для анализа речи.

## Что делает

- возвращает слова с таймкодами (`word`)
- возвращает длинные паузы (`long-pause`)
- отмечает слова/фразы-паразиты (`word-parasite`)
- для `word`/`word-parasite` возвращает `lang: ru|en|mixed|other`

## API

### `POST /analyze_test`

Принимает аудиофайл (`multipart/form-data`, поле `file`) и возвращает:

```json
{
  "items": [
    { "start": "00:00:00:0220", "end": "00:00:00:0480", "type": "word", "content": "Привет", "lang": "ru" },
    { "start": "00:00:00:0480", "end": "00:00:01:0310", "type": "long-pause" },
    { "start": "00:00:01:0310", "end": "00:00:01:0660", "type": "word-parasite", "content": "ну", "lang": "ru" }
  ]
}
```

### `POST /analyze`

Принимает JSON:

```json
{
  "file_key": "path/in/bucket/audio_001.wav"
}
```

Сервис скачивает файл из Backblaze B2 (S3-compatible) и возвращает тот же формат ответа, что и `analyze_test`.

Если `APP_DEBUG=true`, в ответ дополнительно включается блок `debug`:

- `filler_threshold`
- `filler_quantile`
- `words[]` с `confidence`, `filler_score`, `is_word_parasite`, `reasons`

## Запуск

Локально:

```bash
poetry install
poetry run uvicorn app.main:app --reload
```

Docker:

```bash
docker compose up --build
```

Для длинных запросов в Docker выставлен очень большой keep-alive timeout (`UVICORN_TIMEOUT_KEEP_ALIVE=86400`).

Swagger: `http://127.0.0.1:8000/docs`

## Переменные окружения

- `APP_DEBUG` (`false` по умолчанию)
- `APP_MODEL_SIZE` (`small` по умолчанию)
- `APP_DEVICE` (`cuda` или `cpu`)
- `APP_COMPUTE_TYPE` (`float16` для GPU, `int8` для CPU)
- `APP_ASR_LANGUAGE` (`null` по умолчанию; поставьте `ru` для ускорения на русском)
- `APP_ASR_INITIAL_PROMPT`
- `APP_ASR_BEAM_SIZE` (по умолчанию `1`, меньше = быстрее)
- `APP_ASR_BEST_OF` (по умолчанию `1`, меньше = быстрее)
- `APP_ASR_PATIENCE` (по умолчанию `1.0`)
- `APP_ASR_CONDITION_ON_PREVIOUS_TEXT` (по умолчанию `false`, обычно ускоряет)
- `APP_ASR_VAD_FILTER` (по умолчанию `true`; `false` может быть быстрее)
- `APP_PAUSE_THRESHOLD_SEC` (по умолчанию `0.7`)
- `APP_FILLER_QUANTILE` (по умолчанию `0.8`)
- `APP_FILLER_MIN_SCORE` (по умолчанию `0.65`)
- `APP_FILLER_MAX_RATIO` (по умолчанию `0.3`)
- `B2_REGION`
- `B2_KEY_ID`
- `B2_APPLICATION_KEY`
- `B2_BUCKET_NAME`
- `B2_ENDPOINT`
- `UVICORN_TIMEOUT_KEEP_ALIVE` (по умолчанию `86400`)

Примечание: полностью "бесконечного" HTTP timeout в Uvicorn нет. Если у вас перед API стоит Nginx/Traefik/Ingress/Cloudflare, их timeout тоже нужно увеличить отдельно.

## Как ускорить без апгрейда железа

Для быстрого режима попробуйте:

- `APP_MODEL_SIZE=base`
- `APP_ASR_LANGUAGE=ru`
- `APP_ASR_BEAM_SIZE=1`
- `APP_ASR_BEST_OF=1`
- `APP_ASR_CONDITION_ON_PREVIOUS_TEXT=false`
