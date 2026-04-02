# Speech Analyzer API (MVP)

MVP сервис анализа речи на базе FastAPI + faster-whisper.

## Что делает

- распознает слова с таймкодами (`word`)
- определяет длинные паузы между словами (`long-pause`)
- помечает слова/фразы-паразиты (`word-parasite`) без словарей

`bad-intonation` в этом MVP отключен.

## API

### `POST /analyze`

Принимает аудиофайл как multipart-поле `file`.

Пример ответа:

```json
{
  "items": [
    { "start": 0.22, "end": 0.48, "type": "word", "content": "Привет", "lang": "ru" },
    { "start": 0.48, "end": 1.31, "type": "long-pause" },
    { "start": 1.31, "end": 1.66, "type": "word", "content": "startup", "lang": "en" }
  ]
}
```

При `APP_DEBUG=true` в ответ добавляется поле `debug` с внутренней диагностикой детектора `word-parasite`:

- итоговый порог `filler_threshold`
- список слов с `filler_score`
- флаг `is_word_parasite`
- причины срабатывания (`reasons`)

## Локальный запуск

```bash
poetry install
poetry run uvicorn app.main:app --reload
```

## Docker

```bash
docker compose up --build
```

Сервис будет доступен на `http://localhost:8000`, Swagger: `http://localhost:8000/docs`.

### Веб-разметка

Откройте `http://localhost:8000/labeling` для ручной разметки `target_is_word_parasite`.
UI читает сэмплы из `APP_LABELING_SOURCE_DIR` и сохраняет результат в `APP_LABELING_OUTPUT_DIR`.

### Запуск на GPU (RTX 4080)

Текущая конфигурация уже настроена на GPU:

- `APP_DEVICE=cuda`
- `APP_COMPUTE_TYPE=float16`
- в `docker-compose.yml` включен `gpus: all`

Перед запуском убедитесь, что установлен NVIDIA Container Toolkit.

Проверка доступа к GPU в контейнере:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-runtime-ubuntu22.04 nvidia-smi
```

Если команда выше работает, запускайте API обычной командой:

```bash
docker compose up --build
```

## Как находится `word-parasite`

Сервис не использует фиксированный словарь.
Вместо этого применяется адаптивный детектор дисфлюентности, который для каждого слова считает признаки:

- пауза перед словом
- пауза после слова
- длительность слова
- неуверенность ASR (низкая confidence)
- повторы соседних слов
- сверхкороткие токены

Дальше считается итоговый скор и автоматически выбирается порог внутри текущей записи.
Это позволяет находить слова-паразиты даже если их нет в заранее заданном списке.

### ML-детектор и fallback

- Если есть файл модели `APP_FILLER_MODEL_PATH`, используется обучаемый классификатор.
- Если файла модели нет, API автоматически откатывается на rule-based детектор.
- Для ML порог берется из модели или переопределяется `APP_FILLER_MODEL_THRESHOLD`.

## Русский приоритет и английские слова

- ASR работает в мультиязычном режиме с русским `initial_prompt`, чтобы русский оставался приоритетным.
- Для каждого `word` и `word-parasite` в ответ добавляется `lang`: `ru`, `en`, `mixed` или `other`.
- `long-pause` не содержит `content` и `lang`.

## Настройки через env

- `APP_DEBUG` (`false` по умолчанию; при `true` добавляет блок `debug` в `/analyze`)
- `APP_MODEL_SIZE` (по умолчанию `small`)
- `APP_DEVICE` (`cuda` по умолчанию, можно `cpu`)
- `APP_COMPUTE_TYPE` (`float16` по умолчанию, для CPU можно `int8`)
- `APP_ASR_INITIAL_PROMPT` (русский prompt с поддержкой английских слов)
- `APP_PAUSE_THRESHOLD_SEC` (по умолчанию `0.7`)
- `APP_FILLER_QUANTILE` (по умолчанию `0.8`; ниже -> агрессивнее выделение паразитов)
- `APP_FILLER_MIN_SCORE` (по умолчанию `0.65`; ниже -> агрессивнее выделение паразитов)
- `APP_FILLER_MAX_RATIO` (по умолчанию `0.3`; максимум доли слов с меткой `word-parasite`)
- `APP_FILLER_MODEL_PATH` (по умолчанию `models/filler_classifier.joblib`)
- `APP_FILLER_MODEL_THRESHOLD` (опционально `0..1`; ручной порог для ML)
- `APP_LABELING_SOURCE_DIR` (по умолчанию `data/raw_analyze_responses`)
- `APP_LABELING_OUTPUT_DIR` (по умолчанию `data/labeled_responses`)

## Grid search для снижения FPR

Если `word-parasite` дает высокий FPR, подберите пороги на размеченной валидации:

1) Сначала сделайте шаблон датасета из сохраненных ответов `/analyze` (c `APP_DEBUG=true`):

```bash
poetry run python scripts/build_filler_labeling_dataset.py \
  --inputs data/raw_analyze_responses \
  --output data/filler_val.jsonl
```

2) В `data/filler_val.jsonl` проставьте вручную `target_is_word_parasite: true/false` для слов.

3) Запустите подбор:

```bash
poetry run python scripts/grid_search_filler_params.py --dataset data/filler_val.json
```

Поддерживаются оба формата: `.json` и `.jsonl`.

Пример `.jsonl` (одна запись на строку):

```json
{"words":[{"filler_score":0.91,"target_is_word_parasite":true},{"filler_score":0.22,"target_is_word_parasite":false}]}
```

Пример `.json` (одна запись):

```json
{"sample_id":"response1","words":[{"filler_score":0.91,"target_is_word_parasite":true},{"filler_score":0.22,"target_is_word_parasite":false}]}
```

Опционально можно предзаполнить `target_is_word_parasite` модельными метками:

```bash
poetry run python scripts/build_filler_labeling_dataset.py \
  --inputs data/raw_analyze_responses \
  --output data/filler_val_prefilled.jsonl \
  --prefill-model-labels
```

Скрипт выводит топ комбинаций и готовые env-переменные:

- `APP_FILLER_QUANTILE`
- `APP_FILLER_MIN_SCORE`
- `APP_FILLER_MAX_RATIO`

## Обучение ML-детектора

```bash
poetry run python scripts/train_filler_classifier.py \
  --dataset data/filler_val.json \
  --output models/filler_classifier.joblib \
  --target-fpr 0.12
```

Скрипт обучает классификатор и автоматически подбирает порог под целевой FPR.

## Полезные команды Poetry

```bash
poetry run uvicorn app.main:app --host 0.0.0.0 --port 8000
poetry run python -m compileall app
```
