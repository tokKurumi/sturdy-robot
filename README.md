# NYC Taxi: классификация длительных поездок

Лабораторные 1–8 реализованы единым Python-конвейером: EDA, контракты данных, DVC, MLflow, CI, FastAPI, Prometheus/Grafana, drift detection и автоматическое переобучение. Jupyter-ноутбуки не нужны: результаты сохраняются в отчёты и артефакты.

Код сервисов находится в `src/taxi_ml/`, тесты — в `tests/`, конфигурации инфраструктуры и Dockerfile — в `infra/`; `docker-compose.yml` остаётся в корне.

## Запуск стека

Требуются Docker и Docker Compose. Из корня проекта:

```bash
cp .env.example .env
docker compose up --build
```

При первом запуске `bootstrap` скачает официальный NYC TLC yellow taxi parquet за январь 2023, прочитает до 250 000 строк, проверит и очистит данные, создаст отчёты и обучит baseline. API запустится после успешного bootstrap. Нужен доступ к официальному источнику данных. Размер выборки меняется через `DATA_MAX_ROWS` в `.env`.

Dockerfile сначала копирует зависимости, затем исходники; BuildKit сохраняет pip-кэш между сборками, поэтому изменения кода не переустанавливают библиотеки. Multi-stage target `tools` добавляет DVC/pytest/Ruff только в отдельный dev-образ, не в runtime-образы.
Python-сервисы работают не от root и без Linux capabilities. `APP_UID`/`APP_GID` в `.env` должны совпадать с `id -u`/`id -g` пользователя-хозяина (по умолчанию 1000:1000). Все опубликованные порты доступны только через localhost.

| Компонент | Адрес |
|---|---|
| API / OpenAPI | http://localhost:8000 / http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| Метрики API / drift monitor | http://localhost:8000/metrics/ / http://localhost:8001/metrics |

Grafana по умолчанию: `admin` / `admin`; задайте свои значения в `.env`. Конфигурации Prometheus, datasource и dashboard монтируются read-only из `infra/`. `data/`, `artifacts/`, `reports/` и `logs/` монтируются с хоста, создаются сервисами по необходимости и целиком игнорируются Git. Состояние MLflow, Prometheus и Grafana хранится в именованных Docker volumes.

## Инференс и drift

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"trip_distance":2.4,"passenger_count":1,"pickup_hour":8,"fare_amount":12,"total_amount":16,"pickup_location_id":161,"dropoff_location_id":236}'
```

Для проверки drift отправьте не менее `DRIFT_MIN_SAMPLES` запросов со сдвинутыми признаками (например, дистанция 80, час 23, стоимость 400). Порог задаётся `DRIFT_THRESHOLD`. Монитор сформирует `reports/drift-latest.html`, опубликует PSI и alert для Prometheus/Grafana (alert rule также виден в Prometheus), затем worker автоматически запустит retraining и запишет эксперимент в MLflow.

Чтобы измерять качество на реальных результатах, передавайте `actual_duration_minutes`. Только размеченные запросы используются для online accuracy; без разметки система сигнализирует о data drift, а не утверждает о concept drift. Запросы сохраняются построчно в `logs/inference.jsonl`.

## Отчёты, DVC и тесты

- `reports/data-quality.md` объясняет найденные нарушения в сырой выборке и исход строгого Pandera-контракта для очищенной; Evidently создаёт HTML-профили обеих.
- `reports/eda.md` и графики содержат профили распределений, выбросы, корреляции и баланс классов.
- `artifacts/metrics.json` содержит ROC-AUC, F1, accuracy и RMSE; параметры, метрики и модель также логируются в MLflow.
- DVC pipeline: загрузка → подготовка/контракты → EDA → обучение. Он инициализирован в no-SCM режиме для папки без Git-репозитория. Локальный remote указан в `.dvc/config` (`.dvc-cache`); DVC хранит тяжёлые версии данных/модели, а `dvc.lock` — метаданные pipeline.

```bash
docker compose --profile tools run --build --rm --no-deps tools
docker compose --profile tools run --build --rm tools dvc repro
docker compose --profile tools run --rm tools dvc push
```

GitHub Actions на каждый push/pull request показывает отдельные jobs: `quality` (Ruff), `tests` (unit-тесты на fixture-данных) и `drift` (искусственно сдвинутый поток проходит мониторинг, создаёт запрос на переобучение и запускает реальное обучение модели с локальным MLflow). Drift job стартует после успешных quality и tests; полный NYC Taxi датасет не скачивается. Стек выключается командой `docker compose down`; `docker compose down -v` также удаляет именованные volumes MLflow, Grafana и Prometheus.
