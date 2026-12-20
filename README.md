# Ранжирование объявлений Авито

Для запуска нужны Python 3.12 и uv. На Windows можно использовать WSL.

В корне проекта нужно создать папку `data` и положить в неё четыре файла из задания.

```text
data/
    train.csv.gz
    test.csv.gz
    sample_submission.csv
    pack_submission.py
```

Распаковывать `.gz` не нужно. При первом запуске нужен доступ к Hugging Face для скачивания весов.

Обучение и прогноз запускаются из корня проекта.

```bash
uv sync --locked --no-dev
uv run --locked --no-dev python -m scripts.run_hybrid pack --model spread --download
```

В конце скрипт выведет путь к папке с результатом. В `submission.csv` будут все прогнозы, а в `submission-top10.txt` ответ для Stepik.
