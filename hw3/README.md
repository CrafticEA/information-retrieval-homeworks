# ДЗ 3

Kaggle: shakirovtimur. Public nDCG@10: **0.63228**, private: **0.63619**.

Python 3.12, CPU. Запуск из папки hw3:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python solution.py --train --model_file=model.bin /path/to/data
python solution.py --model_file=model.bin --submission_file=submission.csv /path/to/data
```

Ансамбль LightGBM, XGBoost и двух MLP:

- LightGBM: XE_NDCG, 500 итераций, 63/31 лист, learning_rate=0.04, seed=42/17/123.
- XGBoost: rank:ndcg, 1150 итераций, depth=5, learning_rate=0.04, seed=42/17.
- MLP: слои 128–128–64–4, dropout=0.15, 16/26 эпох, AdamW, learning_rate=0.0005, seed=42.

Веса семейств: 0.20, 0.15, 0.15, 0.25, 0.25. Скоры нормируются внутри запроса.
Подбор параметров проводился на train с разделением по запросам.
Используются готовые признаки, их нормировки, ранги, разности и отношения.

На Linux обучение занимает около 3.5 минут и 1.9 ГиБ памяти.
Сабмишн для Kaggle получен на Windows; при обучении XGBoost на Linux скоры отличаются.
