# ДЗ 2

Kaggle: shakirovtimur. Public nDCG@10: **0.62241**, private: **0.62986**.

Python 3.11. Запуск из папки hw2:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python solution.py --submission_file=submission.csv /path/to/data
```

Сумма трёх скоров: символьный BM25F, TF-IDF по лучшему окну Body и близость лемм.
Параметры находятся в best_config.json и подбирались на обучающих запросах.
