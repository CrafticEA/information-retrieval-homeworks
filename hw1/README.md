# ДЗ 1

Kaggle: shakirovtimur. Public F1: **1.0**.

Python 3.12. Запуск из папки hw1:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python solution.py --build_index --index_dir=index /path/to/data
python solution.py --submission_file=submission.csv --index_dir=index /path/to/data
```

Индекс по Title и Body. Словарь хранится в SQLite, списки документов сжаты Variable Byte.
Для поиска используется пересечение списков слов запроса.
