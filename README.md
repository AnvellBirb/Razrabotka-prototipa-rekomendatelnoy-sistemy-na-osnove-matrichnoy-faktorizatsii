Python 3.10, PowerShell. Скачайте [MovieLens 10M](https://files.grouplens.org/datasets/movielens/ml-10m.zip) в `data/ml-10m.zip` без распаковки.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python train.py
.\.venv\Scripts\python -m streamlit run app.py
```

Для повторного запуска достаточно последней команды.
