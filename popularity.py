"""Контрольный подсчёт для раздела 3.2 отчёта. Обучать модель не требуется."""
from pathlib import Path

import numpy as np

from train import SEED, load_movielens, split_ratings


if __name__ == "__main__":
    ids, titles, _, users, films, ratings = load_movielens(Path("data/ml-10m.zip"))
    train, test, _, _ = split_ratings(users, len(ids), np.random.default_rng(SEED))
    counts = np.bincount(films[train], minlength=len(titles))
    top = np.argsort(-counts, kind="stable")[:10]
    positive = test[ratings[test] >= 4]
    likes = np.bincount(films[positive], minlength=len(titles))
    for film in top:
        print(f"{titles[film]}: train={counts[film]}, test >= 4: {likes[film]}")
    print(f"Total: {likes[top].sum()} / {len(positive)} = {likes[top].sum()/len(positive):.2%}")
