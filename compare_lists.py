"""Сравнить число попаданий двух методов для каждого зрителя MovieLens 10M."""
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from model import top_movies
from train import SEED, load_movielens, split_ratings, user_offsets


def compare():
    ids, titles, _, users, films, ratings = load_movielens(Path("data/ml-10m.zip"))
    train, test, _, _ = split_ratings(users, len(ids), np.random.default_rng(SEED))
    with np.load("artifacts/10m/model.npz") as model:
        if not (np.array_equal(ids, model["user_ids"]) and np.array_equal(titles, model["titles"])):
            raise ValueError("Каталог или пользователи не соответствуют модели.")
        p, q, mean = model["p"], model["q"], float(model["mean"])
    counts = np.bincount(films[train], minlength=len(titles))
    popular = np.argsort(-counts, kind="stable")[:np.count_nonzero(counts)]
    positive = test[ratings[test] >= 4]
    train_offsets = user_offsets(users[train], len(ids))
    test_offsets = user_offsets(users[positive], len(ids))
    eligible = np.flatnonzero(np.diff(test_offsets))
    print("More than 10 relevant films:", (np.diff(test_offsets) > 10).sum())
    print("Relevant ratings for films absent from training:", (counts[films[positive]] == 0).sum())
    hits = np.zeros((len(eligible), 2), dtype=int)
    for start in range(0, len(eligible), 128):
        batch = eligible[start:start + 128]
        predictions = p[batch] @ q.T
        predictions[:, counts == 0] = -np.inf
        for row, (u, scores) in enumerate(zip(batch, predictions), start):
            seen = films[train[slice(*train_offsets[u:u + 2])]]
            relevant = positive[slice(*test_offsets[u:u + 2])]
            scores[seen] = -np.inf
            baseline = popular[np.isfinite(scores[popular])]
            hits[row] = [
                np.isin(top_movies(scores), films[relevant]).sum(),
                np.isin(baseline[:10], films[relevant]).sum(),
            ]
            if ids[u] in (37, 45809, 47244):
                order = np.argsort(-scores, kind="stable")
                print(f"ID {ids[u]}:", len(baseline), "candidates; cutoff:", mean + scores[order[9]])
                print("Hits (model, popularity):", hits[row], "out of", len(relevant))
                for idx in relevant:
                    i = films[idx]
                    print(titles[i], ratings[idx], mean + scores[i],
                          np.flatnonzero(order == i)[0] + 1, np.flatnonzero(baseline == i)[0] + 1)

    diff = hits[:, 0] - hits[:, 1]
    print("Model wins / ties / popularity wins:", (diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum())
    print("Both zero:", np.all(hits == 0, axis=1).sum())
    print("Recall@10 (model, popularity):", (hits / np.diff(test_offsets)[eligible, None]).mean(axis=0))


if __name__ == "__main__":
    with threadpool_limits(limits=4, user_api="blas"):
        compare()
