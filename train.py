import argparse
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import recall_at_k, sgd_epoch, top_movies


SEED = 42
FACTORS = 24
RATE = 0.02
REG = 0.04


def load_movielens(path):
    with ZipFile(path) as archive:
        files = {Path(name).name: name for name in archive.namelist()}
        text = archive.read(files["movies.dat"])
        try:
            text = text.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = text.decode("latin-1")
        catalog = [line.split("::", 2) for line in text.splitlines() if line]
        catalog.sort(key=lambda movie: int(movie[0]))
        movie_ids = np.array([int(movie[0]) for movie in catalog], dtype=np.int32)
        titles = np.array([movie[1] for movie in catalog])
        genres = np.array([movie[2].replace("|", ", ") for movie in catalog])
        with archive.open(files["ratings.dat"]) as file:
            ratings = pd.read_csv(
                file, sep=":", header=None, usecols=[0, 2, 4], encoding="ascii",
                dtype={0: np.int32, 2: np.int32, 4: np.float32},
            )

    user_ids = np.unique(ratings[0])
    users = np.searchsorted(user_ids, ratings[0]).astype(np.int32)
    movie_rows = ratings[2].to_numpy()
    movies = np.searchsorted(movie_ids, movie_rows).astype(np.int32)
    values = ratings[4].to_numpy()
    if np.any(movies >= movie_ids.size) or not np.array_equal(movie_ids[movies], movie_rows):
        raise ValueError("В оценках есть фильмы, которых нет в каталоге.")
    if not np.all((values >= 0.5) & (values <= 5)):
        raise ValueError("Оценки должны быть от 0,5 до 5.")
    return user_ids, titles, genres, users, movies, values


def user_offsets(users, total_users):
    return np.r_[0, np.cumsum(np.bincount(users, minlength=total_users))]


def split_ratings(users, total_users, rng):
    """Перемешать оценки внутри каждого пользователя и отложить около 20%."""
    order = rng.permutation(users.size)
    order = order[np.argsort(users[order], kind="stable")]
    counts = np.bincount(users, minlength=total_users)
    offsets = user_offsets(users, total_users)
    test_counts = np.where(counts > 1, np.maximum(1, counts // 5), 0)
    test_limits = np.repeat(offsets[:-1] + test_counts, counts)
    is_test = np.arange(users.size) < test_limits
    return order[~is_test], order[is_test], order, offsets


def evaluate(p, q, mean, train_data, test_data, popular):
    train_users, train_movies, _ = train_data
    test_users, test_movies, test_values = test_data
    train_offsets = user_offsets(train_users, len(p))
    relevant = test_values >= 4
    relevant_movies = test_movies[relevant]
    relevant_offsets = user_offsets(test_users[relevant], len(p))
    eligible_users = np.flatnonzero(np.diff(relevant_offsets))
    unavailable = np.ones(len(q), dtype=bool)
    unavailable[popular] = False

    squared_error = 0.0
    for start in range(0, len(test_values), 100_000):
        batch = slice(start, start + 100_000)
        predictions = mean + np.sum(p[test_users[batch]] * q[test_movies[batch]], axis=1)
        squared_error += np.square(test_values[batch] - predictions.clip(0.5, 5)).sum(
            dtype=np.float64
        )

    model_recall = popularity_recall = 0.0
    for start in range(0, eligible_users.size, 128):
        batch = eligible_users[start:start + 128]
        predictions = p[batch] @ q.T
        predictions[:, unavailable] = -np.inf
        for user, scores in zip(batch, predictions):
            seen = train_movies[train_offsets[user]:train_offsets[user + 1]]
            relevant_for_user = relevant_movies[relevant_offsets[user]:relevant_offsets[user + 1]]
            scores[seen] = -np.inf
            model_recall += recall_at_k(top_movies(scores), relevant_for_user)
            baseline = popular[np.isfinite(scores[popular])][:10]
            popularity_recall += recall_at_k(baseline, relevant_for_user)

    return {
        "rmse_model": float(np.sqrt(squared_error / len(test_values))),
        "rmse_mean": float(np.sqrt(np.mean(np.square(test_values - mean), dtype=np.float64))),
        "recall_model": float(model_recall / eligible_users.size) if eligible_users.size else None,
        "recall_popular": float(popularity_recall / eligible_users.size) if eligible_users.size else None,
        "recall_users": int(eligible_users.size),
        "recall_skipped_users": int(len(p) - eligible_users.size),
        "test_ratings_untrained_movies": int(unavailable[test_movies].sum()),
    }


def run(data, output, epochs):
    user_ids, titles, genres, users, movies, values = load_movielens(data)
    rng = np.random.default_rng(SEED)
    train, test, history, offsets = split_ratings(users, len(user_ids), rng)
    train_data = users[train], movies[train], values[train]
    test_data = users[test], movies[test], values[test]
    del train, test
    print(f"Ratings: {len(values):,}; train: {len(train_data[0]):,}; test: {len(test_data[0]):,}")

    counts = np.bincount(train_data[1], minlength=len(titles))
    popular = np.argsort(-counts, kind="stable")[:np.count_nonzero(counts)]
    mean = float(train_data[2].mean(dtype=np.float64))
    p = rng.normal(0, 0.1, size=(len(user_ids), FACTORS)).astype(np.float32)
    q = rng.normal(0, 0.1, size=(len(titles), FACTORS)).astype(np.float32)
    q[counts == 0] = 0

    start = perf_counter()
    for epoch in range(epochs):
        order = rng.permutation(len(train_data[0]))
        sgd_epoch(*train_data, order, p, q, mean, RATE, REG)
        print(f"Epoch {epoch + 1}/{epochs}: {perf_counter() - start:.1f} s since training start")
    training_seconds = perf_counter() - start

    start = perf_counter()
    with threadpool_limits(limits=4, user_api="blas"):
        metrics = evaluate(p, q, mean, train_data, test_data, popular)
    metrics.update(
        dataset=data.name, ratings=len(values), users=len(user_ids), movies=len(titles),
        train_ratings=len(train_data[0]), test_ratings=len(test_data[0]),
        seed=SEED, factors=FACTORS, epochs=epochs, rate=RATE, regularization=REG,
        training_seconds=training_seconds, evaluation_seconds=perf_counter() - start,
    )
    output.mkdir(parents=True, exist_ok=True)
    np.savez(
        output / "model.npz", p=p, q=q, mean=mean, user_ids=user_ids, titles=titles,
        genres=genres, popular=popular, offsets=offsets, history_movies=movies[history],
        history_ratings=values[history],
    )
    report = json.dumps(metrics, indent=2)
    (output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение рекомендательной модели MovieLens")
    parser.add_argument("--data", type=Path, default=Path("data/ml-10m.zip"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/10m"))
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs должно быть больше нуля")
    run(args.data, args.output, args.epochs)
