import numpy as np
from numba import njit


@njit(cache=True)
def sgd_epoch(users, movies, ratings, order, p, q, mean, rate, reg):
    """Обновить матрицы признаков за один проход по известным оценкам."""
    for row in order:
        user, movie = users[row], movies[row]
        prediction = mean
        for k in range(p.shape[1]):
            prediction += p[user, k] * q[movie, k]
        error = ratings[row] - prediction
        for k in range(p.shape[1]):
            old_p, old_q = p[user, k], q[movie, k]
            p[user, k] += rate * (error * old_q - reg * old_p)
            q[movie, k] += rate * (error * old_p - reg * old_q)


def top_movies(scores, k=10):
    """Вернуть индексы лучших фильмов; -inf означает, что фильм исключён."""
    if k <= 0 or scores.size == 0:
        return np.empty(0, dtype=np.intp)
    k = min(k, scores.size)
    cutoff = np.partition(scores, scores.size - k)[scores.size - k]
    above = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero((scores == cutoff) & np.isfinite(scores))
    best = np.concatenate((above, tied[:k - above.size]))
    return best[np.argsort(-scores[best], kind="stable")]


def recall_at_k(recommended, relevant):
    return np.isin(recommended, relevant).sum() / relevant.size
