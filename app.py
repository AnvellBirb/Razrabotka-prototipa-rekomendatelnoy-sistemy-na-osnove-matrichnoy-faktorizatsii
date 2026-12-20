import os
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st

from model import top_movies


@st.cache_resource
def load_model(path, modified_at):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


GENRES = {
    "Action": "боевик", "Adventure": "приключения", "Animation": "анимация",
    "Children": "детский", "Comedy": "комедия", "Crime": "криминал",
    "Documentary": "документальный", "Drama": "драма", "Fantasy": "фэнтези",
    "Film-Noir": "нуар", "Horror": "ужасы", "Musical": "мюзикл",
    "Mystery": "детектив", "Romance": "мелодрама", "Sci-Fi": "фантастика",
    "Thriller": "триллер", "War": "военный", "Western": "вестерн",
    "(no genres listed)": "—",
}


def film_table(movies, scores=None, heading="Прогноз"):
    rows = []
    for rank, movie in enumerate(movies, 1):
        title = escape(model["titles"][movie])
        genres = ", ".join(GENRES.get(g, g) for g in model["genres"][movie].split(", "))
        score = ""
        if scores is not None:
            value = f"{scores[rank - 1]:.2f}".replace(".", ",")
            score = f'<td class="score">{value}</td>'
        rows.append(
            f'<tr><td class="rank">{rank}</td><th scope="row">{title}</th>'
            f'<td class="genres">{escape(genres)}</td>{score}</tr>'
        )
    last = f'<th class="score">{heading}</th>' if scores is not None else ""
    st.html(
        '<table class="films"><thead><tr><th class="rank">№</th>'
        f'<th>Фильм</th><th class="genres">Жанры</th>{last}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
    )


def select_profile(user_id):
    st.session_state.profile = user_id
    st.session_state.custom_id = ""


def personal_movies():
    by_activity = np.argsort(np.diff(offsets), kind="stable")
    positions = [len(by_activity) * i // 4 for i in (1, 2, 3)]
    examples = user_ids[np.unique(by_activity[positions])].astype(str).tolist()
    if st.session_state.get("profile") not in examples:
        st.session_state.profile = examples[0]
    custom = st.session_state.get("custom_id", "").strip()
    st.caption("Пользователь MovieLens")
    controls = st.container(horizontal=True, vertical_alignment="center", key="profiles")
    with controls.container(horizontal=True, wrap=False, gap="xsmall", width="content"):
        for example in examples:
            active = not custom and st.session_state.profile == example
            st.button(
                f"ID {example}", type="primary" if active else "secondary",
                on_click=select_profile, args=(example,),
            )
    entry = controls.container(horizontal=True, wrap=False, vertical_alignment="center")
    value = entry.text_input(
        "Свой ID", placeholder="Свой ID", key="custom_id", label_visibility="collapsed",
        autocomplete="off",
    )
    user_id = value.strip() or st.session_state.profile
    if not user_id.isascii() or not user_id.isdecimal() or len(user_id) > 10:
        st.write("Введите числовой ID и нажмите Enter или выберите готовый профиль.")
        return
    user = np.searchsorted(user_ids, int(user_id))
    if user == user_ids.size or user_ids[user] != int(user_id):
        st.write("Пользователь не найден. Проверьте ID или откройте вкладку «Популярные».")
        return

    start, end = offsets[user:user + 2]
    seen = model["history_movies"][start:end]
    ratings = model["history_ratings"][start:end]
    with entry.popover(f"Оценки: {len(seen)}"):
        st.write("Самые высокие оценки пользователя")
        best = np.argsort(-ratings, kind="stable")[:5]
        film_table(seen[best], ratings[best], "Оценка")

    scores = np.full(len(model["titles"]), -np.inf, dtype=np.float32)
    scores[popular] = float(model["mean"]) + model["q"][popular] @ model["p"][user]
    scores[seen] = -np.inf
    recommendations = top_movies(scores)
    film_table(recommendations, scores[recommendations].clip(0.5, 5))


st.set_page_config(page_title="Рекомендации фильмов", page_icon=":material/movie:")
st.html(Path(__file__).with_name("style.css"))
st.title("Рекомендации фильмов", anchor=False)
path = Path(os.environ.get("MOVIELENS_MODEL", "artifacts/10m/model.npz"))
if not path.is_file():
    st.error("Модель не найдена. Сначала обучите её по инструкции в README.md.")
    st.stop()

model = load_model(path, path.stat().st_mtime_ns)
user_ids = model["user_ids"]
popular = model["popular"]
offsets = model["offsets"]
personal, trending = st.tabs(["Персональные", "Популярные"])
with personal:
    personal_movies()
with trending:
    st.caption("Фильмы, которые чаще всего оценивали в MovieLens.")
    film_table(popular[:10])
