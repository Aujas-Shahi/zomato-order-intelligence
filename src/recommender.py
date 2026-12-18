"""Item-based collaborative filtering with mean-centred cosine similarity (Part C task 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd


class ItemCF:
    """Fit on a ratings frame (user_id, restaurant_id, rating).

    Prediction rule for user u and restaurant i: among restaurants u rated in the fitted data with
    positive similarity to i, keep the (at most) 10 most similar (ties -> smaller restaurant_id) and
    predict mean_u + sum(sim * centred rating) / sum(|sim|). No positive neighbour -> mean_u; user
    with no fitted rating -> global mean.
    """

    def __init__(self, n_neighbors: int = 10):
        self.k = n_neighbors

    def fit(self, ratings: pd.DataFrame, n_items: int):
        self.n_items = n_items
        self.global_mean = float(ratings["rating"].mean())
        self.user_mean = ratings.groupby("user_id")["rating"].mean().to_dict()
        users = sorted(ratings["user_id"].unique())
        self.uidx = {u: k for k, u in enumerate(users)}
        M = np.zeros((len(users), n_items))                         # unrated = 0 after centring
        rows = ratings["user_id"].map(self.uidx).to_numpy()
        cols = ratings["restaurant_id"].to_numpy() - 1
        centred = ratings["rating"].to_numpy() - ratings["user_id"].map(self.user_mean).to_numpy()
        M[rows, cols] = centred
        self.M = M
        norms = np.linalg.norm(M, axis=0)
        denom = np.outer(norms, norms)
        S = np.divide(M.T @ M, denom, out=np.zeros((n_items, n_items)), where=denom > 0)
        np.fill_diagonal(S, 0.0)
        self.S = S
        self.rated = ratings.groupby("user_id")["restaurant_id"].apply(lambda s: np.sort(s.to_numpy())).to_dict()
        return self

    def predict_one(self, u: int, i: int) -> float:
        if u not in self.uidx:
            return self.global_mean
        mu = self.user_mean[u]
        js = self.rated[u]
        js = js[js != i]
        sims = self.S[i - 1, js - 1]
        keep = sims > 0
        js, sims = js[keep], sims[keep]
        if len(js) == 0:
            return mu
        order = np.lexsort((js, -sims))[: self.k]                  # highest similarity, then smaller id
        js, sims = js[order], sims[order]
        cent = self.M[self.uidx[u], js - 1]
        return float(mu + (sims * cent).sum() / np.abs(sims).sum())

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict_one(int(u), int(i)) for u, i in zip(frame["user_id"], frame["restaurant_id"])])

    def top_n(self, u: int, all_rated: set, n: int = 5) -> list[tuple[int, float]]:
        cands = [(i, self.predict_one(u, i)) for i in range(1, self.n_items + 1) if i not in all_rated]
        cands.sort(key=lambda x: (-round(x[1], 6), x[0]))
        return cands[:n]
