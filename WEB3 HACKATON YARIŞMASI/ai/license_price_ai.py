from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from sklearn.ensemble import RandomForestRegressor


@dataclass
class TrackFeatures:
    plays_7d: int
    likes_7d: int
    saves_7d: int
    completion_rate: float
    genre_popularity: float
    social_trend: float
    creator_reputation: float


def _generate_synthetic_data(n_samples: int = 1200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    plays = rng.integers(200, 300_000, size=n_samples)
    likes = rng.integers(20, 80_000, size=n_samples)
    saves = rng.integers(10, 50_000, size=n_samples)
    completion = rng.uniform(0.25, 0.98, size=n_samples)
    genre_pop = rng.uniform(0.2, 1.0, size=n_samples)
    social = rng.uniform(0.0, 1.0, size=n_samples)
    reputation = rng.uniform(0.0, 1.0, size=n_samples)

    X = np.column_stack([
        plays,
        likes,
        saves,
        completion,
        genre_pop,
        social,
        reputation,
    ])

    engagement = (likes / np.maximum(plays, 1)) * 5.0 + (saves / np.maximum(plays, 1)) * 7.5
    baseline = 0.003
    price = (
        baseline
        + 0.00000003 * plays
        + 0.0000001 * likes
        + 0.00000012 * saves
        + 0.03 * completion
        + 0.02 * genre_pop
        + 0.02 * social
        + 0.02 * reputation
        + 0.025 * engagement
    )

    noise = rng.normal(0, 0.006, size=n_samples)
    y = np.clip(price + noise, 0.001, 0.75)

    return X, y


class LicensePriceAI:
    def __init__(self) -> None:
        self.model = RandomForestRegressor(
            n_estimators=300,
            max_depth=14,
            random_state=42,
            n_jobs=-1,
        )
        X, y = _generate_synthetic_data()
        self.model.fit(X, y)

    def recommend_price_eth(self, features: TrackFeatures) -> Dict[str, float]:
        row = np.array(
            [
                features.plays_7d,
                features.likes_7d,
                features.saves_7d,
                features.completion_rate,
                features.genre_popularity,
                features.social_trend,
                features.creator_reputation,
            ]
        ).reshape(1, -1)

        per_tree_predictions = np.array([tree.predict(row)[0] for tree in self.model.estimators_])
        prediction = float(np.mean(per_tree_predictions))
        uncertainty = float(np.std(per_tree_predictions))

        min_price = max(0.001, prediction - uncertainty)
        max_price = min(0.95, prediction + uncertainty)

        return {
            "recommended_price_eth": round(prediction, 4),
            "min_reasonable_eth": round(min_price, 4),
            "max_reasonable_eth": round(max_price, 4),
            "model_uncertainty": round(uncertainty, 4),
        }

    def suggest_split_bps(self, collaborator_count: int, creator_reputation: float) -> Dict[str, List[int]]:
        collaborator_count = max(0, collaborator_count)

        creator_base = 8000 + int(creator_reputation * 1500)
        creator_bps = min(9500, creator_base)
        remaining = 10_000 - creator_bps

        if collaborator_count == 0:
            return {"shares_bps": [10000], "note": ["single-owner"]}

        each = remaining // collaborator_count
        shares = [creator_bps] + [each] * collaborator_count
        dust = 10_000 - sum(shares)
        shares[-1] += dust

        return {"shares_bps": shares, "note": ["creator-first heuristic"]}


ai_engine = LicensePriceAI()
