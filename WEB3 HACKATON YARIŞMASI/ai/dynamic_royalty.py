from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class TrendMetrics:
    total_plays: int
    social_engagement_score: float
    platform_popularity_score: float
    current_creator_bps: int
    max_creator_bps: int = 9500


class DynamicRoyaltyEngine:
    def evaluate(self, m: TrendMetrics) -> Dict[str, object]:
        if m.current_creator_bps < 0 or m.current_creator_bps > 10_000:
            raise ValueError("current_creator_bps must be between 0 and 10000")

        qualifies_by_plays = m.total_plays >= 1_000_000
        qualifies_by_momentum = m.social_engagement_score >= 0.75 and m.platform_popularity_score >= 0.75
        qualifies = qualifies_by_plays or qualifies_by_momentum

        target_creator_bps = m.current_creator_bps
        reason = "below-threshold"

        if qualifies:
            target_creator_bps = min(m.max_creator_bps, max(m.current_creator_bps, 9500))
            reason = "threshold-reached"

        return {
            "should_update": target_creator_bps != m.current_creator_bps,
            "target_creator_bps": int(target_creator_bps),
            "qualifies": qualifies,
            "reason": reason,
            "signals": {
                "plays": m.total_plays,
                "social_engagement_score": m.social_engagement_score,
                "platform_popularity_score": m.platform_popularity_score,
            },
        }


royalty_engine = DynamicRoyaltyEngine()
