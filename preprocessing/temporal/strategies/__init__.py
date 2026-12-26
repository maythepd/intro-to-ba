"""Temporal behavior embeddings using GRU and optional attention."""

from typing import Any, Dict

from .base import BaseTemporalStrategy
from .unsupervised import UnsupervisedStrategy
from .temporal_attention import TemporalAttentionStrategy

STRATEGY_REGISTRY = {
    "unsupervised": UnsupervisedStrategy,
    "temporal_attention": TemporalAttentionStrategy,
}


def get_temporal_strategy(strategy_name: str = "unsupervised", **kwargs) -> BaseTemporalStrategy:
    """
    Factory function to instantiate the requested temporal representation strategy.
    Raises ValueError for an unknown strategy.
    """
    key = str(strategy_name).lower().strip()
    strategy_cls = STRATEGY_REGISTRY.get(key)
    if strategy_cls is None:
        valid_keys = list(STRATEGY_REGISTRY.keys())
        raise ValueError(f"Unknown temporal manifold strategy '{strategy_name}'. Valid options: {valid_keys}")
    return strategy_cls(**kwargs)


__all__ = [
    "BaseTemporalStrategy",
    "UnsupervisedStrategy",
    "TemporalAttentionStrategy",
    "STRATEGY_REGISTRY",
    "get_temporal_strategy",
]

