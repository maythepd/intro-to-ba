"""Temporal behavior embeddings using GRU and optional attention."""

from .extractor import TemporalSnapshotExtractor
from .raw_extractor import RawEventSequenceExtractor
from .model import BiGRUTemporalAutoencoder, TemporalAutoencoderTrainer
from .manager import TemporalEmbeddingManager
from .strategies import (
    BaseTemporalStrategy,
    get_temporal_strategy,
    UnsupervisedStrategy,
    STRATEGY_REGISTRY,
)

__all__ = [
    "TemporalSnapshotExtractor",
    "RawEventSequenceExtractor",
    "BiGRUTemporalAutoencoder",
    "TemporalAutoencoderTrainer",
    "TemporalEmbeddingManager",
    "BaseTemporalStrategy",
    "get_temporal_strategy",
    "UnsupervisedStrategy",
    "STRATEGY_REGISTRY",
]
