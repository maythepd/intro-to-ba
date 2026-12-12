"""Public preprocessing API with on-demand research imports.

Importing a shared ETL submodule must not initialize deep-learning or training
dependencies. Public research exports retain their existing import paths.
"""
from importlib import import_module

_EXPORTS = {
    "pipeline": (".pipeline", None),
    "BaseFeatureTransformer": (".base", "BaseFeatureTransformer"),
    "BankDataETL": (".ingestion", "BankDataETL"),
    "load_or_build_dataset": (".ingestion", "load_or_build_dataset"),
    "FullDatasetProcessor": (".ingestion", "FullDatasetProcessor"),
    "load_or_build_full_dataset": (".ingestion", "load_or_build_full_dataset"),
    "DataSplitter": (".ingestion", "DataSplitter"),
    "DatasetSplit": (".ingestion", "DatasetSplit"),
    "CVFold": (".ingestion", "CVFold"),
    "CVResult": (".ingestion", "CVResult"),
    "SkewnessTransformer": (".transforms", "SkewnessTransformer"),
    "FeatureScaler": (".transforms", "FeatureScaler"),
    "CategoricalEncoder": (".transforms", "CategoricalEncoder"),
    "BehavioralMomentumEngineer": (".domain", "BehavioralMomentumEngineer"),
    "CustomerFrictionEngineer": (".domain", "CustomerFrictionEngineer"),
    "ProductPortfolioEngineer": (".domain", "ProductPortfolioEngineer"),
    "RiskInteractionsEngineer": (".domain", "RiskInteractionsEngineer"),
    "DomainFeatureEngineer": (".domain", "DomainFeatureEngineer"),
    "FeatureSelector": (".selection", "FeatureSelector"),
    "ClassBalancer": (".selection", "ClassBalancer"),
    "SampleWeightConfig": (".selection", "SampleWeightConfig"),
    "SampleWeightGenerator": (".selection", "SampleWeightGenerator"),
    "FeatureEngineeringPipeline": (".pipeline", "FeatureEngineeringPipeline"),
    "PipelineConfig": (".pipeline", "PipelineConfig"),
    "PipelineResult": (".pipeline", "PipelineResult"),
    "load_dataset": (".pipeline", "load_dataset"),
    "TemporalSnapshotExtractor": (".temporal", "TemporalSnapshotExtractor"),
    "BiGRUTemporalAutoencoder": (".temporal", "BiGRUTemporalAutoencoder"),
    "TemporalAutoencoderTrainer": (".temporal", "TemporalAutoencoderTrainer"),
    "TemporalEmbeddingManager": (".temporal", "TemporalEmbeddingManager"),
    "CustomerGraphBuilder": (".gnn", "CustomerGraphBuilder"),
    "GraphAttentionLayer": (".gnn", "GraphAttentionLayer"),
    "SelfSupervisedGNNAutoencoder": (".gnn", "SelfSupervisedGNNAutoencoder"),
    "GNNTrainer": (".gnn", "GNNTrainer"),
    "GNNEmbeddingManager": (".gnn", "GNNEmbeddingManager"),
    "QuantSignalFeatureExtractor": (".quant_signals", "QuantSignalFeatureExtractor"),
    "PsychologyFeatureEngineer": (".psychology", "PsychologyFeatureEngineer"),
    "MentalAccountingEngineer": (".psychology", "MentalAccountingEngineer"),
    "AnxietyMonitoringEngineer": (".psychology", "AnxietyMonitoringEngineer"),
    "PainOfPayingEngineer": (".psychology", "PainOfPayingEngineer"),
    "PeakEndFrictionEngineer": (".psychology", "PeakEndFrictionEngineer"),
    "ScarcityMindsetEngineer": (".psychology", "ScarcityMindsetEngineer"),
}

__all__ = [
    "pipeline",
    "BaseFeatureTransformer",
    "BankDataETL",
    "load_or_build_dataset",
    "FullDatasetProcessor",
    "load_or_build_full_dataset",
    "SkewnessTransformer",
    "FeatureScaler",
    "BehavioralMomentumEngineer",
    "CustomerFrictionEngineer",
    "ProductPortfolioEngineer",
    "RiskInteractionsEngineer",
    "DomainFeatureEngineer",
    "CategoricalEncoder",
    "ClassBalancer",
    "FeatureSelector",
    "SampleWeightConfig",
    "SampleWeightGenerator",
    "FeatureEngineeringPipeline",
    "PipelineConfig",
    "PipelineResult",
    "load_dataset",
    "DataSplitter",
    "DatasetSplit",
    "CVFold",
    "CVResult",
    "TemporalSnapshotExtractor",
    "BiGRUTemporalAutoencoder",
    "TemporalAutoencoderTrainer",
    "TemporalEmbeddingManager",
    "PsychologyFeatureEngineer",
    "MentalAccountingEngineer",
    "AnxietyMonitoringEngineer",
    "PainOfPayingEngineer",
    "PeakEndFrictionEngineer",
    "ScarcityMindsetEngineer",
]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _EXPORTS[name]
    module = import_module(module_name, __name__)
    value = module if attribute is None else getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
