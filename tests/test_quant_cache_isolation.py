"""Regression coverage for quant-feature cache isolation across ablation settings."""
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.quant_signals import QuantSignalFeatureExtractor


def test_quant_cache_isolated_by_feature_configuration_and_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = Path("data")
    processed = data / "processed"
    (processed / "temporal").mkdir(parents=True)
    bank = data / "full_bank_data.csv"
    ids = np.array([101, 102, 103])
    pd.DataFrame({
        "customer_id": ids, "age": [30, 46, 55],
        "products_number": [1, 2, 3], "active_member": [0, 1, 0],
        "balance": [100., 200., 300.], "country": ["Germany", "France", "Germany"],
        "recency_days": [4, 8, 12], "customer_service_complaints": [1, 0, 2],
        "trans_amount_3m": [10., 20., 30.],
        "trans_amount_prior_3m": [20., 30., 40.],
    }).to_csv(bank, index=False)
    tensor = np.arange(3 * 6 * 37, dtype=np.float32).reshape(3, 6, 37)
    np.savez(processed / "temporal/raw_snapshot_tensor_37d.npz",
             tensor=tensor, customer_ids=ids)
    base = processed / "quant_signal_features.csv"
    # A legacy, unversioned cache must never silently satisfy a new experiment.
    pd.DataFrame({"customer_id": ids, "quant_stale": [1, 2, 3]}).to_csv(base, index=False)

    def extractor(**changes):
        flags = dict(enable_momentum=False, enable_macd=False,
                     enable_volatility=False, enable_fourier=False,
                     enable_exogenous=False, enable_lags=False,
                     enable_rolling=False, enable_cyclic_time=False,
                     enable_interactions=True, enable_multiscale_rolling=False)
        flags.update(changes)
        return QuantSignalFeatureExtractor(cache_path=base, verbose=False, **flags)

    narrow = extractor()
    narrow_df = narrow._get_or_load_features()
    assert len(narrow_df.columns) == 11
    assert all(c.startswith("quant_inter_") for c in narrow_df.columns if c != "customer_id")
    wide = extractor(enable_lags=True, enable_rolling=True)
    wide_df = wide._get_or_load_features()
    assert any(c.startswith("quant_lag_") for c in wide_df)
    assert any(c.startswith("quant_rolling_") for c in wide_df)
    assert not any(c.startswith("quant_multiscale_") for c in wide_df)
    assert len(wide_df.columns) > len(narrow_df.columns)
    assert narrow._cache_files() != wide._cache_files()

    reloaded = extractor()
    def unexpected():
        raise AssertionError("Matching cache should be reused")
    monkeypatch.setattr(reloaded, "_extract_all_features", unexpected)
    pd.testing.assert_frame_equal(narrow_df, reloaded._get_or_load_features(), check_dtype=False)

    # A malformed schema cannot be treated as a valid cache.
    csv, _ = narrow._cache_files()
    pd.DataFrame({"customer_id": ids, "quant_stale": [1, 2, 3]}).to_csv(csv, index=False)
    repaired = extractor()._get_or_load_features()
    pd.testing.assert_frame_equal(narrow_df, repaired, check_dtype=False)

    old_cache = narrow._cache_files()
    changed = pd.read_csv(bank)
    changed.loc[0, "age"] = 130
    changed.to_csv(bank, index=False)
    fresh = extractor()
    assert fresh._cache_files() != old_cache
    assert fresh._get_or_load_features().loc[0, "quant_inter_age_x_products"] == 130
