# Merge integration

Parents: fork main `db81e0dae287563e4a7f31148c3c8843001a3280`, demo `ed6725c7caa0009e303fbe92369ab025f2b1a8b8`, upstream main `d26a0376e9ba20834ad948da8cb1b0b8d3a7e9e6`.

- Research: current upstream root pipeline, feature engineering, models, results and research-specific tests. Original demo study implementation and checkpoints remain under model_development/.
- Serving: demo API, React UI, monitoring, replay, campaign, segmentation adapter, deployment configuration and serving tests are kept together as the verified study contract. The upstream alternative API and dashboard (including its separate live threshold/model selector and telemetry endpoints) are not combined at the function level; those implementations remain available at the upstream parent commit. No assertion is made that the two serving contracts are interchangeable.
- Upstream preprocessor, manifests and customer serving snapshot are retained under research_artifacts/upstream_snapshot/ to prevent incompatible checkpoint data from being loaded by the demo serving stack. Regenerate active artifacts with the documented serving preparation command. Frontend dist is generated, not tracked. Upstream research documentation is in RESEARCH_README.md.
- Use separate Python environments for root research and pinned serving dependencies. CI monitoring runs the demo serving tests separately from the root research tests. No local runtime test has been run for this integration; review CI before upstream merge or deployment.

## Serving dependency boundary

Shared ETL and splitting modules remain importable without loading the root research pipeline. The root preprocessing package resolves public research exports lazily; serving checkpoint preparation and synthetic no-refit checks use the frozen `model_development` pipeline. Module 5 CI runs explicit serving tests; Module 7 CI runs the monitoring and replay suite. Both include a subprocess import-boundary regression test that rejects PyTorch, Optuna, and root research pipeline imports. The pinned serving dependency set and model checkpoints are unchanged.
