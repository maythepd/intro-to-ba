"""Guard the lightweight serving environment against research-only imports."""
import subprocess
import sys


def test_serving_imports_do_not_initialize_research_dependencies():
    code = """
import importlib.abc
import sys

class RejectResearchDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "optuna"} or fullname in {
            "preprocessing.pipeline", "preprocessing.temporal", "preprocessing.gnn"
        }:
            raise AssertionError("Unexpected research import: " + fullname)

sys.meta_path.insert(0, RejectResearchDependencies())
from preprocessing import BankDataETL
from preprocessing.ingestion.etl import BankDataETL as DirectETL
assert BankDataETL is DirectETL
from api.main import app
from api import prepare_module5, challenger_models, segmentation_service
from demo_data import generate, validate
from tools import prepare_demo_source, prepare_serving
assert "torch" not in sys.modules
assert "optuna" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)
