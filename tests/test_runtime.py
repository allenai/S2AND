from __future__ import annotations

import subprocess
import sys
from importlib import import_module
from types import SimpleNamespace

import pytest

import s2and
import s2and.runtime as runtime
from s2and.production_bundle_contract import PAIRWISE_FEATURE_CONTRACT_VERSION


def test_runtime_context_checks_the_extension_and_names_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[bool] = []
    monkeypatch.setattr(runtime, "load_s2and_rust_extension", lambda: loads.append(True))

    context = runtime.build_runtime_context("unit_test")
    assert loads == [True]
    assert context.operation == "unit_test"
    assert context.run_id.startswith("unit_test-")
    assert runtime.build_runtime_context("unit_test", run_id="fixed").run_id == "fixed"
    with pytest.raises(ValueError, match="non-empty"):
        runtime.build_runtime_context("")


def test_load_rust_extension_validates_package_and_version(monkeypatch: pytest.MonkeyPatch) -> None:
    exact = SimpleNamespace(
        __version__=s2and.__version__, PAIRWISE_FEATURE_CONTRACT_VERSION=PAIRWISE_FEATURE_CONTRACT_VERSION
    )
    assert runtime.load_s2and_rust_extension(import_module=lambda _name: exact) is exact

    mismatched = SimpleNamespace(__version__="1.0.1")
    with pytest.raises(RuntimeError, match="does not match the Python package"):
        runtime.load_s2and_rust_extension(import_module=lambda _name: mismatched)

    def missing(_name: str) -> object:
        raise ModuleNotFoundError("missing", name="s2and._s2and_rust")

    with pytest.raises(RuntimeError, match="not importable"):
        runtime.load_s2and_rust_extension(import_module=missing)

    def broken(_name: str) -> object:
        raise ModuleNotFoundError("missing dependency", name="native_dependency")

    with pytest.raises(ModuleNotFoundError, match="missing dependency"):
        runtime.load_s2and_rust_extension(import_module=broken)

    # The extension reports its Cargo version; the wheel and s2and use the PEP 440 spelling.
    monkeypatch.setattr(runtime, "__version__", "1.0.0b1")
    beta = SimpleNamespace(
        __version__="1.0.0-beta.1", PAIRWISE_FEATURE_CONTRACT_VERSION=PAIRWISE_FEATURE_CONTRACT_VERSION
    )
    assert runtime.load_s2and_rust_extension(import_module=lambda _name: beta) is beta

    other_beta = SimpleNamespace(__version__="1.0.0-beta.2")
    with pytest.raises(RuntimeError, match="does not match the Python package"):
        runtime.load_s2and_rust_extension(import_module=lambda _name: other_beta)


@pytest.mark.parametrize("contract", [None, PAIRWISE_FEATURE_CONTRACT_VERSION - 1])
def test_load_rust_extension_rejects_incompatible_feature_contract(contract: int | None) -> None:
    extension = SimpleNamespace(__version__=s2and.__version__)
    if contract is not None:
        extension.PAIRWISE_FEATURE_CONTRACT_VERSION = contract

    with pytest.raises(RuntimeError, match="pairwise feature contract mismatch.*rebuild"):
        runtime.load_s2and_rust_extension(import_module=lambda _name: extension)


def test_native_pairwise_feature_contract_matches_python() -> None:
    extension = import_module("s2and._s2and_rust")
    assert extension.PAIRWISE_FEATURE_CONTRACT_VERSION == PAIRWISE_FEATURE_CONTRACT_VERSION


def test_json_built_datasets_are_rejected_at_featurization_boundaries() -> None:
    runtime.require_arrow_backed_dataset(SimpleNamespace(arrow_dataset=object()), "unit_test")
    with pytest.raises(ValueError, match="unit_test needs an Arrow-backed dataset"):
        runtime.require_arrow_backed_dataset(SimpleNamespace(arrow_dataset=None), "unit_test")
    with pytest.raises(ValueError, match="convert_to_arrow"):
        runtime.require_arrow_backed_dataset(SimpleNamespace(), "unit_test")


def test_short_lived_threads_can_load_and_use_rust_extension() -> None:
    """First-importing `_s2and_rust` on a thread that exits must not crash later threads.

    mimalloc v3 tears down `theap_main` when the dlopen thread exits and segfaults in
    `_mi_subproc` once a subsequent thread reuses that pthread id; pinning mimalloc v2
    keeps `_mi_heap_main` intact.
    """
    script = "\n".join(
        [
            "from concurrent.futures import ThreadPoolExecutor",
            "import numpy as np",
            "from s2and.runtime import load_s2and_rust_extension",
            "",
            'MODEL = """tree',
            "version=v3",
            "num_class=1",
            "num_tree_per_iteration=1",
            "label_index=0",
            "max_feature_idx=1",
            "objective=binary sigmoid:1",
            "feature_names=Column_0 Column_1",
            "feature_infos=[0:1] [0:1]",
            "tree_sizes=220",
            "",
            "Tree=0",
            "num_leaves=2",
            "num_cat=0",
            "split_feature=0",
            "split_gain=1",
            "threshold=0.5",
            "decision_type=2",
            "left_child=-1",
            "right_child=-2",
            "leaf_value=-1 1",
            "leaf_weight=1 1",
            "leaf_count=1 1",
            "internal_value=0",
            "internal_weight=2",
            "internal_count=2",
            "is_linear=0",
            "shrinkage=1",
            "",
            "end of trees",
            '"""',
            "",
            "def run(n, num_threads):",
            "    ext = load_s2and_rust_extension()",
            "    booster = ext.RustLightGBMBooster.from_string(MODEL)",
            "    probs = booster.predict_proba_positive(np.zeros((n, 2), dtype=np.float64), num_threads=num_threads)",
            "    assert probs.shape == (n,)",
            "",
            "for n, threads in [(2, 1), (1000, 1), (1000, 2), (1000, 1), (512, 4)]:",
            "    with ThreadPoolExecutor(1) as pool:",
            "        pool.submit(run, n, threads).result()",
        ]
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"returncode={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
