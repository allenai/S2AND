from __future__ import annotations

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


@pytest.mark.parametrize(
    "contract", [None, PAIRWISE_FEATURE_CONTRACT_VERSION - 1, PAIRWISE_FEATURE_CONTRACT_VERSION + 1]
)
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
