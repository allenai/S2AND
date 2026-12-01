# Training and Evaluation

Use the release commands to train S2AND models. Run
[`train_pairwise.py`](../scripts/pairwise/train_pairwise.py) to fit the main and
nameless pairwise heads, then run
[`release_pairwise.py calibrate-eps`](../scripts/pairwise/release_pairwise.py) to
choose the clustering distance threshold (EPS) and close-pair settings on the
corrected fixed grid of validation blocks. The incremental linker has its own
[training stage](../scripts/release/README.md#complete-model-and-linker-evaluation).
Follow the [reproduction guide](reproduce.md) for commands and published inputs
and the [release process](release.md) for model acceptance and publication.
To refit 1.5, use the [frozen inputs and commands](v15_training_design.md#refit-from-the-published-bundles).
Install the `train` extra for pairwise hyperparameter search and the `plots`
extra for evaluation plots (`uv sync --extra train --extra plots`).

## Build a Rust-backed evaluation dataset

The maintained training constructor consumes an open, manifest-backed
`ArrowDataset`. Ground-truth clusters remain JSON by design, but signatures,
papers, paper authors, embeddings, batch indexes, and name counts come from the
same corrected snapshot and common index.

Set `bundle_dir` to a benchmark Arrow directory, such as `s2and/data/benchmarks/pubmed`.

```python
import json
from pathlib import Path

from s2and.arrow_inputs import ArrowDataset
from s2and.arrow_training import build_training_anddata_from_arrow

bundle_dir = Path("s2and/data/benchmarks/pubmed")
manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
manifest_paths = manifest["paths"]
arrow_dataset = ArrowDataset.open(
    bundle_dir,
    require_specter=True,
    require_name_counts_index=True,
)

dataset = build_training_anddata_from_arrow(
    arrow_dataset,
    "pubmed",
    clusters=str((bundle_dir / manifest_paths["clusters"]).resolve()),
    train_pairs_size=1000,
    val_pairs_size=200,
    test_pairs_size=200,
    n_jobs=1,
)
```

Opening the handle validates required tables, raw-planner batch indexes,
checksums, public format `1`, and the name-count index before any pairs are sampled.
Keep `arrow_dataset` open while using the returned dataset, then close it.
The constructor selects the Rust training runtime and pins canonical preprocessing.
Pair sampling is random within blocks. The requested pair counts are upper
bounds when a split contains fewer eligible pairs. Set `all_test_pairs_flag`
on `ANDData` to enumerate every within-block test pair.
The returned dataset's Python-visible signatures and papers are reconstructed
from the validated Arrow bundle; the constructor never injects pre-conversion
source objects. Keep source and reconstructed datasets separate in parity
checks.

Pass `use_orcid_id=False` when a benchmark must remove ORCID evidence. The
policy applies to both reconstructed signatures and the native Rust
featurizer without rewriting the immutable Arrow bundle.

## Featurize pairs for evaluation

`s2and/feature_schema.py` defines the ordered feature names, groups, and
monotonic constraints. Python derives selection metadata from that specification;
Rust writes calculated values to its generated named column constants. The
pairwise model uses 33 feature columns; the separate 53-feature target in
`tests/fixtures/incremental_linker_training_target.json` belongs to the
incremental linker.

After a deliberate feature-contract change, regenerate native constants with
`uv run --no-project python scripts/dev/sync_feature_schema.py`. Shared local and
hosted CI run the script with `--check` to reject stale generated code. Rust is
the only feature implementation; `tests/test_python_reference_features.py` keeps
it equal to the values the retired Python featurizer produced.

Set the model path to a complete native bundle for the current feature contract.

```python
from s2and.featurizer import featurize
from s2and.production_model import load_production_model

clusterer = load_production_model("path/to/complete-model")
featurization_info = clusterer.featurizer_info
_, _, test = featurize(dataset, featurization_info, n_jobs=1)
X_test, y_test, _ = test
```

The release trainer featurizes the Arrow data named in `model_plan.json`.
Use `featurize` to inspect pair features from an Arrow-backed dataset.

## Evaluate the pairwise classifier

```python
from s2and.eval import pairwise_eval

pairwise_metrics = pairwise_eval(
    X_test,
    y_test,
    clusterer.classifier,
    figs_path="figs/",
    title="example",
    shap_feature_names=featurization_info.get_feature_names(),
    skip_shap=True,
)
print(pairwise_metrics)
```

This writes ROC and precision-recall plots under `figs/`.
SHAP diagnostics support directly fitted tree and LightGBM classifiers.

## Clustering distances

S2AND uses agglomerative clustering with average linkage on top of the pairwise model.
Linkage treats each pair at exactly `LARGE_DISTANCE` as a hard negative: the pair
never joins one cluster below EPS in any block that fits in memory. These pairs include
explicit disallows, caller hard disallows, pairs in different seed groups, and
name-rule conflicts. Other distances keep their averaged meaning. Seed
restoration after linkage enforces only explicit disallows.

FastCluster's condensed distance matrices use `float64` in both Python and
Rust, including matrices retained for EPS calibration. This matches streaming
inference and prevents cache rounding from changing merges near the threshold.
Storage is eight bytes per pair, or `8 * n * (n - 1) / 2` bytes for a block of
`n` signatures, and the allocation guard budgets the full eight bytes.

When supplying prediction `dists`, generate the
distances at `float64` precision; casting lower-precision values to `float64`
cannot recover the original scores.

Pairwise training and clustering evaluation resolve the
same signature splits: explicit block lists take precedence over explicit
signature lists, followed by the configured block, signature, or time split.
Recompute precomputed distance matrices whenever the selected signatures or
their order change: the precomputed matrix mapping does not record signature
identities and cannot detect an obsolete matrix from its dimensions.

## Evaluate clustering

```python
from s2and.eval import cluster_eval

metrics, metrics_per_signature = cluster_eval(dataset, clusterer)
print(metrics)
```

`metrics_per_signature` is useful when you want to slice performance by signature properties.

`cluster_eval()` predicts and scores the selected split. In
`incremental_cluster_eval()`, validation prediction also includes observed
training signatures, and test prediction includes observed training and
validation signatures in the tested blocks. Only signatures belonging to the
requested evaluation split contribute per-signature scores. Records outside
explicit split lists are excluded from prediction context. B-cubed (B3) uses
the prediction context, and pairwise metrics use evaluation-only memberships.

## Publish and reload a trained model

The public loader requires a complete native bundle with the promoted linker
and validated release artifacts. See the
[bundle contract](production_inference.md#complete-model-bundles) for required
files, feature provenance, checksums, and staged publication. Follow the
[release process](release.md) for pairwise training, validation-only EPS
selection, linker finalization, and evaluation through the reloaded bundle.

See [production linker training and evaluation](../scripts/release/README.md#complete-model-and-linker-evaluation) for the training splits and reports.
After a complete bundle passes the acceptance checks, [load the model and run inference](production_inference.md#load-a-production-model).

## Reference scripts

- `scripts/pairwise/train_pairwise.py`: pairwise production-bundle stage
- `scripts/pairwise/release_pairwise.py`: EPS calibration and outer-test
  evaluation
- `scripts/linker/train_linker_and_finalize.py`: fit from frozen tasks, finalize the
  complete bundle, and write the training report
- `scripts/tutorial_for_predicting_with_the_prod_model.py`: complete-model
  prediction example on one Arrow or JSON dataset
- `scripts/README.md`: script catalog
