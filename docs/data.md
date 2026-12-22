# Data and models

S2AND publishes separate `inference/` and `dataset/` bundles. Sync both into the same local
directory for refitting or evaluation. Each bundle adds files beside the other.

## Choose the required data

| Bundle | Use | Contents | Size |
| --- | --- | --- | --- |
| `inference/` | Run the production model | Complete production model and binary name-count index | 3.0 GB (`1.4`) |
| `dataset/` | Train, tune, and evaluate models | Benchmark Arrow, labels, fixed pairs, and the model plan. From `1.5`, includes frozen linker fitting inputs. | 12.3 GB (`1.4`, including replay Arrow) |
| `source/` | Correct records and prepare the next release | Editable JSON records with full paper text, SPECTER2 pickles, and giant-block replay records | 25.6 GB (`1.3` only) |

Inference needs `inference/` only.
Training and evaluation need `inference/` and `dataset/`.
Release preparation uses the internal intake and correction sources.

| Release | `inference/` | `dataset/` | `source/` | Change |
| --- | --- | --- | --- | --- |
| `1.3` | `s2and/1.3/inference/` | `s2and/1.3/dataset/` | `s2and/1.3/source/` | Initial `1.3` release |
| `1.3.1` | `s2and/1.3.1/inference/` | `s2and/1.3.1/dataset/` | `s2and/1.3/source/` | Changes only the model's linkage settings. The dataset changes only `pairwise/model_plan.json`. |
| `1.3.2` | `s2and/1.3.2/inference/` | `s2and/1.3.1/dataset/` | `s2and/1.3/source/` | Binds the `1.3.1` model to an index rebuilt with the `1.0.0b11` Georgian and Armenian name rules. Requires `s2and` `1.0.0b11` or later. |
| `1.4` | `s2and/1.4/inference/` | `s2and/1.4/dataset/` | none | Retrained model (EPS `0.38`) on corrected labels and November giant-block ORCID data, a refreshed name-count index and ORCID counts. Every published paper is in the 2026-11-17 Semantic Scholar Academic Graph (S2AG) snapshot; abstracts appear only where sharing is permitted, and emails are hashed. Use `s2and` `1.0.0b14`; earlier wheels lack the `1.4` ORCID counts. |
| `1.5` (interim) | `s2and/1.5/inference/` | none | none | Interim feature-contract-4 inference bundle (`EPS 0.425`, `t_full 0.883`, `t_init 0.835`) trained with `B + L` supervision, reusing the `1.4` `name_counts_index` and packaged `orcid_prefix_counts_v1_4`. Load with `s2and` `1.0.0b15`. No `1.5` `dataset/` bundle is published; full public refit data ships in `1.5.1` (`1.6` on a contract change). |
| `1.5.1` (planned; `1.6` if contract changes) | `s2and/1.5.1/inference/` | `s2and/1.5.1/dataset/` | none | Full refreshed release with rebuilt name-count index, refreshed ORCID prefix counts, and the Minimal dataset including `pairwise/extra_main_train/`. |

Models `1.4` and earlier use feature contract 1. Load `1.4` with the `1.0.0b14` wheel.
Unreleased builds wrote contracts 2 and 3. `1.0.0b15` and the current checkout read only contract 4.
It keeps missing features as NaN and computes the pairwise SPECTER feature for English
and undetected title languages when both vectors are usable.

Small canonical name tuples and ORCID prefix counts remain in normal Git and the Python wheel.
Starting with `1.0.0b14`, the wheel ships the original `1.3.x` ORCID counts and the refreshed
`1.4` counts. Each production model selects the counts by its contract's data SHA-256.
New training contracts record the `1.4` hash.
The complete model contains both pairwise boosters, the reviewed EPS, the incremental linker, and required prediction fixtures.
See [the inference contract](production_inference.md#complete-model-bundles).

## Download

For inference on the current contract-4 runtime (`s2and==1.0.0b15`), sync the interim `1.5`
inference bundle:

~~~bash
aws s3 sync --no-sign-request s3://ai2-s2-research-public/s2and/1.5/inference/ s2and/data/
~~~

For the published `1.4` model **and** `dataset/` bundle (contract 1), use `s2and==1.0.0b14`:

~~~bash
aws s3 sync --no-sign-request s3://ai2-s2-research-public/s2and/1.4/inference/ s2and/data/
aws s3 sync --no-sign-request s3://ai2-s2-research-public/s2and/1.4/dataset/ s2and/data/
~~~

Use the commands in the [public refit guide](reproduce.md#download-and-verify) once `1.5.1`
(or `1.6`) publishes both `inference/` and `dataset/`.

Git ignores everything in `s2and/data/` except its small tracked files.
Code that reads the name-count index from the default location finds it there without configuration.
After syncing `inference/` and `dataset/`, check the layout and index digests.
The validator requires the root `manifest.json` and `checksums.json` from `dataset/`.
It checks 1.5 and later releases. Validate 1.4 with the matching runtime.

```bash
uv run python scripts/release/verification/validate_local_arrow_release.py --release-root s2and/data
```

For an inference-only download, verify the index directly. `load_production_model`
checks the model's manifest when it loads the model.

```python
from s2and.name_counts_index import NameCountsIndex

NameCountsIndex.open("s2and/data/name_counts_index", verify=True)
```

The model and the index bind their files through these manifests:

| Manifest | SHA-256 |
| --- | --- |
| `production_model_v1.5/manifest.json` | `be6d25f4d4a73c4e5c24ba9a6767619b89172cd81f1e3f58b8a83cc781bfdbb2` |
| `production_model_v1.4/manifest.json` | `7b8fc77341a0061eac3b4b24805d55e84a47b1f47cb0e7bef0738bcc9461db2b` |
| `name_counts_index/manifest.json` (`1.4` and interim `1.5`) | `d3ff6450a6b58a10a9c403871564f87cf1cb785aaced6118159b2551b802704c` |

The production count authority is A: one contribution per source author-table row.
The Athena export preserves all raw first/last groups, including null names.
The current repository normalizer creates the lookup keys after export.
The [count guide](../scripts/intake/counts/README.md) defines the complete build command.
Only AI2 staff can build the index, because its input is an internal Semantic Scholar author-table export.
Other users use the released index and cannot regenerate it.
Each future refresh of the index is a staff step.

## Folder layout

The merged 1.5 root contains the inference files and the Minimal dataset:

```text
release-root/
  LICENSE.txt
  name_counts_index/          # inference: binary name-count index
  production_model_v1.5/      # inference: complete model
  manifest.json               # dataset: format-1 public-data manifest
  checksums.json              # dataset: SHA-256 map for its payload
  benchmarks/<source>/        # dataset: Arrow tables, <source>_clusters.json, unknown-signature list
  pairwise/
    model_plan.json           # dataset: training populations, held-out tests and compatible plan fields
    permissions.json          # dataset: paper and abstract permission digests
    population_corrections.json  # dataset: optional fingerprints when the gate changes development membership
    heldout/<source>/         # dataset: held-out benchmark pairs and random-block test IDs
    dev_splits/<source>.json  # dataset: frozen development folds
    excluded/<source>.json    # dataset: optional reserved signatures
    augmented/                # dataset: augmented Arrow tables, fixed pairs, and held-out test_pairs.json
    extra_main_train/         # dataset: B + L main-head features and labels the model binds
      extra_main_train.json   # counts, feature names and digests
      extra_main_train.npz    # numeric feature matrix X and binary labels y
  linker/
    requests/datasets/<block>/  # permission-gated signatures, papers, authors, vectors and lookup indexes
    freeze/assignments.json   # fit_pool role projection
    tasks/
      manifest.json          # fit_pool binding and artifact paths
      fit_pool.parquet       # frozen candidate windows
      seeds/<block>.parquet  # frozen seed membership in stored row order
```

The model plan names one complete benchmark Arrow dataset per source.
It also names that source's clusters, held-out blocks, frozen held-out pairs, and unknown-signature list.
The development population excludes held-out blocks and reserved signatures.
The plan preserves the post-gate training, validation, and unused test folds.
The trainer selects pairs and computes features from the same Arrow data.
Permission gating may remove whole blocks or individual signatures. The optional
`population_corrections.json` records the pre-gate and post-gate development fingerprints.
The 1.5 fit uses the post-gate population directly. The plan retains the earlier EPS policy
fields for readers of the public format. The [private calibration grid](eps_calibration.md)
and its results are separate. Read the selected production EPS from the model's `clusterer.json`.

The 1.5 `main` head also trains on [`B + L` supervision](release.md#main-head-production-supervision-b--l-15-baseline).
Its published files hold only the 33 numeric pair features (including corpus name-frequency
counts), binary labels and aggregate counts. The private pair lists (`B.parquet` and `L.parquet`,
carrying raw signature IDs, ORCIDs and pair provenance) are never published. The model's
`reproducibility/pairwise_training_config.json` binds both files by SHA-256 and records the repeat.

## Incremental tasks

The public linker table contains ordered `fit_pool` candidate rows and their labels.
It records the original request view, retrieval order, and candidate component key. Seed Parquet
files preserve each component's membership and row order. The projected role assignments retain
only the fitting blocks and their pairwise validation membership. The full role assignments,
identity evidence, gate and evaluation requests, captured decisions, judgments,
acceptance evidence and training report stay in the private release work. The pairwise heads live inside the complete inference model.

The linker fits a safe attachment target. An abstention can reflect insufficient evidence.
Use the [public linker refit](reproduce.md#refit-the-linker-against-the-published-model) to recompute
features with the published heads and index.

## Permission gating and formats

Use the release's Semantic Scholar Academic Graph (S2AG) list to remove unavailable papers and
their dependent records before conversion. Share full abstract text only where the allowlist
permits it. Keep abstract presence as `Has Abstract` for a restricted, nonempty abstract and
retain the existing SPECTER2 vector. Benchmark Arrow stores abstract presence. Request Arrow
can retain shareable text. Refreshed vectors for restricted text require authorized source access.

Arrow IPC stores runtime records and vectors. Parquet stores linker tasks and seeds. Benchmark
labels and split sidecars use JSON. Augmentation uses CSV for fitting pairs and JSON for held-out pairs.

The 1.5 intake stores raw titles, venues, journal names, paper-author names, and affiliations.
The extension normalizes them while building the featurizer. Intake detects language on the raw
title and preserves any language a request already has. Public email fields store SHA-256 hashes
of the normalized local part and domain joined by `@`. A malformed value becomes
`sha256:<hash of the whole value>`. Intake replaces email addresses in free text with `[***]`,
which text normalization removes. The strict scan checks the result before publication.
Request signature tables retain their source `author_orcid` fields.

Dataset manifests point to the shared index by relative path. The model's feature contract
pins the index manifest SHA-256. Keep Arrow tables and their batch indexes together and publish
changed records at a fresh path. [Arrow dataset specification](rust/arrow_dataset_spec.md)

## Update rules

| Change | Required update |
| --- | --- |
| Correct records or labels; add or remove a dataset | Update the private masters and rebuild affected projections and derived inputs |
| Change paper text | Refresh affected embeddings with the declared encoder recipe |
| Change feature calculations | Recompute affected feature tables and retrain affected models |
| Change a pairwise booster | Recompute incremental features and retrain the incremental model |
| Change EPS alone | Re-evaluate affected partitions; retain unchanged incremental features |
| Change profile membership or query evidence | Recheck affected safe-action labels and recompute affected block features |
| Change common assets | Publish changed assets once and bind affected models to their hashes |

Added components can change retrieval statistics for other queries within the same block.
A feature change alone does not require manual relabels if the label evidence and task scope remain valid.
Each release identifies its exact source snapshot, feature contract, model, and common assets.

## Configuring `s2and/data/path_config.json`

Classic `ANDData` defaults to `<main_data_dir>/name_counts_index`.
`s2and/data/path_config.json`, or the file named by `S2AND_PATH_CONFIG`, sets `main_data_dir`.
Arrow routes and production scripts take explicit paths.

```json
{
  "main_data_dir": "/absolute/path/to/release-root"
}
```

Set `main_data_dir` to the directory that contains the common index.
The checked-in placeholder falls back to the package data directory with a warning.
Other values must name an existing directory.

Follow the [release runbook](release.md) for preparation, fitting, and publication.
