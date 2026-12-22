# Release tooling

Follow the [release runbook](../../docs/release.md) for the order and commands.
Use the [public refit guide](../../docs/reproduce.md) after merging the bundles.
For the examples below, set `$Root` to the merged root, `$RunRoot` to a separate directory for release outputs, and `$Bundle` to `production_model_v<RELEASE_VERSION>` (for example `production_model_v1.5.1`).

## Release bundles

Run `write_release_bundles.py` once with the gated work root, reviewed complete model,
private fitting task manifest, full role assignments, `--decision` from the
[sealed comparison](../../docs/release.md#sealed-comparison) and `--extra-main-train` for the
[`B + L` baseline](../../docs/release.md#main-head-production-supervision-b--l-15-baseline). For every complete model release,
the writer requires `CLEAR` for `final_test` with the same model manifest and role file
and a [supported linker comparison](../../docs/judged_bank.md#decisive-support).
For a positive change in weighted author unhappiness, the decision must include explicit
[release owner acceptance](../../docs/release.md#accept-a-tradeoff) of that card.
Only `improvement_established` supports an improvement claim.
Keep the private decision and its supporting evidence outside the bundles.
Place `benchmarks/`, `pairwise/`, and the shared `name_counts_index/` under the work root.
The writer finds each request dataset from the frozen task manifest and verifies its permission receipt.

The writer projects the matching `fit_pool` requests, roles, table, and ordered seeds.
It preserves the model plan and Arrow manifests, removes source paths from conversion
provenance, and writes `dataset/checksums.json`.
Only declared files are staged. Private notes and scratch files beside them stay in the work root.
When the model's training configuration binds `extra_main_train`, the writer requires
`--extra-main-train` (the JSON or its directory) and refuses it otherwise. It checks the manifest
and NPZ digests against that binding, the safe `npz_path`, the shared index digest and the absence
of local paths, then stages only `pairwise/extra_main_train/extra_main_train.json` and
`extra_main_train.npz`. The private `B.parquet` and `L.parquet` beside them are never staged.
The writer checks the request permission digests and contract columns, and scans every staged file for plaintext email.
It rejects diagnostic models, models with provisional cutoffs, and models trained with mined pairs.
The published fit pool must match the model's `fit_pool_task_content_sha256`.

The writer validates the merged layout in a staging directory before renaming the result.
The validation opens every Arrow dataset against the shared index and verifies the plan's file
digests, the model's bindings including `extra_main_train`, and `checksums.json`, and rejects
files that no manifest lists.
Files are hardlinked on the same volume and copied across volumes. The data license defaults to
`LICENSE-DATA`. See the [dataset inventory](../../docs/data.md#folder-layout).

## Count artifacts

Reuse unchanged common assets.
Build global author-table counts with the [count index producers](../intake/counts/README.md#global-name-count-index).
Build Open Researcher and Contributor ID (ORCID) prefix counts with the [ORCID producer](../intake/counts/README.md#orcid-prefix-evidence).

The reviewed tuple source reproduces the canonical artifact byte-for-byte:

```powershell
uv run --no-sync python scripts/intake/generate_canonical_name_tuples.py `
  --source s2and/data/s2and_unnormalized_filtered_name_tuples.txt `
  --output <fresh-output>/s2and_name_tuples_canonical.txt
```

Regenerate it only when the source or canonical rules change.

## Distribution and Arrow checks

The release workflow builds the source distribution and wheels, checks their inventories and
licenses, and exercises the native API on every wheel. Python 3.11 covers a source install and a
full bulk and incremental prediction smoke on the Linux x86-64 wheel. The workflow builds a
synthetic bundle with the `train` extra, then replays it in a clean runtime-only environment.
For a local packaging rehearsal, build one source distribution and one wheel for the local platform.
Set `$DistRoot` to a fresh external directory for an asset-only check.
Run from the repository root so Maturin reads `[tool.maturin]` in `pyproject.toml`.
Build for Python 3.11 to match the installed release smoke.

```powershell
$DistRoot = "$RunRoot\stages\local-dist"
uv run --no-project python scripts/dev/sync_version.py --check
uv build --sdist --out-dir $DistRoot --clear
uv run --no-project --python 3.11 --with 'maturin==1.14.1' maturin build `
  --interpreter python `
  --release `
  --locked `
  --compatibility pypi `
  --out $DistRoot
uv run --no-project python `
  scripts/release/verification/verify_production_model_distributions.py `
  --dist-dir $DistRoot `
  --source-root .
```

The verifier requires the runtime data files and license notices, and rejects packaged models, default model declarations, and data files that `pyproject.toml` does not declare. The install smokes cover everything else.

For a bounded local Arrow layout check:

```powershell
uv run python scripts/release/verification/validate_local_arrow_release.py `
  --release-root path/to/data_root
```

Use `scripts/intake/convert_to_arrow.py validate --dataset-dir ...` when a deep table
scan is required.

## Exact held-out metrics

Use the [public held-out command](../../docs/reproduce.md#evaluate-held-out-benchmarks).
The evaluator checks the plan digests, Arrow manifests, shared index, and recorded
development population. It verifies the held-out pair boundary and augmentation leakage.
Unknown signatures remain in prediction context and are excluded from supervised scores.

## Acceptance checks

Run these checks on the final complete model before publication.
Freeze their populations, thresholds, and workloads before you look at candidate scores.
Compare old and new models only on the same population and workload.
The owner reviews the [acceptance card](../../docs/release.md#acceptance-card) and any unresolved cases before publication.

### Subblocking quality

Run native subblocking on one reviewed Arrow block with the ORCID repair
disabled. Inspect subblock sizes and the share of repeated ORCID groups
preserved by the partition.

```powershell
uv run python scripts/release/verification/analyze_giant_block_subblocking.py `
  --arrow-dataset "$Root/benchmarks/REVIEWED_DATASET" `
  --block "REVIEWED_BLOCK" `
  --thresholds REVIEWED_MAXIMUM_SIZE `
  --output-dir "$RunRoot/reports/subblocking" `
  --random-seed REVIEWED_SEED `
  --component-members-parquet path/to/reviewed_components.parquet `
  --n-jobs 12
```

The component-members file needs `signature_id` and `candidate_component_key` columns.
Rows for signatures outside the block are ignored.
The sweep fails, and writes no report, if a subblock exceeds the threshold or a
reviewed component spans two subblocks.

### Promoted incremental performance

Run a bounded profile first:

```powershell
uv run --with psutil python scripts/release/verification/profile_promoted_incremental_arrow.py `
  --model-path "$Root/$Bundle" `
  --arrow-root path/to/reviewed_arrow_collection_root `
  --dataset REVIEWED_DATASET `
  --query-limit 400 `
  --max-seed-clusters 400 `
  --n-jobs 12 `
  --require-rust-release `
  --write-json "$RunRoot/reports/performance_evaluation_report.json"
```

With the released data in `s2and/data/`, use `--arrow-root s2and/data --dataset aminer`.
The report path must be new.
Add `--full-run` after the bounded run for a workload above the built-in query or seed limits.
The report records the workload and Rust extension identity.
It records per-run time, process-tree resident set size (RSS), and summary statistics.
Keep command logs beside the report.

## Installed release smoke

Before upload, use the [local acceptance copy](../../docs/release.md#accept-the-local-copy), not a
public download. Start a fresh Windows PowerShell session at the clean checkout of the accepted
`main` or `release/*` commit. Use the release workflow run awaiting `pypi` approval. Replace
`REVIEWED_DATASET` with a benchmark from `accepted-root/manifest.json` and the three placeholders
with distinct `signature_id` values from that benchmark's `signatures.arrow`: two seeds, then the
query. The smoke uses an 8 GiB budget.

~~~powershell
$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path .).Path
$RunRoot = (Resolve-Path (Read-Host 'Absolute path to RUN')).Path
$Root = (Resolve-Path (Join-Path $RunRoot 'accepted-root')).Path
$Bundle = Read-Host 'Model bundle dir (e.g. production_model_v1.5.1)'
$RunId = Read-Host 'Release workflow run ID'
$ExpectedSHA = git rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw 'Check the source checkout' }
$RunInfo = gh run view $RunId --json headBranch,headSha | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or ($RunInfo.headBranch -ne 'main' -and $RunInfo.headBranch -notlike 'release/*') -or
    $RunInfo.headSha -ne $ExpectedSHA) { throw 'Check the release run and checkout' }

$Attempt = Join-Path $RunRoot "smoke-$RunId-$([guid]::NewGuid())"
New-Item -ItemType Directory -Path $Attempt | Out-Null
$DistRoot = Join-Path $Attempt 'dist'
gh run download $RunId --name dist-s2and-windows-py3.11 --dir $DistRoot
if ($LASTEXITCODE -ne 0) { throw 'Wheel download failed' }
$Wheels = @(Get-ChildItem "$DistRoot\*.whl")
if ($Wheels.Count -ne 1) { throw 'Expected one tested Windows 3.11 wheel' }

$SmokeVenv = Join-Path $Attempt 'venv'
$SmokePython = "$SmokeVenv\Scripts\python.exe"
$PathConfig = Join-Path $Attempt 'path-config.json'
$PathConfigJson = @{ main_data_dir = $Root } | ConvertTo-Json
[IO.File]::WriteAllText($PathConfig, $PathConfigJson, (New-Object System.Text.UTF8Encoding($false)))
uv venv --python 3.11 $SmokeVenv
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
uv pip install --python $SmokePython $Wheels[0].FullName
if ($LASTEXITCODE -ne 0) { throw 'Wheel installation failed' }

$env:S2AND_PATH_CONFIG = $PathConfig
Push-Location $Attempt
try {
  & $SmokePython -I "$Repo\scripts\release\verification\smoke_installed_incremental_arrow.py" `
    release-candidate `
    --model-dir "$Root/$Bundle" `
    --data-root $Root `
    --dataset REVIEWED_DATASET `
    --signature-ids REVIEWED_SEED_1 REVIEWED_SEED_2 REVIEWED_QUERY
  if ($LASTEXITCODE -ne 0) { throw 'Installed release smoke failed' }
} finally {
  Pop-Location
}
~~~

Success reports `bulk_pair_count: 3`, `bulk_signature_count: 3`,
`arrow_promoted_incremental: 1`, `query_view: raw_arrow`, and
`signature_count: 3`. After publication, optionally repeat the smoke against PyPI
in a second empty environment:

```powershell
$PublicSmokeVenv = Join-Path $Attempt 'public-venv'
$PublicSmokePython = "$PublicSmokeVenv\Scripts\python.exe"
$Version = (Get-Content -Raw (Join-Path $Repo 'VERSION')).Trim()
uv venv --python 3.11 $PublicSmokeVenv
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
uv pip install --python $PublicSmokePython `
  --refresh `
  --default-index https://pypi.org/simple `
  "s2and==$Version"
if ($LASTEXITCODE -ne 0) { throw 'Package installation failed' }
```

Repeat the `Push-Location` through `Pop-Location` block with `$PublicSmokePython` in place of
`$SmokePython`. Keep the same path config, model, data root, dataset and signature IDs.
