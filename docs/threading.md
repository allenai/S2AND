# Threading and parallelism

S2AND uses multiple libraries that can each create their own thread pools (Rust Rayon, LightGBM/OpenMP, BLAS, etc.).
If those pools are configured independently, runs can oversubscribe CPU cores and show higher-than-expected CPU usage.

This doc describes the intended “single knob” behavior and the practical rules to keep thread counts predictable.

## Single knob: `n_jobs`

Within the Python API, treat `n_jobs` as the canonical concurrency setting for a run:

`n_jobs=None` selects one worker. Negative integers follow sklearn semantics
(`-1` means all CPUs); zero, booleans, strings, and floats are rejected.

Defaults differ by entry point: `ANDData(...)` uses `n_jobs=1`, a newly
constructed `Clusterer(...)` uses `n_jobs=16`, and a bundle loaded with
`load_production_model(...)` keeps the bundle's stored `n_jobs=1` unless you
pass `n_jobs=N` (or set `clusterer.n_jobs` later); otherwise production scoring
is single-threaded.

- **Rust Arrow routes**: Python passes `num_threads=n_jobs` into the Rust extension for batch constraints + featurization.
- **Production model scoring**: `Clusterer.n_jobs` propagates into the underlying
  estimators. `NativeLightGBMBinaryClassifier` passes its configured `n_jobs` to
  `RustLightGBMBooster`, which scores through Rayon. OpenMP does not control this
  inference path.
- **Python preprocessing**: `ANDData(n_jobs=...)` controls the limited (and platform-dependent) pooling used in some
  preprocessing phases (see “Python preprocessing parallelism” below).

`Clusterer.n_jobs` updates estimators that expose an `n_jobs` parameter.
Serial estimators, including decision trees inside fitted random forests, stay serial.

### Batched model scoring

On x86-64 CPUs with AVX2, eligible numerical models evaluate 128 or 256 rows
together per Rayon work item. Smaller tails use the model's existing traversal.
Fused pair scoring uses the same kernel inside each featurization worker.
Both routes keep the original tree order.

The batched kernel accepts forests with at least 16 trees and a largest tree
of 8 to 256 leaves. It accepts numerical splits with ordinary or NaN missing
handling, up to 256 input features, and at most 255 distinct thresholds per
feature. The sum of those threshold counts must fit within 8,192, which caps
the split masks at 512 KiB per active scoring thread. Eligibility depends on
the fitted trees. Training examples per leaf have no direct effect.

Each spawned process loads its own booster. With an outer process pool, divide
the available compute threads among workers using `n_jobs` per process. For
eight available compute threads, four processes can each use `n_jobs=2`.
Warm workers reuse their loaded models across batches.

## Python preprocessing parallelism

S2AND has two main Python preprocessing phases that can dominate end-to-end runtime:

1. **Papers**: `preprocess_paper_1` (title/author normalization + word ngrams; and venue/journal normalization when `preprocess=True`)
2. **Signatures**: `ANDData.preprocess_signatures` (normalization + feature creation)

**Current default behavior:**

- **Linux / WSL2**: use a process pool for **Papers** when `n_jobs > 1`; run **Signatures** serial.
- **Windows/macOS (native)**: run **Papers** serial (even if `n_jobs > 1`); run **Signatures** serial.

Rationale (high level): `preprocess_paper_1` is CPU-bound and benefits from `fork` multiprocessing on Linux, while
`spawn` platforms (Windows/macOS) pay heavy import/pickle overhead. For signature preprocessing,
the overhead of shipping large Python objects around dominates, so pooling is net negative.

Pair featurization (`many_pairs_featurize`, `featurize`) runs in the Rust featurizer on
Rayon threads, using `n_jobs`.

`build_training_anddata_from_arrow` skips Python paper preprocessing and uses
Rust Rayon. See [Build a Rust-backed training dataset](training.md#build-a-rust-backed-training-dataset).

## Recommended run setup

1. **Pick one `n_jobs`** and use it everywhere:
   - `ANDData(..., n_jobs=N)`
   - `clusterer.n_jobs = N` (or pass `n_jobs=N` when constructing `Clusterer`)

2. **Set thread environment variables before imports.** See the
   [environment variable reference](environment.md#threading--parallelism).

   Keep Basic Linear Algebra Subprograms (BLAS) and NumExpr pools at one thread
   by default. Rayon and OpenMP already parallelize the main inference and
   training work. Helper pools can oversubscribe CPUs when they run inside those
   phases. Increase the helper budget only when profiling shows a benefit.

   Pairwise training, linker training, and the promoted incremental profiler
   overwrite `OMP_NUM_THREADS` after import using their `n_jobs` settings.
   `train_pairwise.py`, `train_linker_and_finalize.py`, and
   `profile_promoted_incremental_arrow.py` require `--n-jobs`.
   Set the script's allocation explicitly. The parent setting still matters for runtimes that initialize
   before the override.
   [Pairwise trainer](../scripts/pairwise/train_pairwise.py) ·
   [Linker trainer](../scripts/linker/train_linker_and_finalize.py) ·
   [Profiler](../scripts/release/verification/profile_promoted_incremental_arrow.py)

   For release jobs, follow the [operating rules](release.md#operating-rules).

3. **Choose one parallelism layer per phase.** Let Rayon handle Rust batch
   featurization and production scoring. Avoid additional pools around
   featurization and concurrent `predict_proba()` calls from outer workers.

   - **One S2AND process uses the available thread budget.**

     ```bash
     export PYTHONUNBUFFERED=1
     export OMP_NUM_THREADS=36
     export MKL_NUM_THREADS=1
     export OPENBLAS_NUM_THREADS=1
     export NUMEXPR_NUM_THREADS=1
     export RAYON_NUM_THREADS=36

     uv run python your_script.py --n_jobs 36
     ```

     `--n_jobs 36` controls production Rust inference concurrency.
     `OMP_NUM_THREADS=36` sets the budget for any OpenMP phases in the same job.
     Set `OMP_NUM_THREADS=1` when the process only uses the Rust inference route.

   - **An outer scheduler or worker pool supplies concurrency.**

     ```bash
     export PYTHONUNBUFFERED=1
     export OMP_NUM_THREADS=1
     export MKL_NUM_THREADS=1
     export OPENBLAS_NUM_THREADS=1
     export NUMEXPR_NUM_THREADS=1
     export RAYON_NUM_THREADS=1

     uv run python your_worker_script.py --n_jobs 1
     ```

     With `W` workers and a budget of `N` logical CPUs, allocate up to
     `floor(N / W)` inner threads per worker, often one.

4. **Set `PYTHONUNBUFFERED=1` to flush logs promptly.**

## Rust Rayon pool lifetime

The Rust extension caches up to eight Rayon thread pools, keyed by thread count.
Adding a ninth cached thread count evicts the least recently used entry.
Worker threads stay alive while their pool is retained by the cache or an active
call, including between calls for cached pools. Idle workers should not consume
CPU, but thread-count tools may show more threads than the current call requests.

If you need to guarantee that all worker threads fully exit between runs, use process boundaries (run each workload in a
fresh Python process).
