# Installation

This document covers the fuller install and setup options for S2AND.

## Requirements

- Python `3.11`, `3.12`, or `3.13`
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- Rust, if you are working from a source checkout or building the native extension from source:
  [`rustup`](https://www.rust-lang.org/tools/install)

The `s2and` wheel includes `s2and._s2and_rust`. Installing a supported wheel needs no Rust compiler.
Source installations compile the extension from the same source archive.

If you are building the Rust extension from source, install OS prerequisites first.

Ubuntu / Debian / WSL2:

```bash
sudo apt-get update
sudo apt-get install -y build-essential pkg-config libgomp1
```

Windows:

- Install Visual Studio Build Tools with the `Desktop development with C++` workload.

Toolchain sanity check:

```bash
uv --version
rustc --version
cargo --version
```

## Package install

> **Update at v1.3 release:** Runtime `1.0.0` is not on PyPI yet.
> Install the latest `1.0.0` beta with `uv pip install --pre s2and`, or use the checkout flow below.

Runtime install:

```bash
uv pip install "s2and==1.0.0"
```

The `s2and==1.0.0` distribution supports model/public-data version `1.3`.

## Repo checkout

Download the model, the index, and the data from S3 with [the data guide](data.md#download).

Install repo dependencies into the project environment (`.venv`), building
the Rust extension:

```bash
uv sync               # runtime
uv sync --extra train # runtime plus training (hyperparameter search)
uv sync --extra dev   # runtime plus training, plots, and the test, lint, and build tools
```

To choose the interpreter or work in an activated environment instead, create
it first, activate it, and sync with `--active`:

```bash
uv venv --python 3.11

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
. .venv\Scripts\Activate.ps1

# Windows CMD
.venv\Scripts\activate.bat

uv sync --active --extra dev
```

The `dev` extra includes everything the tests need. You can install each of the other extras on its own.

- `train` installs `hyperopt` for [pairwise and clustering training](training.md).
- `plots` installs `matplotlib`, `seaborn`, `shap`, and `pillow` for the plots of `s2and.eval.pairwise_eval` and the plotting scripts.
- `orcid-counts` installs `orjson` for [ORCID prefix counts](../scripts/intake/counts/generate_orcid_name_prefix_counts.py).
- `author-counts` installs `boto3` and `duckdb` for [Athena author counts](../scripts/intake/counts/generate_author_counts_from_athena.py).

## Build the Rust extension from source

`uv sync --extra dev` builds the unified `s2and` package and installs it
into the project environment, and syncing `uv run` commands rebuild it after
ordinary Rust edits. The test suite stops before collection if the installed
extension was built from different native sources than the checkout.

If a rebuild is missed, force a refresh:

```bash
uv sync --extra dev --reinstall-package s2and
```

If a forced reinstall still reports a mismatch (for example after edits that
preserve timestamps, or after switching checkouts that share
`CARGO_TARGET_DIR`), clear the local crates' cached release artifacts and
repeat the forced refresh:

```bash
uv run --no-sync cargo clean -p s2and_rust -p cld2 -p cld2-sys --manifest-path s2and_rust/Cargo.toml --release
```

Notes:

- If you just installed Rust with `rustup` in the current shell, load its environment first if needed.
- Keep the Python code and native extension from the same checkout.
- Editable builds place the extension inside `s2and/`. After switching revisions, force a reinstall.

How rebuild detection and the source digest work is described in
[native build troubleshooting](development.md#native-build-troubleshooting).

## Running repo scripts

Run repository scripts with:

```bash
uv run python path/to/script.py
```

The command rebuilds the extension when its inputs change.
Use `uv run --no-sync python` only in an environment that you already synchronized.

For expensive model jobs, follow the [bounded model run instructions](development.md#bounded-model-runs).

## WSL notes

- Some Ubuntu images do not provide a `python` alias by default. Use `python3` for system-Python commands when needed.
- On repo paths mounted from Windows, `uv` may warn about failed hardlinks. To suppress that and avoid repeated warnings, set `UV_LINK_MODE=copy` before `uv sync` or `uv pip install`.
