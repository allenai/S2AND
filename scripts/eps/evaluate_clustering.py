"""Select EPS on eps_cal or compare predeclared development fits."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from s2and._atomic_io import replace_json, write_fresh_json
from s2and._sha256 import sha256_file
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.production_bundle_contract import PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES
from scripts.common.arrow_roots import read_json_object
from scripts.common.block_roles import load_block_roles
from scripts.common.bundle_hashes import SHIPPED_MANIFEST_SHA256
from scripts.common.distance_policy import DISTANCE_POLICY_VERSION
from scripts.common.identity_ledger import IdentityLedger, load_identity_ledger
from scripts.eps import sweep_eps_on_linking_gold as sweep
from scripts.eps.clustering_metrics import (
    MIXED_WEIGHT,
    Fits,
    Panel,
    block_score,
    compare_fits,
    first_names,
    select_eps,
)
from scripts.eps.compare_assignments import _read_block_file, role_files

# Canonical, seed-independent LightGBM parameters of the large-block study's C heads.
CONTROL_PARAMETERS_SHA256 = "731db6bcec277c7062e9035a05dbc42bc4754f10051173f80da520e7d4303100"


def _without_seeds(parameters: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        head: {k: v for k, v in params.items() if k not in {"random_state", "seed"} and not k.endswith("_seed")}
        for head, params in parameters.items()
    }


def control_parameters(v14_model: Path) -> dict[str, dict[str, Any]]:
    """Recover the historical C recipe for fresh development fits, without copying any fitted model or cut."""
    manifest = v14_model / "manifest.json"
    if sha256_file(manifest) != SHIPPED_MANIFEST_SHA256:
        raise ValueError("Extract the development control from the shipped 1.4 bundle")
    relative = PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES["pairwise_training_config"]
    config = v14_model / relative
    if sha256_file(config) != read_json_object(manifest)["sha256"][relative]:
        raise ValueError("Training parameters do not match the shipped 1.4 manifest")
    parameters = _without_seeds(read_json_object(config)["fixed_parameters"])
    # C recorded this explicitly. The main head of 1.4 inherited it from PairwiseModeler.
    parameters["main"]["monotone_constraints_method"] = "advanced"
    if canonical_json_digest(parameters) != CONTROL_PARAMETERS_SHA256:
        raise ValueError("The recovered parameters differ from the historical C recipe")
    return parameters


def _blocks(ledger: IdentityLedger, role: str, *, screen_limit: int | None = None) -> list[str]:
    if role not in {"eps_cal", "dev_test"}:
        raise ValueError("Expected a frozen development cohort")
    blocks = ledger.role_blocks(role)
    if screen_limit is not None:
        blocks = [b for b in blocks if ledger.evidence.blocks[b]["signature_count"] <= screen_limit]
        if not blocks:
            raise ValueError(f"No {role} blocks qualify for this pairwise screen")
    return blocks


def _selection(path: Path, ledger: IdentityLedger) -> dict[str, Any]:
    result = read_json_object(path)
    if result["role"] != "eps_cal" or any(result.get(k) != v for k, v in ledger.bindings.items()):
        raise ValueError(f"Calibration must use the same frozen eps_cal role: {path}")
    return result


def _sweep_role(args: argparse.Namespace, ledger: IdentityLedger) -> None:
    """Run one predeclared panel, resuming only matching completed blocks."""
    model_sha = sha256_file(args.model_path / "manifest.json")
    linkage = read_json_object(args.model_path / "clusterer.json")["cluster_model"]
    screen_limit = args.batching_threshold if args.screen else None
    if args.calibration is None:
        role = "eps_cal"
        cuts = sweep.eps_grid(args.eps_values)
        if sum(e > linkage.get("large_merge_eps", -1) for e in cuts) < 2:
            raise ValueError("Calibration needs at least two deployable EPS values")
    else:
        role = "dev_test"
        result = _selection(args.calibration, ledger)
        if (
            result["model_manifest_sha256"] != model_sha
            or result["batching_threshold"] != args.batching_threshold
            or bool(result.get("screen")) != args.screen
        ):
            raise ValueError("Use the calibrated model, route and batching threshold for dev_test")
        cuts = [result["selected_eps"]]
    blocks = _blocks(ledger, role, screen_limit=screen_limit)
    args.sweep_root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.sweep_root / "sweep.log", encoding="utf-8")],
    )
    pairs = signatures = 0
    assignments, digests = {}, {}
    dirs = ledger.evidence.dataset_dirs(blocks)
    for index, block in enumerate(blocks, 1):
        dataset = ledger.evidence.blocks[block]["dataset"]
        out = args.sweep_root / dataset
        print(f"{role} {index}/{len(blocks)} {dataset}", flush=True)
        if (out / "summary.json").is_file():
            summary = _read_block(ledger, block, args.sweep_root, model_sha, screen=args.screen)
            plan = summary["plan"]
            if plan["eps_values"] != cuts or plan["batching_threshold"] != args.batching_threshold:
                raise ValueError(f"Incompatible completed sweep for {dataset}. Use a fresh output root")
        else:
            options = argparse.Namespace(**vars(args))
            options.dataset, options.output_dir, options.role = dataset, out, role
            options.arrow_root = ledger.evidence.snapshot_root
            options.eps_values = cuts
            options.write_assignments = role != "eps_cal" and not args.screen
            # A role sweep always covers whole blocks. Only --dry-run stops before scoring.
            options.compute_missing_dists = options.allow_full_run = not args.dry_run
            if args.distance_cache_dir:
                options.distance_cache_dir = args.distance_cache_dir / dataset
            summary = sweep.run(options, ledger, dataset_root=dirs[block])
            plan = summary["plan"]
        signatures += plan["executed_signature_count"]
        pairs += plan["executed_pair_count"]
        if role != "eps_cal" and not args.dry_run and not args.screen:
            relative = sweep.assignment_file(cuts[0])
            if str(relative) not in summary["outputs"]:
                raise ValueError(f"Missing development assignments for {dataset}. Use a fresh sweep root")
            assignments[block] = (Path(dataset) / relative).as_posix()
            digests[block] = summary["outputs"][str(relative)]
    if assignments:
        replace_json(
            args.sweep_root / "assignments.json",
            {
                **ledger.bindings,
                "role": role,
                "model_manifest_sha256": model_sha,
                "eps": cuts[0],
                "batching_threshold": args.batching_threshold,
                "blocks": assignments,
                "sha256": digests,
                "orcid_hidden": True,
            },
            private=True,
        )
    print(json.dumps({"role": role, "blocks": len(blocks), "signatures": signatures, "pairs": pairs, "eps": cuts}))


def _read_block(
    ledger: IdentityLedger, block: str, root: Path, model_sha256: str, *, screen: bool = False
) -> dict[str, Any]:
    """Only resume complete sweeps of this cohort using the same model and distance policy."""
    dataset = ledger.evidence.blocks[block]["dataset"]
    role = ledger.roles.role_for(block)
    summary = read_json_object(root / dataset / "summary.json")
    plan = summary.get("plan", {})
    ledger.roles.require_bindings(plan, {block}, context=dataset)
    if any(plan.get(key) != value for key, value in ledger.bindings.items()):
        raise ValueError(f"Wrong frozen identity evidence for {dataset}")
    if (
        plan["dataset"] != dataset
        or plan["role"] != role
        or plan["distance_policy_version"] != DISTANCE_POLICY_VERSION
        or plan["route"] != ("screen" if screen else "production")
        or plan["limited_run"]
        or plan["clustering_source"] != sweep.CLUSTERING_SOURCE
        or plan["use_orcid_subblocking"]
        or not plan["suppress_orcid_constraints"]
        or plan["model_manifest_sha256"] != model_sha256
    ):
        raise ValueError(f"Expected a full ORCID-hidden production sweep of the same model on {role}: {dataset}")
    return summary


def _panel(
    ledger: IdentityLedger, role: str, root: Path, model_sha256: str, *, screen_limit: int | None = None
) -> tuple[dict[float, Panel], int]:
    """Load every block in a frozen role, including unscored blocks for count drift."""
    grid: dict[float, Panel] = {}
    threshold = 0
    for block in _blocks(ledger, role, screen_limit=screen_limit):
        summary = _read_block(ledger, block, root, model_sha256, screen=screen_limit is not None)
        plan = summary["plan"]
        cuts = plan["eps_values"]
        if not grid:
            threshold = plan["batching_threshold"]
            grid = {eps: {} for eps in cuts}
        if (
            cuts != list(grid)
            or plan["batching_threshold"] != threshold
            or (screen_limit is not None and threshold != screen_limit)
        ):
            raise ValueError(f"Inconsistent EPS grid or batching threshold at {block}")
        for row in summary["rows"]:
            grid[row["eps"]][block] = row
    return grid, threshold


def calibrate(
    ledger: IdentityLedger, model: Path, sweeps: Path, *, draws: int, seed: int, screen_limit: int | None = None
) -> dict[str, Any]:
    """Choose EPS for one freshly fitted model without reading any comparator or development outcomes."""
    manifest = model / "manifest.json"
    hashes = read_json_object(manifest)["sha256"]
    model_sha = sha256_file(manifest)
    training_path = PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES["pairwise_training_config"]
    for path in (training_path, "clusterer.json"):
        if sha256_file(model / path) != hashes[path]:
            raise ValueError(f"Model input does not match its manifest: {path}")
    config = read_json_object(model / training_path)
    # Changing the sample seed or pair limits changes the fit population even under one data plan.
    population = {
        key: config[key]
        for key in (
            "model_plan_content_sha256",
            "data_random_seed",
            "train_pairs_size",
            "validation_pairs_size",
            "input_artifact_hashes",
            "unknown_signature_inputs",
        )
    }
    seeds = config["model_random_seeds_by_head"]
    if seeds["main"] != seeds["nameless"]:
        raise ValueError("Use a paired --model-seed for both fresh heads")
    linkage = read_json_object(model / "clusterer.json")["cluster_model"]
    grid, threshold = _panel(ledger, "eps_cal", sweeps, model_sha, screen_limit=screen_limit)
    # A large-merge cut must be strictly lower than the bundle's deployable EPS.
    eligible = {eps: rows for eps, rows in grid.items() if eps > linkage.get("large_merge_eps", -1)}
    recipes = _without_seeds(config["fixed_parameters"])
    settings = {k: v for k, v in linkage.items() if k != "eps"}
    if screen_limit is not None and config["fixed_parameters_model_seed"] != seeds["main"]:
        raise ValueError("Refit screen arms with --model-seed so component seeds are paired")
    return {
        **ledger.bindings,
        "model_manifest_sha256": model_sha,
        "model_plan_content_sha256": config["model_plan_content_sha256"],
        "training_population_sha256": canonical_json_digest(population),
        "model_seed": seeds["main"],
        "recipe_sha256": canonical_json_digest([recipes, settings]),
        "head_parameters_sha256": canonical_json_digest(recipes),
        "linkage": settings,
        "batching_threshold": threshold,
        "role": "eps_cal",
        "screen": screen_limit is not None,
        "metric": "log1p_author_unhappiness",
        "mixed_weight": MIXED_WEIGHT,
        "excluded_eps": sorted(grid.keys() - eligible.keys()),
        **select_eps(eligible, draws=draws, seed=seed),
    }


def _reference(ledger: IdentityLedger, path: Path) -> tuple[Panel, str]:
    blocks = _blocks(ledger, "dev_test")
    files = role_files(path, ledger, "dev_test", require_binding=True)
    dirs = ledger.evidence.dataset_dirs(blocks)
    reference = {}
    digests = {}
    for block in blocks:
        assignments = _read_block_file(files[block])
        eligible = ledger.for_block(block, dataset_dir=dirs[block])
        eligible.require_signatures(assignments)
        gold = eligible.scored()
        reference[block] = block_score(gold, assignments, first_names(dirs[block], gold))
        digests[block] = canonical_json_digest(assignments)
    return reference, canonical_json_digest(digests)


def compare(
    ledger: IdentityLedger, v14: Path | None, fits: list[list[str]], *, draws: int, seed: int
) -> dict[str, Any]:
    """Screen paired refits against C or compare complete models with shipped 1.4."""
    if draws < 1 or seed < 0:
        raise ValueError("Bootstrap draws must be positive and the seed nonnegative")
    screen = v14 is None
    arms: dict[str, Fits] = defaultdict(dict)
    selections: dict[str, dict[int, Any]] = defaultdict(dict)
    recipes: dict[str, str] = {}
    cohorts = set()
    for arm, selection, root in fits:
        result = _selection(Path(selection), ledger)
        s, eps = result["model_seed"], result["selected_eps"]
        if s in arms[arm] or recipes.setdefault(arm, result["recipe_sha256"]) != result["recipe_sha256"]:
            raise ValueError(f"Use unique fit seeds and the same recipe within {arm}")
        if result["screen"] != screen:
            raise ValueError("Supply --v14-assignments only for complete development fits")
        if screen and arm == "control" and result["head_parameters_sha256"] != CONTROL_PARAMETERS_SHA256:
            raise ValueError("Use the historical C parameters for the development control")
        cohorts.add(
            (
                result["training_population_sha256"],
                result["batching_threshold"],
                tuple(r["eps"] for r in result["curve"]),
                canonical_json_digest(result["linkage"]) if screen else None,
            )
        )
        grid, threshold = _panel(
            ledger,
            "dev_test",
            Path(root),
            result["model_manifest_sha256"],
            screen_limit=result["batching_threshold"] if screen else None,
        )
        if list(grid) != [eps] or threshold != result["batching_threshold"]:
            raise ValueError(f"Replay only the calibrated EPS and batching threshold on dev_test: {selection}")
        arms[arm][s] = grid[eps]
        selections[arm][s] = {
            "eps": eps,
            "boundary": result["boundary_minimum"],
            "calibration_sha256": sha256_file(Path(selection)),
            "model_manifest_sha256": result["model_manifest_sha256"],
            "recipe_sha256": result["recipe_sha256"],
        }
    if len(cohorts) != 1 or len({frozenset(rows) for rows in arms.values()}) != 1:
        raise ValueError("Pair all arms on the same seeds, population, grid, route and batching threshold")
    report: dict[str, Any] = {
        **ledger.bindings,
        "role": "dev_test",
        "fits": selections,
        "bootstrap": {"unit": "scored block, paired across all fits", "draws": draws, "seed": seed},
    }

    def paired(candidate: Fits, reference: Fits) -> dict[str, Any]:
        return compare_fits(candidate, reference, draws=draws, seed=seed, strata=ledger.roles.block_strata)

    if v14 is None:
        if "control" not in arms or len(arms) < 2 or len(arms["control"]) != 2:
            raise ValueError("Compare named arms with the historical control on two paired seeds")
        report["versus_control"] = {
            name: paired(rows, arms["control"]) for name, rows in arms.items() if name != "control"
        }
    else:
        reference, digest = _reference(ledger, v14)
        report["v14_assignments_sha256"] = digest
        report["versus_v14"] = {name: paired(rows, dict.fromkeys(rows, reference)) for name, rows in arms.items()}
        if "base" in arms:
            report["versus_base"] = {name: paired(rows, arms["base"]) for name, rows in arms.items() if name != "base"}
    return report


def _comparison_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Show whether the screen actually measured the larger non-giant blocks."""
    scopes = result["scopes"]
    keys = ("scored_blocks", "delta_u_pts", "ci95_pts")
    return {
        scope: {key: scopes[scope][key] for key in keys} if scope in scopes else None
        for scope in ("pooled", "6001-15000")
    }


def main(argv: list[str] | None = None) -> None:
    """Write a private calibration or paired development report."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    control = commands.add_parser("control", help="Export seed-free historical C parameters for --fixed-parameters.")
    control.add_argument("--v14-model", type=Path, required=True)
    control.add_argument("--output-json", type=Path, required=True)
    run = commands.add_parser("sweep", help="Plan or run a complete eps_cal grid or frozen dev_test replay.")
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--eps-values", nargs="+", type=float, help="Exact eps_cal search grid.")
    mode.add_argument("--calibration", type=Path, help="Use this EPS selection for dev_test.")
    run.add_argument(
        "--screen", action="store_true", help="Use only pairwise heads on blocks within the batching threshold."
    )
    run.set_defaults(
        route="production",
        max_subblocks=None,
        overwrite_dists=False,
        pair_chunk_size=1_000_000,
    )
    run.add_argument("--dry-run", action="store_true", help="Write each block's plan without scoring.")
    run.add_argument("--n-jobs", type=int, required=True)
    run.add_argument("--batching-threshold", type=int, default=15_000)
    run.add_argument("--total-ram-bytes", type=int, default=None)
    run.add_argument("--distance-cache-dir", type=Path)
    cal = commands.add_parser("calibrate", help="Minimize pooled author unhappiness on eps_cal.")
    cal.add_argument("--screen-limit", type=int, help="Batching threshold for the two-seed pairwise comparison.")
    for sub in (run, cal):
        sub.add_argument("--sweep-root", required=True, type=Path)
        sub.add_argument("--model-path", required=True, type=Path)
    dev = commands.add_parser("compare", help="Evaluate preselected EPS values on dev_test.")
    dev.add_argument("--v14-assignments", type=Path)
    dev.add_argument("--fit", action="append", nargs=3, required=True, metavar=("ARM", "CALIBRATION", "DEV_ROOT"))
    for sub in (run, cal, dev):
        sub.add_argument("--block-role-assignments", required=True, type=Path)
        sub.add_argument("--identity-evidence", required=True, type=Path)
    for sub in (cal, dev):
        sub.add_argument("--draws", type=int, default=10000)
        sub.add_argument("--bootstrap-seed", type=int, default=42)
        sub.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "control":
        parameters = control_parameters(args.v14_model)
        write_fresh_json(args.output_json, parameters, private=True)
        print(json.dumps({"head_parameters_sha256": canonical_json_digest(parameters)}))
        return
    ledger = load_identity_ledger(args.identity_evidence, load_block_roles(args.block_role_assignments))
    if args.command == "sweep":
        _sweep_role(args, ledger)
        return
    if args.output_json.exists():
        raise FileExistsError(f"Use a new report path: {args.output_json}")
    if args.command == "calibrate":
        report = calibrate(
            ledger,
            args.model_path,
            args.sweep_root,
            draws=args.draws,
            seed=args.bootstrap_seed,
            screen_limit=args.screen_limit,
        )
        summary = {key: report[key] for key in ("blocks", "model_seed", "selected_eps", "boundary_minimum")}
    else:
        report = compare(ledger, args.v14_assignments, args.fit, draws=args.draws, seed=args.bootstrap_seed)
        summary = {
            comparison: {arm: _comparison_summary(result) for arm, result in report[comparison].items()}
            for comparison in ("versus_v14", "versus_base", "versus_control")
            if report.get(comparison)
        }
    write_fresh_json(args.output_json, report, private=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
