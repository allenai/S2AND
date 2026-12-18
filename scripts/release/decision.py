"""Combine one frozen comparison, its blind study, and the required case reviews."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from s2and._atomic_io import write_fresh_json
from s2and._sha256 import sha256_file
from scripts.common.arrow_roots import read_json_object
from scripts.common.block_roles import ROLE_SHA256_FIELD
from scripts.common.bundle_hashes import SHIPPED_MANIFEST_SHA256
from scripts.common.identity_ledger import EVIDENCE_SHA256_FIELD
from scripts.common.release_evidence import owner_disposition
from scripts.eps.changes import EVENT_REVIEWS, mandatory_profiles

Row = dict[str, Any]


def decide(
    card_path: Path,
    draw_path: Path,
    *,
    result: Path | None,
    archive: Path | None,
    review: Path | None,
    owner_decision: Path | None = None,
) -> Row:
    """Stop verified failures, hold missing evidence and leave advisory diagnostics visible."""
    card, draw = (read_json_object(path) for path in (card_path, draw_path))
    role = card["role"]
    final = role == "final_test"
    study = "linker" if final else "clustering"
    bindings = {k: card[k] for k in (ROLE_SHA256_FIELD, EVIDENCE_SHA256_FIELD)}
    draw_sha = sha256_file(draw_path)
    if (
        role not in ("dev_test", "final_test")
        or draw["role"] != role
        or draw["study"] != study
        or any(draw[k] != v for k, v in bindings.items())
        or card["arms"] != draw["arms"]
        or card["arms"]["incumbent"]["model_manifest_sha256"] != SHIPPED_MANIFEST_SHA256
        or card["arms"]["candidate"]["model_manifest_sha256"] == SHIPPED_MANIFEST_SHA256
        or (not final and card["blind_draw_sha256"] != draw_sha)
    ):
        raise ValueError("Use the card and draw for the same candidate and shipped 1.4 replays")
    if final and archive is not None:
        raise ValueError("Historical evidence belongs only to development")

    stop: list[str] = []
    hold: list[str] = []
    warnings: list[str] = list(draw.get("warnings", [])) if final else []
    linker_supported = False
    profiles = {f"{kind}/{i}" for kind in ("join_profiles", "split_profiles") for i in range(len(card[kind]))}
    # Every flagged profile stays a valid case, but only these need a review before CLEAR.
    mandatory = {
        f"{action}_profiles/{i}"
        for action in ("join", "split")
        for i in mandatory_profiles(card[f"{action}_profiles"], joins=action == "join")
    }
    required: set[str] = set()
    result_sha = sha256_file(result) if result else None
    (stop if final else hold).extend(card["card_failures"])
    if card["unmeasured_bands"]:
        hold.append("Missing required size bands")
    if final and card["count_reviews"]:
        # Judges see development changes only. A sealed count change is covered by the development review.
        moved = " and ".join(card["count_reviews"])
        warnings.append(f"Sealed cluster count changed past the review limit ({moved} events)")
    for action in ("join", "split"):
        cases = card[f"{action}_profiles"]
        if unlisted := sum(case["unlisted_pairs"] for case in cases):
            total = sum(case["new_pairs"] for case in cases)
            warnings.append(
                f"Review all fragments in flagged {action} profiles. {unlisted}/{total} changed pairs "
                "are outside the listed events."
            )
    if not final:
        if archive is None:
            hold.append("Missing historical comparison")
        else:
            history = read_json_object(archive)
            if history["draw_sha256"] != draw_sha:
                raise ValueError("The historical comparison must follow the exact development draw")
            for name in ("bank", "pilot100"):
                panel = history[name]
                if not panel["measured"]:
                    warnings.append(f"{name} unmeasured")
                elif panel["changed"]:
                    warnings.append(f"{name} has {panel['changed']} historical transitions to inspect")
    if draw.get("status") == "hold":
        hold.append("Reconcile one-sided captures")
    elif result is None:
        hold.append("Missing blind study result")
    else:
        scored = read_json_object(result)
        if scored["study"] != study or scored["role"] != role or scored["draw_sha256"] != draw_sha:
            raise ValueError("Blind result must score this exact draw")
        linker_supported = scored.get("linker_supported") is True
        if scored["status"] == "stop":
            stop.append("Worse paired linker cost")
        elif scored["status"] == "investigate" and not final:
            required.add("concern/ordinary_missing_label")
        elif scored["status"] != ("clear" if final else "diagnostic"):
            hold.append("Blind study failed controls or has unresolved evidence")
        elif final and not linker_supported:
            hold.append("Rescore the frozen judgments with the decisive coverage checks")
        if final:
            for view, section in scored.get("views", {}).items():
                if section["outcome"] == "parity" and section["blocks"] == 1:
                    warnings.append(f"{view} linker parity covers only one block.")
        else:
            for direction, section in scored.get("missing_gold", {}).items():
                if section.get("supported") is False and section["population"]:
                    warnings.append(f"Insufficient decisive support for ordinary missing-label changes ({direction})")
            for name, cell in draw.get("cells", {}).items():
                if cell["excluded"]:
                    total = cell["excluded"] + cell["same"] + cell["different"] + cell["missing"]
                    warnings.append(
                        f"{name} eligibility excluded {cell['excluded']}/{total} ordinary changed pairs. "
                        f"The blind sample represents {cell['missing']} eligible pairs with missing labels."
                    )
        if not final and any(name in draw for name in EVENT_REVIEWS.values()):
            # Joins and splits are judged together under the 2:1 pair cost. Each alone can look poor
            # because most events move a piece that the incumbent also placed somewhere.
            events = scored.get("event_review") or {}
            if not events.get("supported"):
                hold.append("Too few changed events were decided to judge the count change")
            elif not events.get("passed"):
                hold.append("Changed events have worse paired cost than the incumbent")

    pooled = card["paired"]["scopes"]["pooled"]
    card_sha = sha256_file(card_path)
    delta = pooled["delta_u_pts"]
    worse = delta is not None and delta > 0
    owner = None
    if owner_decision is not None:
        if not worse:
            raise ValueError("An owner tradeoff decision applies only to increased pooled author unhappiness")
        owner = read_json_object(owner_decision)
        if owner_disposition(owner, card_sha) == "reject":
            stop.append("Release owner rejected the increase in author unhappiness")
    elif worse:
        hold.append("Missing release owner decision on increased author unhappiness")
    elif delta is None:
        hold.append("Unmeasured pooled author unhappiness")

    findings = {}
    if review:
        reviewed = read_json_object(review)
        if reviewed["card_sha256"] != card_sha:
            raise ValueError("Review the exact card that generated these cases")
        findings = reviewed["cases"]
        for key, case in findings.items():
            if key not in profiles and not key.startswith("concern/") and not (worse and key == "author_loss"):
                raise ValueError(f"Unknown review case {key}")
            verdict = case["verdict"]
            if verdict not in {"supported", "harmful", "unresolved"} or not case["evidence"].strip():
                raise ValueError("Each finding needs a disposition and a reference to its independent evidence")
            if verdict == "harmful":
                stop.append(f"Verified severe harm in {key}")
            elif verdict == "unresolved":
                hold.append(f"Unresolved review of {key}")
            elif (
                key == "concern/ordinary_missing_label" and key in required and case.get("result_sha256") != result_sha
            ):
                hold.append("Review the exact scored study for the adverse missing-label result")
    # Resolve an adverse study before requesting profile reviews. Always honor findings
    # already supplied for any flagged profile, even if an earlier check failed.
    if not stop and not hold and required.issubset(findings):
        required.update(mandatory)
    hold.extend(f"Missing review of {key}" for key in sorted(required - findings.keys()))
    return {
        **bindings,
        "role": role,
        "status": "STOP" if stop else "HOLD" if hold else "CLEAR",
        **({"linker_supported": linker_supported} if final else {}),
        "improvement_established": card["improvement_established"],
        "stop": stop,
        "hold": hold,
        "warnings": warnings,
        "model_manifest_sha256": card["arms"]["candidate"]["model_manifest_sha256"],
        "batching_threshold": card["batching_threshold"],
        "delta_u_pts": delta,
        "ci95_pts": pooled["ci95_pts"],
        "card_sha256": card_sha,
        "draw_sha256": draw_sha,
        "required_cases": sorted(required),
        "flagged_profiles": len(profiles),
        "mandatory_profiles": len(mandatory),
        "reviewed_profiles": len(profiles & findings.keys()),
        "development_sha256": card.get("development_sha256"),
        "result_sha256": result_sha,
        "archive_sha256": sha256_file(archive) if archive else None,
        "review_sha256": sha256_file(review) if review else None,
        "owner_decision": owner,
        "owner_decision_sha256": sha256_file(owner_decision) if owner_decision else None,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("card", "draw", "output-json"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("result", "archive", "review"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument(
        "--owner-decision", type=Path, help="Private, card-specific acceptance or rejection of worse author loss."
    )
    args = parser.parse_args(argv)
    report = decide(
        args.card,
        args.draw,
        result=args.result,
        archive=args.archive,
        review=args.review,
        owner_decision=args.owner_decision,
    )
    write_fresh_json(args.output_json, report, private=True)
    print(json.dumps(report, indent=2))
    if report["status"] != "CLEAR":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
