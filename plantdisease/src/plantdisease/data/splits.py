"""Grouped 80/20 development assignment with explicit multi-label coverage."""

from collections import defaultdict
from typing import Any

import numpy as np

from plantdisease.data.records import Asset
from plantdisease.errors import DataError


def split_groups(
    assets: list[Asset],
    objects: list[dict[str, Any]],
    group_ids: dict[str, str],
    excluded: set[str],
    seed: int,
    settings: dict[str, Any],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Keep accepted groups intact and optimize class/source balance on PD train only.

    PV sources linked to a PD validation group also become validation. Remaining
    PV sources are deterministically grouped at the same ratio, without using test
    labels. Exhausted coverage search fails explicitly for >=3 retained sources.
    """
    eligible = [a for a in assets if a.origin != "pd_test" and a.source_id not in excluded]
    pd_sources = {a.source_id for a in eligible if a.origin == "pd_train"}
    by_source: dict[str, set[str]] = defaultdict(set)
    for row in objects:
        if row["source_id"] in pd_sources:
            by_source[row["source_id"]].add(row["original_label"])
    by_group: dict[str, list[str]] = defaultdict(list)
    for source in sorted(pd_sources):
        by_group[group_ids[source]].append(source)
    if len(by_group) < 2:
        raise DataError("Fewer than two retained PlantDoc duplicate groups: cannot split.")
    labels = sorted({row["original_label"] for row in objects})
    if not labels:
        raise DataError("No retained PlantDoc classes remain after duplicate exclusion.")
    groups = sorted(by_group)
    matrix = np.array(
        [
            [sum(label in by_source[source] for source in by_group[group]) for label in labels]
            for group in groups
        ],
        dtype=np.int64,
    )
    sizes = np.array([len(by_group[group]) for group in groups], dtype=np.int64)
    totals = matrix.sum(axis=0)
    support = (matrix > 0).sum(axis=0)
    fraction = float(settings["validation_fraction"])
    target = max(1, round(len(pd_sources) * fraction))
    rng = np.random.default_rng(seed)
    best: np.ndarray[Any, np.dtype[np.bool_]] | None = None
    best_score = float("inf")
    # Coverage when there are >=3 sources and >=2 groups is mandatory. Also try
    # to cover two-source classes, but never split a duplicate group to do so.
    mandatory = (totals >= settings["minimum_sources_for_coverage"]) & (support >= 2)
    desirable = support >= 2
    for _ in range(int(settings["search_trials"])):
        selected = np.zeros(len(groups), dtype=bool)
        running = np.zeros(len(labels), dtype=np.int64)
        size = 0
        order = rng.permutation(len(groups))
        for idx in order:
            if size >= target:
                break
            selected[idx] = True
            running += matrix[idx]
            size += int(sizes[idx])
        # Repair absent classes by moving one whole group in the needed direction.
        for _repair in range(len(labels) * 2):
            missing_val = desirable & (running == 0)
            missing_train = desirable & (running == totals)
            if not (missing_val.any() or missing_train.any()):
                break
            label_idx = int(np.flatnonzero(missing_val | missing_train)[0])
            to_val = bool(missing_val[label_idx])
            choices = np.flatnonzero((matrix[:, label_idx] > 0) & (selected != to_val))
            best_move: tuple[float, int] | None = None
            for idx in rng.permutation(choices):
                trial_counts = running + matrix[idx] * (1 if to_val else -1)
                bad = int((((trial_counts == 0) | (trial_counts == totals)) & mandatory).sum())
                balance = float(np.abs(trial_counts / np.maximum(totals, 1) - fraction).mean())
                delta_size = int(sizes[idx]) * (1 if to_val else -1)
                score = bad * 1000 + balance + abs(size + delta_size - target) / len(pd_sources)
                if best_move is None or score < best_move[0]:
                    best_move = score, int(idx)
            if best_move is None:
                break
            idx = best_move[1]
            selected[idx] = to_val
            running += matrix[idx] * (1 if to_val else -1)
            size += int(sizes[idx]) * (1 if to_val else -1)
        if not selected.any() or selected.all():
            continue
        bad = int((((running == 0) | (running == totals)) & mandatory).sum())
        desired_misses = int((((running == 0) | (running == totals)) & desirable).sum())
        score = (
            bad * 10000
            + desired_misses * 100
            + float(np.abs(running / np.maximum(totals, 1) - fraction).mean())
            + abs(size - target) / len(pd_sources)
        )
        if score < best_score:
            best, best_score = selected.copy(), score
    if best is None:
        raise DataError("No nonempty grouped train/validation assignment is possible.")
    validation_counts = matrix[best].sum(axis=0)
    if np.any(mandatory & ((validation_counts == 0) | (validation_counts == totals))):
        raise DataError(
            "Grouped coverage search could not cover a class with >=3 sources. "
            "Increase search_trials or review duplicate groups; nothing was reassigned."
        )
    group_roles = {group: "val" if best[i] else "train" for i, group in enumerate(groups)}
    # Classes confined to one group must stay in train; no invented validation support.
    for j in np.flatnonzero(support == 1):
        group_roles[groups[int(np.flatnonzero(matrix[:, j] > 0)[0])]] = "train"
    if not {"train", "val"}.issubset(set(group_roles.values())):
        raise DataError("Class/group constraints leave no nonempty validation split.")
    roles: dict[str, str] = {}
    for group in sorted({group_ids[a.source_id] for a in eligible} - set(group_roles)):
        import hashlib

        value = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:16], 16) / 16**16
        group_roles[group] = "val" if value < fraction else "train"
    for asset in assets:
        roles[asset.source_id] = (
            "test_locked"
            if asset.origin == "pd_test"
            else "excluded_test_duplicate"
            if asset.source_id in excluded
            else group_roles[group_ids[asset.source_id]]
        )
    coverage = []
    for label, total, groups_count in zip(labels, totals, support, strict=True):
        train = sum(label in by_source[s] and roles[s] == "train" for s in pd_sources)
        val = int(total) - train
        if total >= settings["minimum_sources_for_coverage"] and train == 0:
            raise DataError(f"No training sources for class {label}; review grouping.")
        if total >= settings["minimum_sources_for_coverage"] and groups_count >= 2 and not val:
            raise DataError(
                f"Validation coverage lost for {label}; grouping constraints conflict."
            )
        coverage.append(
            {
                "original_label": label,
                "retained_sources": int(total),
                "duplicate_groups": int(groups_count),
                "train_sources": train,
                "val_sources": val,
                "coverage_note": "covered"
                if train and val
                else "one_group_only_train"
                if groups_count == 1
                else "absent_after_exclusion"
                if total == 0
                else "rare_class_not_covered",
            }
        )
    return roles, coverage
