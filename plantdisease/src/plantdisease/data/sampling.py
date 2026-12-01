"""Class -> source -> object replacement sampling within each domain."""

import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from typing import Any

import numpy as np
from torch.utils.data import Sampler

from plantdisease.errors import DataError


class DomainBatchSampler(Sampler[list[int]]):
    """Each full batch has the configured domain counts; no object-rich source bias."""

    def __init__(
        self,
        rows: list[dict[str, str]],
        *,
        plantdoc: int = 24,
        plantvillage: int = 8,
        batches: int | None = None,
        seed: int = 42,
        class_balance_power: float = 0.0,
    ):
        if plantdoc < 0 or plantvillage < 0 or plantdoc + plantvillage < 1:
            raise DataError("Sampler counts must be nonnegative with a positive total.")
        if not 0 <= class_balance_power <= 1:
            raise DataError("class_balance_power must be in [0, 1].")
        self.power = class_balance_power
        self.rows = rows
        self.counts = {"pd_train": plantdoc, "pv": plantvillage}
        primary = "pd_train" if plantdoc else "pv"
        self.batches = (
            batches
            if batches is not None
            else math.ceil(sum(r["origin"] == primary for r in rows) / self.counts[primary])
        )
        if self.batches < 1:
            raise DataError("Sampler needs at least one batch.")
        self.seed, self.epoch = seed, 0
        self.groups: dict[str, dict[int, dict[str, list[int]]]] = {}
        for domain in self.counts:
            if self.counts[domain] == 0:
                continue
            grouped: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
            for index, row in enumerate(rows):
                if row["role"] != "train" or row["origin"] not in {"pd_train", "pv"}:
                    raise DataError("Sampler accepts frozen training development rows only.")
                if row["origin"] == domain:
                    grouped[int(row["target_index"])][row["source_id"]].append(index)
            if not grouped:
                raise DataError(f"Sampler has no enabled training classes for {domain}.")
            # Plain dicts make the sampler serializable and deterministic.
            self.groups[domain] = {
                cls: {sid: indices for sid, indices in sorted(sources.items())}
                for cls, sources in sorted(grouped.items())
            }
        self.source_counts: Counter[tuple[str, str]] = Counter()
        self.class_counts: Counter[tuple[str, int]] = Counter()
        self.class_source_counts: Counter[tuple[str, int, str]] = Counter()

    def __len__(self) -> int:
        return self.batches

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative.")
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        self.source_counts.clear()
        self.class_counts.clear()
        self.class_source_counts.clear()
        # Shuffled cycles give each domain's classes counts differing by at most one.
        schedules = {
            domain: np.concatenate(
                [
                    rng.permutation(list(groups))
                    for _ in range(math.ceil(self.batches * self.counts[domain] / len(groups)))
                ]
            )
            for domain, groups in self.groups.items()
        }
        if self.power:
            schedules = {
                domain: rng.choice(
                    list(groups),
                    self.batches * self.counts[domain],
                    p=self.probabilities(domain),
                )
                for domain, groups in self.groups.items()
            }
        positions = Counter[str]()
        for _ in range(self.batches):
            batch = []
            for domain, count in self.counts.items():
                for _ in range(count):
                    cls = int(schedules[domain][positions[domain]])
                    positions[domain] += 1
                    sources = self.groups[domain][cls]
                    sid = list(sources)[int(rng.integers(len(sources)))]
                    indices = sources[sid]
                    batch.append(indices[int(rng.integers(len(indices)))])
                    self.source_counts[domain, sid] += 1
                    self.class_counts[domain, cls] += 1
                    self.class_source_counts[domain, cls, sid] += 1
            rng.shuffle(batch)
            yield batch

    def probabilities(self, domain: str) -> list[float]:
        weights = np.array(
            [len(sources) ** self.power for sources in self.groups[domain].values()]
        )
        return [float(value) for value in weights / weights.sum()]

    def repetition_report(self) -> dict[str, Any]:
        """Measured repetition, including every rare-class source, after consumption."""
        per_class = []
        for domain, classes in self.groups.items():
            for cls, sources in classes.items():
                counts = {sid: self.class_source_counts[domain, cls, sid] for sid in sources}
                draws = self.class_counts[domain, cls]
                seen = sum(v > 0 for v in counts.values())
                per_class.append(
                    {
                        "origin": domain,
                        "target_index": cls,
                        "available_sources": len(sources),
                        "draws": draws,
                        "unique_sources_drawn": seen,
                        "repeated_source_draws": draws - seen,
                        "maximum_source_draws": max(counts.values()),
                        "rare_source_draws": counts if len(sources) <= 5 else {},
                        "rare_sources_total_draws_across_classes": {
                            sid: self.source_counts[domain, sid] for sid in sources
                        }
                        if len(sources) <= 5
                        else {},
                    }
                )
        return {
            "epoch": self.epoch,
            "seed": self.seed,
            "batches": self.batches,
            "domain_counts": self.counts,
            "class_balance_power": self.power,
            "class_frequency_unit": "distinct source images",
            "class_probabilities": {
                domain: dict(zip(classes, self.probabilities(domain), strict=True))
                for domain, classes in self.groups.items()
            },
            "classes": per_class,
        }
