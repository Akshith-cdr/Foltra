import math
from collections import defaultdict

import numpy as np
from torch.utils.data import Sampler


class DomainBatchSampler(Sampler):
    """Every batch has a fixed number of PlantDoc and PlantVillage crops.

    Within a domain we pick a class, then a source image, then one leaf from that image.
    Classes are drawn with probability proportional to (number of source images) ** power.
    """

    def __init__(self, rows, plantdoc=24, plantvillage=8, batches=273, seed=42, power=0.5):
        self.counts = {"pd_train": plantdoc, "pv": plantvillage}
        self.batches = batches
        self.seed = seed
        self.power = power
        self.epoch = 0
        self.groups = {}
        for domain, count in self.counts.items():
            if count == 0:
                continue
            grouped = defaultdict(lambda: defaultdict(list))
            for index, row in enumerate(rows):
                if row["origin"] == domain:
                    grouped[int(row["target_index"])][row["source_id"]].append(index)
            self.groups[domain] = {
                cls: dict(sorted(sources.items())) for cls, sources in sorted(grouped.items())
            }

    def __len__(self):
        return self.batches

    def set_epoch(self, epoch):
        self.epoch = epoch

    def class_probabilities(self, domain):
        weights = np.array([len(sources) ** self.power for sources in self.groups[domain].values()])
        return weights / weights.sum()

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        # Balanced class cycles; replaced by weighted draws when power > 0.
        # Both are always generated so the random stream matches across settings.
        schedules = {
            domain: np.concatenate([
                rng.permutation(list(groups))
                for _ in range(math.ceil(self.batches * self.counts[domain] / len(groups)))
            ])
            for domain, groups in self.groups.items()
        }
        if self.power:
            schedules = {
                domain: rng.choice(list(groups), self.batches * self.counts[domain],
                                   p=list(self.class_probabilities(domain)))
                for domain, groups in self.groups.items()
            }
        position = defaultdict(int)
        for _ in range(self.batches):
            batch = []
            for domain, count in self.counts.items():
                for _ in range(count):
                    cls = int(schedules[domain][position[domain]])
                    position[domain] += 1
                    sources = self.groups[domain][cls]
                    source = list(sources)[int(rng.integers(len(sources)))]
                    indices = sources[source]
                    batch.append(indices[int(rng.integers(len(indices)))])
            rng.shuffle(batch)
            yield batch
