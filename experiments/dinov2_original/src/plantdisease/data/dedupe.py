"""Deterministic exact/near source grouping, including a single locked-test screen."""

import hashlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from plantdisease.data.images import Array, Fingerprint, variants
from plantdisease.errors import DataError


class Groups:
    """Union-find for supported source relationships; labels never influence edges."""

    def __init__(self, identifiers: list[str]) -> None:
        self.parent = {key: key for key in identifiers}

    def find(self, key: str) -> str:
        """Find and compress a source's component."""
        while key != self.parent[key]:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, left: str, right: str) -> None:
        """Join an accepted duplicate relationship deterministically."""
        a, b = sorted((self.find(left), self.find(right)))
        self.parent[b] = a

    def identifiers(self) -> dict[str, str]:
        """Generate portable group IDs from all member IDs."""
        members: dict[str, list[str]] = defaultdict(list)
        for key in self.parent:
            members[self.find(key)].append(key)
        names = {
            root: hashlib.sha256("\n".join(sorted(items)).encode()).hexdigest()[:24]
            for root, items in members.items()
        }
        return {key: names[self.find(key)] for key in self.parent}


@dataclass
class Node:
    """One unique 64-bit hash in a Hamming-distance BK tree."""

    value: int
    sources: list[str] = field(default_factory=list)
    children: dict[int, "Node"] = field(default_factory=dict)


class HashIndex:
    """Exact radius retrieval, avoiding an all-pairs image comparison."""

    def __init__(self) -> None:
        self.root: Node | None = None

    def add(self, value: int, source: str) -> None:
        """Index one source's identity-orientation perceptual hash."""
        if self.root is None:
            self.root = Node(value, [source])
            return
        node = self.root
        while True:
            distance = (node.value ^ value).bit_count()
            if not distance:
                node.sources.append(source)
                return
            if distance not in node.children:
                node.children[distance] = Node(value, [source])
                return
            node = node.children[distance]

    def query(self, value: int, radius: int) -> list[str]:
        """Return every indexed source within the configured Hamming radius."""
        found: list[str] = []
        pending = [] if self.root is None else [self.root]
        while pending:
            node = pending.pop()
            distance = (node.value ^ value).bit_count()
            if distance <= radius:
                found.extend(node.sources)
            pending.extend(
                child
                for edge, child in node.children.items()
                if distance - radius <= edge <= distance + radius
            )
        return found


def correlation(
    left: np.ndarray[Any, Any],
    right: np.ndarray[Any, Any],
    mask: np.ndarray[Any, Any] | None = None,
) -> float:
    """Pearson gray correlation; low-texture arrays cannot establish a near match."""
    a = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if mask is not None:
        a, b = a[mask > 0], b[mask > 0]
    if a.size < 64 or min(float(a.std()), float(b.std())) < 5:
        return 0.0
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def verify_near(
    left: Array, right: Array, variant: int, settings: dict[str, Any]
) -> tuple[bool, dict[str, Any]]:
    """Require close pixels or spatially verified local-feature agreement."""
    a = cv2.resize(variants(left)[variant], (256, 256), interpolation=cv2.INTER_LINEAR)
    b = cv2.resize(right, (256, 256), interpolation=cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(a, (0, 0), settings["verification_blur_sigma"])
    b = cv2.GaussianBlur(b, (0, 0), settings["verification_blur_sigma"])
    mae = float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean() / 255)
    corr = correlation(a, b)
    evidence: dict[str, Any] = {
        "variant": variant,
        "color_mae": round(mae, 6),
        "correlation": round(corr, 6),
    }
    if corr >= settings["correlation_min"] and mae <= settings["color_mae_max"]:
        return True, {**evidence, "verification": "close_oriented_pixels"}
    a = cv2.resize(variants(left)[variant], (512, 512), interpolation=cv2.INTER_LINEAR)
    b = cv2.resize(right, (512, 512), interpolation=cv2.INTER_LINEAR)
    orb = cv2.ORB.create(nfeatures=settings["orb_max_features"])
    kp_a, desc_a = orb.detectAndCompute(
        cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), np.full(a.shape[:2], 255, np.uint8)
    )
    kp_b, desc_b = orb.detectAndCompute(
        cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), np.full(b.shape[:2], 255, np.uint8)
    )
    if desc_a is None or desc_b is None or len(desc_b) < 2:
        return False, {**evidence, "verification": "insufficient_features"}
    neighbors = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2)
    good = [
        pair[0]
        for pair in neighbors
        if len(pair) == 2 and pair[0].distance < settings["orb_ratio_test"] * pair[1].distance
    ]
    if len(good) < settings["orb_min_inliers"]:
        return False, {**evidence, "verification": "insufficient_matches", "matches": len(good)}
    points_a = np.asarray([kp_a[m.queryIdx].pt for m in good], dtype=np.float32)
    points_b = np.asarray([kp_b[m.trainIdx].pt for m in good], dtype=np.float32)
    homography, mask = cv2.findHomography(
        points_a, points_b, cv2.RANSAC, settings["ransac_reprojection_threshold"]
    )
    if homography is None or mask is None or not np.isfinite(homography).all():
        return False, {**evidence, "verification": "no_valid_homography"}
    inliers = mask.ravel().astype(bool)
    count = int(inliers.sum())
    coverage = (
        min(
            cv2.contourArea(cv2.convexHull(points_a[inliers])),
            cv2.contourArea(cv2.convexHull(points_b[inliers])),
        )
        / 512**2
    )
    ratio = count / len(good)
    evidence.update(inliers=count, inlier_ratio=round(ratio, 6), coverage=round(coverage, 6))
    if (
        count < settings["orb_min_inliers"]
        or ratio < settings["orb_inlier_ratio_min"]
        or coverage < settings["orb_coverage_min"]
    ):
        return False, {**evidence, "verification": "weak_geometric_support"}
    aligned = cv2.warpPerspective(a, homography, (512, 512))
    overlap = cv2.warpPerspective(np.full((512, 512), 255, np.uint8), homography, (512, 512))
    sigma = settings["verification_blur_sigma"] * 2
    aligned = cv2.GaussianBlur(aligned, (0, 0), sigma)
    b = cv2.GaussianBlur(b, (0, 0), sigma)
    aligned_corr = correlation(aligned, b, overlap)
    aligned_mae = float(
        np.abs(aligned.astype(np.float32) - b.astype(np.float32))[overlap > 0].mean() / 255
    )
    accepted = (
        aligned_corr >= settings["aligned_correlation_min"]
        and aligned_mae <= settings["aligned_color_mae_max"]
    )
    return accepted, {
        **evidence,
        "verification": "orb_homography",
        "aligned_correlation": round(aligned_corr, 6),
        "aligned_color_mae": round(aligned_mae, 6),
    }


def group_duplicates(
    fingerprints: list[Fingerprint],
    preview: Callable[[str], Array],
    settings: dict[str, Any],
    emit: Callable[[dict[str, Any]], None],
    progress: Callable[[str], None] = print,
) -> tuple[dict[str, str], set[str], dict[str, int]]:
    """Group supported edges, then exclude all development components touching test.

    Test labels/predictions are neither accepted nor read. Source pixels are
    compared within this one preparation run. Rejected near candidates are
    retained as evidence; no duplicate screen establishes complete independence.
    """
    groups = Groups([f.asset.source_id for f in fingerprints])
    by_id = {f.asset.source_id: f for f in fingerprints}
    exact: dict[str, Fingerprint] = {}
    representatives: list[Fingerprint] = []
    counts = {
        "exact_byte_edges": 0,
        "exact_pixel_edges": 0,
        "near_accepted_edges": 0,
        "near_rejected_candidates": 0,
    }
    for fp in fingerprints:
        previous = exact.get(fp.pixel_sha256)
        if previous is None:
            exact[fp.pixel_sha256] = fp
            representatives.append(fp)
            continue
        kind = "exact_byte" if fp.sha256 == previous.sha256 else "exact_oriented_pixel"
        counts["exact_byte_edges" if kind == "exact_byte" else "exact_pixel_edges"] += 1
        groups.join(previous.asset.source_id, fp.asset.source_id)
        emit(
            {
                "left": previous.asset.source_id,
                "right": fp.asset.source_id,
                "kind": kind,
                "accepted": True,
                "evidence": {},
            }
        )
    index = HashIndex()
    for i, fp in enumerate(representatives):
        candidates: set[str] = set()
        for value in set(fp.phashes):
            candidates.update(index.query(value, settings["phash_radius"]))
        if len(candidates) > settings["max_candidates_per_image"]:
            raise DataError(
                f"Near-match candidate cap exceeded for {fp.asset.path}. "
                "No candidates were silently truncated; review settings/input."
            )
        for other in sorted(candidates):
            earlier = by_id[other]
            # Components already linked by supported edges need no redundant edge.
            if groups.find(other) == groups.find(fp.asset.source_id):
                continue
            if earlier.asset.origin == fp.asset.origin == "pd_test":
                continue
            variant = min(
                range(8), key=lambda k: (fp.phashes[k] ^ earlier.phashes[0]).bit_count()
            )
            accepted, evidence = verify_near(
                preview(fp.asset.source_id), preview(other), variant, settings
            )
            evidence["phash_hamming"] = (fp.phashes[variant] ^ earlier.phashes[0]).bit_count()
            evidence["dhash_hamming"] = (fp.dhash ^ earlier.dhash).bit_count()
            emit(
                {
                    "left": fp.asset.source_id,
                    "right": other,
                    "kind": "near",
                    "accepted": accepted,
                    "evidence": evidence,
                }
            )
            counts["near_accepted_edges" if accepted else "near_rejected_candidates"] += 1
            if accepted:
                groups.join(fp.asset.source_id, other)
        index.add(fp.phashes[0], fp.asset.source_id)
        if (i + 1) % 2000 == 0:
            progress(f"Near screen {i + 1}/{len(representatives)} unique-pixel sources")
    group_ids = groups.identifiers()
    locked_groups = {
        group_ids[f.asset.source_id] for f in fingerprints if f.asset.origin == "pd_test"
    }
    excluded = {
        f.asset.source_id
        for f in fingerprints
        if f.asset.origin != "pd_test" and group_ids[f.asset.source_id] in locked_groups
    }
    return group_ids, excluded, counts
