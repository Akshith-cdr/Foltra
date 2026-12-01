"""Deterministic allowlisted bundles; frozen manifests and cache verification only."""

import json
import os
import shutil
import stat
import zipfile
from pathlib import Path
from typing import Any

from plantdisease.data.cache import FrozenRelease, safe_path, validate_cache
from plantdisease.data.compositing import validate_composites
from plantdisease.data.loaders import find_composite_cache
from plantdisease.data.records import sha256_file
from plantdisease.errors import DataError
from plantdisease.reporting import write_json
from plantdisease.stage_b import find_crop_cache
from plantdisease.stage_b_config import load_settings

ARCHIVES = {
    "plantdisease_code.zip",
    "frozen_release.zip",
    "crop_cache.zip",
    "composite_cache.zip",
}


def zip_files(output: Path, files: dict[str, Path]) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
            for name, source in sorted(files.items()):
                if source.is_symlink() or not source.is_file():
                    raise DataError(f"Bundle input must be an ordinary file: {source}")
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                info.compress_type = (
                    zipfile.ZIP_STORED
                    if source.suffix.lower() == ".jpg"
                    else zipfile.ZIP_DEFLATED
                )
                with (
                    source.open("rb") as incoming,
                    archive.open(info, "w", force_zip64=True) as out,
                ):
                    shutil.copyfileobj(incoming, out, 1024 * 1024)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "bytes": output.stat().st_size,
        "sha256": sha256_file(output),
        "members": len(files),
    }


def code_files(project: Path) -> dict[str, Path]:
    code = {}
    for directory, suffixes in [
        ("src", {".py"}),
        ("scripts", {".py"}),
        ("configs", {".yaml", ".json"}),
    ]:
        for path in sorted((project / directory).rglob("*")):
            if path.is_file() and path.suffix in suffixes:
                code[path.relative_to(project).as_posix()] = path
    code["pyproject.toml"] = project / "pyproject.toml"
    return code


def make_bundle(
    project: Path, output: Path, *, composites: bool = False, data_config: Path | None = None
) -> dict[str, Any]:
    project, output = project.resolve(), output.resolve()
    cfg = load_settings(data_config or project / "configs/stage_b.yaml")
    for protected in [
        project / "src",
        project / "configs",
        project / "scripts",
        cfg.dataset,
        cfg.release,
        cfg.output,
        project / ".venv",
        project / "experiments",
        project / ".git",
    ]:
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise DataError("Bundle output overlaps protected inputs.")
    release = FrozenRelease(cfg)
    cache = find_crop_cache(cfg, release)
    crop_rows = validate_cache(cache, release, deep=True)
    if cfg.reference is None:
        raise DataError("Colab bundle requires the versioned Stage A hash anchor.")
    reference = json.loads(cfg.reference.read_text())
    membership = cfg.reference.parent / "split_manifest.json"
    if sha256_file(membership) != reference["membership_sha256"]:
        raise DataError("Versioned Stage A membership hash mismatch.")
    code = code_files(project)
    hashes = json.loads((cfg.release / "release_hashes.json").read_text())
    frozen = {
        f"artifacts/stage_a_v1/{name}": safe_path(cfg.release, name)
        for name in [*hashes, "release_hashes.json"]
    }
    frozen.update(
        {
            "manifests/stage_a_v1/release_reference.json": cfg.reference,
            "manifests/stage_a_v1/split_manifest.json": membership,
        }
    )
    cache_prefix = f"artifacts/stage_b_v1/{cache.name}"
    crops = {
        f"{cache_prefix}/{name}": cache / name
        for name in ["index.csv", "receipt.json", "minimum_crop_report.csv"]
    }
    crops.update(
        {
            f"{cache_prefix}/{r['cache_path']}": safe_path(cache, r["cache_path"])
            for r in crop_rows
        }
    )
    groups = {
        "plantdisease_code.zip": code,
        "frozen_release.zip": frozen,
        "crop_cache.zip": crops,
    }
    if composites:
        root = find_composite_cache(cfg, release, cache)
        rows = validate_composites(root, release, deep=True)
        receipt = json.loads((root / "receipt.json").read_text())
        prefix = f"artifacts/stage_b_v1/{root.name}"
        files = {
            f"{prefix}/{name}": safe_path(root, name)
            for name in ["index.csv", "receipt.json", *receipt["support_hashes"]]
        }
        files.update(
            {
                f"{prefix}/{r['cache_path']}": safe_path(root, r["cache_path"])
                for r in rows.values()
            }
        )
        groups["composite_cache.zip"] = files
    output.mkdir(parents=True, exist_ok=True)
    if any(p.name in ARCHIVES - groups.keys() for p in output.iterdir()):
        raise DataError("Output has a stale optional zip; choose a fresh bundle directory.")
    result: dict[str, Any] = {
        "schema_version": 1,
        "frozen_release_sha256": release.digest,
        "prepare_invoked": False,
        "raw_datasets_included": False,
        "composites": composites,
        "files": {},
    }
    for name, files in groups.items():
        result["files"][name] = zip_files(output / name, files)
        print(f"{name}: {result['files'][name]['bytes']:,} bytes", flush=True)
    notebook = project / "notebooks/colab_train.ipynb"
    if notebook.is_file():
        shutil.copyfile(notebook, output / notebook.name)
        result["files"][notebook.name] = {
            "bytes": notebook.stat().st_size,
            "sha256": sha256_file(output / notebook.name),
        }
    write_json(output / "bundle_manifest.json", result)
    listed = {
        **result["files"],
        "bundle_manifest.json": {"sha256": sha256_file(output / "bundle_manifest.json")},
    }
    (output / "SHA256SUMS").write_text(
        "".join(f"{r['sha256']}  {name}\n" for name, r in sorted(listed.items()))
    )
    return result


def verify_sums(folder: Path) -> dict[str, str]:
    records = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if (
            Path(name).name != name
            or len(digest) != 64
            or name in records
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise DataError("Malformed bundle SHA256SUMS.")
        if sha256_file(folder / name) != digest:
            raise DataError(f"Checksum mismatch: {name}; recopy the original bundle.")
        records[name] = digest
    if not {"plantdisease_code.zip", "frozen_release.zip", "crop_cache.zip"} <= records.keys():
        raise DataError("Missing required bundle files.")
    return records


def extract_archive(archive: Path, root: Path, digest: str) -> str:
    if sha256_file(archive) != digest:
        raise DataError(f"Checksum mismatch before unzip: {archive.name}")
    receipt = root / ".bundle_receipts" / f"{archive.name}.json"
    if receipt.exists():
        if json.loads(receipt.read_text())["sha256"] != digest:
            raise DataError("Local bundle differs; use a fresh LOCAL extraction directory.")
        return "SKIPPED_PRESENT"
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        names = set()
        for info in source.infolist():
            path = Path(info.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or info.filename in names
                or stat.S_ISLNK(info.external_attr >> 16)
            ):
                raise DataError("Unsafe or duplicate zip member.")
            safe_path(root, info.filename)
            names.add(info.filename)
        source.extractall(root)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    write_json(receipt, {"sha256": digest})
    return "EXTRACTED"


def refresh_code(project: Path, output: Path) -> dict[str, Any]:
    """Refresh code/notebook after verifying that all existing data zips are unchanged."""
    verify_sums(output)
    result: dict[str, Any] = json.loads((output / "bundle_manifest.json").read_text())
    cfg = load_settings(project / "configs/stage_b.yaml")
    if sha256_file(cfg.release / "release_hashes.json") != result["frozen_release_sha256"]:
        raise DataError("Code refresh requires the same frozen data release.")
    result["files"]["plantdisease_code.zip"] = zip_files(
        output / "plantdisease_code.zip", code_files(project)
    )
    notebook = project / "notebooks/colab_train.ipynb"
    shutil.copyfile(notebook, output / notebook.name)
    result["files"][notebook.name] = {
        "bytes": notebook.stat().st_size,
        "sha256": sha256_file(output / notebook.name),
    }
    write_json(output / "bundle_manifest.json", result)
    listed = {
        **result["files"],
        "bundle_manifest.json": {"sha256": sha256_file(output / "bundle_manifest.json")},
    }
    (output / "SHA256SUMS").write_text(
        "".join(f"{row['sha256']}  {name}\n" for name, row in sorted(listed.items()))
    )
    for name, row in result["files"].items():
        print(f"{name}: {row['bytes']:,} bytes (verified data reused where applicable)")
    return result
