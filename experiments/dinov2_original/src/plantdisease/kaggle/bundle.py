"""Upload-safe Kaggle bundle built from immutable Colab v2 data archives."""

import shutil
import zipfile
from pathlib import Path
from typing import Any

from plantdisease.colab.bundle import code_files, verify_sums, zip_files
from plantdisease.data.records import sha256_file
from plantdisease.errors import DataError
from plantdisease.reporting import write_json

DATA_ARCHIVES = ("frozen_release.zip", "crop_cache.zip", "composite_cache.zip")


def make_bundle(project: Path, source: Path, output: Path) -> dict[str, Any]:
    project, source, output = project.resolve(), source.resolve(), output.resolve()
    if output.exists():
        raise DataError("Choose a new Kaggle bundle directory; existing outputs are preserved.")
    sums = verify_sums(source)
    if not set(DATA_ARCHIVES) <= sums.keys():
        raise DataError("The complete v2 bundle with composites is required.")
    # Preserve every v2 config/label-map byte, not just selected hyperparameters.
    files = code_files(project)
    with zipfile.ZipFile(source / "plantdisease_code.zip") as archive:
        for name in archive.namelist():
            if name.startswith("configs/") and (
                name not in files or files[name].read_bytes() != archive.read(name)
            ):
                raise DataError(f"Configuration differs from bundle v2: {name}")
    output.mkdir(parents=True)
    records: dict[str, Any] = {}
    for name in DATA_ARCHIVES:
        target = output / (name + ".bin")
        shutil.copyfile(source / name, target)
        digest = sha256_file(target)
        if digest != sums[name]:
            raise DataError(f"Copied data archive changed: {name}")
        records[target.name] = {
            "bytes": target.stat().st_size,
            "sha256": digest,
            "identical_to_v2": name,
        }
    code = output / "plantdisease_code.zip.bin"
    records[code.name] = zip_files(code, files)
    notebook = output / "kaggle_train.ipynb"
    shutil.copyfile(project / "notebooks/kaggle_train.ipynb", notebook)
    records[notebook.name] = {"bytes": notebook.stat().st_size, "sha256": sha256_file(notebook)}
    report: dict[str, Any] = {
        "schema_version": 1,
        "source": "colab_bundle_v2",
        "source_manifest_sha256": sha256_file(source / "bundle_manifest.json"),
        "source_sums_sha256": sha256_file(source / "SHA256SUMS"),
        "training_performed": False,
        "official_test_used": False,
        "all_v2_config_bytes_identical": True,
        "grad_scaler_init_scale": 1.0,
        "seeds": [42],
        "files": records,
    }
    manifest = output / "bundle_manifest.json"
    write_json(manifest, report)
    listed = {**records, manifest.name: {"sha256": sha256_file(manifest)}}
    (output / "SHA256SUMS").write_text(
        "".join(f"{r['sha256']}  {name}\n" for name, r in sorted(listed.items()))
    )
    total = 0
    print("Upload this exact flat folder to a private Kaggle Dataset:")
    for path in sorted(output.iterdir()):
        total += path.stat().st_size
        print(f"  {path.name}: {path.stat().st_size:,} bytes")
    print(f"TOTAL: {total:,} bytes ({total / 1024**3:.4f} GiB)")
    print("Import kaggle_train.ipynb separately as the notebook; attach this Dataset.")
    return {**report, "total_upload_bytes": total}
