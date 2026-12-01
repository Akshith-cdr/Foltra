"""Export best PlantDoc validation vectors from saved CSVs; no model/image loading."""

import csv
import hashlib
import io
import json
import math
from pathlib import Path


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_best_pd_vectors(project, run):
    """Check frozen identity and save or verify two deterministic companion files."""
    project, run = Path(project), Path(run)
    context = json.loads((run / "data_config.json").read_text())
    label_map = json.loads((run / "label_map.json").read_text())
    classes = label_map["shared_classes"]
    if len(classes) != 38 or len(set(classes)) != 38 or label_map != context["label_map"]:
        raise ValueError("Best VAL export requires the exact frozen 38-class label order.")
    if context.get("official_test_used") is not False:
        raise ValueError("Best VAL export requires official_test_used=false provenance.")
    release = (project / context["settings"]["paths"]["frozen_release"]).resolve()
    if not release.is_relative_to(project.resolve()):
        raise ValueError("Frozen development release must remain inside the project.")
    hashes_path = release / "release_hashes.json"
    if _sha256_file(hashes_path) != context["frozen_release_sha256"]:
        raise ValueError("Frozen release identity differs from this selected run.")
    release_hashes = json.loads(hashes_path.read_text())
    val_path = release / "val.csv"
    if _sha256_file(val_path) != release_hashes["val.csv"]:
        raise ValueError("Frozen VAL metadata changed.")
    with val_path.open(newline="") as stream:
        frozen = {r["object_id"]: r for r in csv.DictReader(stream)}
    allowed = set(context["val_object_ids"])
    if not allowed <= frozen.keys():
        raise ValueError("Configured VAL cohort is not part of the frozen development release.")
    expected = {
        oid: frozen[oid]
        for oid in allowed
        if frozen[oid]["origin"] == "pd_train" and frozen[oid]["role"] == "val"
    }
    if len(expected) != 1580:
        raise ValueError(f"Expected exactly 1,580 PlantDoc VAL crops; found {len(expected)}.")
    source = run / "best_val_predictions.csv"
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"logits", "probabilities"} <= set(reader.fieldnames or []):
            raise ValueError(
                "Existing best predictions are compact: 38-class vectors cannot be recovered "
                "without checkpoint inference. No inference is performed by this exporter."
            )
        rows = list(reader)
    if len(rows) != len({r["object_id"] for r in rows}):
        raise ValueError("Duplicate VAL object IDs in best predictions.")
    if {r["object_id"] for r in rows} != allowed:
        raise ValueError("Best predictions do not exactly match this run's full VAL cohort.")
    selected = {}
    for row in rows:
        if row["role"] != "val" or row["origin"] not in {"pv", "pd_train"}:
            raise ValueError("Only development VAL predictions can be exported.")
        oid = row["object_id"]
        if row["origin"] != "pd_train":
            continue
        original = expected.get(oid)
        if original is None or any(
            str(row[k]) != str(original[k])
            for k in ["source_id", "target_index", "mapped_label", "role", "origin"]
        ):
            raise ValueError("PlantDoc VAL target/source metadata disagrees with frozen identity.")
        target = int(row["target_index"])
        if not 0 <= target < 38 or classes[target] != row["mapped_label"]:
            raise ValueError("Target index disagrees with frozen class order.")
        logits, probabilities = (json.loads(row[k]) for k in ["logits", "probabilities"])
        if len(logits) != 38 or len(probabilities) != 38:
            raise ValueError("Each selected crop needs all 38 logits and probabilities.")
        if not all(type(v) in {int, float} and math.isfinite(v) for v in logits + probabilities):
            raise ValueError("Nonfinite or invalid saved vector value.")
        if any(v < 0 or v > 1 for v in probabilities) or not math.isclose(
            sum(probabilities), 1.0, rel_tol=0, abs_tol=1e-5
        ):
            raise ValueError("Saved probabilities must be nonnegative and sum to one.")
        maximum = max(logits)
        exponentials = [math.exp(v - maximum) for v in logits]
        total = sum(exponentials)
        if not all(
            math.isclose(p, z / total, rel_tol=1e-4, abs_tol=2e-7)
            for p, z in zip(probabilities, exponentials, strict=True)
        ):
            raise ValueError("Saved probabilities disagree with softmax of the saved logits.")
        prediction = int(row["prediction"])
        if prediction != max(range(38), key=lambda i: probabilities[i]):
            raise ValueError("Saved prediction disagrees with the probability argmax.")
        selected[oid] = {
            "object_id": oid,
            "source_id": row["source_id"],
            "origin": "pd_train",
            "role": "val",
            "target": target,
            "target_index": target,
            "mapped_label": classes[target],
            "prediction": prediction,
            "logits": json.dumps(logits),
            "probabilities": json.dumps(probabilities),
        }
    if selected.keys() != expected.keys():
        raise ValueError("Selected predictions do not cover exactly 1,580 frozen PlantDoc crops.")
    buffer = io.StringIO(newline="")
    fields = list(next(iter(selected.values())))
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(selected[oid] for oid in sorted(selected))
    csv_bytes = buffer.getvalue().encode("utf-8")
    summary = json.loads((run / "summary.json").read_text())
    csv_path = run / "best_plantdoc_val_vectors.csv"
    metadata_path = run / "best_plantdoc_val_vectors.metadata.json"
    metadata = {
        "schema_version": 1,
        "prediction_source": "best_val_predictions.csv from native best-checkpoint selection",
        "checkpoint": "best.pt",
        "checkpoint_sha256": _sha256_file(run / "best.pt"),
        "source_csv_sha256": _sha256_file(source),
        "vectors_csv": csv_path.name,
        "vectors_csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "class_order": classes,
        "target_encoding": "zero-based index into class_order; shared by logits and probabilities",
        "crops": len(selected),
        "sources": len({r["source_id"] for r in selected.values()}),
        "object_ids_sha256": hashlib.sha256(
            json.dumps(sorted(selected), separators=(",", ":")).encode()
        ).hexdigest(),
        "selection_precision": summary.get("precision", "not recorded"),
        "selection_metric": summary.get("selection_metric", "plantdoc_val.macro_f1_all_classes"),
        "frozen_release_sha256": context["frozen_release_sha256"],
        "label_map_sha256": _sha256_file(run / "label_map.json"),
        "official_test_used": False,
        "model_or_image_inference_performed_by_exporter": False,
        "fixture_only_no_training": summary.get("fixture_only_no_training", False),
    }
    metadata_bytes = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode()
    # Check both destinations before writing either. Repeated results cells verify bytes.
    for path, content in [(csv_path, csv_bytes), (metadata_path, metadata_bytes)]:
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Existing export differs; preserving it without overwriting: {path}")
    for path, content in [(csv_path, csv_bytes), (metadata_path, metadata_bytes)]:
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(content)
    print(
        f"BEST PD VAL VECTORS: {len(selected)} crops; {metadata['sources']} sources; "
        "38 logits + 38 probabilities; frozen targets and class order verified."
    )
    print("Saved/verified:", csv_path, metadata_path)
    return metadata
