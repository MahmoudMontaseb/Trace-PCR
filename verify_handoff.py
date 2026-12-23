"""Check a downloaded, extracted intake package before handing it to the team."""
import argparse
from pathlib import Path

from tracepcr.handoff import IntakeManifest
from tracepcr.pipeline import digest


def verify(folder: Path) -> IntakeManifest:
    manifest = IntakeManifest.model_validate_json((folder / "experiment_manifest.json").read_bytes())
    expected = {
        "assembled": {"samples.csv", "expression.parquet", "label_mapping_report.csv",
                      "samples_all_with_exclusions.csv"},
        "single-study mapping": {"samples.tsv", "expression.tsv.gz"},
    }
    if manifest.schema_version != 1 or set(manifest.files) != expected.get(manifest.stage):
        raise ValueError("Unexpected manifest version or file list.")
    if manifest.model_execution_authorized:
        raise ValueError("Intake cannot authorize model execution.")
    for name, record in manifest.files.items():
        if digest(folder / name) != record.get("sha256"):
            raise ValueError(f"File differs from manifest: {name}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    try:
        result = verify(parser.parse_args().folder)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print(f"Verified {len(result.files)} files. Intake status: {result.status}. "
          f"Open questions: {len(result.questions)}. This check does not approve modeling.")
