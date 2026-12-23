"""Read tab-delimited GEO Series Matrix files, streamed by probe set."""

import csv
import gzip
import re
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


class IntakeError(ValueError):
    """Invalid or unsupported source data."""


BEGIN = "!series_matrix_table_begin"
END = "!series_matrix_table_end"


@dataclass
class Matrix:
    study_id: str
    sample_ids: list[str]  # In expression order
    metadata_ids: list[str]
    series: dict
    characteristics: dict
    processing: list[str]
    platforms: list[str]
    expression_rows: Iterator[list[str]]
    format: str
    compression: str


def only(rows, label):
    if len(rows) != 1:
        raise IntakeError(f"Expected exactly one {label} header row.")
    return rows[0]


def validate_ids(ids, label):
    if not ids or any(not re.fullmatch(r"GSM[0-9]+", value) for value in ids):
        raise IntakeError(f"{label} must contain valid GSM accessions. Supply the corrected GEO export.")
    seen = set()
    for gsm in ids:
        if gsm in seen:
            raise IntakeError(f"Duplicate GSM identifier {gsm} in {label}. Resolve it in the source before joining.")
        seen.add(gsm)


def expression_rows(reader):
    for row in reader:
        if row == [END]:
            break
        if row:
            yield row
    else:
        raise IntakeError("Truncated expression table. Download a complete Series Matrix with its end marker.")
    if any(any(row) for row in reader):
        raise IntakeError("Unexpected data after expression table end. Supply an intact Series Matrix.")


@contextmanager
def open_series_matrix(path: Path):
    with path.open("rb") as probe:
        magic = probe.read(2)
    opener = gzip.open if magic == b"\x1f\x8b" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", strict=True)
        headers = defaultdict(list)
        for row in reader:
            if not row:
                continue
            if row == [BEGIN]:
                break
            if not row[0].startswith(("!Series_", "!Sample_")):
                raise IntakeError("Expected a GEO Series Matrix. Supply a Series Matrix or a format specification.")
            headers[row[0]].append(row[1:])
        else:
            raise IntakeError("Series Matrix table marker missing. Check the source format or download.")

        accession = only(headers["!Series_geo_accession"], "!Series_geo_accession")
        if len(accession) != 1 or not re.fullmatch(r"GSE\d+", accession[0]):
            raise IntakeError("Invalid Series accession.")
        metadata_ids = only(headers["!Sample_geo_accession"], "!Sample_geo_accession")
        header = next(reader, [])
        sample_ids = header[1:]
        if not header or header[0] != "ID_REF":
            raise IntakeError("Missing ID_REF expression header. Supply the complete Series Matrix.")
        validate_ids(metadata_ids, "sample metadata")
        validate_ids(sample_ids, "expression header")
        metadata_only = sorted(set(metadata_ids) - set(sample_ids))
        expression_only = sorted(set(sample_ids) - set(metadata_ids))
        if metadata_only or expression_only:
            raise IntakeError(
                "Metadata and expression GSM sets differ. "
                f"Metadata only ({len(metadata_only)}): {metadata_only[:10]}; "
                f"expression only ({len(expression_only)}): {expression_only[:10]}. "
                "Supply a matrix with the same GSM accessions in both headers."
            )
        for tag, rows in headers.items():
            if tag.startswith("!Sample_") and any(len(row) != len(metadata_ids) for row in rows):
                raise IntakeError(f"Wrong sample count in {tag}.")

        memberships = headers.get("!Sample_series_id", [])
        if memberships:
            for gsm, cells in zip(metadata_ids, zip(*memberships), strict=True):
                ids = {item for cell in cells for item in re.split(r"[,;|\s]+", cell) if item}
                if accession[0] not in ids or any(not re.fullmatch(r"GSE[0-9]+", item) for item in ids):
                    raise IntakeError(f"Check !Sample_series_id for {gsm}. Expected membership in {accession[0]}.")
        if len(headers["!Sample_platform_id"]) > 1:
            raise IntakeError("Duplicate sample platform rows. Supply one platform per GSM.")
        declared = {value for row in headers["!Series_platform_id"] for value in row}
        observed = {value for row in headers["!Sample_platform_id"] for value in row}
        if declared and not observed <= declared:
            raise IntakeError("Check conflicting Series and sample platform identifiers.")

        characteristics = defaultdict(dict)
        for tag, rows in headers.items():
            if not re.fullmatch(r"!Sample_characteristics_ch\d+", tag):
                continue
            for row in rows:
                for gsm, cell in zip(metadata_ids, row, strict=True):
                    if not cell.strip():
                        continue
                    field, separator, value = cell.partition(":")
                    field = field.strip().casefold()
                    if not separator or not field:
                        raise IntakeError(f"Unlabeled characteristic for {gsm}. Supply a field description.")
                    qualified = f"{tag.removeprefix('!Sample_characteristics_')}/{field}"
                    if gsm in characteristics[qualified]:
                        raise IntakeError(f"Duplicate characteristic {qualified} for {gsm}. Review source metadata.")
                    characteristics[qualified][gsm] = value.removeprefix(" ")

        descriptions = {}
        for key in ("title", "summary", "overall_design", "type", "pubmed_id", "last_update_date", "source"):
            descriptions[key] = [value for row in headers[f"!Series_{key}"] for value in row]
        for key in ("organism_ch1", "source_name_ch1", "treatment_protocol_ch1"):
            descriptions[key] = sorted({v for row in headers[f"!Sample_{key}"] for v in row})[:8]
        descriptions["organism_complete"] = ["yes" if len(headers["!Sample_organism_ch1"]) == 1 and len(descriptions["organism_ch1"]) == 1 else "no"]
        yield Matrix(
            accession[0], sample_ids, metadata_ids, descriptions, dict(characteristics),
            sorted({value for row in headers["!Sample_data_processing"] for value in row}),
            sorted(observed),
            expression_rows(reader), "geo_series_matrix", "gzip" if opener is gzip.open else "plain",
        )


def is_series_matrix(first_line):
    return first_line.startswith((b"!Series_", b"!Sample_"))


READERS = [(is_series_matrix, open_series_matrix)]


@contextmanager
def open_source(path: Path):
    # New readers can be registered here. Each must yield the Matrix contract.
    with path.open("rb") as raw:
        magic = raw.read(2)
        raw.seek(0)
        if magic == b"\x1f\x8b":
            with gzip.GzipFile(fileobj=raw) as content:
                first_line = first_content_line(content)
        else:
            first_line = first_content_line(raw)
    for matches, read in READERS:
        if matches(first_line):
            with read(path) as matrix:
                yield matrix
            return
    raise IntakeError("Unsupported file format. Supply the format and a data dictionary.")


def first_content_line(handle):
    for line in handle:
        line = line.removeprefix(b"\xef\xbb\xbf")
        if line.strip():
            return line
    return b""
