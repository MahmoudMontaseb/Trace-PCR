"""Reassemble the official GSE20271 sample-table export into a local Series Matrix."""

import csv
import gzip
import shutil
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .geo import BEGIN, END, IntakeError, validate_ids
from .pipeline import digest


STUDY = "GSE20271"
QUERY = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={STUDY}"
SERIES_URL = QUERY + "&targ=self&form=text&view=full"
SAMPLES_URL = QUERY + "&targ=gsm&form=text&view=full"
SERIES_FIELDS = {
    "!Series_geo_accession", "!Series_title", "!Series_summary", "!Series_overall_design",
    "!Series_type", "!Series_pubmed_id", "!Series_last_update_date",
}
SAMPLE_FIELDS = (
    "!Sample_geo_accession", "!Sample_platform_id", "!Sample_data_processing",
)


def fetch_soft_matrix(path):
    with TemporaryDirectory(dir=path.parent) as temp:
        series, samples = Path(temp) / "series.soft", Path(temp) / "samples.soft"
        for url, target in ((SERIES_URL, series), (SAMPLES_URL, samples)):
            with urlopen(url, timeout=120) as response, target.open("wb") as output:
                shutil.copyfileobj(response, output)
        assemble_soft_matrix(series, samples, path)
    return {"series_metadata": SERIES_URL, "sample_tables": SAMPLES_URL}


def read_sample(handle, gsm):
    headers = defaultdict(list)
    for line in handle:
        if line.rstrip("\r\n") == "!sample_table_begin":
            break
        key, separator, value = line.rstrip("\r\n").partition(" = ")
        if separator:
            headers[key].append(value)
    else:
        raise IntakeError(f"Missing expression table for {gsm} in the GEO export.")
    if (
        headers["!Sample_geo_accession"] != [gsm]
        or STUDY not in headers["!Sample_series_id"]
        or headers["!Sample_platform_id"] != ["GPL96"]
        or handle.readline().rstrip("\r\n") != "ID_REF\tVALUE"
    ):
        raise IntakeError(f"Unexpected accession, platform or expression header for {gsm}.")
    probes = {}
    for line in handle:
        if line.rstrip("\r\n") == "!sample_table_end":
            break
        probe, separator, value = line.rstrip("\r\n").partition("\t")
        if not separator or not probe or probe in probes:
            raise IntakeError(f"Invalid or duplicate probe ID in the expression table for {gsm}.")
        probes[probe] = value
    else:
        raise IntakeError(f"Truncated expression table for {gsm}.")
    if headers["!Sample_data_row_count"] != [str(len(probes))]:
        raise IntakeError(f"Incomplete GEO expression table for {gsm}. Request the full text export.")
    return headers, probes


def assemble_soft_matrix(series_path, samples_path, path):
    series = defaultdict(list)
    with series_path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            key, separator, value = line.rstrip("\r\n").partition(" = ")
            if separator:
                series[key].append(value)
    ids = series["!Series_sample_id"]
    validate_ids(ids, "GSE20271 Series sample list")
    if series["!Series_geo_accession"] != [STUDY]:
        raise IntakeError(f"Expected the {STUDY} GEO Series metadata export.")

    samples = {}
    probe_ids = []
    field_values = defaultdict(dict)
    with samples_path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.startswith("^SAMPLE = "):
                continue
            gsm = line.removeprefix("^SAMPLE = ").strip()
            if gsm in samples:
                raise IntakeError(f"Duplicate sample {gsm} in the GEO sample export.")
            headers, probes = read_sample(handle, gsm)
            if not probe_ids:
                probe_ids = list(probes)
            if len(probes) != len(probe_ids) or any(probe not in probes for probe in probe_ids):
                raise IntakeError(f"Probe sets for {gsm} differ from the other GEO sample tables.")
            samples[gsm] = headers, [probes[probe] for probe in probe_ids]
            for cell in headers["!Sample_characteristics_ch1"]:
                field, separator, _ = cell.partition(":")
                field = field.strip().casefold()
                if not field or not separator or gsm in field_values[field]:
                    raise IntakeError(f"Invalid or duplicate characteristic in the GEO export for {gsm}.")
                field_values[field][gsm] = cell
    if set(samples) != set(ids):
        raise IntakeError("GSE20271 sample tables do not match its GEO Series sample list.")

    with gzip.GzipFile(str(path), "wb", mtime=0) as raw:
        with TextIOWrapper(raw, encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            for key, values in series.items():
                if key in SERIES_FIELDS:
                    writer.writerows([key, value] for value in values)
            writer.writerow(["!Series_source", "Reassembled from full NCBI GEO SOFT record and sample expression tables."])
            writer.writerow(["!Series_source", SERIES_URL, f"sha256:{digest(series_path)}"])
            writer.writerow(["!Series_source", SAMPLES_URL, f"sha256:{digest(samples_path)}"])
            for key in SAMPLE_FIELDS:
                writer.writerow([key, *(next(iter(samples[gsm][0][key]), "") for gsm in ids)])
            for values in field_values.values():
                writer.writerow(["!Sample_characteristics_ch1", *(values.get(gsm, "") for gsm in ids)])
            writer.writerow([BEGIN])
            writer.writerow(["ID_REF", *ids])
            columns = [samples[gsm][1] for gsm in ids]
            for probe, values in zip(probe_ids, zip(*columns, strict=True), strict=True):
                writer.writerow([probe, *values])
            writer.writerow([END])
