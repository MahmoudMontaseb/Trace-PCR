"""Local human review of a study-specific codebook. No edits to reference profiles."""
import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .catalog import unique_keys, profile, authorized_rules
from .geo import IntakeError, open_source
from .pipeline import digest, inspect


def require(condition, message):
    if not condition:
        raise IntakeError(message)


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def inventory(path):
    original = digest(path)
    facts = inspect(path)
    with open_source(path) as m:
        fields = {k: dict(counts=dict(Counter(v.values())), absent=len(m.sample_ids)-len(v))
                  for k, v in m.characteristics.items()}
        require(original == digest(path), "Source changed during inspection")
        return dict(study=m.study_id, platforms=m.platforms, input_sha256=digest(path),
                    assessment=facts.get("discovery", "reviewed profile"), fields=fields,
                    expression=facts["expression"], metadata=m.series, processing=m.processing)


def propose(path, book):
    data = inventory(path)
    require(data["study"] == book["study"] and data["platforms"] == [book["platform"]], "Study/platform mismatch")
    require(data["expression"]["missing_cells"] == 0, "Missing expression cells")
    if isinstance(data["assessment"], dict):
        require(data["assessment"]["relevance"] == "relevant", "Resolve relevance, timing or conflicting evidence first")
    with open_source(path) as m:
        require(m.series["organism_complete"] == ["yes"] and set(m.series["organism_ch1"]) == {"Homo sapiens"}, "Verify human organism for every sample")
        require(m.series["type"] == ["Expression profiling by array"], "Only expression arrays supported")
        require(m.processing and all(v.strip() for v in m.processing), "Missing processing metadata")
        rules = authorized_rules(m.platforms, profile(m.study_id))
        require(not profile(m.study_id) or rules, "Reference platform mismatch")
        require(book["patient"] != book["outcome"] and book["patient"] in m.characteristics, "Patient field required")
        field = book["outcome"]
        require(field in m.characteristics and not re.search(r"predict|rcb|survival|proxy|radiolog|clinical response", field), "Invalid or proxy endpoint")
        if not rules:
            require(any(c["field"] == field and c["target"] == "pcr_binary" and not c["contradictions"]
                        for c in data["assessment"]["candidates"]), "No independent endpoint support")
        for key in ("source", "endpoint_definition", "identity_evidence", "timing_evidence", "normalization", "namespace", "scale", "patient_namespace", "treatment"):
            require(isinstance(book[key], str) and book[key].strip(), "Document " + key)
        require(book["baseline_only"] is True and book["overlap_checked"] is True, "Review leakage and overlap")
        mapping = book["pcr_binary"]
        require(isinstance(mapping, dict), "Supply an explicit code dictionary")
        require(re.fullmatch(r"GPL[0-9]+",book["platform"]), "Invalid platform")
        require("patient" in book and not re.search(r"sample|specimen|biopsy|gsm",book["patient"]),
                "A specimen identifier cannot establish patient identity")
        require(not re.search(r"raw counts|unprocessed|not normalized", " ".join(m.processing), re.I),
                "Unsupported processing")
        require(re.search(r"\bpcr\b|complete response|no residual invasive",book["endpoint_definition"],re.I),
                "Explicit pathological endpoint required")
        require(mapping and all(type(v) is int and v in (0,1) and k.strip().lower() not in
                ("", "unknown","missing","na","n/a","null") for k,v in mapping.items()), "Invalid codes")
        require(len({k.casefold().strip() for k in mapping}) == len(mapping), "Conflicting normalized codes")
        if rules:
            rule = rules["pcr_binary"]
            from .catalog import default_mapping
            require(default_mapping(m.characteristics, rules).get("pcr_binary") == field and
                    all(str(rule["values"].get(k.strip().casefold())) == str(v) for k,v in mapping.items()),
                    "Cannot override reviewed rules")
        counts = data["fields"][field]
        require(not counts["absent"] and set(counts["counts"]) == set(mapping), "Absent or unsupported outcomes. Keep separate raw export.")
        require(digest(path) == data["input_sha256"], "Source changed during review")
        return dict(version=1, input_sha256=data["input_sha256"], dictionary_sha256=fingerprint(book),
                    profile_sha256=profile(m.study_id).get("sha256"), evidence=book, observed=counts)


def decide(path, book, reviewer, accepted):
    require(reviewer.strip(), "Name the reviewer")
    proposal = propose(path, book)
    return dict(proposal=proposal, decision="confirmed" if accepted else "rejected",
                reviewer=reviewer, time=datetime.now(timezone.utc).isoformat(), digest=fingerprint(proposal))


def combine(entries, out):
    samples, frames, records, studies = [], [], [], set()
    signature = None
    for path, book, record in entries:
        p = propose(path, book)
        require(record["decision"] == "confirmed" and record["reviewer"].strip() and record["time"]
                and record["proposal"] == p and record["digest"] == fingerprint(p), "Stale or absent confirmation")
        require(book["study"] not in studies, "Repeated study")
        studies.add(book["study"])
        with open_source(path) as m:
            current = [book[k] for k in ("platform","namespace","scale","normalization","endpoint_definition",
                                         "patient_namespace","treatment")] + [m.processing]
            require(signature is None or signature == current, "Different platform, assay, processing, identity scope, treatment or endpoint")
            signature = current
            patients = m.characteristics[book["patient"]]
            for gsm in m.sample_ids:
                patient = patients.get(gsm, "").strip()
                require(patient.casefold() not in ("","na","n/a","unknown","missing","null"), "Missing patient identity")
                raw = m.characteristics[book["outcome"]][gsm]
                samples.append(dict(study=m.study_id, sample=gsm, patient=patient, raw=raw, pcr_binary=book["pcr_binary"][raw]))
            frame = pd.DataFrame(m.expression_rows, columns=["probe", *m.sample_ids]).set_index("probe")
            require(not frames or set(frame.index) == set(frames[0].index), "Feature sets differ")
            frames.append(frame)
        require(digest(path) == p["input_sha256"], "Input changed during export")
        records.append(record)
    table = pd.DataFrame(samples)
    for key in ("sample","patient"):
        require(table[key].str.casefold().is_unique, "Overlapping " + key)
    expression = pd.concat(frames, axis=1)
    require(list(expression.columns) == list(table["sample"]), "Misaligned samples")
    require(not expression.astype(float).T.duplicated().any(), "Identical expression profiles")
    out.mkdir(parents=True, exist_ok=False)
    table.to_parquet(out/"samples.parquet", index=False)
    expression.astype(float).to_parquet(out/"expression.parquet")
    (out/"audit.json").write_text(json.dumps(dict(records=records, exclusions=[],
        action="Aligned identical feature sets by probe ID. No rescaling or imputation.",
        limitation="Review batch effects and near duplicates. Split by study before fitting. No model authorization."), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inspect","propose","confirm","reject","merge"])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--reviewer", default="")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = args.files
    if args.action == "merge":
        require(len(paths)%3 == 0, "Supply matrix, dictionary and decision for each study")
        return combine([(paths[i], read(paths[i+1]), read(paths[i+2])) for i in range(0,len(paths),3)], args.out)
    if args.action == "inspect":
        result = inventory(paths[0])
    elif args.action == "propose":
        result = dict(status="proposed", proposal=propose(paths[0], read(paths[1])))
    else:
        result = decide(paths[0], read(paths[1]), args.reviewer, args.action=="confirm")
        require(result["proposal"] == read(paths[2])["proposal"], "Inspect fresh proposal before deciding")
    with args.out.open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        raise SystemExit(f"Review stopped: {exc}") from None
