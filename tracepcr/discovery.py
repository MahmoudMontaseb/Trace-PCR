"""Review-only concept retrieval. Never imports clinical value rules."""
import os
import re
from collections import Counter
from .semantic_retrieval import normalize, reviewed_vectors

# Phase 1 endpoint, receptor covariates and study identity metadata.
CONCEPTS = {
    "pcr_binary": "pcr pathological complete response absence of residual invasive cancer after systemic therapy",
    "er_status": "er estrogen receptor expression immunostaining",
    "pr_status": "pr progesterone receptor expression immunostaining",
    "her2_status": "her2 erbb2 amplification receptor status",
    "patient_id": "patient subject participant identifier id",
    "sample_id": "sample specimen biopsy accession identifier id",
    "treatment": "treatment regimen drug chemotherapy arm",
    "time": "collection time before therapy baseline pretreatment",
    "platform": "platform assay microarray technology",
    "cohort": "cohort subgroup population study site",
}
SIGNALS = {
    "breast": r"\b(breast|mammary|tnbc)\b",
    "malignancy": r"carcinoma|cancer|tumou?r|malignan|tnbc",
    "therapy": r"neo\s*adjuvant|pre\s*operative|primary systemic|\bnac\b",
    "endpoint": r"\bpcr\b|pathologic\w* (?:complete )?(?:response|remission)|residual (?:invasive )?disease",
    "baseline": r"pre\s*treatment|baseline|before (?:therapy|treatment|chemotherapy)|treatment naïve",
    "expression": r"expression profil|gene expression|transcriptom|rna seq",
    "conflict": r"post treatment only|no (?:neo\s*adjuvant|pcr)|cell lines? only|quantitative pcr|rt pcr|adjuvant only|after treatment|posttherapy|posttreatment",
    "other": r"lung cancer|prostate cancer|melanoma|leukemia|colon cancer|mouse|mus musculus",
}


def candidates(fields):
    names = list(fields)[:64]
    texts = tuple(CONCEPTS.values())
    scores = None
    if names and os.getenv("TRACE_EMBEDDINGS_ENABLED", "true").lower() == "true":
        try:
            scores = reviewed_vectors(tuple(normalize(n[:200]) for n in names)) @ reviewed_vectors(texts).T
        except Exception:  # optional ONNX binaries may report platform-specific failures
            pass
    result = []
    for i, name in enumerate(names):
        query = normalize(name)
        ranked = []
        for j, (key, description) in enumerate(CONCEPTS.items()):
            words = set(query.split())
            lexical = len(words & set(description.split())) / max(1, len(words))
            cosine = float(scores[i, j]) if scores is not None else 0
            exact = query == normalize(key)
            score = max(float(exact), lexical, cosine)
            if score < .38:
                continue
            conflict = bool(re.search(r"\b(prediction|predicted|rcb|survival|ct|rt|quantitative|proxy)\b", query))
            ranked.append(dict(field=name, target=key, score=round(score, 4),
                               method="exact" if exact else "cosine" if cosine > lexical else "lexical",
                               definition=description, source="!Sample_characteristics_" + name.split("/")[0],
                               contradictions=["possible proxy or different endpoint"] if conflict else [],
                               review_required=True, validation="unapproved"))
        result.extend(sorted(ranked, key=lambda x: -x["score"])[:2])
    return result


def assess(matrix):
    sources = [(k, v) for k, values in matrix.series.items() for v in values]
    sources += [("characteristic", f) for f in matrix.characteristics]
    sources += [("processing", v) for v in matrix.processing]
    evidence = {}
    for source, value in sources:
        text = normalize(value)
        for label, pattern in SIGNALS.items():
            match = re.search(pattern, text)
            if match:
                evidence.setdefault(label, [source, match.group()])
    if "other" in evidence and "breast" not in evidence:
        status = "incompatible"
    elif all(k in evidence for k in list(SIGNALS)[:6]) and not {"conflict","other"} & evidence.keys():
        status = "relevant"
    elif "breast" in evidence and {"therapy","endpoint","malignancy"} & evidence.keys():
        status = "potentially relevant"
    else:
        status = "insufficient information"
    suggestions = candidates(matrix.characteristics)
    # Only short, low-cardinality code-like tokens are eligible for agent context.
    for item in suggestions:
        if item["target"] != "pcr_binary" or item["contradictions"]:
            continue
        values = matrix.characteristics[item["field"]]
        counts = Counter(values.values())
        item["absent"] = len(matrix.metadata_ids) - len(values)
        item["blank"] = sum(n for k,n in counts.items() if not k.strip())
        if len(counts) <= 12 and all(re.fullmatch(r"[a-zA-Z .+-]{0,15}|[0-9]{1,2}", k) for k in counts):
            item["observed_codes"] = dict(counts)
        item["decision"] = "Request a study-specific definition for each code. Preserve raw values."
    return dict(relevance=status, evidence=evidence, missing=[k for k in list(SIGNALS)[:6] if k not in evidence],
                technical="review required", candidates=suggestions,
                omitted_fields=max(0, len(matrix.characteristics)-64))

