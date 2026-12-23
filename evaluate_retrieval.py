"""Offline retrieval benchmark. Labels are retrieval relevance judgments only."""
from time import perf_counter
from tracepcr.catalog import profile
from tracepcr.semantic_retrieval import ROOT, runtime, suggest, SEMANTIC_MIN

DEV = [
    ("Pathologic complete response", "pcr_binary"),
    ("complete pathologic remission after neoadjuvant therapy", "pcr_binary"),
    ("her2 status", "her2_status"), ("er stat", "er_status"), ("pr state", "pr_status"),
    ("partial response", None), ("residual tumour", None), ("body weight", None),
    ("response", None), ("PCR RCB-I", None), ("treatment arm", None), ("biopsy time", None),
]
HELD = [
    ("ch1/pcr", "pcr_binary"), ("ch1/er", "er_status"), ("ch1/pr", "pr_status"),
    ("ch1/her2stat", "her2_status"), (" CH1/  PcR ", "pcr_binary"),
    ("HER2    STAT", "her2_status"), ("ER STATUS", "er_status"),
    ("her2sta", "her2_status"), ("pr staus", "pr_status"), ("pcr binry", "pcr_binary"),
    ("Pathological complete response after treatment", "pcr_binary"),
    ("complete pathological response following neoadjuvant chemotherapy", "pcr_binary"),
    ("pathologic response complete after neoadjuvant treatment", "pcr_binary"),
    ("absence of residual invasive cancer after therapy", "pcr_binary", "GSE20194", "GPL96"),
    ("ch1/er status ihc", "er_status", "GSE32646", "GPL570"),
    ("HER 2 Status", "her2_status", "GSE20271", "GPL96"),
    ("receptor status", None), ("outcome", None), ("response to therapy", None),
    ("partial pathological response after neoadjuvant treatment", None),
    ("residual disease after neoadjuvant treatment", None), ("pCR/RCB-I", None),
    ("ch1/pcrrcb1", None), ("ch1/her2", None), ("tumor diameter", None),
    ("slide barcode", None), ("incubator voltage", None), ("0", None), ("1", None),
    ("ch1/pcr", None, "GSE999999", "GPL571"), ("ch1/pcr", None, "GSE41998", "GPL96"),
    ("ch1/pcr_vs_rd", None, "GSE41998", "GPL571"),
]


def evaluate(cases, mode):
    hits = recall = false = coverage = 0
    elapsed = 0
    positives = sum(case[1] is not None for case in cases)
    for field, expected, *scope in cases:
        study, platform = scope or ("GSE41998", "GPL571")
        data = profile(study)
        start = perf_counter()
        result = suggest(field, [platform], data, mode, enabled=True)
        elapsed += perf_counter() - start
        if result["semantic"].startswith("unavailable"):
            raise RuntimeError(result)
        targets = [c["target"] for c in result["candidates"]]
        coverage += bool(targets)
        hits += targets[:1] == [expected]
        recall += expected in targets
        false += expected is None and bool(targets)
        print(mode, study, field, expected, [(c["target"], round(c["score"], 3)) for c in result["candidates"]])
    print("SUMMARY", mode, positives, len(cases)-positives, hits, recall, false, coverage,
          round(1000*elapsed/len(cases), 3), "ms")


if __name__ == "__main__":
    start = perf_counter()
    runtime()
    print("INIT", perf_counter()-start, SEMANTIC_MIN, sum(p.stat().st_size for p in ROOT.glob("*")))
    evaluate(DEV, "semantic")
    for method in ("exact", "lexical", "semantic", "hybrid"):
        evaluate(HELD, method)
