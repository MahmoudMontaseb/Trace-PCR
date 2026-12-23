"""Public independent inspection. No model provider required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from tracepcr.dashboard import fetch_series
from tracepcr.review import inventory


def evaluate(path):
    item = inventory(path)
    assert item["study"] == "GSE25066"
    assessment = item["assessment"]
    field = "ch1/pathologic_response_pcr_rd"
    print(json.dumps(dict(study=item["study"], input_sha256=item["input_sha256"],
                          expression=item["expression"], relevance=assessment["relevance"],
                          missing=assessment["missing"], evidence=assessment["evidence"],
                          raw=item["fields"][field],
                          candidates=[x for x in assessment["candidates"] if x["field"] == field]),
                     indent=2))


if __name__ == "__main__":
    import sys
    with TemporaryDirectory() as tmp:
        path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(tmp)/"public.gz"
        if len(sys.argv)==1:
            fetch_series("GSE25066",path)
        evaluate(path)

