import csv
import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from tracepcr.geo import open_source
from tracepcr.pipeline import digest, harmonize, inspect

ROOT = Path(__file__).resolve().parents[1]
UNKNOWN = ROOT / "examples" / "inputs" / "synthetic_unreviewed_series_matrix.txt"
OFFICIAL_41998 = Path(os.getenv("TRACEPCR_GEO_MATRIX", ROOT / "data" / "GSE41998_series_matrix.txt.gz"))
OFFICIAL_20194 = Path(os.getenv("TRACEPCR_ALT_GEO_MATRIX", ROOT / "data" / "GSE20194_series_matrix.txt.gz"))

MATRIX = '''!Series_geo_accession\t"GSE41998"
!Series_title\t"Synthetic fixture"
!Sample_geo_accession\t"GSM1"\t"GSM2"\t"GSM3"\t"GSM4"\t"GSM5"
!Sample_platform_id\t"GPL571"\t"GPL571"\t"GPL571"\t"GPL571"\t"GPL571"
!Sample_characteristics_ch1\t"pcr: Yes"\t"pcr: No"\t"pcr: 0"\t""\t"pcr: "
!Sample_characteristics_ch1\t"pcrrcb1: No"\t"pcrrcb1: Yes"\t"pcrrcb1: Yes"\t""\t""
!Sample_characteristics_ch1\t"ac response: complete response"\t""\t""\t""\t""
!series_matrix_table_begin
"ID_REF"\t"GSM3"\t"GSM1"\t"GSM2"\t"GSM4"\t"GSM5"
"p1"\t1.1000\t2e-2\t3.3\t4.4\t5.5
!series_matrix_table_end
'''


def samples(folder):
    with (folder / "samples.tsv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def cli(command, source, out=None):
    args = [sys.executable, "-m", "tracepcr", command, str(source)]
    if out is not None:
        args.extend(["--out", str(out)])
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")


def audit(folder):
    return json.loads((folder / "audit.json").read_text(encoding="utf-8"))


class IntakeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "input.txt"
        self.source.write_text(MATRIX, encoding="utf-8")
        self.out = self.root / "results"

    def test_aligns_by_gsm_and_keeps_unresolved_codes(self):
        report = harmonize(self.source, self.out)
        rows = samples(self.out)
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual([r["sample_id"] for r in rows], ["GSM3", "GSM1", "GSM2", "GSM4", "GSM5"])
        self.assertEqual([r["pcr_raw"] for r in rows], ["0", "Yes", "No", "", ""])
        self.assertEqual([r["pcr_binary"] for r in rows], ["", "1", "0", "", ""])
        self.assertEqual(rows[3]["pcr_mapping_status"], "review_field_absent")
        self.assertEqual(rows[4]["pcr_mapping_status"], "review_blank")
        self.assertEqual([r["pcrrcb1_raw"] for r in rows], ["Yes", "No", "Yes", "", ""])
        self.assertNotIn("ch1/ac response", rows[0])
        self.assertNotIn("pcrrcb1_raw", report["baseline_predictor_candidates"])
        self.assertEqual(report["raw_only_fields"]["ch1/pcrrcb1"]["role"], "secondary_outcome")
        pcr_questions = {q["reason"]: q["sample_ids"] for q in report["review_questions"] if q["field"] == "pcr_binary"}
        self.assertEqual(pcr_questions, {
            "review_unrecognized_code": ["GSM3"], "review_field_absent": ["GSM4"], "review_blank": ["GSM5"],
        })
        with gzip.open(self.out / "expression.tsv.gz", "rt", encoding="utf-8") as handle:
            header, probe = list(csv.reader(handle, delimiter="\t"))
        self.assertEqual(probe, ["p1", "1.1000", "2e-2", "3.3", "4.4", "5.5"])
        self.assertEqual(header[1:], [r["sample_id"] for r in rows])
        self.assertTrue(report["checks"]["input_metadata_reordered_by_gsm"])
        self.assertEqual(report, audit(self.out))

    def test_identifies_gzip_without_file_suffix(self):
        self.source.write_bytes(gzip.compress(MATRIX.encode("utf-8")))
        summary = inspect(self.source)
        self.assertEqual((summary["format"], summary["compression"]), ("geo_series_matrix", "gzip"))
        self.assertEqual(summary["expression"], {"feature_count": 1, "missing_cells": 0})
        self.assertEqual(cli("harmonize", self.source, self.out).returncode, 0)
        self.assertEqual(audit(self.out)["input"]["compression"], "gzip")

    def test_wrong_mapping_cannot_overwrite_raw_or_invent_label(self):
        report = harmonize(self.source, self.out, proposal={"pcr_binary": "ch1/pcrrcb1"})
        self.assertEqual(report["rejected_proposals"], {"pcr_binary": "ch1/pcrrcb1"})
        self.assertEqual(samples(self.out)[1]["pcr_raw"], "Yes")
        self.assertTrue(all(not r["pcr_binary"] for r in samples(self.out)))

    def test_cli_integrity_failures_block_with_audit_only(self):
        cases = (
            ("sample,pcr\nGSM1,Yes\n", "Unsupported file format"),
            (MATRIX.replace('"GSM3"\t"GSM1"', '"GSM1"\t"GSM1"'), "Duplicate GSM identifier GSM1 in expression"),
            (MATRIX.replace('"GSM1"\t"GSM2"', '"GSM1"\t"GSM1"'), "Duplicate GSM identifier GSM1 in sample metadata"),
            (MATRIX.replace('"GSM3"\t"GSM1"', '"GSM9"\t"GSM1"'), "GSM sets differ"),
            (MATRIX.replace("!series_matrix_table_end", ""), "End marker"),
            (MATRIX.replace("2e-2", "abc"), "Nonnumeric expression value"),
        )
        for i, (content, issue) in enumerate(cases):
            with self.subTest(issue=issue):
                self.source.write_text(content, encoding="utf-8")
                folder = self.root / f"blocked-{i}"
                result = cli("harmonize", self.source, folder)
                self.assertEqual(result.returncode, 2, result.stderr)
                report = audit(folder)
                self.assertEqual(report["status"], "BLOCK")
                self.assertIn(issue.casefold(), report["review_requests"][0].casefold())
                self.assertFalse(report["checks"]["exports_verified"])
                self.assertEqual([p.name for p in folder.iterdir()], ["audit.json"])

    def test_unknown_study_keeps_valid_expression_with_review(self):
        result = cli("simulate", UNKNOWN, self.out)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = audit(self.out)
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["unmapped_fields"], ["ch1/posttherapy outcome"])
        self.assertEqual(report["agent"]["response_mode"], "simulated_groq")
        self.assertEqual(report["agent"]["usage"]["requests"], 2)
        self.assertEqual(report["agent"]["tool_calls"], [
            "inspect_input", "study_metadata", "lookup_evidence", "request_field_description",
        ])
        self.assertEqual(report["agent"]["evidence_requests"][0]["field"], "ch1/posttherapy outcome")
        self.assertEqual(report["applied_mappings"], {})
        self.assertTrue(report["checks"]["sample_ids_same_order_in_outputs"])
        self.assertEqual(set(samples(self.out)[0]), {"sample_id", "study_id"})

    def test_cli_sdk_verifies_mcp_tools_through_streamable_http(self):
        result = cli("mcp-check", self.source)
        self.assertEqual(result.returncode, 0, result.stderr)
        response = json.loads(result.stdout)
        self.assertEqual(set(response["tools"]), {"inspect_input", "study_metadata", "lookup_evidence"})
        self.assertEqual(response["input"]["expression"]["feature_count"], 1)
        self.assertEqual(response["metadata"]["dictionary"]["rules"]["pcr_binary"]["values"], {"yes": "1", "no": "0"})
        self.assertIn("geo_pcr_yes", response["evidence"]["references"])
        self.assertNotIn('"GSM1"', result.stdout)

    def test_sdk_rejects_incorrect_proposal_without_relaxing_cli_result(self):
        from tracepcr.demo import next_action, run_simulated

        def wrong_mapping(messages):
            action = next_action(messages)
            if action and action[0] == "submit_mapping":
                return "submit_mapping", {"links": ["pcr_binary=ch1/pcrrcb1"]}
            return action

        async def simulate_wrong_mapping(path, out):
            return await run_simulated(path, out, decide=wrong_mapping)

        # Call the CLI entry point with the injected HTTP simulator so the exit
        # code, SDK subprocess run and resulting files are checked together.
        import contextlib
        import io
        from unittest.mock import patch
        from tracepcr.__main__ import main

        with patch.object(sys, "argv", ["tracepcr", "simulate", str(self.source), "--out", str(self.out)]):
            with patch("tracepcr.demo.run_simulated", new=simulate_wrong_mapping):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(), 0)
        report = audit(self.out)
        log = report["agent"]["tool_log"]
        self.assertEqual([entry["tool"] for entry in log], [
            "inspect_input", "study_metadata", "lookup_evidence", "request_field_description", "submit_mapping",
        ])
        self.assertIn(log[2]["arguments"]["code"], ("0", ""))
        self.assertEqual(log[2]["result"]["status"], "code_unreviewed")
        decision = report["decision_summary"]
        self.assertEqual(decision["validation"]["rejected_proposals"], {"pcr_binary": "ch1/pcrrcb1"})
        self.assertNotIn("pcr_binary", decision["applied"])
        self.assertEqual(report["rejected_proposals"], {"pcr_binary": "ch1/pcrrcb1"})
        self.assertEqual(samples(self.out)[1]["pcr_raw"], "Yes")
        self.assertTrue(all(not row["pcr_binary"] for row in samples(self.out)))
        self.assertEqual(report["status"], "REVIEW")
        self.assertFalse(report["model_execution_authorized"])

    def test_sdk_stops_on_block(self):
        self.source.write_text("unsupported")
        result = cli("simulate", self.source, self.out)
        self.assertEqual(result.returncode, 2, result.stderr)
        report = audit(self.out)
        self.assertEqual(report["status"], "BLOCK")
        self.assertEqual(report["agent"]["tool_calls"], ["inspect_input"])
        self.assertEqual(report["agent"]["usage"]["requests"], 0)
        self.assertEqual(report["agent"]["tool_log"][0]["result"]["status"], "BLOCK")

    def test_alternate_outcome_mapping_on_small_fixture(self):
        text = MATRIX.replace("GSE41998", "GSE20194").replace("GPL571", "GPL96")
        text = text[:text.index('!Sample_characteristics_ch1\t"pcrrcb1')] + text[text.index("!series_matrix_table_begin"):]
        self.source.write_text(text.replace("pcr: Yes", "pcr_vs_rd: pCR").replace("pcr: No", "pcr_vs_rd: RD").replace(
            "pcr: 0", "pcr_vs_rd: RD"
        ), encoding="utf-8")
        report = harmonize(self.source, self.out)
        self.assertEqual(report["applied_mappings"]["pcr_binary"]["source_field"], "ch1/pcr_vs_rd")
        self.assertEqual([row["pcr_binary"] for row in samples(self.out)], ["0", "1", "0", "", ""])

    def assert_expression_matches_source(self, source, output, ids):
        with open_source(source) as matrix, gzip.open(output, "rt", encoding="utf-8", newline="") as handle:
            rows = csv.reader(handle, delimiter="\t")
            self.assertEqual(next(rows), ["feature_id", *ids])
            for original, exported in zip_longest(matrix.expression_rows, rows):
                self.assertEqual(original, exported)

    @unittest.skipUnless(OFFICIAL_41998.is_file() or "TRACEPCR_GEO_MATRIX" in os.environ, "official GSE41998 matrix absent")
    def test_official_gse41998(self):
        result = cli("simulate", OFFICIAL_41998, self.out)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = audit(self.out)
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["pcr_raw_counts"], {"Yes": 69, "No": 184, "0": 20, "<field absent>": 6})
        self.assertEqual(report["input"]["sha256"], digest(OFFICIAL_41998))
        self.assertEqual(report["checks"]["feature_count"], 22277)
        self.assertTrue(any("RMA" in note for note in report["source_processing"]))
        sample_rows = samples(self.out)
        ids = [row["sample_id"] for row in sample_rows]
        self.assertEqual(len(set(ids)), 279)
        self.assertEqual(Counter(row["pcr_binary"] for row in sample_rows), {"1": 69, "0": 184, "": 26})
        self.assertEqual(len([item for item in report["unresolved_values"] if item["field"] == "pcr_binary"]), 26)
        self.assertEqual(report["agent"]["tool_calls"][-2:], ["request_field_description", "submit_mapping"])
        self.assertEqual(report["agent"]["stop_reason"], "reviewed_links_submitted")
        usage = report["agent"]["usage"]
        self.assertEqual(usage["requests"], 3)
        self.assertIsNone(usage["total_tokens"])
        self.assertEqual({call["provider"] for call in usage["calls"]}, {"simulated_groq"})
        lookup = report["agent"]["tool_log"][2]
        self.assertEqual(lookup["arguments"], {"field": "ch1/pcr", "code": "0"})
        self.assertEqual(lookup["result"]["status"], "code_unreviewed")
        self.assertIsNone(lookup["result"]["mapped_value"])
        self.assertEqual(report["decision_summary"]["unresolved_outcome_samples"], 26)
        self.assertIn("geo_pcr_yes", report["decision_summary"]["applied"]["pcr_binary"]["evidence_ids"])
        self.assert_expression_matches_source(OFFICIAL_41998, self.out / "expression.tsv.gz", ids)

    @unittest.skipUnless(OFFICIAL_20194.is_file() or "TRACEPCR_ALT_GEO_MATRIX" in os.environ, "official GSE20194 matrix absent")
    def test_official_gse20194(self):
        result = cli("simulate", OFFICIAL_20194, self.out)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = audit(self.out)
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["pcr_raw_counts"], {"pCR": 56, "RD": 222})
        self.assertEqual(report["documented_sample_count"], 230)
        self.assertEqual(report["checks"]["sample_count"], 278)
        self.assertEqual(report["checks"]["feature_count"], 22283)
        self.assertEqual(report["source_processing"], ["MAS5"])
        self.assertEqual(report["applied_mappings"]["pcr_binary"]["source_field"], "ch1/pcr_vs_rd")
        self.assertEqual(report["unresolved_values"], [])
        self.assertEqual(report["agent"]["tool_calls"][-2:], ["submit_mapping", "request_field_description"])
        rows = samples(self.out)
        self.assertEqual(Counter(row["pcr_binary"] for row in rows), {"1": 56, "0": 222})
        self.assert_expression_matches_source(OFFICIAL_20194, self.out / "expression.tsv.gz", [row["sample_id"] for row in rows])


if __name__ == "__main__":
    unittest.main()
