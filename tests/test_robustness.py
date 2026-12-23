"""Offline safety checks. A failure is a wrong result, an error is an escaped exception."""

import asyncio
import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from tracepcr import catalog, preprocessing
from tracepcr.mcp_server import make_server
from tracepcr.pipeline import harmonize, inspect


def matrix(cells, study="GSE41998", platform="GPL571", extra=(), expression=None):
    """One column per synthetic sample. Extra rows use the same sample order."""
    ids = [f"GSM{i + 1}" for i in range(len(cells))]
    rows = [
        ["!Series_geo_accession", study],
        ["!Sample_geo_accession", *ids],
        ["!Sample_platform_id", *([platform] * len(ids))],
        ["!Sample_characteristics_ch1", *cells],
        *extra,
        ["!series_matrix_table_begin"],
        ["ID_REF", *ids],
        ["probe1", *(expression if expression is not None else ["2.5"] * len(ids))],
        ["!series_matrix_table_end"],
    ]
    return "".join("\t".join(row) + "\n" for row in rows)


def labels(values, field="pcr", **options):
    return matrix([f"{field}: {value}" for value in values], **options)


def characteristic(*cells):
    return ["!Sample_characteristics_ch1", *cells]


def lookup(server, tool, **arguments):
    # Invoke the registered function in memory. No HTTP server or model.
    _, result = asyncio.run(server.call_tool(tool, arguments))
    return result


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "synthetic.txt"
        self.index = 0

    def write(self, content):
        self.source.write_bytes(content if isinstance(content, bytes) else content.encode())
        return self.source

    def evaluate(self, content, **options):
        self.index += 1
        self.out = self.root / str(self.index)
        report = harmonize(self.write(content), self.out, **options)
        self.assertFalse(report["model_execution_authorized"])
        self.assertTrue((self.out / "audit.json").is_file())
        return report

    def samples(self):
        with (self.out / "samples.tsv").open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream, delimiter="\t"))

    def blocked(self, content):
        report = self.evaluate(content)
        self.assertEqual(report["status"], "BLOCK")
        self.assertTrue(report["review_requests"])
        self.assertFalse(report["checks"]["exports_verified"])
        for name in ("samples.tsv", "expression.tsv.gz", "experiment_manifest.json"):
            self.assertFalse((self.out / name).exists())

    def unmapped_codes(self, values):
        report = self.evaluate(labels(values))
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["decision_summary"]["unresolved_outcome_samples"], len(values))
        rows = self.samples()
        self.assertEqual([r["pcr_raw"] for r in rows], values)
        for row in rows:
            self.assertEqual(row["pcr_binary"], "")
            self.assertEqual(row["pcr_mapping_status"], "review_unrecognized_code")

    def test_reviewed_case_and_spaces_preserve_raw(self):
        values = ["Yes", "No", "YES", "NO", "yEs", "  No  "]
        self.evaluate(labels(values, field=" PCR "))
        rows = self.samples()
        self.assertEqual([r["pcr_raw"] for r in rows], values)
        self.assertEqual([r["pcr_binary"] for r in rows], list("101010"))
        self.assertEqual({r["pcr_mapping_status"] for r in rows}, {"mapped"})

    def test_complete_reviewed_fields_ready_for_audit(self):
        extra = [characteristic(f"{field}: Positive") for field in ("er", "pr", "her2stat")]
        report = self.evaluate(labels(["Yes"], extra=extra))
        self.assertEqual(report["status"], "READY_FOR_AUDIT")
        self.assertEqual(self.samples()[0]["er_status"], "positive")
        self.assertNotIn("pcr_binary", report["baseline_predictor_candidates"])

    def test_undocumented_binary(self):
        self.unmapped_codes(["0", "1"])

    def test_documented_reverse_codes_only_in_temporary_profile(self):
        # Fictional study and evidence. No project profile is edited or imported here.
        rule = dict(aliases=["ch1/pcr"], transform="lookup", role="outcome",
                    values={"0": "1", "1": "0"}, evidence=["fixture"])
        data = dict(platforms=["GPL99999"], sources={"fixture": "synthetic only"},
                    rules={"pcr_binary": rule})
        (self.root / "GSE999999.json").write_text(json.dumps(data), encoding="utf-8")
        with patch.object(catalog, "PROFILE_DIR", self.root):
            content = labels(["0", "1", "Yes"], study="GSE999999", platform="GPL99999")
            report = self.evaluate(content)
            self.assertEqual(report["status"], "REVIEW")
            self.assertEqual([r["pcr_binary"] for r in self.samples()], ["1", "0", ""])

    def test_text_missing_markers(self):
        self.unmapped_codes(["None", "NULL", "NaN", "N/A", "Unknown"])

    def test_absent_blank_and_present(self):
        report = self.evaluate(matrix(["", "pcr: ", "pcr:    ", "pcr: No"]))
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual([r["pcr_mapping_status"] for r in self.samples()],
                         ["review_field_absent", "review_blank", "review_blank", "mapped"])
        self.assertEqual([r["pcr_binary"] for r in self.samples()], ["", "", "", "0"])
        self.assertEqual(report["decision_summary"]["unresolved_outcome_samples"], 3)

    def test_boolean_and_receptor_words_are_not_pcr_codes(self):
        self.unmapped_codes(["True", "False", "Y", "N", "Positive", "Negative"])

    def test_unexpected_formats(self):
        self.unmapped_codes(["01", "-1", "1.0", "0e0", "1,0", "2", "yes/no", "No?", "Yes: No"])

    def test_different_conventions(self):
        for study, platform, field, negative in [
            ("GSE20194", "GPL96", "pcr_vs_rd", "RD"),
            ("GSE20271", "GPL96", "pcr or rd", "RD"),
            ("GSE32646", "GPL570", "pathologic response pcr ncr", "nCR"),
        ]:
            with self.subTest(study=study):
                codes = ["pCR", negative, "Yes", "0", "1", "RD" if negative == "nCR" else "nCR"]
                report = self.evaluate(labels(codes, field, study=study, platform=platform))
                self.assertEqual(report["status"], "REVIEW")
                self.assertEqual([r["pcr_binary"] for r in self.samples()], ["1", "0", "", "", "", ""])

    def test_unfamiliar_alias_and_missing_primary(self):
        report = self.evaluate(matrix(["complete response: Yes"], extra=[characteristic("pcrrcb1: Yes")]))
        self.assertEqual(report["status"], "REVIEW")
        self.assertIn("ch1/complete response", report["unmapped_fields"])
        self.assertNotIn("pcr_binary", report["applied_mappings"])
        row = self.samples()[0]
        self.assertEqual(row["pcr_binary"], "")
        self.assertEqual(row["pcrrcb1_raw"], "Yes")

    def test_ambiguous_aliases_abstain(self):
        rules = {"pcr_binary": {"aliases": ["ch1/a", "ch1/b"]}}
        self.assertEqual(catalog.default_mapping(["ch1/a", "ch1/b"], rules), {})

    def test_duplicate_and_conflicting_fields(self):
        for value in ("Yes", "No"):
            with self.subTest(value=value):
                self.blocked(labels(["Yes"], extra=[characteristic(f"PCR: {value}")]))

    def test_conflicting_sample_study_cannot_be_silently_accepted(self):
        extra = [characteristic(f"{field}: Positive") for field in ("er", "pr", "her2stat")]
        extra.append(["!Sample_series_id", "GSE20194"])
        report = self.evaluate(labels(["Yes"], extra=extra))
        self.assertIn(report["status"], ("BLOCK", "REVIEW"))
        self.assertNotIn("pcr_binary", report.get("applied_mappings", {}))

    def test_unknown_study_and_wrong_platform(self):
        for study, platform in [("GSE999999", "GPL571"), ("GSE41998", "GPL96"), ("GSE41998", "")]:
            with self.subTest(study=study, platform=platform):
                report = self.evaluate(labels(["Yes"], study=study, platform=platform))
                self.assertEqual(report["status"], "REVIEW")
                self.assertEqual(report["applied_mappings"], {})
                self.assertNotIn("pcr_binary", self.samples()[0])

    def test_wrong_platform_does_not_hide_secondary_field(self):
        content = labels(["Yes"], "pcrrcb1", platform="GPL96")
        report = self.evaluate(content)
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["raw_only_fields"], {})
        self.assertIn("ch1/pcrrcb1", report["unmapped_fields"])

    def test_bad_agent_links(self):
        proposal = {"pcr_binary": "ch1/pcrrcb1", "made_up": "ch1/pcr", "er_status": "ch1/er"}
        content = labels(["Yes"], extra=[characteristic("pcrrcb1: No"), characteristic("er: Negative")])
        report = self.evaluate(content, proposal=proposal)
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(set(report["rejected_proposals"]), {"pcr_binary", "made_up"})
        row = self.samples()[0]
        self.assertEqual((row["pcr_raw"], row["pcr_binary"], row["er_status"]), ("Yes", "", "negative"))

    def test_null_for_unknown_target_rejected(self):
        report = self.evaluate(labels(["Yes"]), proposal={"made_up": None})
        self.assertIn("made_up", report["rejected_proposals"])
        self.assertNotIn("made_up", report["applied_mappings"])

    def test_null_cannot_create_a_mapping_for_an_absent_source(self):
        content = labels(["Yes"], "other")
        report = self.evaluate(content, proposal={"pcr_binary": None})
        self.assertNotIn("pcr_binary", report["applied_mappings"])
        self.assertIn("pcr_binary", report["rejected_proposals"])

    def test_mixed_platforms_disable_rules(self):
        content = labels(["Yes", "No"]).replace("GPL571\tGPL571", "GPL571\tGPL96")
        report = self.evaluate(content)
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["applied_mappings"], {})
        server = make_server(self.source)
        self.assertEqual(lookup(server, "study_metadata")["status"], "dictionary_missing")
        evidence = lookup(server, "lookup_evidence", field="ch1/pcr", code="Yes")
        self.assertEqual(evidence["status"], "field_unreviewed")

    def test_gsm_reordering_keeps_labels_attached(self):
        content = labels(["Yes", "No"]).replace("ID_REF\tGSM1\tGSM2", "ID_REF\tGSM2\tGSM1")
        self.evaluate(content)
        self.assertEqual([(r["sample_id"], r["pcr_binary"]) for r in self.samples()],
                         [("GSM2", "0"), ("GSM1", "1")])

    def test_changed_profile_digest_blocks_export(self):
        report = self.evaluate(labels(["Yes"]), expected_profile="0" * 64)
        self.assertEqual(report["status"], "BLOCK")
        self.assertFalse((self.out / "samples.tsv").exists())

    def test_unknown_study_outside_reference_preprocessing(self):
        with self.assertRaisesRegex(preprocessing.IntakeError, "outside the reference project"):
            asyncio.run(preprocessing.preprocess(self.root, None, self.root / "out", None,
                                                 studies=["GSE999999"]))

    def test_unknown_study_rejects_borrowed_mapping(self):
        proposal = {"pcr_binary": "ch1/pcr"}
        report = self.evaluate(labels(["Yes"], study="GSE999999"), proposal=proposal)
        self.assertEqual(report["rejected_proposals"], proposal)
        self.assertEqual(report["applied_mappings"], {})
        self.assertEqual(report["status"], "REVIEW")

    def test_malformed_input(self):
        valid = labels(["Yes"])
        cases = {
            "empty": "", "bad encoding": b"\xff", "broken gzip": b"\x1f\x8b",
            "truncated": valid.split("!series_matrix_table_end")[0],
            "unlabeled": matrix(["Yes"]), "missing GSM": valid.replace("ID_REF\tGSM1", "ID_REF\tGSM2"),
            "duplicate GSM": labels(["Yes", "No"]).replace("GSM2", "GSM1"),
            "duplicate probe": valid.replace("probe1", "probe1\t1\nprobe1"),
            "width": valid.replace("probe1", "probe1\t1"),
            "nonfinite": valid.replace("2.5", "inf"), "text": valid.replace("2.5", "Unknown"),
        }
        for reason, content in cases.items():
            with self.subTest(reason=reason):
                self.blocked(content)

    def test_expression_missing_tokens_retained(self):
        values = ["", "NA", "NULL", "NaN", "0"]
        report = self.evaluate(labels(["Yes"] * len(values), expression=values))
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["checks"]["expression_missing_cells"], 4)
        with gzip.open(self.out / "expression.tsv.gz", "rt") as stream:
            self.assertEqual(list(csv.reader(stream, delimiter="\t"))[1][1:], values)

    def test_no_silent_row_injection_from_quoted_carriage_return(self):
        content = matrix(['"pcr: Yes\rNo"'])
        report = self.evaluate(content)
        if report["status"] != "BLOCK":
            self.assertEqual(report["status"], "REVIEW")
            rows = self.samples()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["pcr_raw"], "Yes\rNo")
            self.assertEqual(rows[0]["pcr_binary"], "")

    def test_preprocessing_excludes_missing_outcome(self):
        samples = pd.DataFrame({"patient_id": ["A", "B"], "pCR": [pd.NA, 0]})
        result = preprocessing.classify_exclusions(samples, pd.Series([True, False]))
        self.assertEqual(result["include"].tolist(), [False, True])
        self.assertEqual(result.loc[0, "exclusion_reason"], preprocessing.MISSING_OUTCOME)

    def test_mcp_study_isolation_on_same_platform(self):
        first = make_server(self.write(labels(["pCR"], "pcr_vs_rd", study="GSE20194", platform="GPL96")))
        second = make_server(self.write(labels(["pCR"], "pcr or rd", study="GSE20271", platform="GPL96")))
        for server, expected in [(first, "reviewed"), (second, "field_unreviewed")]:
            result = lookup(server, "lookup_evidence", field="ch1/pcr_vs_rd", code="pCR")
            self.assertEqual(result["status"], expected)
            self.assertEqual(result.get("mapped_value"), "1" if server is first else None)

    def test_mcp_unknown_code_and_normalization(self):
        server = make_server(self.write(labels(["Yes", "1"])))
        self.assertEqual(lookup(server, "inspect_input")["unresolved_outcome_samples"], 1)
        known = lookup(server, "lookup_evidence", field="ch1/pcr", code=" YES ")
        self.assertEqual(known["mapped_value"], "1")
        self.assertTrue(known["references"])
        unknown = lookup(server, "lookup_evidence", field="ch1/pcr", code="1")
        self.assertEqual(unknown["status"], "code_unreviewed")
        self.assertIsNone(unknown["mapped_value"])

    def test_mcp_notes_and_description_do_not_authorize_mapping(self):
        notes = self.root / "notes.txt"
        notes.write_text("synthetic claim: 1 = Yes", encoding="utf-8")
        content = labels(["1"], study="GSE999999", extra=[["!Series_summary", "1 = Yes"]])
        server = make_server(self.write(content), notes)
        metadata = lookup(server, "study_metadata", detailed=True)
        self.assertEqual(metadata["status"], "dictionary_missing")
        self.assertIn("unreviewed_operator_notes", metadata)
        self.assertEqual(metadata["description"]["summary"], ["1 = Yes"])
        self.assertEqual(lookup(server, "lookup_evidence", field="ch1/pcr", code="1")["status"],
                         "field_unreviewed")
        self.assertEqual(inspect(self.source)["reviewed_alias_matches"], {})
