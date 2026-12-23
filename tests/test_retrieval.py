import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from verify_handoff import verify
from test_robustness import labels, lookup
from tracepcr import catalog, semantic_retrieval as retrieval
from tracepcr.demo import run_simulated
from tracepcr.geo import IntakeError
from tracepcr.mcp_server import make_server
from tracepcr.pipeline import harmonize, inspect


class SafetyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "input.txt"
        self.source.write_text(labels(["Yes"]))
        self.profile = catalog.profile("GSE41998")

    def test_membership_per_sample(self):
        for rows in ([], [["!Sample_series_id", "GSE4; GSE41998", "GSE41998"]],
                     [["!Sample_series_id", "GSE4", ""], ["!Sample_series_id", "GSE41998", "GSE41998"]]):
            self.source.write_text(labels(["Yes", "No"], extra=rows))
            self.assertEqual(inspect(self.source)["reviewed_alias_matches"], {"pcr_binary": "ch1/pcr"})
        for bad in ("GSE419980", "", "GSE41998 junk"):
            self.source.write_text(labels(["Yes", "No"], extra=[["!Sample_series_id", "GSE41998", bad]]))
            self.assertEqual(lookup(make_server(self.source), "inspect_input")["status"], "BLOCK")

    def test_missing_platform_and_conflicts(self):
        self.source.write_text(labels(["Yes"]).replace("!Sample_platform_id\tGPL571\n", ""))
        self.assertFalse(inspect(self.source)["reviewed_alias_matches"])
        for row in (["!Series_platform_id", "GPL96"], ["!Sample_platform_id", "GPL571"]):
            self.source.write_text(labels(["Yes"], extra=[row]))
            with self.assertRaises(IntakeError):
                inspect(self.source)

    def test_profile_conflicts(self):
        self.profile["rules"]["pr_status"]["aliases"] = ["ch1/er"]
        with self.assertRaises(IntakeError):
            catalog.validate_profile(self.profile, "test")
        with self.assertRaises(IntakeError):
            catalog.unique_keys([("x", 1), ("x", 2)])

    def test_malformed_proposals(self):
        self.assertTrue(harmonize(self.source, self.root / "default")["applied_mappings"])
        for i, proposal in enumerate([None, [], "x", {None: None}, {"pcr_binary": []},
                                      {"pcr_binary": 0}, {"": ""}, {"er_status": "ch1/er"}]):
            report = harmonize(self.source, self.root / str(i), proposal=proposal)
            self.assertFalse(report["applied_mappings"])
            self.assertTrue(report["rejected_proposals"])
            self.assertEqual(report["status"], "REVIEW")

    def test_wrong_scope_hidden_dictionary_visible_fields(self):
        self.source.write_text(labels(["Yes"], "pcrrcb1", platform="GPL96"))
        server = make_server(self.source)
        self.assertFalse(lookup(server, "study_metadata", detailed=True)["dictionary"])
        self.assertNotIn("retrieval", lookup(server, "lookup_evidence", field="pcr"))
        report = harmonize(self.source, self.root / "out")
        self.assertFalse(report["intentionally_excluded"] or report["evidence"])
        self.assertEqual(report["unmapped_fields"], lookup(server, "inspect_input")["unmapped_fields"])

    def test_exact_and_codes_skip_model(self):
        server = make_server(self.source)
        with patch.dict(os.environ, TRACE_EMBEDDINGS_ENABLED="true"), patch.object(retrieval, "runtime") as load:
            for code in ("0", "1", None):
                result = lookup(server, "lookup_evidence", field="ch1/pcr", code=code)
                self.assertIsNone(result["mapped_value"])
                self.assertNotIn("retrieval", result)
            self.assertNotIn("retrieval", lookup(server, "lookup_evidence", field="unknown", code="1"))
            load.assert_not_called()

    def test_lexical_limit_and_disabled(self):
        with patch.dict(os.environ, TRACE_EMBEDDINGS_ENABLED="false", TRACE_RETRIEVAL_LIMIT="1"):
            result = retrieval.configured_suggestions("er status", ["GPL571"], self.profile)
            self.assertEqual(len(result["candidates"]), 1)
            self.assertEqual(result["candidates"][0]["method"], "lexical")
            self.assertEqual(retrieval.configured_suggestions("unfamiliar", ["GPL571"], self.profile)["semantic"], "disabled")

    def test_missing_and_corrupt(self):
        retrieval.runtime.cache_clear()
        retrieval.reviewed_vectors.cache_clear()
        with patch.object(retrieval, "ROOT", self.root):
            for corrupt in (False, True):
                if corrupt:
                    (self.root / "model.onnx").write_bytes(b"broken")
                result = retrieval.suggest("unfamiliar", ["GPL571"], self.profile, enabled=True)
                self.assertTrue(result["semantic"].startswith("unavailable"))
                self.assertFalse(result["candidates"])

    def test_invalid_sdk_links(self):
        for i, links in enumerate(([None], ["pcr_binary=ch1/pcr", "pcr_binary=ch1/er"])):
            def decide(messages):
                if not any(m["role"] == "tool" for m in messages):
                    return "submit_mapping", {"links": links}
            report = asyncio.run(run_simulated(self.source, self.root / str(i), decide=decide))
            self.assertFalse(report["applied_mappings"])
            self.assertEqual(report["status"], "REVIEW")

    @unittest.skipUnless((retrieval.ROOT / "model.onnx").exists(), "Provision optional MiniLM files first")
    def test_real_model_sdk_http_review(self):
        field = "complete pathological response following neoadjuvant chemotherapy"
        self.source.write_text(labels(["0"], field))
        out = self.root / "out"
        with patch.dict(os.environ, TRACE_EMBEDDINGS_ENABLED="true", TRACE_EMBEDDINGS_MIN="0.65"):
            report = asyncio.run(run_simulated(self.source, out))
        item = next(t for t in report["agent"]["tool_log"] if t["tool"] == "lookup_evidence")
        result = item["result"]["retrieval"]
        self.assertTrue(result["review_required"])
        self.assertEqual(result["candidates"][0]["method"], "cosine")
        self.assertTrue(result["candidates"][0]["evidence"])
        self.assertEqual(report["status"], "REVIEW")
        self.assertFalse(report["applied_mappings"])
        self.assertNotIn("unmapped.jsonl", verify(out).files)
        self.assertEqual(json.loads((out / "unmapped.jsonl").read_text())["raw"], "0")

    def test_suggested_name_cannot_be_submitted(self):
        field = "ch1/er status"
        self.source.write_text(labels(["Positive"], "er status"))
        evidence = lookup(make_server(self.source), "lookup_evidence", field=field)
        target = evidence["retrieval"]["candidates"][0]["target"]

        def decide(messages):
            if not any(m["role"] == "tool" for m in messages):
                return "submit_mapping", {"links": [f"{target}={field}"]}

        report = asyncio.run(run_simulated(self.source, self.root / "out", decide=decide))
        self.assertEqual(report["rejected_proposals"], {target: field})
        self.assertFalse(report["applied_mappings"])
        self.assertEqual(report["status"], "REVIEW")
