import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tracepcr.agent import DEFAULT_MODEL, groq_config
from tracepcr.geo import open_source
from tracepcr.geo_soft import assemble_soft_matrix
from tracepcr.pipeline import harmonize


class ProjectProfileTests(unittest.TestCase):
    def test_launcher_uses_local_dotenv_without_overwriting_environment(self):
        import run

        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "ROOT", Path(tmp)):
            path = Path(tmp) / ".env"
            original = "GROQ_API_KEY=local-test-value\nGROQ_MODEL=local-model\n"
            path.write_text(original, encoding="utf-8")
            with patch.dict(os.environ, {"GROQ_API_KEY": "", "GROQ_MODEL": ""}):
                self.assertEqual(run.local_groq_settings(), ("local-test-value", "local-model"))
            with patch.dict(os.environ, {"GROQ_API_KEY": "system-test-value", "GROQ_MODEL": "system-model"}):
                self.assertEqual(run.local_groq_settings(), ("system-test-value", "system-model"))
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_four_cohort_instructor_reference_when_available(self):
        from tracepcr.demo import run_simulated
        from tracepcr.preprocessing import COHORTS, preprocess

        root = Path(__file__).resolve().parents[1]
        reference = Path(os.getenv("TRACEPCR_REFERENCE_ZIP", root.parents[1] / "TRACE-pCR-main.zip"))
        data_dir = root / "data"
        if not reference.is_file() or any(not (data_dir / f"{study}_series_matrix.txt.gz").is_file() for study in COHORTS):
            self.skipTest("Four bundled matrices and the instructor ZIP are required")
        with tempfile.TemporaryDirectory() as tmp:
            result = asyncio.run(preprocess(data_dir, reference, Path(tmp) / "output", run_simulated))
        self.assertEqual((result["starting_arrays"], result["samples"], result["probes"]), (850, 782, 22215))
        self.assertEqual(result["status"], "READY_FOR_AUDIT")
        self.assertFalse(result["model_execution_authorized"])
        self.assertEqual(result["checks"], dict.fromkeys((
            "gsm_order_matches", "samples_match_reference", "exclusions_match_reference",
            "label_mapping_report_matches_reference", "expression_matches_reference",
        ), True))

    def test_explicit_windows_env_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "local-settings.env"
            path.write_text("GROQ_API_KEY=test-placeholder\n", encoding="utf-8-sig")
            with patch.dict(os.environ, {"GROQ_API_KEY": "", "GROQ_MODEL": ""}):
                self.assertEqual(groq_config(path), ("test-placeholder", DEFAULT_MODEL))

    def test_soft_fallback_joins_by_gsm_and_probe(self):
        def record(gsm, rows):
            return (
                f"^SAMPLE = {gsm}\n!Sample_geo_accession = {gsm}\n!Sample_series_id = GSE20271\n"
                "!Sample_platform_id = GPL96\n!Sample_data_row_count = 2\n"
                f"!sample_table_begin\nID_REF\tVALUE\n{rows}\n!sample_table_end\n"
            )

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            series, samples, output = root / "series.soft", root / "samples.soft", root / "matrix.gz"
            series.write_text(
                "!Series_geo_accession = GSE20271\n!Series_sample_id = GSM1\n!Series_sample_id = GSM2\n",
                encoding="utf-8",
            )
            samples.write_text(record("GSM2", "p1\t1.00\np2\t2") + record("GSM1", "p2\t3\np1\t4"), encoding="utf-8")
            assemble_soft_matrix(series, samples, output)
            with open_source(output) as result:
                self.assertEqual(result.sample_ids, ["GSM1", "GSM2"])
                self.assertEqual(list(result.expression_rows), [["p1", "4", "1.00"], ["p2", "3", "2"]])
                self.assertIn("Reassembled from full NCBI GEO", result.series["source"][0])

    def test_gse20271_proxy_stays_out_of_handoff(self):
        matrix = [
            '!Series_geo_accession\t"GSE20271"',
            '!Series_title\t"Synthetic fixture for the documented GSE20271 dictionary"',
            '!Sample_geo_accession\t"GSM1"\t"GSM2"',
            '!Sample_platform_id\t"GPL96"\t"GPL96"',
            '!Sample_characteristics_ch1\t"pcr or rd: pCR"\t"pcr or rd: RD"',
            '!Sample_characteristics_ch1\t"er status: P"\t"er status: N"',
            '!Sample_characteristics_ch1\t"pr status: P"\t"pr status: N"',
            '!Sample_characteristics_ch1\t"her 2 status: N"\t"her 2 status: N"',
            '!Sample_characteristics_ch1\t"dlda30 score: 1.0"\t"dlda30 score: 0.0"',
            '!series_matrix_table_begin',
            '"ID_REF"\t"GSM1"\t"GSM2"',
            '"probe_1"\t1\t2',
            '!series_matrix_table_end',
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "matrix.txt"
            path.write_text("\n".join(matrix), encoding="utf-8")
            out = Path(folder) / "out"
            audit = harmonize(path, out)
            self.assertEqual(audit["status"], "REVIEW")
            self.assertEqual(audit["pcr_raw_counts"], {"pCR": 1, "RD": 1})
            self.assertEqual(audit["unresolved_values"], [])
            self.assertIn("ch1/dlda30 score", audit["intentionally_excluded"])
            self.assertNotIn("dlda30", (out / "samples.tsv").read_text(encoding="utf-8"))

    def test_preprocess_without_reference_preserves_project_probe_order(self):
        import pandas as pd
        from tracepcr.preprocessing import preprocess

        async def local_intake(path, out):
            return harmonize(path, out)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fields = [
                ("pathologic response pcr ncr", "pCR", "nCR"),
                ("er status ihc", "Positive", "Negative"),
                ("pr status ihc", "Positive", "Negative"),
                ("her2 status fish", "Positive", "Negative"),
            ]
            matrix = root / "GSE32646_series_matrix.txt"
            matrix.write_text(
                '!Series_geo_accession\t"GSE32646"\n'
                '!Sample_geo_accession\t"GSM1"\t"GSM2"\n'
                '!Sample_platform_id\t"GPL570"\t"GPL570"\n'
                + "".join(f'!Sample_characteristics_ch1\t"{key}: {a}"\t"{key}: {b}"\n'
                          for key, a, b in fields)
                + '!series_matrix_table_begin\n"ID_REF"\t"GSM1"\t"GSM2"\n'
                'a\t1\t2\nb\t2\t1\n!series_matrix_table_end\n',
                encoding="utf-8",
            )
            probes = root / "probes.txt"
            probes.write_text("b\na\n", encoding="ascii")
            out = root / "out"
            with patch("tracepcr.preprocessing.PROBE_LIST", probes):
                audit = asyncio.run(preprocess(root, None, out, local_intake, studies=["GSE32646"]))
            self.assertIsNone(audit["reference"])
            self.assertEqual(audit["checks"], {"gsm_order_matches": True})
            self.assertEqual(pd.read_parquet(out / "expression.parquet").columns.tolist(), ["b", "a"])

    def test_exclusion_priority_preserves_first_eligible_array_per_patient(self):
        import pandas as pd
        from tracepcr.preprocessing import classify_exclusions

        source = pd.DataFrame({
            "patient_id": ["A", "A", "A", "A", "B"],
            "pCR": [pd.NA, 1, 1, 0, 0],
        }, index=["GSM1", "GSM2", "GSM3", "GSM4", "GSM5"])
        quality = pd.Series([True, True, False, False, False], index=source.index)
        result = classify_exclusions(source, quality)
        self.assertEqual(result["include"].tolist(), [False, False, True, False, True])
        self.assertEqual(result["exclusion_reason"].tolist(), [
            "pCR outcome missing", "low-quality array", "", "extra array from same patient (kept one)", "",
        ])
