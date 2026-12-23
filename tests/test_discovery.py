import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from tracepcr.agent import has_field_request
from tracepcr.review import combine, decide, inventory, propose, read

ROOT = Path(__file__).resolve().parents[1]/"examples"/"inputs"


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"matrix"
        self.text = (ROOT/"fifth.txt").read_text()
        self.path.write_text(self.text)
        self.book = read(ROOT/"fifth.json")
        self.out = self.path.parent/"result"

    def entry(self):
        return self.path, self.book, decide(self.path, self.book, "tester", True)

    def test_specific_request(self):
        q = dict(field="ch1/event", question="Which cohort?", code=None)
        self.assertFalse(has_field_request([q], q["field"], ["0"]))
        self.assertTrue(has_field_request([dict(q, code="0", question="Define 0")], q["field"], ["0"]))

    def test_unknown(self):
        a = inventory(self.path)
        self.assertEqual(a["assessment"]["relevance"], "relevant")
        self.assertEqual(a["fields"][self.book["outcome"]]["counts"], {"1":1,"2":1})
        self.assertIn("pcr_binary", [c["target"] for c in a["assessment"]["candidates"]])

    def test_reject_stale(self):
        p,b,r = self.entry()
        with self.assertRaises(ValueError):
            combine([(p,b,decide(p,b,"tester",False))], self.out)
        with self.assertRaises(ValueError):
            combine([(p,dict(b,source="new"),r)],self.out)
        p.write_text(self.text.replace("biopsy","tissue"))
        with self.assertRaises(ValueError):
            combine([(p,b,r)],self.out)

    def test_conflicts(self):
        for old,new in [("breast carcinoma","lung cancer"),("Baseline","Post-treatment only"),
                        ("response: 2","response: 0"),("response: 2","response: "),
                        ("Subject number: B","Subject number: "),("GPL99","GPL888"),
                        ("Pathological complete response","Clinical response"),
                        ("Pathological complete response","pCR prediction")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.path.write_text(self.text.replace(old,new))
                combine([self.entry()],self.out)

    def test_merge(self):
        first = self.entry()
        self.path = self.path.parent/"second"
        second = self.text.replace("980001","980002").replace("GSM1","GSM2").replace(": A",": C").replace(": B",": D")
        second = second.replace("response: 2","response: 0").replace("a\t1\t3","a\t6\t7")
        self.book = dict(self.book, study="GSE980002", source="0 complete, 1 residual", pcr_binary={"0":1,"1":0})
        self.path.write_text(second.replace("GPL99","GPL77"))
        self.book["platform"]="GPL77"
        with self.assertRaises(ValueError):
            combine([first,self.entry()], self.out)
        self.book["platform"]="GPL99"
        self.path.write_text(second)
        combine([first,self.entry()], self.out)
        self.assertEqual(pd.read_parquet(self.out/"samples.parquet").pcr_binary.tolist(),[0,1,1,0])
        self.assertEqual(pd.read_parquet(self.out/"expression.parquet").loc["a"].tolist(),[1,3,6,7])


    def test_synonyms_and_proxy(self):
        from tracepcr.discovery import candidates
        with patch.dict("os.environ", TRACE_EMBEDDINGS_ENABLED="false"):
            rows = candidates(["ch1/complete pathological remission", "ch1/pcr prediction"])
        self.assertEqual(rows[0]["target"], "pcr_binary")
        self.assertTrue(rows[-1]["contradictions"])

    def test_ambiguous_and_unrelated(self):
        for old,new,expected in [("breast carcinoma","lung cancer","incompatible"),
                                 ("Pathological complete response","Clinical response","potentially relevant"),
                                 ("Baseline","Post-treatment only","potentially relevant")]:
            self.path.write_text(self.text.replace(old,new))
            self.assertEqual(inventory(self.path)["assessment"]["relevance"],expected)

    def test_identity_and_features(self):
        for old,new in [("number: B","number: A"),("Homo sapiens","Mus musculus"),
                        ("log2 RMA","unprocessed"),("a\t1\t3","a\tNA\t3")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.path.write_text(self.text.replace(old,new))
                combine([self.entry()],self.out)

    def test_conflicting_values(self):
        self.book["pcr_binary"][" 1"] = 0
        with self.assertRaises(ValueError):
            propose(self.path,self.book)
