import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
from test_intake import MATRIX
from tracepcr.agent import ModelRouter, ProviderUnavailable
from tracepcr.dashboard import inspect_one
from tracepcr.demo import run_simulated
from tracepcr.geo import IntakeError
from tracepcr.intake_service import IntakeService
from tracepcr.preprocessing import summarize_relationship


class HandoffTests(unittest.TestCase):
    def test_cloud_fallback_after_rate_limit(self):
        from httpx import Request, Response
        from openai import RateLimitError
        response = Response(429, request=Request("POST", "https://example.org"))
        error = RateLimitError("Quota", response=response, body=None)
        router = ModelRouter("cloud")
        operation = AsyncMock(side_effect=[error, "ok"])
        self.assertEqual(asyncio.run(router.invoke(operation)), "ok")
        self.assertEqual(router.used, "gemini")
        self.assertIn("429", router.failures[0])

    def test_no_false_negative_for_constant_array(self):
        result = summarize_relationship(pd.DataFrame([[1,1],[1,2]]), np.array(["a","b"]))
        self.assertEqual(result["status"], "unscorable")
        self.assertIsNone(result["maximum"])

    def test_only_auto_retries_provider_errors(self):
        operation = AsyncMock(side_effect=[ProviderUnavailable("unavailable"), "local"])
        router = ModelRouter("auto")
        self.assertEqual(asyncio.run(router.invoke(operation)), "local")
        self.assertEqual(router.used, "local")
        self.assertTrue(router.failures)
        for mode, error in [("live", ProviderUnavailable("down")), ("auto", IntakeError("bad input"))]:
            operation = AsyncMock(side_effect=error)
            with self.assertRaises(IntakeError):
                asyncio.run(ModelRouter(mode).invoke(operation))
            self.assertEqual(operation.await_count, 1)

    def test_checkpoint_and_changed_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "matrix.txt"
            path.write_text(MATRIX, encoding="utf8")
            study = "GSE41998"
            runner = AsyncMock(wraps=run_simulated)
            service = IntakeService(root, {"combined":True, "inspection":{study:inspect_one(path)}}, runner)
            def prepare(folder):
                out = root / folder / study
                out.parent.mkdir()
                asyncio.run(service.prepare(path, out, notify=lambda _:None))
                return json.loads((out / "experiment_manifest.json").read_text(encoding="utf8"))
            first = prepare("first")
            self.assertEqual(first["status"], "needs_clarification")
            self.assertFalse(first["model_execution_authorized"])
            self.assertEqual(prepare("resume"), first)
            self.assertEqual(runner.await_count, 1)
            (root / ".cancel").touch()
            with self.assertRaisesRegex(IntakeError, "stopped"):
                prepare("cancel")
            (root / ".cancel").unlink()
            path.write_text(MATRIX.replace("pcr: Yes", "pcr: No"), encoding="utf8")
            with self.assertRaisesRegex(IntakeError, "changed"):
                prepare("changed")
            self.assertEqual(runner.await_count, 1)
