"""Exercise real SDK and MCP paths with all model traffic intercepted."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

from test_intake import MATRIX
from tracepcr import agent, study_chat
from tracepcr.geo import IntakeError


def completion(content):
    return httpx.Response(200, json={
        "id": "fixture", "object": "chat.completion", "created": 1, "model": "fixture",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
    })


class PhaseTwoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "source.txt"
        self.source.write_text(MATRIX, encoding="utf8")
        self.out = self.source.parent / "out"
        self.hosts = []

    def intake(self, mode, status=429, *, missing=False, local_down=False):
        def respond(request):
            self.hosts.append(request.url.host)
            if request.url.host == "api.groq.com":
                return httpx.Response(status, json={"error": {"message": "private provider details"}})
            if local_down:
                raise httpx.ConnectError("offline", request=request)
            return completion(json.loads(request.content)["messages"][-1]["content"])

        def client(**kwargs):
            return AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))

        with (patch.object(agent, "AsyncOpenAI", side_effect=client),
              patch.object(agent, "_session_groq_key", "" if missing else "fixture")):
            return asyncio.run(agent.run_agent(self.source, self.out, mode=mode))

    def test_auto_429_reuses_mcp_and_counts_each_attempt(self):
        report = self.intake("auto")
        self.assertEqual(self.hosts, ["api.groq.com", "127.0.0.1"])
        record = report["agent"]
        self.assertEqual(record["tool_calls"][:3], ["inspect_input", "study_metadata", "lookup_evidence"])
        self.assertEqual(record["tool_calls"].count("inspect_input"), 1)
        self.assertEqual(record["response_mode"], "local_qwen")
        self.assertIn("429", record["fallback"][0])
        self.assertNotIn("private provider details", str(record))
        usage = record["usage"]
        self.assertEqual(usage["requests"], 2)
        self.assertIsNone(usage["total_tokens"])
        self.assertEqual([r["total_tokens"] for r in usage["calls"]], [None, 15])
        self.assertEqual(report["decision_summary"]["unresolved_outcome_samples"], 3)

    def test_no_retry_or_simulation_on_terminal_errors(self):
        for mode, code in [("live", 429), ("auto", 401)]:
            self.hosts.clear()
            with self.assertRaisesRegex(IntakeError, str(code)) as error:
                self.intake(mode, code)
            self.assertNotIn("private provider details", str(error.exception))
            self.assertEqual(self.hosts, ["api.groq.com"])
            self.assertFalse(self.out.exists())
        self.hosts.clear()
        with self.assertRaisesRegex(IntakeError, "429.*Local Qwen"):
            self.intake("auto", local_down=True)
        self.assertEqual(self.hosts, ["api.groq.com", "127.0.0.1"])
        self.assertFalse(self.out.exists())

    def test_missing_key(self):
        with self.assertRaises(agent.ProviderUnavailable):
            self.intake("live", missing=True)
        self.assertFalse(self.hosts)
        record = self.intake("auto", missing=True)["agent"]
        self.assertEqual(self.hosts, ["127.0.0.1"])
        self.assertEqual(record["usage"]["requests"], 1)
        self.assertEqual(record["usage"]["total_tokens"], 15)

    def test_failed_metadata_stops_before_any_provider(self):
        original = agent.RecordedMCP.call_tool

        async def missing_rules(server, name, arguments, meta=None):
            result = await original(server, name, arguments, meta)
            if name == "study_metadata":
                result.structuredContent["dictionary"] = {}
            return result

        with patch.object(agent.RecordedMCP, "call_tool", missing_rules):
            with self.assertRaisesRegex(IntakeError, "evidence"):
                self.intake("auto")
        self.assertFalse(self.hosts)
        self.assertFalse(self.out.exists())

    def test_study_follow_up_context_is_scoped(self):
        contexts = []
        prompts = []

        def respond(request):
            prompts.append(request.content.decode())
            prompt = json.loads(request.content)["messages"][-1]["content"]
            contexts.append(json.loads(prompt.split("\nLatest question:")[0]))
            return completion("See the current audit.")

        def client(**kwargs):
            return AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))

        with (patch.object(study_chat, "AsyncOpenAI", side_effect=client),
              patch.object(study_chat, "groq_config", return_value=("fixture", "test-model"))):
            for study in ("GSE41998", "GSE20194"):
                messages = [{"role": "assistant", "content": "preview", "queries": [{"filter_value": study}]}]
                messages.extend({"role": "user", "content": study + str(i)} for i in range(6))
                mapping = {"evidence": [study + "-source"]}
                chat = dict(messages=messages, mode="live", study=study, decision={}, counts={}, pcr_mapping=mapping,
                            outcome_reasons={}, status="REVIEW", files=[])
                router = agent.ModelRouter("live")
                asyncio.run(router.invoke(lambda mode: study_chat.answer_with_study(
                    self.out, chat, "What is its source?", False, router.usage)))
                usage = router.usage.summary()
                self.assertEqual([usage[k] for k in ("requests", "input_tokens", "output_tokens", "total_tokens")],
                                 [1, 11, 4, 15])
                self.assertEqual(contexts[-1]["audit"]["pcr_mapping"], mapping)
                self.assertEqual(contexts[-1]["conversation"], messages[-4:])
                self.assertEqual(contexts[-1]["previous_queries"], messages[0]["queries"])
        self.assertNotIn("GSE41998", prompts[1])
        self.assertNotIn("GSE20194", prompts[0])

    def test_gemini_transport_and_usage(self):
        with patch.dict("os.environ", GEMINI_API_KEY="fixture"):
            result = self.intake("gemini")
        self.assertEqual(self.hosts, ["generativelanguage.googleapis.com"])
        self.assertEqual(result["agent"]["response_mode"], "live_gemini")
        self.assertEqual(result["agent"]["usage"]["calls"][0]["provider"], "gemini")
        self.assertFalse(result["applied_mappings"])
