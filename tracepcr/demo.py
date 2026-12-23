"""Keyless demonstration using simulated Groq replies and the real SDK and MCP server."""

import json

import httpx
from agents import OpenAIChatCompletionsModel
from openai import AsyncOpenAI

from .agent import DEFAULT_MODEL, pending_codes, run_with_model


def next_action(messages):
    """Select a simulated response using the tool results visible to the model."""
    invoked = {}
    questions = []
    results = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
    for message in messages:
        for call in message.get("tool_calls") or []:
            invoked[call["id"]] = call["function"]["name"]
            if call["function"]["name"] == "request_field_description":
                questions.append(json.loads(call["function"]["arguments"]))
        if message["role"] == "tool":
            name = invoked[message["tool_call_id"]]
            results[name] = (
                json.loads(message["content"]) if name == "lookup_evidence"
                else message["content"]
            )

    inspected = results["inspect_input"]
    mappings = inspected["reviewed_alias_matches"]
    fields = inspected["field_present_counts"]
    field = mappings.get("pcr_binary") or next(
        (name for name in fields if any(word in name for word in ("pcr", "response", "outcome"))), "outcome field"
    )
    counts = inspected["code_counts"].get(field, {})
    metadata = results["study_metadata"]
    values = metadata["dictionary"].get("rules", {}).get("pcr_binary", {}).get("values", {})
    unmapped = next((code for code in counts if code != "field_absent" and code.strip().casefold() not in values), None)
    if "lookup_evidence" not in results:
        code = unmapped if unmapped is not None else next(
            (raw for raw in counts if raw.strip().casefold() in values), None
        )
        return "lookup_evidence", {"field": field, "code": None if code == "<other code>" else code}
    if not mappings and (pending := pending_codes(inspected, questions)):
        target, literal = pending[0]
        return "request_field_description", {
            "field": target, "code": literal,
            "question": f"What is the endpoint definition and what does {literal!r} mean in {target}?",
        }
    if "request_field_description" not in results:
        evidence = results["lookup_evidence"]
        if evidence["status"] == "field_unreviewed" or "pcr_binary" not in mappings:
            return "request_field_description", {
                "field": field, "question": f"What is the submitter's endpoint definition and codebook for {field}?",
            }
        if evidence["status"] == "code_unreviewed" or unmapped is not None or counts.get("field_absent"):
            return "request_field_description", {
                "field": field, "code": None if unmapped == "<other code>" else unmapped,
                "question": f"Can the submitter define the unresolved codes in {field} and clarify missing values for the affected samples?",
            }
    if mappings and "submit_mapping" not in results:
        return "submit_mapping", {
            "links": [f"{target}={source}" for target, source in mappings.items()],
        }
    documented = metadata["documented_sample_count"]
    if documented and documented != inspected["sample_count"] and "request_field_description" not in results:
        return "request_field_description", {
            "field": field, "question": f"Which GSMs belong to the documented {documented}-sample cohort, and does its endpoint definition cover the additional records?",
        }
    return None


def simulated_client(decide):
    calls = 0

    def respond(request):
        nonlocal calls
        body = json.loads(request.content)
        action = decide(body["messages"])
        calls += 1
        choice = {"role": "assistant", "content": "Handoff complete."}
        reason = "stop"
        if action is not None:
            name, arguments = action
            available = {tool["function"]["name"] for tool in body.get("tools", [])}
            if name not in available:
                raise ValueError(f"Simulation selected an unavailable tool: {name}")
            choice["content"] = None
            choice["tool_calls"] = [{
                "id": f"call_{calls}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }]
            reason = "tool_calls"
        return httpx.Response(200, json={
            "id": f"simulated-{calls}", "object": "chat.completion", "created": 1,
            "model": DEFAULT_MODEL, "choices": [{"index": 0, "message": choice, "finish_reason": reason}],
        })

    transport = httpx.MockTransport(respond)
    return AsyncOpenAI(api_key="offline-demo", base_url="https://simulation.invalid/v1", max_retries=0, http_client=httpx.AsyncClient(transport=transport))


async def run_simulated(path, out, *, decide=next_action, **run_options):
    async with simulated_client(decide) as client:
        model = OpenAIChatCompletionsModel(DEFAULT_MODEL, client)
        return await run_with_model(path, out, model, DEFAULT_MODEL, response_mode="simulated_groq", **run_options)
