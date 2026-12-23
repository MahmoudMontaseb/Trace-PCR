"""Command-line entry point for TRACE-pCR."""

import argparse
import asyncio
import json
import re
from functools import partial
from pathlib import Path
from zipfile import BadZipFile

from .pipeline import INPUT_ERRORS, download, harmonize, inspect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("dashboard", help="Serve the local study chat at http://127.0.0.1:8765.")
    fetch = commands.add_parser("download", help="Download a registered official GEO file.")
    fetch.add_argument("study")
    fetch.add_argument("path", type=Path)
    project = commands.add_parser("preprocess", help="Build a separate candidate against the supervisor's data package.")
    project.add_argument("data_dir", type=Path)
    project.add_argument("--reference", type=Path, help="Optional read-only supervisor ZIP for parity checks.")
    project.add_argument("--out", required=True, type=Path)
    modes = project.add_mutually_exclusive_group()
    modes.add_argument("--simulate", action="store_true", help="Use simulated Groq replies with the real SDK and MCP.")
    modes.add_argument("--provider", choices=["live", "local", "auto", "gemini", "cloud"], default="live")
    project.add_argument("--env-file", type=Path, help="Read Groq settings from an explicit local file.")
    project.add_argument("--study", action="append", help="Select a project cohort. Repeat for a partial demonstration.")
    for name, help_text in (
        ("inspect", "Inspect the input locally."),
        ("harmonize", "Export using reviewed Python rules without a model."),
        ("mcp-check", "Start the local MCP subprocess and verify its tools through the SDK."),
        ("simulate", "Run the SDK and MCP with simulated Groq responses."),
        ("agent", "Run the SDK and MCP with live Groq responses."),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("input", type=Path)
        if name in {"agent", "simulate", "harmonize"}:
            command.add_argument("--out", required=True, type=Path)
        if name == "agent":
            command.add_argument("--provider", choices=["live", "local", "auto", "gemini", "cloud"], default="live")
            command.add_argument("--study-notes", type=Path)
            command.add_argument("--env-file", type=Path, help="Read Groq settings from an explicit local file.")
    args = parser.parse_args()
    if args.command == "dashboard":
        from .dashboard import serve
        serve()
        return 0
    try:
        if args.command == "download":
            if not re.fullmatch(r"GSE\d+", args.study):
                parser.error("Expected a GEO accession such as GSE41998.")
            result = download(args.study, args.path)
        elif args.command == "inspect":
            result = inspect(args.input)
        elif args.command == "harmonize":
            result = harmonize(args.input, args.out)
        elif args.command == "simulate":
            from .demo import run_simulated
            result = asyncio.run(run_simulated(args.input, args.out))
        elif args.command == "preprocess":
            try:
                from .preprocessing import preprocess
            except ModuleNotFoundError as exc:
                if exc.name not in {"numpy", "pandas", "scipy", "pyarrow"}:
                    raise
                parser.exit(2, "TRACE-pCR: Install the preprocessing libraries from requirements.txt.\n")
            if args.simulate:
                from .demo import run_simulated
                run_cohort = run_simulated
            else:
                from .agent import run_agent
                run_cohort = partial(run_agent, env_file=args.env_file, mode=args.provider)
            result = asyncio.run(preprocess(args.data_dir, args.reference, args.out, run_cohort, studies=args.study))
        else:
            from .agent import mcp_check, run_agent
            if args.command == "mcp-check":
                result = asyncio.run(mcp_check(args.input))
            else:
                result = asyncio.run(run_agent(args.input, args.out, args.study_notes,
                                               env_file=args.env_file, mode=args.provider))
    except (OSError, BadZipFile, *INPUT_ERRORS) as exc:
        parser.exit(2, f"TRACE-pCR: {exc}\n")
    if args.command in {"harmonize", "agent", "simulate"}:
        agent = result.get("agent") or {}
        result = {
            "status": result["status"], "audit": str(args.out / "audit.json"),
            "checks": result.get("checks"), "pcr_raw_counts": result.get("pcr_raw_counts"),
            "review_requests": result.get("review_requests"),
            "agent_response_mode": agent.get("response_mode"),
            "agent_usage": agent.get("usage"), "fallback": agent.get("fallback"),
            "agent_tool_calls": agent.get("tool_calls"),
            "agent_evidence_requests": agent.get("evidence_requests"),
            "agent_run_issues": agent.get("run_issues"),
        }
    print(json.dumps(result, indent=2))
    return 2 if result.get("status") == "BLOCK" or (result.get("input") or {}).get("status") == "BLOCK" else 0


if __name__ == "__main__":
    raise SystemExit(main())
