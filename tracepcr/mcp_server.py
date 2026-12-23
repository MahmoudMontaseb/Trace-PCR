"""Read-only streamable-http MCP server. The operator binds one input at startup."""

import argparse
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .catalog import authorized_rules, field_evidence, profile
from .semantic_retrieval import configured_suggestions
from .geo import IntakeError
from .pipeline import INPUT_ERRORS, inspect_bound


READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


def make_server(path, notes=None):
    server, _ = prepare_server(path, notes)
    return server


def prepare_server(path, notes=None):
    """Bind tools and the safety check to the same snapshot, without scanning twice."""
    server = FastMCP("TRACE-pCR GEO Intake", stateless_http=True)
    study_profile = {}
    try:
        summary = inspect_bound(path)
        study_profile = profile(summary["study_id"])
        if study_profile.get("sha256") != summary["reviewed_profile_sha256"]:
            raise IntakeError("The reviewed profile changed during inspection. Re-run with a stable profile.")
    except (OSError, *INPUT_ERRORS) as exc:
        summary = {"status": "BLOCK", "review": str(exc)}
    platforms = summary.get("platforms", [])
    rules = authorized_rules(platforms, study_profile)

    @server.tool(annotations=READ_ONLY)
    def inspect_input() -> dict[str, Any]:
        """Inspect the bound input's format, sample fields, aggregate codes and expression dimensions."""
        return {key: value for key, value in summary.items() if key not in {"description", "source_processing"}}

    @server.tool(annotations=READ_ONLY)
    def study_metadata(detailed: bool = False) -> dict[str, Any]:
        """Retrieve study design, reviewed rules and evidence. Use detailed only for the full description."""
        description = summary.get("description", {})
        dictionary = {**study_profile, "rules": rules} if rules else {}
        if not detailed:
            description = {
                key: values[0][:240] for key, values in description.items()
                if values and key in {"title", "overall_design"}
            }
            dictionary = {key: dictionary[key] for key in ("endpoint", "rules") if key in dictionary}
        result = {
            "study_id": summary.get("study_id"),
            "status": "reviewed" if rules else "dictionary_missing",
            "description": description,
            "documented_sample_count": summary.get("documented_sample_count"),
            "dictionary": dictionary,
        }
        if detailed:
            result["source_processing"] = summary.get("source_processing", [])
        if not rules:
            result["review"] = "Request the submitter's outcome definition and field/code dictionary for this study and platform."
        if notes is not None:
            with notes.open(encoding="utf-8") as handle:
                result["unreviewed_operator_notes"] = handle.read(6000)
        return result

    @server.tool(annotations=READ_ONLY)
    def lookup_evidence(field: str, code: str | None = None) -> dict[str, Any]:
        """Look up a field and optional literal code. Unknown names without codes may return review-only suggestions."""
        result = field_evidence(field, code, platforms, study_profile)
        if rules and result["status"] == "field_unreviewed" and code is None and len(field) <= 256:
            result["retrieval"] = dict(study_id=summary["study_id"],
                                       **configured_suggestions(field, platforms, study_profile))
        if not rules and code is None and field in summary.get("field_present_counts", {}):
            result["domain_candidates"] = [c for c in summary["discovery"]["candidates"] if c["field"] == field]
        if result["status"] == "code_unreviewed":
            result.pop("rule", None)
            result["review"] = "Request a submitter code definition or sample-level clarification before mapping this code."
        return {"field": field, "code": code, **result}

    return server, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--study-notes", type=Path)
    args = parser.parse_args()
    make_server(args.input, args.study_notes).run(transport="streamable-http")


if __name__ == "__main__":
    main()
