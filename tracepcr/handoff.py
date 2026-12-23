"""Portable intake contract. No model execution decisions or credentials."""
from pathlib import Path
from pydantic import BaseModel
import json


class StudyEvidence(BaseModel):
    study: str
    input_sha256: str
    profile_sha256: str | None
    mappings: dict
    sources: dict
    questions: list[str]
    provider: str | None
    model: str | None
    fallback: list[str]
    tool_calls: list[str]

    @classmethod
    def from_report(cls, report):
        agent = report.get("agent") or {}
        return cls(study=report["study_id"], input_sha256=report["input"]["sha256"],
                   profile_sha256=report.get("profile_sha256"), mappings=report.get("applied_mappings", {}),
                   sources=report.get("evidence", {}), questions=report.get("review_requests", []),
                   provider=agent.get("response_mode"), model=agent.get("model"),
                   fallback=agent.get("fallback", []), tool_calls=agent.get("tool_calls", []))


class IntakeManifest(BaseModel):
    schema_version: int = 1
    stage: str
    status: str
    studies: list[StudyEvidence]
    files: dict
    transformations: list[str | dict]
    counts: dict
    questions: list[str]
    model_execution_authorized: bool = False

    @classmethod
    def publish(cls, folder: Path, report):
        if not report.get("files"):
            return
        combined = "cohorts" in report
        records = [json.loads((folder / "cohort_audits" / f"{key}.json").read_text(encoding="utf8"))
                   for key in report["cohorts"]] if combined else [report]
        studies = [StudyEvidence.from_report(record) for record in records]
        questions = list(report["review_requests"])
        if combined:
            questions += [f"{s.study}: {q}" for s in studies for q in s.questions]
        status = "needs_clarification" if questions else "prepared"
        report["intake_status"] = status
        manifest = cls(status=status, stage="assembled" if combined else "single-study mapping",
                       studies=studies, files=report["files"], questions=questions,
                       counts=report.get("combined_statistics", report["checks"]),
                       transformations=report.get("transformations", ["Align by GSM and map verified fields."]))
        (folder / "experiment_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf8")

