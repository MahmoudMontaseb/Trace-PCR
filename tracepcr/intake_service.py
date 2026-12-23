"""An inspected source is immutable for the lifetime of an intake."""
import json
import shutil
from pathlib import Path

from .catalog import profile
from .geo import IntakeError
from .pipeline import digest


class IntakeService:
    """Only successful, fingerprint-matched cohorts may be reused after interruption."""

    def __init__(self, root: Path, chat, runner):
        self.root = root
        self.runner = runner
        self.combined = chat.get("combined")
        self.inspections = chat["inspection"] if self.combined else {chat["study"]: chat["inspection"]}

    def check_stop(self):
        if (self.root / ".cancel").exists():
            raise IntakeError("Preparation stopped. Retry to resume from the last completed study.")

    def verify(self, study, path, report=None):
        self.check_stop()
        facts = self.inspections[study]
        expected = facts.get("input_sha256")
        dictionary = facts["reviewed_profile_sha256"]
        if (not expected or digest(path) != expected or profile(study).get("sha256") != dictionary
                or report and (report["input"]["sha256"] != expected or report.get("profile_sha256") != dictionary)):
            raise IntakeError("Source or dictionary changed. Start a new intake to inspect it again.")

    async def prepare(self, source, destination, **options):
        study = destination.name if self.combined else next(iter(self.inspections))
        self.verify(study, source)
        cache = self.root / "checkpoints" / study
        if self.combined and (cache / "audit.json").is_file():
            report = json.loads((cache / "audit.json").read_text(encoding="utf8"))
            self.verify(study, source, report)
            if "local_review" in report and digest(cache / "unmapped.jsonl") != report["local_review"]["sha256"]:
                raise IntakeError("Review file changed. Start a new intake.")
            for name in ("samples.tsv", "expression.tsv.gz"):
                if digest(cache / name) != report["files"][name]["sha256"]:
                    raise IntakeError("Checkpoint changed. Start a new intake.")
            options["notify"]("Resuming verified study")
            shutil.copytree(cache, destination)
            return report
        report = await self.runner(source, destination, **options)
        if report["status"] != "BLOCK":
            self.verify(study, source, report)
            if self.combined and report.get("files") and not report.get("agent", {}).get("run_issues"):
                cache.parent.mkdir(exist_ok=True)
                temp = cache.with_suffix(".partial")
                shutil.copytree(destination, temp, dirs_exist_ok=True)
                temp.rename(cache)
        return report
