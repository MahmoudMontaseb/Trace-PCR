"""Loopback study chat. Each conversation owns one intake and its exports."""

import asyncio
import csv
import json
import logging
import os
import re
import shutil
import uuid
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from urllib.parse import urlsplit

import uvicorn
import httpx
from agents import MaxTurnsExceeded, ModelBehaviorError
from mcp.shared.exceptions import McpError
from openai import APIError, RateLimitError
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from functools import partial
from .catalog import authorized_rules, profile
from .intake_service import IntakeService
from .agent import ModelRouter, groq_config, run_agent
from .demo import run_simulated
from .geo import IntakeError, open_source
from .pipeline import INPUT_ERRORS, digest, inspect_bound
from .preprocessing import COHORTS, preprocess
from .study_chat import (
    COMBINED_EXPORTS, EXPORTS, answer_during_planning, answer_with_study, head_command, next_page_request, preview_caption, preview_message,
    preview_request, query_export,
)

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).with_name("web")
STORE = ROOT / "runs" / "dashboard"
STUDIES = tuple(COHORTS)
FILES = ("samples.tsv", "expression.tsv.gz", "audit.json")
COMBINED_FILES = ("samples.csv", "expression.parquet", "samples_all_with_exclusions.csv",
                  "label_mapping_report.csv", "audit.json")
UPLOAD_LIMIT = 200 * 1024**2
logger = logging.getLogger(__name__)
lock = RLock()
workers = ThreadPoolExecutor(max_workers=1)
inspectors = ThreadPoolExecutor(max_workers=2, thread_name_prefix="inspection")
active = set()


def folder(request):
    key = request.path_params["key"]
    if (not re.fullmatch("[0-9a-f]{32}", key) or not (STORE / key / "chat.json").is_file()
            or (STORE / key / ".deleted").exists()):
        raise HTTPException(404, "Chat not found.")
    return STORE / key


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def state(base):
    with lock:
        data = read(base / "chat.json")
        data.setdefault("source_name", data["title"] if "title" in data else "Study matrix")
        if data["status"] in {"queued", "running"} and base.name not in active:
            data.update(status="interrupted", error="The server stopped during intake. Resume preparation or inspect again.")
        if "decision" in data and "outcome_reasons" not in data:
            data["outcome_reasons"] = outcome_reasons(read(base / "output" / "audit.json"))
        if "outcome_reasons" in data:
            data["outcome_explanations"] = {
                "en": explain_outcome(data, arabic=False),
                "ar": explain_outcome(data, arabic=True),
            }
        question = ""
        for message in data.get("messages", []):
            if message["role"] == "user":
                question = message["content"]
            elif message.get("tables"):
                caption = preview_caption(message.get("queries", []), message["tables"], question)
                if caption:
                    message["content"] = caption
        data["can_retry"] = bool(data["status"] in {"error", "interrupted"} and data.get("inspection")
                                 and not (base / "output").exists())
        return data


def outcome_reasons(report):
    return dict(Counter(
        row["reason"] for row in report.get("unresolved_values", []) if row["field"] == "pcr_binary"
    ))


def explain_outcome(chat, arabic):
    reasons = chat["outcome_reasons"]
    total = sum(reasons.values())
    if not total:
        return None
    descriptions = {
        "review_field_absent": (
            "the study did not include a pCR field for these samples",
            "بيانات الدراسة ما فيهاش خانة لنتيجة pCR للعينات دي",
        ),
        "review_blank": ("the study left the pCR field blank", "الدراسة سابت خانة نتيجة pCR فاضية"),
        "review_unrecognized_code": (
            "the code has no documented meaning in the available dictionary",
            "خانة النتيجة فيها كود معناه مش موثّق في القاموس المتاح",
        ),
        "review_unmapped_field": (
            "the field mapping needs review before assigning a result",
            "ربط الخانة لسه محتاج مراجعة قبل تحديد النتيجة",
        ),
    }
    intro = f"{total} عينة نتيجتها محتاجة مراجعة." if arabic else f"pCR results need review for {total} samples."
    fallback = ("the study evidence needs review", "بيانات الدراسة محتاجة مراجعة")
    lines = [intro]
    for reason, count in reasons.items():
        en, ar = descriptions.get(reason, fallback)
        lines.append(f"• عدد العينات {count}، {ar}." if arabic else f"• {count} {'sample' if count == 1 else 'samples'} — {en}.")
    lines.append("علشان كده سِبنا خانة النتيجة فاضية للعينات دي." if arabic else "Their exported pCR results were left blank.")
    return "\n".join(lines)


def outcome_record(chat, arabic):
    """Show audited codes directly when the small model cannot safely interpret them."""
    mapping = chat.get("pcr_mapping", {})
    lines = [f"{chat['study']} · audit.json"]
    if definition := chat.get("endpoint_definition"):
        lines.append(definition)
    if mapping:
        lines.append(mapping["source_field"] + " → pcr_binary")
        lines.extend(f"{code} → {value}" for code, value in mapping["values"].items())
        lines.append(", ".join(mapping["evidence"]))
    if counts := chat.get("counts"):
        lines.append(("القيم الأصلية · " if arabic else "Raw counts · ") +
                     ", ".join(f"{code}={n}" for code, n in counts.items()))
    if explanation := explain_outcome(chat, arabic):
        lines.append(explanation)
    lines.append("النتيجة الفاضية مش سلبية. أي كود أو تعريف مش موثّق هنا محتاج قاموس الدراسة قبل تفسيره أو مقارنته."
                 if arabic else "Blank outcomes are not negative. Check the study codebook before interpreting "
                 "or comparing any codes or endpoints not documented here.")
    return "\n".join(lines)


def run(base, source):
    started = time.monotonic()

    def event(name):
        with lock:
            chat = state(base)
            chat["status"] = "running"
            chat["events"].append(name)
            save(base / "chat.json", chat)

    try:
        event("open_study")
        chat = state(base)
        bound = source.items() if isinstance(source, dict) else [(chat["study"], source)]
        runner = run_simulated if chat["mode"] == "demo" else partial(run_agent, mode=chat["mode"])
        logger.info("Starting intake | mode=%s", chat["mode"])
        service = IntakeService(base, chat, runner)
        with TemporaryDirectory(dir=base) as temp:
            stage = Path(temp) / "candidate"
            if chat.get("combined"):
                result = asyncio.run(run_combined(stage, source, service.prepare, event))
                result["comparison"] = comparison_after(chat, result.pop("cohort_statistics"),
                                                        result.pop("combined_statistics"), result["status"])
            else:
                report = asyncio.run(service.prepare(source, stage, question=chat["request"], notify=event))
                decision = report["decision_summary"]
                observed, validation = decision["observed"], decision["validation"]
                result = {"status": report["status"], "study": report.get("study_id"), "decision": decision,
                          "counts": report.get("pcr_raw_counts", {}), "issues": report["agent"]["run_issues"],
                          "outcome_reasons": outcome_reasons(report),
                          "endpoint_definition": report.get("endpoint_definition"),
                          "pcr_mapping": report.get("applied_mappings", {}).get("pcr_binary", {}),
                          "tools": report["agent"]["tool_log"], "usage": report["agent"]["usage"],
                          "files": [n for n in FILES if (stage / n).is_file()]}
                after = single_after(report, stage)
                result["comparison"] = comparison_after(chat, {chat["inspection"]["study_id"]: after}, None, report["status"])
                logger.info("Scientific validation: %s | samples=%s probes=%s | exports_verified=%s | "
                            "applied_mappings=%d rejected_proposals=%d review_questions=%d",
                            report["status"], observed["sample_count"], observed["feature_count"],
                            validation["exports_verified"], len(decision["applied"]),
                            len(validation["rejected_proposals"]), len(decision["open_questions"]))
            if result["issues"]:
                logger.warning("Intake has %d run issue(s). See the audit for the review details.", len(result["issues"]))
            logger.info("Exported files: %s", ", ".join(result["files"]) or "none")
            manifest = stage / "experiment_manifest.json"
            if manifest.exists():
                delivery = read(manifest)
                result["delivery"] = delivery
                result["decision"]["open_questions"] = delivery["questions"]
            for key, path in bound:
                service.verify(key, path)
            with lock:
                service.check_stop()
                stage.rename(base / "output")
    except IntakeError as exc:
        result = {"status": "error", "error": str(exc)}
    except Exception as exc:
        logger.error("Intake stopped (%s)", type(exc).__name__)
        result = {"status": "error", "error": "Intake stopped. Check the study file and try a new chat."}
    with lock:
        chat = state(base)
        chat.update(result)
        chat["elapsed_seconds"] = round(time.monotonic() - started, 1)
        save(base / "chat.json", chat)
        active.discard(base.name)


async def run_combined(output, sources, runner, event):
    reference = os.getenv("TRACEPCR_REFERENCE_ZIP")
    if reference:
        reference = Path(reference)
    else:
        reference = next((path for path in (ROOT / "TRACE-pCR-main.zip", ROOT.parent.parent / "TRACE-pCR-main.zip")
                          if path.is_file()), None)

    async def run_cohort(source, destination):
        study = destination.name
        event(f"{study} · intake")
        result = await runner(source, destination, notify=lambda name: event(f"{study} · {name}"))
        event(f"{study} · clean_arrays")
        return result

    report = await preprocess(None, reference, output, run_cohort, studies=list(sources), sources=sources)
    event("package_files")
    assemble = {key: report[key] for key in ("cohorts", "starting_arrays", "samples", "probes", "checks",
                "exclusion_counts", "reference", "transformations") if key in report}
    files = [name for name in COMBINED_FILES if (output / name).is_file()]
    files += [f"cohort_audits/{study}.json" for study in report["cohorts"]]
    logger.info("Combined decision: %s | arrays=%s samples=%s probes=%s | exclusions=%s checks=%s",
                report["status"], report.get("starting_arrays"), report.get("samples"), report.get("probes"),
                report.get("exclusion_counts"), report.get("checks"))
    return {"status": report["status"], "assembly": assemble, "files": files, "issues": [],
            "cohort_statistics": report["cohort_statistics"], "combined_statistics": report.get("combined_statistics"),
            "outcome_reasons": {}, "counts": {},
            "decision": {"observed": {"sample_count": report.get("samples"), "feature_count": report.get("probes")},
                         "open_questions": report["review_requests"], "applied": {}}}


def fetch_series(study, destination):
    """Only construct a canonical NCBI URL from an accession. Never fetch a supplied URL."""
    if not re.fullmatch(r"GSE[1-9][0-9]{0,8}", study):
        raise IntakeError("Invalid GEO series accession.")
    group = "GSE" + study[3:-3] + "nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{group}/{study}/matrix/{study}_series_matrix.txt.gz"
    try:
        with httpx.stream("GET", url, timeout=45, follow_redirects=False) as response:
            response.raise_for_status()
            with destination.open("xb") as handle:
                for chunk in response.iter_raw(65536):
                    if handle.tell() + len(chunk) > UPLOAD_LIMIT:
                        raise IntakeError("This GEO matrix exceeds 200 MB.")
                    handle.write(chunk)
    except httpx.HTTPError as exc:
        raise IntakeError("Could not retrieve a single GEO Series Matrix. Upload the matrix file instead.") from exc


def review_source(base, source):
    def progress(label):
        with lock:
            data = state(base)
            data["events"].append(label)
            save(base / "chat.json", data)

    try:
        logger.info("Inspecting GEO input before execution.")
        remote = state(base).get("remote_series")
        if remote:
            fetch_series(remote, source)
        probes, gsms = set(), set()
        if isinstance(source, dict):
            facts = {}
            for study, path in source.items():
                progress(f"{study} · inspect_input")
                facts[study] = inspect_one(path, study, probes, gsms)
        else:
            progress("inspect_input")
            facts = inspect_one(source, remote)
        chat = state(base)
        chat["inspection"] = facts
        question = chat["request"] or "Prepare a preprocessing plan for this study."
        if not chat["request"] and (chat["mode"] in {"local", "auto"} or chat.get("bundled_study")):
            summary = combined_plan(facts, False) if chat.get("combined") else preprocessing_plan(facts, False)
            reply = {"role": "assistant", "content": summary, "response_mode": "inspection_only"}
        else:
            if chat["mode"] != "demo":
                progress("answer_question" if chat["request"] else "prepare_plan")
            reply = asyncio.run(planning_reply(source, chat, question))
        result = {"status": "plan", "inspection": facts, "study": None if chat.get("combined") else facts["study_id"],
                  "planning_reply": reply, "comparison": comparison_before(facts, chat.get("combined"), probes, gsms)}
    except (IntakeError, *INPUT_ERRORS) as exc:
        logger.warning("Source inspection blocked (%s). The dashboard shows the input issue.", type(exc).__name__)
        result = {"status": "error", "error": str(exc)}
    except Exception as exc:
        logger.error("Inspection stopped (%s)", type(exc).__name__)
        result = {"status": "error", "error": "Could not inspect this study file."}
    with lock:
        chat = state(base)
        chat.update(result)
        save(base / "chat.json", chat)
        active.discard(base.name)


def inspect_one(source, expected=None, probes=None, gsms=None):
    fingerprint = digest(source)
    facts = inspect_bound(source, probe_ids=probes, gsm_ids=gsms)
    facts["input_sha256"] = fingerprint
    if "pcr_binary" in facts["reviewed_alias_matches"]:
        reviewed = profile(facts["study_id"])
        if reviewed.get("sha256") != facts["reviewed_profile_sha256"]:
            raise IntakeError("Study dictionary changed. Inspect again.")
        rule = authorized_rules(facts["platforms"], reviewed)["pcr_binary"]
        facts["outcome_rule"] = {key: rule[key] for key in ("values", "evidence")}
    if expected and facts["study_id"] != expected:
        raise IntakeError(f"The bound input no longer declares {expected}.")
    expression = facts["expression"]
    logger.info("Source inspection: %s | samples=%d probes=%d missing_expression_cells=%d",
                facts["study_id"], facts["sample_count"], expression["feature_count"], expression["missing_cells"])
    return facts


def comparison_before(facts, combined, probes, gsms):
    entries = facts if combined else {facts["study_id"]: facts}
    comparison = []
    for study, inspection in entries.items():
        outcome = inspection["reviewed_alias_matches"].get("pcr_binary")
        item = {"samples": inspection["sample_count"], "probes": inspection["expression"]["feature_count"],
                "expression_missing_cells": inspection["expression"]["missing_cells"],
                "duplicate_gsm": 0, "labels": inspection["code_counts"].get(outcome, {}), "outcome_field": outcome,
                "unresolved_labels": inspection.get("unresolved_outcome_samples")}
        comparison.append({"study": study, "before": item, "after": None, "status": "INSPECTED"})
    if combined:
        total = sum(entry["before"]["samples"] for entry in comparison)
        unresolved = [entry["before"]["unresolved_labels"] for entry in comparison]
        raw_by_cohort = {entry["study"]: entry["before"]["labels"] for entry in comparison}
        comparison.append({"study": "Combined", "before": {
            "samples": total, "probes": len(probes), "duplicate_gsm": total - len(gsms),
            "expression_missing_cells": sum(entry["before"]["expression_missing_cells"] for entry in comparison),
            "unresolved_labels": None if None in unresolved else sum(unresolved),
            "labels_by_cohort": raw_by_cohort,
        }, "after": None, "status": "INSPECTED"})
    return comparison


def single_after(report, output):
    checks = report["checks"]
    if not checks["exports_verified"]:
        return None
    with (output / "samples.tsv").open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        labels = Counter(row["pcr_binary"] or "Unresolved" for row in rows) if "pcr_binary" in rows.fieldnames else None
    return {
        "status": report["status"], "samples": checks["sample_count"], "probes": checks["feature_count"],
        "expression_missing_cells": checks["expression_missing_cells"], "excluded": 0,
        "repeated_patient_arrays": None, "gsm_alignment": checks["sample_ids_same_order_in_outputs"],
        "unresolved_labels": report["decision_summary"]["unresolved_outcome_samples"], "labels": labels,
    }


def comparison_after(chat, cohorts, combined, status):
    return [{
        **entry,
        "after": result if result and "samples" in result else None,
        "status": status if entry["study"] == "Combined" or not chat.get("combined")
        else (result or {}).get("status", "NOT_RUN"),
        "unresolved_at_intake": (result or {}).get("unresolved_at_intake"),
    } for entry in chat.get("comparison", [])
      for result in [combined if entry["study"] == "Combined" else cohorts.get(entry["study"])]]


def preprocessing_plan(facts, arabic):
    observed = facts["expression"]
    n, p, missing = facts["sample_count"], observed["feature_count"], observed["missing_cells"]
    lines = [
        f"المعاينة لقت {n:,} عينة و{p:,} مجس، وعدد القيم الناقصة في مصفوفة التعبير {missing:,}."
        if arabic else f"Inspection found {n:,} samples, {p:,} probes and {missing:,} missing expression values."
    ]
    outcome = facts.get("reviewed_alias_matches", {}).get("pcr_binary")
    rule = facts.get("outcome_rule")
    if outcome and rule:
        codes = ", ".join(f"{code} → {value}" for code, value in rule["values"].items())
        raw = ", ".join(f"{key or '(blank)'}={count}" for key, count in facts["code_counts"][outcome].items())
        lines.append(f"{outcome} · {raw}\npcr_binary · {codes}\n" + ", ".join(rule["evidence"]))
    fields = ", ".join(facts["fields_with_unresolved_codes"])
    lines.append(
        ("طبّق الترميز الموثّق بس وسيب النتائج غير المحسومة فاضية للمراجعة." if arabic else
         "Apply only documented mappings. Leave unresolved outcomes blank for review.")
        + (f" ({fields})" if fields else "")
    )
    if notes := facts.get("source_processing"):
        lines.append(("من وصف المصدر · " if arabic else "Source processing · ") + notes[0][:400])
    lines.append(
        "طابق العينات بالمصفوفة باستخدام GSM واحتفظ بقيم التعبير ومعرّفات المجسّات. أي تعويض أو scaling يتعلّم من الداتا يتعمل بعد التقسيم ويتضبط على بيانات التدريب بس."
        if arabic else "Join by GSM and preserve expression values and probe IDs. Fit any learned imputation or scaling on the training partition after splitting."
    )
    return "\n\n".join(lines)


def chat_source(base, chat):
    if sources := chat.get("sources"):
        paths = {item["study"]: source_path(base, item) for item in sources}
        return paths if chat.get("combined") else next(iter(paths.values()))
    study = chat.get("bundled_study")
    return ROOT / "data" / f"{study}_series_matrix.txt.gz" if study else base / "input.matrix"


def source_path(base, item):
    return base / item["file"] if "file" in item else ROOT / "data" / item["name"]


def combined_plan(inspections, arabic):
    lines = []
    for study, facts in inspections.items():
        expression = facts["expression"]
        outcome = facts["reviewed_alias_matches"].get("pcr_binary")
        codes = facts["code_counts"].get(outcome, {})
        counts = ", ".join(f"{code or '(blank)'}={count}" for code, count in codes.items())
        lines.append(f"{study} · " + (
            f"{facts['sample_count']} عينة، {expression['feature_count']} مجس، {expression['missing_cells']} قيمة تعبير ناقصة"
            if arabic else f"{facts['sample_count']} samples, {expression['feature_count']} probes, "
                           f"{expression['missing_cells']} missing expression values"
        ) + (f" · {outcome}: {counts}" if counts else ""))
    lines.append(
        "راجع ترميز pCR لكل دراسة لوحدها. بعد التنفيذ يتوثّق الاستبعاد، وتتطابق المجسات مع قائمة المشروع، وتتجمّع النواتج المتحقّق منها."
        if arabic else "Review each cohort's pCR dictionary separately. Execution records exclusions, aligns the frozen "
                       "probe list, and assembles validated cohorts. Unresolved labels are never guessed."
    )
    return "\n\n".join(lines)


async def planning_reply(source, chat, question):
    arabic = bool(re.search(r"[\u0621-\u064a]", question))
    summary = combined_plan(chat["inspection"], arabic) if chat.get("combined") else preprocessing_plan(chat["inspection"], arabic)
    calls = []
    reason = "offline_demo"
    router = ModelRouter(chat["mode"])
    if chat["mode"] != "demo":
        try:
            text = await router.invoke(lambda mode: answer_during_planning(
                source, dict(chat, mode=mode), question, summary, calls, router.usage))
            logger.info("Planning response delivered | language=%s characters=%d MCP calls=%d",
                        "Arabic" if arabic else "English", len(text), len(calls))
            return {"role": "assistant", "content": text, "fallback": router.failures,
                    "response_mode": router.labels[router.used],
                    "usage": router.usage.summary(), "planning_tools": calls}
        except (APIError, IntakeError) as exc:
            reason = "groq_unavailable" if router.used == "live" else "planning_unavailable"
            if isinstance(exc, RateLimitError):
                reason = "rate_limit"
            logger.warning("Live planning failed (%s).", type(exc).__name__)
        except (MaxTurnsExceeded, ModelBehaviorError, McpError, OSError, RuntimeError, ExceptionGroup) as exc:
            reason = "planning_unavailable"
            logger.warning("Live planning failed (%s).", type(exc).__name__)
    notices = {
        "rate_limit": ("تم بلوغ حد الطلبات (429)", "Provider rate limit reached (429)"),
        "offline_demo": ("وضع العرض بدون اتصال", "Offline demo"),
        "groq_unavailable": ("Groq غير متاح", "Groq unavailable"),
        "planning_unavailable": ("تعذّر إكمال الرد المباشر", "Live planning could not complete"),
    }
    notice = notices[reason][0 if arabic else 1]
    fallback = (
        "الرد التالي ملخص محلي للفحص، من غير نموذج لغوي. اختار نوع التجهيز لبدء التنفيذ."
        if arabic else "Local read-only inspection summary (no LLM response). Choose an output to start processing."
    )
    text = f"{notice}. {fallback}\n\n{summary}"
    logger.info("Planning response delivered: local summary | reason=%s", reason)
    return {"role": "assistant", "content": text, "response_mode": "local_fallback",
            "fallback_reason": reason, "planning_tools": calls, "usage": router.usage.summary(),
            "fallback": router.failures}


async def home(request):
    return FileResponse(WEB / "index.html")


async def capabilities(request):
    return JSONResponse({"modes": sorted(available_modes())})


async def health(request):
    return PlainTextResponse("TRACE-pCR Intake")


async def history(request):
    chats = []
    for path in STORE.glob("*/chat.json"):
        if (path.parent / ".deleted").exists():
            continue
        chat = state(path.parent)
        if (mode := chat.get("mode")) is not None and mode not in available_modes():
            continue
        item = {k: chat.get(k) for k in ("id", "title", "status", "created", "pinned", "project", "mode")}
        if delivery := chat.get("delivery"):
            item["output"] = "Cleaned" if chat.get("combined") else "Mapped"
            item["rows"] = delivery["counts"].get("samples", delivery["counts"].get("sample_count"))
        chats.append(item)
    return JSONResponse(sorted(chats, key=lambda c: c["created"], reverse=True))


def same_origin(request):
    origin = request.headers.get("origin")
    if (origin and urlsplit(origin).netloc != request.headers["host"]) or request.headers.get("x-trace-client") != "dashboard":
        raise HTTPException(403, "Use the local dashboard.")


async def start(request):
    same_origin(request)
    q = request.query_params
    mode, study, prompt = q.get("mode", "live"), q.get("study"), q.get("prompt", "").strip()
    if mode not in available_modes() or (study and study not in STUDIES) or len(prompt) > 1200:
        raise HTTPException(400, "Invalid study, message or mode.")
    base = STORE / uuid.uuid4().hex
    base.mkdir(parents=True)
    if study:
        source = ROOT / "data" / f"{study}_series_matrix.txt.gz"
        if not source.is_file():
            base.rmdir()
            raise HTTPException(404, "Bundled input missing. Upload a Series Matrix.")
        logger.info("Selected bundled GEO dataset: %s.", study)
    else:
        source = base / "input.matrix"
        try:
            with source.open("xb") as dest:
                async for chunk in request.stream():
                    if dest.tell() + len(chunk) > UPLOAD_LIMIT:
                        raise HTTPException(413, "Upload limit is 200 MB.")
                    dest.write(chunk)
                if dest.tell() == 0:
                    raise HTTPException(400, "Select a study or attach a file.")
                logger.info("GEO dataset uploaded | bytes=%d", dest.tell())
        except BaseException:
            source.unlink(missing_ok=True)
            base.rmdir()
            raise
    data = {"id": base.name, "title": study or Path(q.get("name", "Uploaded study")).name[:100],
            "mode": mode, "status": "queued", "created": datetime.now(timezone.utc).isoformat(),
            "request": prompt, "events": [], "messages": [], "bundled_study": study}
    return queue_inspection(base, data, source)


def queue_inspection(base, data, source):
    with lock:
        active.add(base.name)
        save(base / "chat.json", data)
        inspectors.submit(review_source, base, source)
    return JSONResponse(data, status_code=202)


async def start_batch(request):
    same_origin(request)
    q = request.query_params
    mode, prompt = q.get("mode", "live"), q.get("prompt", "").strip()
    if mode not in available_modes() or len(prompt) > 1200:
        raise HTTPException(400, "Invalid message or mode.")
    length = request.headers.get("content-length")
    if length is None or not length.isdigit():
        raise HTTPException(411, "Supply a valid upload length.")
    if int(length) > len(STUDIES) * UPLOAD_LIMIT + 1024**2:
        raise HTTPException(413, "Upload exceeds the total limit.")
    STORE.mkdir(parents=True, exist_ok=True)
    async with request.form(max_files=len(STUDIES), max_fields=len(STUDIES)) as form:
        studies, uploads = form.getlist("study"), form.getlist("files")
        if remote := form.get("series"):
            if studies or uploads or not isinstance(remote, str) or not re.fullmatch(r"GSE[1-9][0-9]{0,8}", remote):
                raise HTTPException(400, "Open one GEO series link at a time.")
            base = STORE / uuid.uuid4().hex
            base.mkdir()
            entry = {"study": remote, "name": f"{remote}_series_matrix.txt.gz", "file": "series.matrix.gz"}
            data = {"id": base.name, "title": remote, "mode": mode, "status": "queued", "combined": False,
                    "created": datetime.now(timezone.utc).isoformat(), "events": ["fetch_series"], "messages": [],
                    "request": prompt, "sources": [entry], "remote_series": remote}
            return queue_inspection(base, data, base / entry["file"])
        count = len(studies) + len(uploads)
        if not 1 <= count <= len(STUDIES) or any(study not in STUDIES for study in studies):
            raise HTTPException(400, "Select up to four registered inputs.")
        if len(studies) != len(set(studies)):
            raise HTTPException(400, "Duplicate study selection.")
        if any(not isinstance(upload, UploadFile) or not upload.size or upload.size > UPLOAD_LIMIT for upload in uploads):
            raise HTTPException(400, "Each attachment must be a nonempty file of at most 200 MB.")
        entries = [{"study": study, "name": f"{study}_series_matrix.txt.gz"} for study in studies]
        base = STORE / uuid.uuid4().hex
        with TemporaryDirectory(dir=STORE) as temporary:
            staging = Path(temporary) / "sources"
            staging.mkdir()
            for index, upload in enumerate(uploads, 1):
                filename = f"source_{index}.matrix"
                try:
                    study = await asyncio.to_thread(copy_and_identify, upload, staging / filename)
                except IntakeError as exc:
                    logger.warning("Uploaded GEO source failed format or identity checks.")
                    raise HTTPException(400, str(exc)) from exc
                except (OSError, *INPUT_ERRORS) as exc:
                    logger.warning("Uploaded input rejected (%s).", type(exc).__name__)
                    raise HTTPException(400, "Attachment is not a valid GEO Series Matrix.") from exc
                if any(item["study"] == study for item in entries):
                    raise HTTPException(400, f"Duplicate study: {study}.")
                if count > 1 and study not in STUDIES:
                    raise HTTPException(400, f"{study} is outside the registered project assembly. Open it in a separate chat.")
                name = Path(upload.filename or filename).name[:100]
                entries.append({"study": study, "name": name, "file": filename})
            for item in entries:
                if "file" not in item and not source_path(STORE, item).is_file():
                    raise HTTPException(404, f"Bundled input missing for {item['study']}.")
            staging.rename(base)
    combined = count > 1
    title = ", ".join(item["study"] for item in entries) if combined else entries[0]["study"]
    data = {"id": base.name, "title": title, "mode": mode, "status": "queued",
            "created": datetime.now(timezone.utc).isoformat(), "request": prompt, "events": [], "messages": [],
            "sources": entries, "combined": combined}
    logger.info("Selected inputs: %s", ", ".join(f"{item['study']} ({item.get('file', item['name'])})" for item in entries))
    return queue_inspection(base, data, chat_source(base, data))


def copy_and_identify(upload, destination):
    with destination.open("xb") as handle:
        shutil.copyfileobj(upload.file, handle)
    with open_source(destination) as matrix:
        return matrix.study_id


async def execute(request):
    same_origin(request)
    with lock:
        base = folder(request)
        chat = state(base)
        if chat["mode"] not in available_modes():
            raise HTTPException(409, "Start a new workspace with an available provider.")
        retry = chat["can_retry"]
        if retry:
            chat.pop("error", None)
        if chat["status"] != "plan" and not retry:
            raise HTTPException(409, "A reviewed plan is required before starting.")
        if chat["mode"] == "live":
            try:
                groq_config()
            except ValueError as exc:
                logger.warning("Run preprocessing refused: Live Groq key unavailable.")
                raise HTTPException(400, str(exc)) from exc
        source = chat_source(base, chat)
        if request.query_params.get("scope") == "project" and not chat.get("combined"):
            if chat.get("study") not in STUDIES:
                raise HTTPException(400, "Full preprocessing requires a registered project study.")
            study = chat["study"]
            chat.update(combined=True, inspection={study: chat["inspection"]})
            source = {study: source}
        elif chat.get("combined") and not isinstance(source, dict):
            source = {chat["study"]: source}
        (base / ".cancel").unlink(missing_ok=True)
        chat.update(status="queued", events=[], can_retry=False, cancelling=False,
                    started_at=datetime.now(timezone.utc).isoformat(), prior_messages=len(chat["messages"]))
        save(base / "chat.json", chat)
        active.add(base.name)
        logger.info("Operator approved intake via Run preprocessing | mode=%s",
                    chat["mode"])
        workers.submit(run, base, source)
    return JSONResponse(chat, status_code=202)


async def cancel(request):
    same_origin(request)
    with lock:
        base = folder(request)
        data = state(base)
        if not data.get("inspection") or base.name not in active or (base / "output").exists():
            raise HTTPException(409, "No preparation in progress.")
        (base / ".cancel").touch()
        data["cancelling"] = True
        save(base / "chat.json", data)
        return JSONResponse(data, status_code=202)


async def get_chat(request):
    return JSONResponse(state(folder(request)))


async def organize(request):
    same_origin(request)
    changes = await request.json()
    if not isinstance(changes, dict) or not changes or changes.keys() - {"pinned", "title", "project"}:
        raise HTTPException(400, "Invalid chat settings.")
    for name, value in changes.items():
        if name == "pinned":
            if not isinstance(value, bool):
                raise HTTPException(400, "Choose pin or unpin.")
        elif not isinstance(value, str) or len(value.strip()) > 100 or (name == "title" and not value.strip()):
            raise HTTPException(400, "Enter a valid name of up to 100 characters.")
        else:
            changes[name] = value.strip()
    with lock:
        base = folder(request)
        chat = state(base)
        chat.update(changes)
        save(base / "chat.json", chat)
    return JSONResponse({"updated": True})


async def input_file(request):
    base = folder(request)
    chat = state(base)
    if sources := chat.get("sources"):
        index = request.path_params.get("index", 0)
        if index >= len(sources):
            raise HTTPException(404, "Source file unavailable.")
        item = sources[index]
        path = source_path(base, item)
        if path.is_file():
            return FileResponse(path, filename=item["name"])
        raise HTTPException(404, "Source file unavailable.")
    path = base / "input.matrix"
    if path.is_file():
        return FileResponse(path, filename=Path(chat["source_name"]).name)
    study = chat["source_name"]
    if study in STUDIES:
        path = ROOT / "data" / f"{study}_series_matrix.txt.gz"
        if path.is_file():
            return FileResponse(path, filename=path.name)
    raise HTTPException(404, "Source file unavailable.")


async def delete_chat(request):
    same_origin(request)
    with lock:
        base = folder(request)
        if base.name in active:
            raise HTTPException(409, "Wait for intake to finish before deleting this chat.")
        (base / ".deleted").touch(exist_ok=False)
    return JSONResponse({"deleted": True})


async def download(request):
    base = folder(request)
    name = request.path_params["name"]
    allowed = ("experiment_manifest.json", *FILES, *COMBINED_FILES, *(f"cohort_audits/{study}.json" for study in STUDIES))
    if name not in allowed or not (base / "output" / name).is_file():
        raise HTTPException(404, "Export unavailable.")
    return FileResponse(base / "output" / name, filename=Path(name).name)


def package(request):
    from tempfile import NamedTemporaryFile
    from zipfile import ZipFile
    from starlette.background import BackgroundTask
    base = folder(request)
    manifest = base / "output" / "experiment_manifest.json"
    if not manifest.is_file():
        raise HTTPException(404, "No prepared dataset.")
    with NamedTemporaryFile(delete=False, suffix=".zip") as temp:
        path = Path(temp.name)
    try:
        with ZipFile(path, "w") as archive:
            archive.write(manifest, manifest.name)
            for name, facts in read(manifest)["files"].items():
                artifact = manifest.parent / name
                if name not in (*FILES, *COMBINED_FILES) or digest(artifact) != facts["sha256"]:
                    raise HTTPException(409, "Export changed. Prepare a fresh dataset.")
                archive.write(artifact, name)
        return FileResponse(path, filename="TRACE-intake.zip", background=BackgroundTask(path.unlink))
    except Exception:
        path.unlink(missing_ok=True)
        raise


async def original_preview(request):
    base = folder(request)
    chat = state(base)
    index = request.path_params["index"]
    if sources := chat.get("sources"):
        if index >= len(sources):
            raise HTTPException(404, "Source file unavailable.")
        path = source_path(base, sources[index])
    elif index == 0:
        path = chat_source(base, chat)
    else:
        raise HTTPException(404, "Source file unavailable.")
    try:
        return JSONResponse(await asyncio.to_thread(peek_geo, path))
    except (OSError, *INPUT_ERRORS) as exc:
        raise HTTPException(400, "Source preview unavailable for this input.") from exc


def peek_geo(path):
    with open_source(path) as matrix:
        rows = [row[:9] for row in islice(matrix.expression_rows, 10)]
        return {"source": f"{matrix.study_id} original expression (first 8 samples)", "columns": ["Probe", *matrix.sample_ids[:8]],
                "rows": rows, "total": len(rows), "offset": 0}


async def ask(request):
    same_origin(request)
    base = folder(request)
    chat = state(base)
    if chat["mode"] not in available_modes():
        raise HTTPException(409, "Start a new workspace with an available provider.")
    if "decision" not in chat and chat["status"] != "plan":
        raise HTTPException(409, "Wait for the intake report.")
    body = await request.json()
    question = str(body.get("question", "")).strip()
    if not 0 < len(question) <= 1200:
        raise HTTPException(400, "Enter a question up to 1200 characters.")
    arabic = bool(re.search(r"[\u0621-\u064a]", question))
    tables, queries = [], []
    output = base / "output"
    requested = body.get("preview")
    available = COMBINED_EXPORTS if chat.get("combined") else EXPORTS
    preview = (requested, 10) if isinstance(requested, str) and requested in available else None
    simple_samples = re.fullmatch(
        r"(?:(?:show(?: me)? )?(?:the )?first\s+\d+ samples|(?:وريني |اعرض )?[أا]ول\s*\d+ عين(?:ات|ة))[.!؟]?",
        question, re.I)
    if preview is None and (chat["mode"] == "demo" or head_command(question) or simple_samples):
        preview = preview_request(question)
    router = None
    audit_reply = False
    query = None
    if preview:
        table, limit = preview
        query = {"table": table, "operation": "preview", "limit": limit, "offset": 0}
        if cohort := body.get("cohort"):
            if table != "samples" or not chat.get("combined") or cohort not in chat["inspection"]:
                raise HTTPException(400, "Choose a selected cohort for the combined sample preview.")
            query.update(filter_column="gse", filter_value=cohort)
    elif requested is None:
        query = next_page_request(question, chat["messages"])
        group = re.fullmatch(r"count (?:rows|samples) by ([a-z_]\w*)[.?]?", question, re.I)
        if group:
            query = dict(table="samples", operation="count", group_by=group.group(1))
    planning_question = re.search(r"pre[ -]?pro(?:c|s)|جهز|تجهيز|معالج|مشكلة الداتا", question, re.I)
    comparison_question = re.search(r"\bbefore\b|\bafter\b|\bcompare\b|قبل|بعد|قارن", question, re.I)
    if chat["status"] == "plan":
        reply = await planning_reply(chat_source(base, chat), chat, question)
    elif not query and chat["mode"] == "demo" and chat.get("comparison") and comparison_question:
        lines = ["مقارنة محلية من بيانات الفحص والتدقيق." if arabic else "Local comparison from the inspection and audit."]
        for item in chat["comparison"]:
            before, after = item["before"], item["after"]
            before_text = f"{before['samples']} × {before['probes']}"
            after_text = f"{after['samples']} × {after['probes']}" if after else ("غير متاح" if arabic else "unavailable")
            lines.append(f"{item['study']} · {before_text} → {after_text} · {item['status']}")
            if after:
                reasons = ", ".join(f"{reason}: {count}" for reason, count in after.get("exclusions", {}).items())
                lines.append(("العينات المستبعدة: " if arabic else "Excluded samples: ") + str(after["excluded"])
                             + (f" ({reasons})" if reasons else ""))
        answer = "\n".join(lines)
    elif planning_question and not comparison_question and not query and not chat.get("combined"):
        facts = chat.get("inspection") or next(
            (call["result"] for call in chat.get("tools", [])
             if call.get("tool") == "inspect_input" and call.get("result", {}).get("status") == "INSPECTED"), None
        )
        exported = "samples.tsv" in chat.get("files", [])
        if arabic:
            answer = ("التشغيل السابق وحّد الحقول الموثّقة وصدّر الملفات مع تقرير المراجعة."
                      if exported else "التشغيل السابق ما طلّعش جدول عينات قابل للاستخدام.")
            answer += " السؤال ده للشرح فقط. مفيش تشغيل جديد."
        else:
            answer = ("The prior run exported harmonized tables and an audit." if exported else
                      "The prior run produced no usable sample table.") + " This reply explains the workflow."
        if facts:
            answer += "\n\n" + preprocessing_plan(facts, arabic)
    elif query:
        try:
            _, display = await asyncio.to_thread(query_export, output, **query)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        tables.append(display)
        queries.append(query)
        answer = preview_message(display, arabic)
        if query["operation"] == "count":
            answer = f"{display['source']} · {query['group_by']} · {display['total']} groups"
    elif chat["mode"] != "demo":
        router = ModelRouter(chat["mode"])
        try:
            async def respond(mode):
                nonlocal audit_reply
                previous = chat["messages"][-1] if chat["messages"] else {}
                follow_up = previous.get("topic") == "outcome" and re.search(
                    r"evidence|source|simpler|simply|previous|دليل|مصدر|بسط|السابق", question, re.I)
                if (mode == "local" and not chat.get("combined") and
                        (follow_up or re.search(r"\bpcr\b|rcb|outcome|endpoint|unresolved|blank|zero|صفر|فاضي|نتيج|استجابة", question, re.I))
                        and not re.search(r"\b(rows|samples|count|show|preview)\b|اعرض|وريني", question, re.I)):
                    audit_reply = True
                    if follow_up and re.search(r"simpler|simply|بسط", question, re.I):
                        if explanation := explain_outcome(chat, arabic):
                            return explanation, [], []
                    return outcome_record(chat, arabic), [], []
                return await answer_with_study(output, dict(chat, mode=mode), question, arabic, router.usage)

            answer, tables, queries = await router.invoke(respond)
        except RateLimitError as exc:
            if router.used == "local":
                raise HTTPException(429, "Local Qwen is busy. Retry shortly.") from exc
            logger.warning("Study follow-up hit a provider rate limit.")
            notice = ("Groq مشغول مؤقتًا. جرّب السؤال كمان شوية أو افتح معاينة العينات."
                      if arabic else "Groq is temporarily busy. Retry shortly or use Preview samples.")
            if router.used == "gemini":
                notice = notice.replace("Groq", "Gemini")
            raise HTTPException(429, notice) from exc
        except (APIError, MaxTurnsExceeded, ModelBehaviorError) as exc:
            logger.warning("Study follow-up failed (%s).", type(exc).__name__)
            raise HTTPException(502, "Could not answer this question. Try again or use Preview samples.") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not answer:
            raise HTTPException(502, "The study assistant returned an empty answer.")
    elif chat.get("combined"):
        summary = chat["assembly"]
        answer = ("ملخص نتائج التنفيذ المحلي" if arabic else "Offline assembly audit") + "\n\n"
        answer += json.dumps(summary, ensure_ascii=False, indent=2)
    else:
        d = chat["decision"]
        outcome_question = re.search(r"\bpcr\b|استجابة|نتيج", question, re.I)
        missing_question = re.search(r"missing|blank|empty|without|unresolved|ليه|فاضي|ناقص|من غير|بدون|مفقود|غايب|لماذا", question, re.I)
        explanation = explain_outcome(chat, arabic) if outcome_question and missing_question else None
        if explanation:
            answer = explanation
        elif re.search(r"map|code|كود|ترميز", question, re.I):
            answer = json.dumps({"raw_counts": chat["counts"], "applied": d["applied"]}, indent=2)
        elif re.search(r"file|export|ملف", question, re.I):
            answer = "\n".join(chat["files"])
        else:
            answer = "\n".join([chat["status"], *d["open_questions"]]) if d["open_questions"] else json.dumps(d, indent=2)
        answer = "Offline audit extract\n" + answer
    if chat["status"] != "plan":
        reply = {"role": "assistant", "content": answer, "response_mode": "local_fallback"}
        if router:
            reply.update(fallback=router.failures, usage=router.usage.summary())
            if audit_reply:
                reply["topic"] = "outcome"
            else:
                reply["response_mode"] = router.labels[router.used]
    with lock:
        chat = state(folder(request))
        if queries:
            reply["queries"] = queries
        if tables:
            reply["tables"] = tables
        chat["messages"].extend([{"role": "user", "content": question}, reply])
        save(base / "chat.json", chat)
    return JSONResponse(chat)


app = Starlette(routes=[
    Route("/", home), Route("/healthz", health), Route("/api/capabilities", capabilities),
    Route("/api/chats", history), Route("/api/chats", start, methods=["POST"]),
    Route("/api/chats/batch", start_batch, methods=["POST"]),
    Route("/api/chats/{key}", get_chat), Route("/api/chats/{key}", delete_chat, methods=["DELETE"]),
    Route("/api/chats/{key}/ask", ask, methods=["POST"]),
    Route("/api/chats/{key}/cancel", cancel, methods=["POST"]),
    Route("/api/chats/{key}/package", package),
    Route("/api/chats/{key}/run", execute, methods=["POST"]),
    Route("/api/chats/{key}", organize, methods=["PATCH"]),
    Route("/api/chats/{key}/source", input_file),
    Route("/api/chats/{key}/source/{index:int}", input_file),
    Route("/api/chats/{key}/source-preview/{index:int}", original_preview),
    Route("/api/chats/{key}/files/{name:path}", download), Mount("/assets", StaticFiles(directory=WEB)),
])
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


def serve(sockets=None):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8765, access_log=False))
    try:
        server.run(sockets=sockets)
    finally:
        if active:
            logger.info("Waiting for active intake work to finish before closing.")
        inspectors.shutdown(wait=True)
        workers.shutdown(wait=True)


def available_modes():
    modes = {"live", "gemini", "cloud"}
    if os.getenv("TRACE_CONTAINER") != "1":
        modes.update(("auto", "local", "demo"))
    return modes
