"""Optional CPU retrieval. No sample values or proposal validation here."""
import hashlib
import os
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

from .catalog import authorized_rules

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ROOT = Path(__file__).resolve().parents[1] / "models" / "minilm"
FILES = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
LEXICAL_MIN = 0.88
SEMANTIC_MIN = 0.65


def verified(path, expected):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def provision():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        path = ROOT / Path(name).name
        if path.is_file() and verified(path, checksum):
            continue
        temp = path.with_suffix(".part")
        urlretrieve(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", temp)
        if not verified(temp, checksum):
            raise ValueError(f"Checksum mismatch for {name}")
        temp.replace(path)


@lru_cache(maxsize=1)
def runtime():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    for name, checksum in FILES.items():
        if not verified(ROOT / Path(name).name, checksum):
            raise ValueError("Invalid model files")
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=128)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(ROOT / "model.onnx"), options, providers=["CPUExecutionProvider"])
    return tokenizer, session


def encode(texts):
    tokenizer, session = runtime()
    tokens = tokenizer.encode_batch(list(texts))
    inputs = {name: np.asarray([getattr(t, attr) for t in tokens], dtype=np.int64)
              for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                 ("token_type_ids", "type_ids"))}
    hidden = session.run(None, inputs)[0]
    mask = inputs["attention_mask"][:, :, None]
    pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


@lru_cache(maxsize=16)
def reviewed_vectors(texts):
    return encode(texts)


def normalize(text):
    text = re.sub(r"^ch[0-9]+/", "", text.strip().casefold())
    return " ".join(re.findall(r"[^\W_]+", text))


def catalog(rules, profile):
    rows = []
    single_endpoint = sum(rule["role"] == "outcome" for rule in rules.values()) == 1
    for target, rule in rules.items():
        description = rule.get("description")
        if not description and single_endpoint and rule["role"] == "outcome":
            description = profile.get("endpoint")
        names = [normalize(name) for name in [target, *rule["aliases"]]]
        if description:
            names.append(normalize(description))
        for text in dict.fromkeys(names):
            if text:
                rows.append((target, text, description))
    return rows


def suggest(field, platforms, profile, mode="hybrid", threshold=SEMANTIC_MIN, limit=3, enabled=False):
    rules = authorized_rules(platforms, profile)
    result = {"review_required": True, "profile_sha256": profile.get("sha256"),
              "platforms": platforms, "candidates": [], "semantic": "unused"}
    query = normalize(field[:256])
    if not rules or not query or field in profile.get("raw_only", {}) or field in profile.get("excluded", {}):
        return result
    rows = catalog(rules, profile)

    def rank(scores, method, minimum):
        seen = set()
        for score, (target, text, description) in sorted(zip(scores, rows), key=lambda pair: -pair[0]):
            if target in seen or score < minimum:
                continue
            seen.add(target)
            result["candidates"].append(dict(target=target, matched_text=text, description=description,
                                             evidence=rules[target]["evidence"], method=method, score=float(score)))
            if len(seen) >= max(1, min(3, limit)):
                break

    if mode in ("exact", "hybrid"):
        rank([int(field in rules[target]["aliases"]) for target, _, _ in rows], "exact", 1)
    if not result["candidates"] and mode in ("lexical", "hybrid"):
        rank([SequenceMatcher(None, query, text).ratio() for _, text, _ in rows], "lexical", LEXICAL_MIN)
    if not result["candidates"] and mode in ("semantic", "hybrid"):
        result["semantic"] = "disabled"
        if enabled:
            result.update(model=MODEL, revision=REVISION)
            try:
                vectors = reviewed_vectors(tuple(text for _, text, _ in rows))
                scores = vectors @ encode([query])[0]
            except Exception as exc:  # Native runtime errors vary by platform. Never block intake.
                result["semantic"] = f"unavailable ({type(exc).__name__})"
            else:
                result["semantic"] = "evaluated"
                rank(scores, "cosine", threshold)
    return result


def configured_suggestions(field, platforms, profile):
    try:
        threshold = float(os.getenv("TRACE_EMBEDDINGS_MIN") or SEMANTIC_MIN)
        limit = int(os.getenv("TRACE_RETRIEVAL_LIMIT", 3))
    except ValueError:
        threshold, limit = SEMANTIC_MIN, 3
    enabled = os.getenv("TRACE_EMBEDDINGS_ENABLED", "").lower() == "true"
    return suggest(field, platforms, profile, enabled=enabled, limit=limit,
                   threshold=threshold if 0 <= threshold <= 1 else SEMANTIC_MIN)


if __name__ == "__main__":
    provision()
