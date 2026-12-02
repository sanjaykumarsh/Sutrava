"""Guard service: prompt-injection scoring and PII redaction, running locally.

    POST /injection   {"texts": [...]}                    -> {"scores": [0..1, ...]}
    POST /rerank      {"query": "...", "passages": [...]}  -> {"scores": [0..1, ...]}   (relevance)
    POST /redact      {"texts": [...], "entities": [...]}  -> {"texts": [...], "found": [{"type": n}, ...]}
    GET  /health

Injection: ProtectAI deberta-v3-base-prompt-injection-v2 (Apache-2.0) in ONNX Runtime, no PyTorch.
Long texts are scored in overlapping 512-token windows; a text's score is its highest window.
PII: Microsoft Presidio with the small English spaCy model; pattern recognisers (phone, email, card,
bank, IP ...) don't need the language model, PERSON / LOCATION do.
Rerank: a cross-encoder (default BAAI bge-reranker-v2-m3, multilingual, Apache-2.0; INT8 ONNX build)
reads the question and each passage together and scores relevance. It loads in the background, so
/injection and /redact are ready first; /rerank answers 503 until it has loaded.
The models are downloaded into the /models volume on first start.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("guard")

MODEL_REPO = os.environ.get("INJECTION_MODEL", "protectai/deberta-v3-base-prompt-injection-v2")
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/models")) / MODEL_REPO.replace("/", "--")
MAX_TOKENS, STRIDE = 512, 384
DEFAULT_PII = ["PHONE_NUMBER", "EMAIL_ADDRESS", "CREDIT_CARD", "IBAN_CODE", "US_BANK_NUMBER", "US_SSN",
               "US_ITIN", "US_PASSPORT", "US_DRIVER_LICENSE", "IP_ADDRESS", "CRYPTO", "MEDICAL_LICENSE"]

RERANK_REPO = os.environ.get("RERANK_MODEL", "onnx-community/bge-reranker-v2-m3-ONNX")
RERANK_FILE = os.environ.get("RERANK_FILE", "onnx/model_int8.onnx")
RERANK_DIR = Path(os.environ.get("MODEL_DIR", "/models")) / RERANK_REPO.replace("/", "--")
RERANK_MAX_TOKENS = int(os.environ.get("RERANK_MAX_TOKENS", "512"))
RERANK_BATCH = int(os.environ.get("RERANK_BATCH", "8"))
# change 0046: the reranker can run on an NVIDIA GPU (docker-compose.gpu.yml builds the guard with onnxruntime-gpu
# and sets RERANK_DEVICE=cuda and the fp16 model). Anything else, or CUDA not working, means the CPU.
RERANK_DEVICE = os.environ.get("RERANK_DEVICE", "cpu").strip().lower()
# windows per long passage (change 0038): the first starts it, the last ends it. 2 measured best on the eval set
# (4 cost twice the reranking time and lost a passage that 2 kept first).
RERANK_MAX_WINDOWS = max(1, int(os.environ.get("RERANK_MAX_WINDOWS", "2")))

# Answer checking (change 0009): does a source passage support a sentence of the answer? A multilingual
# natural-language-inference model (mDeBERTa-v3 XNLI, MIT), INT8 ONNX, CPU only, so confidential text stays here.
NLI_REPO = os.environ.get("NLI_MODEL", "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
NLI_FILE = os.environ.get("NLI_FILE", "onnx/model_int8.onnx")
NLI_DIR = Path(os.environ.get("MODEL_DIR", "/models")) / NLI_REPO.replace("/", "--")
NLI_MAX_TOKENS = int(os.environ.get("NLI_MAX_TOKENS", "384"))
NLI_BATCH = 8

# Supply chain (change 0018, OWASP LLM03): every model is pinned to the Hugging Face commit it was tested with.
# A download fetches exactly that commit, and a cached copy from another commit is replaced, so a change
# upstream can't silently swap the model. To move to a newer commit, test it and change the pin here (or the
# matching *_REVISION setting).
MODEL_REVISION = os.environ.get("INJECTION_MODEL_REVISION", "90c9989b1a342275dd0d1a95aad283c04e075671")
RERANK_REVISION = os.environ.get("RERANK_MODEL_REVISION", "6f5ff65298512715a1e669753bc754d2bc8f367b")
NLI_REVISION = os.environ.get("NLI_MODEL_REVISION", "0864ced79bf1ef851bfaf9dd9de0aa54d735d9d0")

state: dict = {}


def cached_revision(local_dir: Path) -> str | None:
    """The commit the files in local_dir were downloaded from (huggingface_hub writes it next to each file)."""
    meta = local_dir / ".cache" / "huggingface" / "download" / "config.json.metadata"
    try:
        return meta.read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        return None


def fetch_pinned(repo: str, local_dir: Path, revision: str, patterns: list[str], needed: Path) -> None:
    """Make local_dir hold repo at exactly this commit."""
    from huggingface_hub import snapshot_download
    have = cached_revision(local_dir)
    if needed.exists() and have == revision:
        return
    log.info("downloading %s at %s (%s)", repo, revision[:12],
             "first start" if not needed.exists() else f"cached copy is from {(have or 'an unknown commit')[:12]}")
    snapshot_download(repo, revision=revision, local_dir=local_dir, allow_patterns=patterns)
    if cached_revision(local_dir) != revision:
        raise RuntimeError(f"{repo}: downloaded files are not from the pinned commit {revision}")


def load_injection_model():
    import onnxruntime as ort
    ort.disable_telemetry_events()          # onnxruntime 1.32 reports usage to Microsoft (1DS); never (change 0046)
    from tokenizers import Tokenizer
    fetch_pinned(MODEL_REPO, MODEL_DIR, MODEL_REVISION, ["onnx/*", "config.json"], MODEL_DIR / "onnx" / "model.onnx")
    tok = Tokenizer.from_file(str(MODEL_DIR / "onnx" / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    sess = ort.InferenceSession(str(MODEL_DIR / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"])
    import json
    labels = json.loads((MODEL_DIR / "onnx" / "config.json").read_text()).get("id2label", {"0": "SAFE", "1": "INJECTION"})
    injection_index = next(int(i) for i, name in labels.items() if "INJECT" in name.upper())
    return tok, sess, injection_index


def load_presidio():
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_anonymizer import AnonymizerEngine
    nlp = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy",
                                               "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]})
    return AnalyzerEngine(nlp_engine=nlp.create_engine(), supported_languages=["en"]), AnonymizerEngine()


def load_reranker():
    import onnxruntime as ort
    ort.disable_telemetry_events()          # onnxruntime 1.32 reports usage to Microsoft (1DS); never (change 0046)
    from tokenizers import Tokenizer
    fetch_pinned(RERANK_REPO, RERANK_DIR, RERANK_REVISION,
                 [RERANK_FILE, RERANK_FILE + "_data", "tokenizer.json", "config.json"], RERANK_DIR / RERANK_FILE)
    tok = Tokenizer.from_file(str(RERANK_DIR / "tokenizer.json"))
    tok.enable_truncation(RERANK_MAX_TOKENS, strategy="only_second")
    tok.enable_padding()
    full = Tokenizer.from_file(str(RERANK_DIR / "tokenizer.json"))     # counts tokens to cut windows (change 0038)
    full.no_truncation()
    full.no_padding()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("RERANK_THREADS", "0"))   # 0 = all cores
    sess = None
    if RERANK_DEVICE in ("cuda", "gpu"):
        try:
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()          # CUDA and cuDNN from the nvidia-* pip packages (onnxruntime-gpu[cuda,cudnn])
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("this onnxruntime has no CUDA provider")
            sess = ort.InferenceSession(str(RERANK_DIR / RERANK_FILE), opts, providers=[
                ("CUDAExecutionProvider", {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"}),
                "CPUExecutionProvider"])
            if sess.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("the CUDA provider did not start")
        except Exception as exc:            # no GPU, no driver, out of GPU memory: rerank on the CPU instead
            log.warning("reranker on the CPU: GPU not usable (%s)", str(exc)[:200])
            state["rr_device_note"] = f"GPU not usable: {str(exc)[:160]}"
            sess = None
    if sess is None:
        sess = ort.InferenceSession(str(RERANK_DIR / RERANK_FILE), opts, providers=["CPUExecutionProvider"])
    state["rr_device"] = "gpu" if sess.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
    return tok, sess, full


def _load_reranker_in_background():
    try:
        state["rr_tok"], state["rr_sess"], state["rr_full"] = load_reranker()
        log.info("reranker ready: %s (%s)", RERANK_REPO, RERANK_FILE)
    except Exception as exc:          # the guard keeps working without it; search falls back to fusion order
        state["rr_error"] = f"{type(exc).__name__}: {exc}"[:300]
        log.exception("reranker failed to load")


def load_nli():
    import onnxruntime as ort
    ort.disable_telemetry_events()          # onnxruntime 1.32 reports usage to Microsoft (1DS); never (change 0046)
    from tokenizers import Tokenizer
    fetch_pinned(NLI_REPO, NLI_DIR, NLI_REVISION, [NLI_FILE, "tokenizer.json", "config.json"], NLI_DIR / NLI_FILE)
    tok = Tokenizer.from_file(str(NLI_DIR / "tokenizer.json"))
    tok.enable_truncation(NLI_MAX_TOKENS, strategy="only_first")     # trim the passage, never the sentence
    tok.enable_padding()
    import json
    labels = {int(k): v.lower() for k, v in json.loads((NLI_DIR / "config.json").read_text())["id2label"].items()}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("NLI_THREADS", "0"))
    sess = ort.InferenceSession(str(NLI_DIR / NLI_FILE), opts, providers=["CPUExecutionProvider"])
    return tok, sess, labels


def _load_nli_in_background():
    try:
        state["nli_tok"], state["nli_sess"], state["nli_labels"] = load_nli()
        log.info("answer checker ready: %s (%s)", NLI_REPO, NLI_FILE)
    except Exception as exc:          # answers are then shown unchecked
        state["nli_error"] = f"{type(exc).__name__}: {exc}"[:300]
        log.exception("answer checker failed to load")


@asynccontextmanager
async def lifespan(app: FastAPI):
    import threading
    state["tok"], state["sess"], state["inj"] = load_injection_model()
    state["analyzer"], state["anonymizer"] = load_presidio()
    if os.environ.get("RERANK_ENABLED", "true").lower() not in ("0", "false", "no"):
        threading.Thread(target=_load_reranker_in_background, daemon=True, name="reranker-load").start()
    if os.environ.get("ANSWER_CHECK_ENABLED", "true").lower() not in ("0", "false", "no"):
        threading.Thread(target=_load_nli_in_background, daemon=True, name="nli-load").start()
    log.info("guard ready: %s + presidio", MODEL_REPO)
    yield


app = FastAPI(title="Guard", lifespan=lifespan)


class Texts(BaseModel):
    texts: list[str] = Field(max_length=256)


class RedactRequest(Texts):
    entities: list[str] | None = None
    score_threshold: float = 0.4


def _windows(ids: list[int]) -> list[list[int]]:
    """512-token windows (with CLS/SEP kept) overlapping by 128 tokens."""
    cls, sep, body = ids[0], ids[-1], ids[1:-1]
    room = MAX_TOKENS - 2
    if len(body) <= room:
        return [ids]
    return [[cls, *body[i:i + room], sep] for i in range(0, max(len(body) - room, 0) + STRIDE, STRIDE)
            if body[i:i + room]]


def injection_scores(texts: list[str]) -> list[float]:
    tok, sess, idx = state["tok"], state["sess"], state["inj"]
    input_names = {i.name for i in sess.get_inputs()}
    scores = []
    for text in texts:
        enc = tok.encode(text or "")
        best = 0.0
        for window in _windows(enc.ids):
            feed = {"input_ids": np.array([window], dtype=np.int64),
                    "attention_mask": np.ones((1, len(window)), dtype=np.int64)}
            if "token_type_ids" in input_names:
                feed["token_type_ids"] = np.zeros((1, len(window)), dtype=np.int64)
            logits = sess.run(None, {k: v for k, v in feed.items() if k in input_names})[0][0]
            exp = np.exp(logits - logits.max())
            best = max(best, float(exp[idx] / exp.sum()))
        scores.append(round(best, 4))
    return scores


@app.get("/health")
def health():
    rerank = "ready" if "rr_sess" in state else ("failed" if "rr_error" in state else "loading")
    nli = "ready" if "nli_sess" in state else ("failed" if "nli_error" in state else "loading")
    return {"status": "ok" if "sess" in state else "loading", "model": MODEL_REPO,
            "rerank": rerank, "rerank_model": RERANK_REPO, "rerank_error": state.get("rr_error"),
            "rerank_file": RERANK_FILE, "rerank_device": state.get("rr_device"),
            "rerank_device_note": state.get("rr_device_note"),
            "nli": nli, "nli_model": NLI_REPO, "nli_error": state.get("nli_error"),
            "revisions": {MODEL_REPO: cached_revision(MODEL_DIR), RERANK_REPO: cached_revision(RERANK_DIR),
                          NLI_REPO: cached_revision(NLI_DIR)},
            "pinned": {MODEL_REPO: MODEL_REVISION, RERANK_REPO: RERANK_REVISION, NLI_REPO: NLI_REVISION}}


class RerankRequest(BaseModel):
    query: str = Field(max_length=4000)
    passages: list[str] = Field(max_length=100)
    # change 0038: a heading per passage (document title, section path), kept in front of every window
    prefixes: list[str] | None = Field(default=None, max_length=100)


def rerank_windows(query: str, passage: str, prefix: str = "") -> list[str]:
    """The texts one passage is scored as (change 0038). A passage that fits the token budget next to the query
    and its heading is one text. A longer one is cut into overlapping windows of its body, each after the
    heading, so a fact at the end of a long section is read too (the budget truncated it before)."""
    head = f"{prefix}\n" if prefix else ""
    full = state["rr_full"]
    # query with its <s> </s>, the pair's other two separators, the heading, and a little slack where the
    # heading and window meet (tokenised together they can differ by a token)
    used = len(full.encode(query).ids) + 2 + len(full.encode(head, add_special_tokens=False).ids) + 4
    room = RERANK_MAX_TOKENS - used
    body = full.encode(passage or "", add_special_tokens=False)
    if room < 64 or len(body.ids) <= room or RERANK_MAX_WINDOWS == 1:
        return [head + (passage or "")]
    stride = room - room // 4                       # windows overlap by a quarter
    starts = list(range(0, len(body.ids) - room, stride)) + [len(body.ids) - room]
    starts = starts[:RERANK_MAX_WINDOWS - 1] + [starts[-1]] if len(starts) > RERANK_MAX_WINDOWS else starts
    offs = body.offsets
    return [head + passage[offs[s][0]:offs[min(s + room, len(offs)) - 1][1]] for s in starts]


def rerank_scores(query: str, passages: list[str], prefixes: list[str] | None = None) -> list[float]:
    tok, sess = state["rr_tok"], state["rr_sess"]
    names = {i.name for i in sess.get_inputs()}
    texts, owner = [], []
    for n, p in enumerate(passages):
        if prefixes is None:
            wins = [p or ""]                         # the caller sent whole texts: truncated as before
        else:
            wins = rerank_windows(query, p or "", prefixes[n] if n < len(prefixes) else "")
        texts += wins
        owner += [n] * len(wins)
    raw: list[float] = []
    for i in range(0, len(texts), RERANK_BATCH):
        enc = tok.encode_batch([(query, t) for t in texts[i:i + RERANK_BATCH]])
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        logits = sess.run(None, {k: v for k, v in feed.items() if k in names})[0].reshape(len(enc), -1)[:, -1]
        raw += [float(1 / (1 + np.exp(-x))) for x in logits.astype(np.float64)]   # fp16 logits on the GPU
    scores = [0.0] * len(passages)
    for n, s in zip(owner, raw):
        scores[n] = max(scores[n], s)
    return [round(s, 4) for s in scores]


@app.post("/rerank")
def rerank(req: RerankRequest):
    if "rr_sess" not in state:
        raise HTTPException(503, state.get("rr_error") or "reranker is still loading")
    return {"scores": rerank_scores(req.query, req.passages, req.prefixes), "model": RERANK_REPO}


class NliPair(BaseModel):
    premise: str = Field(max_length=20000)
    hypothesis: str = Field(max_length=2000)


class NliRequest(BaseModel):
    pairs: list[NliPair] = Field(max_length=200)


def nli_scores(pairs: list[tuple[str, str]]) -> list[dict]:
    """Probabilities that each premise entails, is neutral to, or contradicts its hypothesis."""
    tok, sess, labels = state["nli_tok"], state["nli_sess"], state["nli_labels"]
    names = {i.name for i in sess.get_inputs()}
    out: list[dict] = []
    for i in range(0, len(pairs), NLI_BATCH):
        enc = tok.encode_batch([(p or "", h or "") for p, h in pairs[i:i + NLI_BATCH]])
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        logits = sess.run(None, {k: v for k, v in feed.items() if k in names})[0]
        for row in logits:
            e = np.exp(row - row.max())
            probs = e / e.sum()
            out.append({labels[j]: round(float(probs[j]), 4) for j in range(len(probs))})
    return out


@app.post("/nli")
def nli(req: NliRequest):
    if "nli_sess" not in state:
        raise HTTPException(503, state.get("nli_error") or "the answer checker is still loading")
    return {"scores": nli_scores([(p.premise, p.hypothesis) for p in req.pairs]), "model": NLI_REPO}


@app.post("/injection")
def injection(req: Texts):
    return {"scores": injection_scores(req.texts), "model": MODEL_REPO}


@app.post("/redact")
def redact(req: RedactRequest):
    from presidio_anonymizer.entities import OperatorConfig
    entities = req.entities or DEFAULT_PII
    analyzer, anonymizer = state["analyzer"], state["anonymizer"]
    out, found = [], []
    for text in req.texts:
        if not text:
            out.append(text)
            found.append({})
            continue
        if len(text) > 200_000:
            raise HTTPException(413, "text too long")
        results = analyzer.analyze(text=text, language="en", entities=entities, score_threshold=req.score_threshold)
        counts: dict = {}
        for r in results:
            counts[r.entity_type] = counts.get(r.entity_type, 0) + 1
        redacted = anonymizer.anonymize(
            text=text, analyzer_results=results,
            operators={"DEFAULT": OperatorConfig("replace", {"new_value": "<redacted>"})}).text if results else text
        out.append(redacted)
        found.append(counts)
    return {"texts": out, "found": found}
