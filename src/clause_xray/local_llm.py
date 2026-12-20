"""Second labeller: Gemma 3 12B (4-bit) on a free Colab GPU, as an alternative to the Gemini API.

Where this fits: step 2 ("Label") of ``docs/new-topics-plan.md``. ``clause_xray.labeller`` selects
the clauses and tags the keyword candidates locally; normally the LLM step then runs against the
Gemini API (``clause-xray label``). This module moves only that LLM step to notebook 07 on Colab:

1. **Export** (local, no model, no API; ``clause-xray label-export``): the selection with the exact
   input text and its ``input_hash``, plus the prompt spec (instructions, topics, schema,
   fingerprint) as JSON, into a folder the user names (their Drive folder). Never into the repo.
2. **Label** (notebook 07, Colab T4): Gemma reads the export, gets the SAME prompt (built by
   ``labeller.prompt_parts``, folded into one user turn), answers in the SAME JSON schema under a
   grammar, and the answers go to an answers CSV in the SAME format as Gemini's
   (``labeller.result_columns``), named ``labels_llm_<prompt fingerprint>_<model tag>.csv``.
   The resumable loop is the Gemini one (``gemini.run_resumable``): saved answers are reused while
   their ``input_hash`` matches, so a disconnected Colab session continues where it stopped.
3. **Combine** (local): ``clause-xray label-combine --model-tag gemma-3-12b`` (or ``--answers``)
   runs the unchanged ``labeller.combine``; the keyword-vs-LLM ``source`` works as with Gemini.

Why Gemma: no API rate or daily limits, open weights with a pinned revision (reproducible), and a
second, independent labeller to compare with Gemini on the same prompt. Its labels are model
labels, not gold, exactly like Gemini's.

Inference stack (reasons and sources in notebook 07): llama.cpp through ``llama-cpp-python`` with
Google's official quantisation-aware-trained Q4_0 GGUF. Gemma 3 is numerically unstable in plain
float16 and the T4 has no bfloat16, which rules out the usual vLLM / transformers fp16 paths;
llama.cpp runs the 4-bit weights with integer kernels and float32 accumulation, supports a JSON
schema grammar, and reuses the KV cache of the shared prompt prefix between clauses.

Everything that needs ``llama_cpp`` imports it inside the function, so this module (and its
tests) work without it. Data: only public clause texts of the collected shops go to Colab.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from clause_xray import labeller
from clause_xray.data import REPO_ROOT
from clause_xray.gemini import current_rows, input_hash, read_results, run_resumable

log = logging.getLogger(__name__)

# --- model and settings ---------------------------------------------------------------------------

TAG = "gemma-3-12b"  # model tag in the answers file name; --model-tag of label-combine
# Google's own 4-bit build of Gemma 3 12B instruction-tuned: quantisation-aware trained (QAT), so
# Q4_0 loses much less quality than quantising the bf16 weights after training. Gated: accept the
# licence on the model page first. Checked 2026-12-20 on the repo's file list: one 8.07 GB GGUF
# (the 854 MB ``mmproj`` file is the image encoder, not needed for text).
REPO_ID = "google/gemma-3-12b-it-qat-q4_0-gguf"
FILENAME = "gemma-3-12b-it-q4_0.gguf"
QUANTISATION = "Q4_0 GGUF, quantisation-aware trained (Google)"
LLAMA_CPP_PYTHON = "0.3.37"  # newest version with prebuilt CUDA wheels on 2026-12-20
SEED = 20261220
# Greedy decoding: temperature 0 picks the most likely token, so the same prompt gives the same
# answer (the seed is recorded but does not matter for greedy). No repetition penalty: it would
# push the model away from repeating clause words in its reason, and the grammar prevents loops.
# max_tokens: a reason of at most REASON_MAX_CHARS characters plus two enums fits well under it.
DECODING = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
            "max_tokens": 192, "seed": SEED}
# Context window. The prompt is ~2,200 tokens, clauses are mostly a few hundred; 6,144 leaves room
# for long clauses. KV cache in f16 with the full (non-sliding) cache: 2 (K and V) x 48 layers x
# 8 KV heads x 256 head dim x 2 bytes = 384 KiB per token, so ~2.3 GiB at 6,144 tokens (layer
# numbers from the Gemma 3 12B config). Plus the 8.07 GB weights: ~10.5 GB of the T4's 15 GB.
N_CTX = 6144
REASON_MAX_CHARS = 300  # parse_answer cuts the reason at 300 characters anyway
# Second try after an unusable answer. Greedy decoding would repeat the same answer for the same
# prompt, so the re-ask adds this note (after the clause, so the cached prompt prefix still fits).
REASK_NOTE = ("Your previous answer could not be used. Answer with the JSON object only: "
              "reason (at most 25 words), topic, confidence.")

SELECTION_FILE = "selection_{set}.csv"
SPEC_FILE = "prompt_spec.json"
EXPORT_COLUMNS = ["id", "site", "split", "group", "keyword", "input_text", "input_hash"]
# Folders inside the repo that git ignores (see .gitignore): the only places in the repo an export
# may go. The export holds collected AGB texts, which must never be committed.
IGNORED_DATA_DIRS = ("data/merged", "data/collected", "data/raw", "data/processed")


# --- prompt ---------------------------------------------------------------------------------------


def gemma_prompt(text: str, reask: bool = False) -> str:
    """The full Gemma 3 prompt for one clause, in its chat format.

    Gemma 3 has no system role: instructions and clause go into the first user turn
    (``labeller.single_turn_prompt``, the same text Gemini gets as system prompt + user turn).
    Instructions come first, so every clause shares the same ~2,200-token prefix and llama.cpp
    reuses its KV cache instead of reading it again. No ``<bos>`` here: llama-cpp-python adds it
    when it tokenizes, and a second one would degrade the answers."""
    user = labeller.single_turn_prompt(text)
    if reask:
        user = f"{user}\n\n{REASK_NOTE}"
    return f"<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n"


def local_schema() -> dict:
    """The labeller's answer schema with a length cap on the reason. The grammar enforces it, so
    a model that starts quoting the clause cannot run on until ``max_tokens`` cuts the JSON."""
    schema = copy.deepcopy(labeller.response_schema())
    schema["properties"]["reason"]["maxLength"] = REASON_MAX_CHARS
    return schema


def local_spec(repo_id: str = REPO_ID, filename: str = FILENAME, decoding: dict | None = None) -> str:
    """Fingerprint of everything that decides a local answer: prompt, chat format, re-ask note,
    model file, schema and decoding. Written to the ``spec`` column of every answer; a file whose
    rows carry another spec is not appended to (``check_file_spec``)."""
    blob = json.dumps({
        "prompt": labeller.prompt_fingerprint(), "template": gemma_prompt("{clause}"), "reask": REASK_NOTE,
        "model": repo_id, "file": filename, "schema": local_schema(), "decoding": decoding or DECODING,
    }, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:10]


def answers_path(out_dir: Path, tag: str = TAG) -> Path:
    """``labels_llm_<prompt fingerprint>_<tag>.csv``: one file per prompt and local model. The
    prompt fingerprint is model-independent, so a Gemini file and a Gemma file for the same prompt
    can be found and compared."""
    return Path(out_dir) / f"labels_llm_{labeller.prompt_fingerprint()}_{tag}.csv"


# --- export for Colab (local) ---------------------------------------------------------------------


def prompt_spec(which: str, n: int) -> dict:
    """The prompt as data, for the export: Colab checks it against the code it imports."""
    instructions, user = labeller.prompt_parts("{clause}")
    return {
        "prompt_fingerprint": labeller.prompt_fingerprint(),
        "system_instruction": instructions,
        "user_template": user,
        "single_turn_template": labeller.single_turn_prompt("{clause}"),
        "topics": list(labeller.TOPICS),
        "topic_descriptions": labeller.topic_descriptions(),
        "confidence": list(labeller.CONFIDENCE),
        "schema": labeller.response_schema(),
        "gemini_model": labeller.MODEL,
        "gemini_answers_file": labeller.answers_path(Path("."), labeller.MODEL).name,
        "set": which,
        "clauses": n,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def check_export_dir(out_dir: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Refuse an export folder inside the repo, except the gitignored data folders: the export
    holds collected AGB texts, which are never committed."""
    out = Path(out_dir).resolve()
    root = Path(repo_root).resolve()
    if out == root or root in out.parents:
        rel = out.relative_to(root).as_posix()
        if not any(rel == d or rel.startswith(d + "/") for d in IGNORED_DATA_DIRS):
            raise ValueError(f"{out} is inside the repo: the export holds collected AGB texts and must not be "
                             f"committed. Use your Drive folder (e.g. .../clause-x-ray/labels-in) or one of {IGNORED_DATA_DIRS}")
    return out


def export_selection(sel: pd.DataFrame, out_dir: Path, which: str, gemini_answers: Path | None = None,
                     repo_root: Path = REPO_ROOT) -> dict[str, Path]:
    """Write the selection (``EXPORT_COLUMNS``) and the prompt spec to ``out_dir`` for notebook 07.

    ``gemini_answers``: an existing Gemini answers file to copy along, so the notebook can compare
    the two labellers (it holds the reasons, which can quote the clauses; the folder is the user's
    own Drive). Logs counts and file names only, never text."""
    out = check_export_dir(out_dir, repo_root)
    out.mkdir(parents=True, exist_ok=True)
    frame = sel.assign(input_hash=sel["input_text"].map(input_hash))[EXPORT_COLUMNS]
    paths = {"selection": out / SELECTION_FILE.format(set=which), "spec": out / SPEC_FILE}
    # "\n" line ends: the text must come back byte for byte, or its hash no longer matches.
    frame.to_csv(paths["selection"], index=False, lineterminator="\n", encoding="utf-8")
    paths["spec"].write_text(json.dumps(prompt_spec(which, len(frame)), indent=2, ensure_ascii=False), encoding="utf-8")
    if gemini_answers is not None:
        if Path(gemini_answers).exists():
            paths["gemini"] = out / Path(gemini_answers).name
            shutil.copy2(gemini_answers, paths["gemini"])
        else:
            log.warning("no Gemini answers at %s: nothing to compare with in notebook 07 yet", gemini_answers)
    log.info("Exported %d clauses from %d shops (set %s; %s) and the prompt spec (fingerprint %s) to %s",
             len(frame), frame["site"].nunique(), which,
             ", ".join(f"{k} {v}" for k, v in frame.groupby("split").size().items()),
             labeller.prompt_fingerprint(), out)
    return paths


# --- reading the export (Colab) -------------------------------------------------------------------


def read_export(in_dir: Path, which: str = "all") -> tuple[pd.DataFrame, dict]:
    """The exported selection and prompt spec, checked against the code that runs now.

    Raises ValueError when the prompt of the imported ``labeller`` differs from the exported one
    (the code on Drive and the export are from different versions), or when a text no longer
    matches its hash (the file was changed on the way)."""
    in_dir = Path(in_dir)
    sel = pd.read_csv(in_dir / SELECTION_FILE.format(set=which), dtype={"id": str, "input_hash": str},
                      keep_default_na=False, na_values={"keyword": [""]})
    spec = json.loads((in_dir / SPEC_FILE).read_text(encoding="utf-8"))
    if spec["prompt_fingerprint"] != labeller.prompt_fingerprint():
        raise ValueError(f"prompt of the export ({spec['prompt_fingerprint']}) differs from the code's "
                         f"({labeller.prompt_fingerprint()}): run scripts/sync_to_drive.py and clause-xray "
                         "label-export again from the same commit")
    bad = sel["input_text"].map(input_hash) != sel["input_hash"]
    if bad.any():
        raise ValueError(f"{int(bad.sum())} exported texts no longer match their hash (ids "
                         f"{', '.join(sel.loc[bad, 'id'].head(5))}): export again")
    sel["keyword"] = sel["keyword"].astype(object).where(sel["keyword"].notna(), None)
    return sel, spec


# --- one clause -----------------------------------------------------------------------------------


@dataclass
class Generation:
    """One model answer: the raw text and token counts (``finish`` is "stop" or "length")."""

    text: str
    tokens_in: int
    tokens_out: int
    finish: str | None = None


Generate = Callable[[str, int], Generation]  # (prompt, max_tokens) -> Generation


def _is_context_overflow(exc: Exception) -> bool:
    """llama-cpp-python raises ValueError("Requested tokens (...) exceed context window of ...")."""
    return isinstance(exc, ValueError) and bool(re.search(r"context window|exceed", str(exc), re.IGNORECASE))


def ask_local(generate: Generate, text: str, max_tokens: int | None = None) -> dict:
    """Label one clause; returns the same dict as ``labeller.label_one``: ``topic``,
    ``confidence``, ``reason``, ``tokens``, ``tokens_out``, or ``error``.

    An unusable answer (not JSON, a value outside the enums, cut off) is asked once more with
    ``REASK_NOTE`` and twice the token budget; if that fails too it becomes an error row, as in the
    Gemini path. Error messages and warnings carry lengths, never text. A clause too long for the
    context window is an error row, not a crash."""
    max_tokens = max_tokens or DECODING["max_tokens"]
    try:
        g = generate(gemma_prompt(text), max_tokens)
    except ValueError as exc:
        if not _is_context_overflow(exc):
            raise
        return {"error": f"too long for the context window ({len(text)} characters)", "tokens": 0, "tokens_out": 0}
    tin, tout = g.tokens_in, g.tokens_out
    out = labeller.parse_answer(g.text, quote=False)
    if "error" in out:
        log.warning("unusable answer (%s, finish %s): asking once more", out["error"], g.finish)
        try:
            g2 = generate(gemma_prompt(text, reask=True), 2 * max_tokens)
        except ValueError as exc:
            if not _is_context_overflow(exc):
                raise
            return {"error": f"{out['error']}; re-ask too long for the context window", "tokens": tin, "tokens_out": tout}
        tin, tout = tin + g2.tokens_in, tout + g2.tokens_out
        second = labeller.parse_answer(g2.text, quote=False)
        if "error" in second:
            return {"error": f"unusable answer twice: {second['error']} (finish {g2.finish})",
                    "tokens": tin, "tokens_out": tout}
        out = second
    return out | {"tokens": tin, "tokens_out": tout}


def llama_generate(llm, decoding: dict | None = None) -> Generate:
    """A ``Generate`` on a loaded ``llama_cpp.Llama``: greedy decoding under the JSON-schema
    grammar of ``local_schema`` (the topic can only be one of the 25 options)."""
    from llama_cpp import LlamaGrammar

    d = dict(decoding or DECODING)
    grammar = LlamaGrammar.from_json_schema(json.dumps(local_schema()))  # stateless, built once

    def generate(prompt: str, max_tokens: int) -> Generation:
        res = llm.create_completion(
            prompt, grammar=grammar, max_tokens=max_tokens, temperature=d["temperature"], top_k=d["top_k"],
            top_p=d["top_p"], min_p=d["min_p"], repeat_penalty=d["repeat_penalty"], seed=d["seed"],
        )
        choice, usage = res["choices"][0], res.get("usage") or {}
        return Generation(choice.get("text") or "", int(usage.get("prompt_tokens") or 0),
                          int(usage.get("completion_tokens") or 0), choice.get("finish_reason"))

    return generate


def load_llama(model_path: Path, n_ctx: int = N_CTX, seed: int = SEED):
    """Load the GGUF fully onto the GPU (``n_gpu_layers=-1``).

    ``swa_full=True``: Gemma 3 uses a 1,024-token sliding window in 5 of 6 layers, and llama.cpp
    can then keep only that window in the cache. To reuse the cached prompt prefix for the next
    clause, the cache must be cut back to the end of the prefix, which a sliding-window cache
    cannot always do (llama-cpp-python then reads the whole prompt again). The full cache costs
    ~2.3 GiB at ``N_CTX`` and keeps the reuse working."""
    from llama_cpp import Llama

    return Llama(model_path=str(model_path), n_gpu_layers=-1, n_ctx=n_ctx, n_batch=512, seed=seed,
                 swa_full=True, logits_all=False, verbose=False)


def gpu_offload_supported() -> bool:
    """True when the installed llama-cpp-python was built with GPU support (a CPU-only wheel would
    run, but ~100x slower)."""
    import llama_cpp

    check = getattr(llama_cpp, "llama_supports_gpu_offload", None)
    return bool(check()) if check else False


def cuda_wheel_index(version_text: str) -> str:
    """The llama-cpp-python wheel index for the CUDA on this machine, from ``nvcc --version``
    ("release 12.5") or ``nvidia-smi`` ("CUDA Version: 12.4"). Prebuilt CUDA wheels exist for
    cu121-cu125 and cu130 (checked 2026-12-20); a wheel must not need a newer CUDA than installed."""
    m = re.search(r"release (\d+)\.(\d+)", version_text) or re.search(r"CUDA Version:\s*(\d+)\.(\d+)", version_text)
    if not m:
        raise ValueError("no CUDA version found: is this a GPU runtime?")
    major, minor = int(m.group(1)), int(m.group(2))
    if major >= 13:
        tag = "cu130"
    elif major == 12 and minor >= 1:
        tag = f"cu12{min(minor, 5)}"
    else:
        raise ValueError(f"CUDA {major}.{minor} is older than the prebuilt wheels (12.1+)")
    return f"https://abetlen.github.io/llama-cpp-python/whl/{tag}"


# --- many clauses, resumable ----------------------------------------------------------------------


def check_file_spec(path: Path, spec: str) -> None:
    """Refuse to append to an answers file written with another prompt, model or decoding: its
    answers would mix with the new ones under one file name. Raises ValueError."""
    saved = read_results(Path(path), labeller.result_columns())
    if len(saved) and "spec" in saved.columns:
        other = saved.loc[saved["spec"].astype(str) != spec, "spec"]
        if len(other):
            raise ValueError(f"{Path(path).name} has {len(other)} answers with spec {sorted(set(other.astype(str)))}, "
                             f"this run is spec {spec}: move the old file away or restore the old settings")


def todo_ids(selection: pd.DataFrame, path: Path) -> list[str]:
    """Ids of ``selection`` without a saved answer for their current text (``input_hash``)."""
    ids = selection["id"].astype(str)
    saved = read_results(Path(path), labeller.result_columns())
    hashes = dict(zip(ids, selection["input_text"].map(input_hash)))
    done = set(saved.loc[current_rows(saved, hashes), "id"].astype(str)) if len(saved) else set()
    return [i for i in ids if i not in done]


def run_chunks(selection: pd.DataFrame, path: Path, generate: Generate, *, spec: str, model: str = REPO_ID,
               name: str = "all", limit: int | None = None, chunk: int = 25, retry_errors: bool = False,
               max_consecutive_errors: int = 5, clock=time.time) -> pd.DataFrame:
    """Label the clauses of ``selection`` still missing in ``path``, ``chunk`` at a time.

    Each chunk is one call of the Gemini path's ``gemini.run_resumable`` (same columns, same
    ``input_hash`` resume, same error rows, same stop after ``max_consecutive_errors`` failures in
    a row), with the rate limits switched off. Rows are flushed one by one; closing the file after
    every chunk makes Google Drive upload it, so a dropped Colab session loses at most one chunk's
    upload. ``limit`` caps the new clauses of this call (the pilot). Logs progress over all chunks.
    Returns the saved answers of ``selection``, in its order.
    """
    path = Path(path)
    check_file_spec(path, spec)

    def one_call(n: int | None, retry: bool) -> pd.DataFrame:
        return run_resumable(
            selection, path, labeller.result_columns(), ask=lambda gen, text: ask_local(gen, text),
            to_row=labeller._to_row, client_factory=lambda: generate, model=model, spec=spec, name=name,
            what="label", done_verb="labelled", tpm=10**12, rpm=10**9, rpd=None, limit=n,
            retry_errors=retry, log_every=max(n or 1, 1), max_consecutive_errors=max_consecutive_errors,
            sleep=lambda s: None,
        )

    todo = todo_ids(selection, path)
    if retry_errors:
        one_call(0, True)  # drops the saved error rows, so they count as to do
        todo = todo_ids(selection, path)
    goal = len(todo) if limit is None else min(limit, len(todo))
    start, done = clock(), 0
    while done < goal:
        step = min(chunk, goal - done)
        one_call(step, False)
        left = len(todo_ids(selection, path))
        new = len(todo) - left - done
        if new <= 0:
            log.warning("a chunk labelled nothing new; stopping (check the log above)")
            break
        done += new
        elapsed = clock() - start
        log.info("progress: %d/%d labelled in this run, %d of %d clauses still to do overall, %.1f s per clause, "
                 "~%.0f min left for this run", done, goal, left, len(selection), elapsed / done,
                 elapsed / done * (goal - done) / 60)
    return one_call(0, False)


# --- tables for the notebook ----------------------------------------------------------------------


def timing_table(n_new: int, seconds: float, n_left: int, n_total: int) -> pd.DataFrame:
    """Time of the pilot and the extrapolation to the rest and to the full selection."""
    per = seconds / n_new if n_new else float("nan")
    return pd.DataFrame({"Value": [
        n_new, round(seconds / 60, 1), round(per, 1), n_left, round(per * n_left / 60, 0), round(per * n_total / 60, 0),
    ]}, index=pd.Index([
        "Clauses labelled now", "Minutes", "Seconds per clause", "Clauses still to label",
        "Estimated minutes for the rest", f"Estimated minutes for all {n_total}",
    ], name="Pilot timing (estimate)"))


def answer_summary(answers: pd.DataFrame, selection: pd.DataFrame) -> pd.DataFrame:
    """Answers per split: labelled, errors, confidence shares, tokens."""
    df = selection[["id", "split"]].merge(answers, on="id", how="inner")
    ok = df[df["error"].isna()]
    rows = []
    for split, part in [*df.groupby("split"), ("all", df)]:
        good = ok[ok["split"] == split] if split != "all" else ok
        rows.append({"Split": split, "Answers": len(part), "Errors": int(part["error"].notna().sum()),
                     "High confidence (%)": 100 * (good["confidence"] == "high").mean() if len(good) else 0.0,
                     "Low confidence (%)": 100 * (good["confidence"] == "low").mean() if len(good) else 0.0,
                     "Input tokens per answer": part["tokens"].mean() if len(part) else 0.0,
                     "Output tokens per answer": part["tokens_out"].mean() if len(part) else 0.0})
    return pd.DataFrame(rows).set_index("Split")


def _valid(answers: pd.DataFrame) -> pd.DataFrame:
    if not len(answers):
        return answers
    return answers[answers["error"].isna() & answers["topic"].isin(labeller.TOPICS)]


def compare_answers(local: pd.DataFrame, gemini: pd.DataFrame, selection: pd.DataFrame,
                    names: tuple[str, str] = ("Gemma", "Gemini")) -> dict[str, pd.DataFrame]:
    """Agreement of two labellers on the clauses both answered (valid answers only).

    Returns ``per split`` (agreement on the topic and on the new-topic question), ``per topic``
    (counts per labeller, both, and agreement = both / either), ``confusion`` (topic pairs of the
    disagreements) and ``disagreements`` (ids, shops and labels only, never text or reasons)."""
    a, b = names
    both = (selection[["id", "site", "split"]]
            .merge(_valid(local)[["id", "topic", "confidence"]].rename(columns={"topic": a, "confidence": f"{a} confidence"}), on="id")
            .merge(_valid(gemini)[["id", "topic", "confidence"]].rename(columns={"topic": b, "confidence": f"{b} confidence"}), on="id"))
    both["same"] = both[a] == both[b]
    new = set(labeller.NEW_TOPICS)
    both["same new-topic decision"] = both[a].where(both[a].isin(new), "no") == both[b].where(both[b].isin(new), "no")

    rows = []
    for split, part in [*both.groupby("split"), ("all", both)]:
        rows.append({"Split": split, "Clauses (both answered)": len(part),
                     "Same topic (%)": 100 * part["same"].mean() if len(part) else float("nan"),
                     "Same new-topic decision (%)": 100 * part["same new-topic decision"].mean() if len(part) else float("nan")})
    per_split = pd.DataFrame(rows).set_index("Split")

    topics = sorted(set(both[a]) | set(both[b]), key=lambda t: (t not in new, t))
    per_topic = pd.DataFrame({
        a: [int((both[a] == t).sum()) for t in topics],
        b: [int((both[b] == t).sum()) for t in topics],
        "Both": [int(((both[a] == t) & (both[b] == t)).sum()) for t in topics],
    }, index=pd.Index(topics, name="Topic"))
    either = per_topic[a] + per_topic[b] - per_topic["Both"]
    per_topic["Agreement (%)"] = 100 * per_topic["Both"] / either.where(either > 0)

    dis = both[~both["same"]]
    confusion = (dis.groupby([b, a]).size().rename("Clauses").sort_values(ascending=False).to_frame()
                 if len(dis) else pd.DataFrame(columns=["Clauses"]))
    listing = dis[["id", "site", "split", b, f"{b} confidence", a, f"{a} confidence"]].rename(
        columns={"id": "Clause id", "site": "Shop", "split": "Split"}).sort_values([b, a, "Shop"]).reset_index(drop=True)
    return {"per split": per_split, "per topic": per_topic, "confusion": confusion, "disagreements": listing}


def run_info(**extra) -> dict:
    """What produced the answers, for the JSON written next to them and the notebook table."""
    return {"model": REPO_ID, "file": FILENAME, "quantisation": QUANTISATION, "tag": TAG,
            "llama_cpp_python": LLAMA_CPP_PYTHON, "decoding": DECODING, "n_ctx": N_CTX,
            "prompt_fingerprint": labeller.prompt_fingerprint(), "spec": local_spec(), **extra}
