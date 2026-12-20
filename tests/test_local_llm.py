"""Tests for the Gemma-on-Colab labeller (``clause_xray.local_llm``) and its CLI side: export,
shared prompt, re-ask, resume, answers-file compatibility with ``combine``. Offline: a fake
generator stands in for llama.cpp; no model, no network."""

import json

import pandas as pd
import pytest
from test_labeller import FakeClient, toy_clauses, toy_split

from clause_xray import labeller as L
from clause_xray import local_llm as LL
from clause_xray.gemini import input_hash

# --- shared prompt -------------------------------------------------------------------------------


def test_gemini_and_gemma_get_the_same_prompt():
    text = "Kündigungsfrist ein Monat.\nZweite Zeile."
    instructions, user = L.prompt_parts(text)
    # Gemini: the system prompt in the config, the user turn as contents.
    client = FakeClient()
    L.label_one(client, text)
    assert client.models.configs[0]["system_instruction"] == instructions
    assert client.models.calls[0] == user
    # Gemma: the same two parts, instructions first, in one user turn of its chat format.
    prompt = LL.gemma_prompt(text)
    assert prompt == f"<start_of_turn>user\n{instructions}\n\n{user}<end_of_turn>\n<start_of_turn>model\n"
    assert "<bos>" not in prompt  # llama-cpp-python adds BOS itself
    # The shared prefix (everything before the clause) is identical for every clause: the KV cache reuse.
    other = LL.gemma_prompt("Rauchen ist verboten.")
    prefix = prompt[: prompt.index("<clause>")]
    assert other.startswith(prefix) and len(prefix) > 1000


def test_reask_note_comes_after_the_clause():
    p = LL.gemma_prompt("x", reask=True)
    assert p.index(LL.REASK_NOTE) > p.index("</clause>")
    assert p.startswith(LL.gemma_prompt("x").split("<clause>")[0])


def test_prompt_fingerprint_is_model_independent_but_follows_the_prompt(monkeypatch):
    fp = L.prompt_fingerprint()
    assert L.spec_fingerprint("a") != L.spec_fingerprint("b")  # Gemini's spec includes the model
    assert LL.answers_path("x").name == f"labels_llm_{fp}_{LL.TAG}.csv"
    spec = LL.local_spec()
    monkeypatch.setitem(L.NEW_TOPIC_CRITERIA, "termination", "Something else.")
    assert L.prompt_fingerprint() != fp and LL.local_spec() != spec


def test_local_spec_follows_decoding():
    assert LL.local_spec(decoding={**LL.DECODING, "temperature": 0.5}) != LL.local_spec()


def test_local_schema_caps_the_reason_and_keeps_the_enums():
    s = LL.local_schema()
    assert s["properties"]["reason"]["maxLength"] == LL.REASON_MAX_CHARS
    assert s["properties"]["topic"]["enum"] == list(L.TOPICS)
    assert "maxLength" not in L.response_schema()["properties"]["reason"]  # Gemini's schema unchanged


# --- export --------------------------------------------------------------------------------------


def test_export_writes_selection_and_spec(tmp_path):
    sel = L.select_clauses(toy_clauses(), toy_split())
    paths = LL.export_selection(sel, tmp_path / "labels-in", "all", repo_root=tmp_path / "repo")
    exported = pd.read_csv(paths["selection"], dtype={"id": str})
    assert list(exported.columns) == LL.EXPORT_COLUMNS and len(exported) == len(sel)
    assert (exported["input_hash"] == sel["input_text"].map(input_hash)).all()
    spec = json.loads(paths["spec"].read_text(encoding="utf-8"))
    assert spec["prompt_fingerprint"] == L.prompt_fingerprint()
    assert spec["system_instruction"] == L.system_instruction()
    assert spec["topics"] == list(L.TOPICS) and spec["schema"] == L.response_schema()
    assert spec["clauses"] == len(sel) and spec["set"] == "all"


def test_export_round_trip_keeps_text_and_keywords(tmp_path):
    sel = L.select_clauses(toy_clauses(), toy_split())
    sel.loc[0, "input_text"] = 'Zeile 1\nZeile "2", mit Komma\r\nZeile 3'  # quotes, commas, line ends
    LL.export_selection(sel, tmp_path, "all", repo_root=tmp_path / "repo")
    back, spec = LL.read_export(tmp_path, "all")
    assert back["input_text"].tolist() == sel["input_text"].tolist()
    assert back["keyword"].tolist() == sel["keyword"].tolist()  # None stays None
    assert spec["clauses"] == len(sel)


def test_export_refuses_the_repo_but_allows_ignored_data_dirs(tmp_path):
    repo = tmp_path / "repo"
    sel = L.select_clauses(toy_clauses(), toy_split())
    for bad in (repo, repo / "notebooks", repo / "data" / "labels"):
        with pytest.raises(ValueError, match="inside the repo"):
            LL.export_selection(sel, bad, "all", repo_root=repo)
    assert not (repo / "data" / "labels").exists()
    LL.export_selection(sel, repo / "data" / "merged" / "export", "all", repo_root=repo)


def test_export_logs_counts_not_text(tmp_path, caplog):
    caplog.set_level("DEBUG")
    sel = L.select_clauses(toy_clauses(), toy_split())
    LL.export_selection(sel, tmp_path, "all", repo_root=tmp_path / "repo")
    assert "Exported 6 clauses" in caplog.text
    assert "MwSt" not in caplog.text and "Kündigungsfrist" not in caplog.text


def test_read_export_refuses_another_prompt(tmp_path, monkeypatch):
    sel = L.select_clauses(toy_clauses(), toy_split())
    LL.export_selection(sel, tmp_path, "all", repo_root=tmp_path / "repo")
    monkeypatch.setitem(L.NEW_TOPIC_CRITERIA, "termination", "Something else.")
    with pytest.raises(ValueError, match="differs from the code"):
        LL.read_export(tmp_path, "all")


def test_read_export_refuses_changed_text(tmp_path):
    sel = L.select_clauses(toy_clauses(), toy_split())
    paths = LL.export_selection(sel, tmp_path, "all", repo_root=tmp_path / "repo")
    df = pd.read_csv(paths["selection"], dtype=str)
    df.loc[0, "input_text"] += " geändert"
    df.to_csv(paths["selection"], index=False)
    with pytest.raises(ValueError, match="no longer match"):
        LL.read_export(tmp_path, "all")


def test_cli_export_writes_outside_the_repo_and_refuses_inside(tmp_path, monkeypatch):
    from clause_xray import cli

    merged, split = tmp_path / "clauses.csv", tmp_path / "split.csv"
    toy_clauses().drop(columns="input_text").to_csv(merged, index=False)
    toy_split().to_csv(split, index=False)
    common = ["--merged", str(merged), "--split-file", str(split), "--out", str(tmp_path)]
    dest = tmp_path / "drive" / "labels-in"
    assert cli.main(["--no-log-file", "-q", "label-export", *common, "--to", str(dest)]) == 0
    assert (dest / "selection_all.csv").exists() and (dest / LL.SPEC_FILE).exists()
    inside = L.REPO_ROOT / "notebooks" / "should-not-exist"
    assert cli.main(["--no-log-file", "-q", "label-export", *common, "--to", str(inside)]) == 2
    assert not inside.exists()


# --- one clause: parsing and re-ask --------------------------------------------------------------

GOOD = json.dumps({"reason": "notice period", "topic": "termination", "confidence": "high"})


class FakeGenerator:
    """Stands in for llama.cpp: returns the scripted answers in order, records prompts."""

    def __init__(self, *answers, finish="stop"):
        self.answers, self.prompts, self.max_tokens, self.finish = list(answers), [], [], finish

    def __call__(self, prompt, max_tokens):
        self.prompts.append(prompt)
        self.max_tokens.append(max_tokens)
        ans = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(ans, Exception):
            raise ans
        return LL.Generation(ans, 2200, 30, self.finish)


def test_ask_local_good_answer():
    gen = FakeGenerator(GOOD)
    out = LL.ask_local(gen, "Kündigungsfrist")
    assert out == {"topic": "termination", "confidence": "high", "reason": "notice period", "tokens": 2200, "tokens_out": 30}
    assert len(gen.prompts) == 1 and gen.max_tokens == [LL.DECODING["max_tokens"]]


def test_ask_local_reasks_once_with_the_note(caplog):
    secret = "GEHEIMER KLAUSELTEXT"
    gen = FakeGenerator('{"reason": "' + secret, GOOD, finish="length")
    out = LL.ask_local(gen, secret)
    assert out["topic"] == "termination" and out["tokens"] == 4400 and out["tokens_out"] == 60
    assert LL.REASK_NOTE not in gen.prompts[0] and LL.REASK_NOTE in gen.prompts[1]
    assert gen.max_tokens[1] == 2 * gen.max_tokens[0]
    assert secret not in caplog.text  # lengths only, never text


def test_ask_local_two_bad_answers_give_an_error_row_without_text():
    secret = "GEHEIMER KLAUSELTEXT"
    gen = FakeGenerator("kein json " + secret, json.dumps({"reason": secret, "topic": "cancellation", "confidence": "high"}))
    out = LL.ask_local(gen, secret)
    assert "error" in out and "topic" not in out and secret not in out["error"]
    assert "unusable answer twice" in out["error"] and out["tokens"] == 4400


def test_ask_local_too_long_clause_is_an_error_row():
    gen = FakeGenerator(ValueError("Requested tokens (7000) exceed context window of 6144"))
    out = LL.ask_local(gen, "x" * 30000)
    assert "context window" in out["error"] and "30000 characters" in out["error"]


def test_ask_local_other_errors_are_raised():
    with pytest.raises(RuntimeError):
        LL.ask_local(FakeGenerator(RuntimeError("CUDA error")), "x")


def test_parse_answer_without_quote_hides_the_answer():
    assert "secret" not in L.parse_answer("secret text", quote=False)["error"]
    assert "secret" not in L.parse_answer('{"topic": "secret", "confidence": "high"}', quote=False)["error"]
    assert "secret" in L.parse_answer("secret text")["error"]  # Gemini path unchanged


@pytest.mark.parametrize("text, index", [
    ("Cuda compilation tools, release 12.5, V12.5.82", "cu125"),
    ("| NVIDIA-SMI 550.54  Driver Version: 550.54  CUDA Version: 12.4 |", "cu124"),
    ("Cuda compilation tools, release 12.8", "cu125"),
    ("Cuda compilation tools, release 13.0", "cu130"),
])
def test_cuda_wheel_index(text, index):
    assert LL.cuda_wheel_index(text).endswith("/" + index)


def test_cuda_wheel_index_refuses_old_or_missing_cuda():
    with pytest.raises(ValueError):
        LL.cuda_wheel_index("release 11.8")
    with pytest.raises(ValueError):
        LL.cuda_wheel_index("no gpu")


# --- many clauses: resume, chunks, format --------------------------------------------------------


def keyword_generator():
    """Answers by keyword like the Gemini fake: kündig -> termination, verboten -> userObligations."""

    def generate(prompt, max_tokens):
        clause = prompt[prompt.index("<clause>"):].lower()
        topic = "termination" if "kündig" in clause else "userObligations" if "verboten" in clause else "payment"
        generate.calls += 1
        return LL.Generation(json.dumps({"reason": "r", "topic": topic, "confidence": "high"}), 2200, 20, "stop")

    generate.calls = 0
    return generate


def test_run_chunks_writes_the_gemini_format_and_resumes_by_hash(tmp_path):
    sel = L.select_clauses(toy_clauses(), toy_split())
    path = LL.answers_path(tmp_path)
    gen = keyword_generator()
    first = LL.run_chunks(sel, path, gen, spec=LL.local_spec(), limit=4, chunk=3)
    assert len(first) == 4 and gen.calls == 4
    assert list(pd.read_csv(path, nrows=0).columns) == L.result_columns()
    out = LL.run_chunks(sel, path, gen, spec=LL.local_spec(), chunk=3)
    assert gen.calls == len(sel) and list(out["id"]) == list(sel["id"])
    saved = pd.read_csv(path, dtype=str)
    assert (saved["model"] == LL.REPO_ID).all() and (saved["spec"] == LL.local_spec()).all()
    assert (saved["input_hash"] == sel["input_text"].map(input_hash).values).all()
    # A changed text is asked again, the others are not.
    sel2 = sel.copy()
    sel2.loc[0, "input_text"] += " (neu)"
    assert LL.todo_ids(sel2, path) == [sel2.loc[0, "id"]]
    LL.run_chunks(sel2, path, gen, spec=LL.local_spec())
    assert gen.calls == len(sel) + 1


def test_run_chunks_refuses_a_file_of_another_spec(tmp_path):
    sel = L.select_clauses(toy_clauses(), toy_split())
    path = LL.answers_path(tmp_path)
    LL.run_chunks(sel, path, keyword_generator(), spec="old", limit=1)
    with pytest.raises(ValueError, match="spec"):
        LL.run_chunks(sel, path, keyword_generator(), spec=LL.local_spec())


def test_run_chunks_error_rows_and_retry(tmp_path):
    sel = L.select_clauses(toy_clauses(), toy_split())
    path = LL.answers_path(tmp_path)
    out = LL.run_chunks(sel, path, FakeGenerator("nonsense"), spec=LL.local_spec(), limit=2, max_consecutive_errors=10)
    assert out["error"].notna().all() and len(out) == 2
    assert len(LL.todo_ids(sel, path)) == len(sel) - 2  # error rows count as answered ...
    out = LL.run_chunks(sel, path, keyword_generator(), spec=LL.local_spec(), retry_errors=True)
    assert out["error"].isna().all() and len(out) == len(sel)  # ... until --retry-errors


def test_many_failures_in_a_row_stop_the_run(tmp_path):
    sel = L.select_clauses(toy_clauses(), toy_split())
    with pytest.raises(RuntimeError, match="in a row"):
        LL.run_chunks(sel, LL.answers_path(tmp_path), FakeGenerator("nonsense"), spec=LL.local_spec(),
                      max_consecutive_errors=3)


def test_gemma_answers_combine_like_gemini_answers(tmp_path):
    """The same answers through both paths give the same labels, apart from model and spec."""
    sel = L.select_clauses(toy_clauses(), toy_split())
    gemma = LL.run_chunks(sel, LL.answers_path(tmp_path), keyword_generator(), spec=LL.local_spec())
    gemini = L.label_clauses(sel, tmp_path, client=FakeClient(), tpm=10**9, rpm=10**6)
    a = L.combine(sel, L.read_answers_file(LL.answers_path(tmp_path)))
    b = L.combine(sel, L.read_answers(tmp_path))
    cols = [c for c in L.LABEL_COLUMNS if c not in ("model", "spec")]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert set(a["model"]) == {LL.REPO_ID} and set(a["source"]) >= {"agree", "llm_test"}
    assert len(gemma) == len(gemini) == len(sel)


def test_combine_drops_stale_gemma_answers(tmp_path, caplog):
    sel = L.select_clauses(toy_clauses(), toy_split())
    LL.run_chunks(sel, LL.answers_path(tmp_path), keyword_generator(), spec=LL.local_spec())
    sel2 = sel.copy()
    sel2.loc[0, "input_text"] += " (neu)"
    labels = L.combine(sel2, L.read_answers_file(LL.answers_path(tmp_path)))
    assert sel2.loc[0, "id"] not in set(labels["id"]) and "older clause text" in caplog.text


def test_cli_label_combine_with_model_tag_and_answers(tmp_path):
    from clause_xray import cli

    merged, split = tmp_path / "clauses.csv", tmp_path / "split.csv"
    toy_clauses().drop(columns="input_text").to_csv(merged, index=False)
    toy_split().to_csv(split, index=False)
    sel = L.select_clauses(toy_clauses(), toy_split())
    LL.run_chunks(sel, LL.answers_path(tmp_path), keyword_generator(), spec=LL.local_spec())
    common = ["--merged", str(merged), "--split-file", str(split), "--out", str(tmp_path)]
    out1, out2 = tmp_path / "a.csv", tmp_path / "b.csv"
    assert cli.main(["--no-log-file", "-q", "label-combine", *common, "--model-tag", LL.TAG, "--labels-out", str(out1)]) == 0
    assert cli.main(["--no-log-file", "-q", "label-combine", *common, "--answers", str(LL.answers_path(tmp_path)),
                     "--labels-out", str(out2)]) == 0
    a, b = pd.read_csv(out1), pd.read_csv(out2)
    assert len(a) == len(sel) and a.equals(b) and set(a["model"]) == {LL.REPO_ID}
    assert "MwSt" not in out1.read_text(encoding="utf-8")
    # No Gemini answers there: a clear error, not an empty label file.
    assert cli.main(["--no-log-file", "-q", "label-combine", *common, "--labels-out", str(tmp_path / "c.csv")]) == 1


# --- tables --------------------------------------------------------------------------------------


def answers_frame(rows):
    return pd.DataFrame(rows, columns=["id", "topic", "confidence", "error"])


def test_compare_answers_tables_hold_ids_and_labels_only():
    sel = pd.DataFrame({"id": ["t1", "t2", "a1", "a2", "a3"], "site": ["joyn.de", "joyn.de", "a.de", "a.de", "a.de"],
                        "split": ["test", "test", "train", "train", "train"], "input_text": "GEHEIM"})
    gemma = answers_frame([("t1", "termination", "high", None), ("t2", "payment", "high", None),
                           ("a1", "userObligations", "medium", None), ("a2", None, None, "bad"), ("a3", "liability", "high", None)])
    gemini = answers_frame([("t1", "termination", "high", None), ("t2", "prices", "low", None),
                            ("a1", "termination", "high", None), ("a2", "payment", "high", None)])
    t = LL.compare_answers(gemma, gemini, sel)
    assert t["per split"].loc["all", "Clauses (both answered)"] == 3  # a2 failed, a3 has no Gemini answer
    assert t["per split"].loc["test", "Same topic (%)"] == 50
    assert t["per topic"].loc["termination", "Agreement (%)"] == 50
    assert list(t["per topic"].index[:2]) == ["termination", "userObligations"]  # new topics first
    assert t["confusion"]["Clauses"].sum() == 2
    assert set(t["disagreements"]["Clause id"]) == {"t2", "a1"}
    for table in t.values():
        assert "GEHEIM" not in table.to_string()


def test_timing_table_extrapolates():
    t = LL.timing_table(n_new=50, seconds=250, n_left=1092, n_total=1142)
    assert t.loc["Seconds per clause", "Value"] == 5
    assert t.loc["Estimated minutes for all 1142", "Value"] == round(5 * 1142 / 60)


def test_run_info_records_model_and_settings():
    info = LL.run_info(revision="abc")
    assert info["spec"] == LL.local_spec() and info["revision"] == "abc"
    assert info["model"] == LL.REPO_ID and info["decoding"]["temperature"] == 0.0
