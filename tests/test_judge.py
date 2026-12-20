"""Tests for the topic judge: pacing, resume, error handling. No network: a fake client."""

import pandas as pd
import pytest

from clause_xray import judge


class FakeAnswer:
    def __init__(self, data):
        self.data = data

    def model_dump(self, exclude_none=True):
        return self.data


class FakeDecisions:
    """Answers "other" for clauses containing "kündigung", else "payment"; can fail on demand."""

    def __init__(self, fail_on=(), status=400):
        self.calls, self.fail_on, self.status = [], set(fail_on), status

    def create(self, model, input, questions):
        self.calls.append(input)
        if input in self.fail_on:
            err = RuntimeError("blocked")
            err.code = self.status
            raise err
        top = "other" if "kündigung" in input else "payment"
        options = questions["topic"]["criteria"]
        probs = {k: (0.9 if k == top else 0.1 / (len(options) - 1)) for k in options}
        return FakeAnswer({"answers": {"topic": {"choice": top, "probabilities": probs, "confidence": 0.9}},
                           "usage": {"total_input_tokens": 800}})


class FakeClient:
    def __init__(self, **kw):
        self.decisions = FakeDecisions(**kw)


def frame(texts):
    return pd.DataFrame({"id": [f"c{i}" for i in range(len(texts))], "input_text": texts})


def test_options_are_the_22_topics_plus_other():
    opts = judge.criteria()
    assert len(opts) == 23 and list(opts)[-1] == judge.OTHER
    assert all(desc.strip() for desc in opts.values())


def test_fingerprint_changes_with_the_wording(monkeypatch):
    before = judge.spec_fingerprint()
    monkeypatch.setitem(judge.TOPIC_CRITERIA, "age", "Something else.")
    assert judge.spec_fingerprint() != before


def test_pacer_waits_when_the_token_window_is_full():
    now = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    pacer = judge.TokenPacer(tpm=2000, rpm=100, clock=lambda: now[0], sleep=sleep)
    pacer.overhead = 900
    assert pacer.wait("x") == 0  # empty window: go
    pacer.record("x", 900)
    assert pacer.wait("x") == 0  # 900 + ~900 <= 2000
    pacer.record("x", 900)
    waited = pacer.wait("x")  # 1800 + ~900 > 2000: wait for the first request to leave the window
    assert waited > 59 and slept


def test_judge_clauses_saves_resumes_and_keeps_order(tmp_path):
    texts = ["zahlung per rechnung", "kündigung des abos", "zahlung per paypal"]
    client = FakeClient()
    first = judge.judge_clauses(frame(texts), tmp_path, "t", client=client, limit=2, tpm=10**9, rpm=10**6)
    assert list(first["id"]) == ["c0", "c1"] and len(client.decisions.calls) == 2
    assert list(first["judge"]) == ["payment", "other"]

    # Second call resumes: only the missing clause is sent.
    out = judge.judge_clauses(frame(texts), tmp_path, "t", client=client, tpm=10**9, rpm=10**6)
    assert len(client.decisions.calls) == 3
    assert list(out["id"]) == ["c0", "c1", "c2"]
    probs = out[[f"p_{k}" for k in judge.criteria()]].to_numpy()
    assert probs.sum(axis=1) == pytest.approx([1.0, 1.0, 1.0])
    assert out["judge_conf"].tolist() == pytest.approx([0.9, 0.9, 0.9])


def test_a_blocked_clause_is_recorded_and_can_be_retried(tmp_path):
    texts = ["zahlung", "blocked text"]
    out = judge.judge_clauses(frame(texts), tmp_path, "t", client=FakeClient(fail_on={"blocked text"}), tpm=10**9, rpm=10**6)
    assert out["error"].notna().tolist() == [False, True]
    retried = judge.judge_clauses(frame(texts), tmp_path, "t", client=FakeClient(), retry_errors=True, tpm=10**9, rpm=10**6)
    assert retried["error"].isna().all() and retried["judge"].tolist() == ["payment", "payment"]


def test_a_bad_key_stops_the_run(tmp_path):
    with pytest.raises(RuntimeError):
        judge.judge_clauses(frame(["zahlung"]), tmp_path, "t", client=FakeClient(fail_on={"zahlung"}, status=403), tpm=10**9, rpm=10**6)


# --- retry policy, answer checks, resume safety ------------------------------------------------


class ScriptedDecisions:
    """Raises the given exceptions in order, then answers "payment"; counts calls."""

    def __init__(self, failures=(), answer=None):
        self.failures, self.calls, self.answer = list(failures), 0, answer

    def create(self, model, input, questions):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        if self.answer is not None:
            return FakeAnswer(self.answer)
        probs = {k: (0.9 if k == "payment" else 0.1 / 22) for k in questions["topic"]["criteria"]}
        return FakeAnswer({"answers": {"topic": {"choice": "payment", "probabilities": probs}},
                           "usage": {"total_input_tokens": 800}})


class Scripted:
    def __init__(self, **kw):
        self.decisions = ScriptedDecisions(**kw)


def http_error(status, headers=None, details=None):
    err = RuntimeError(f"status {status}")
    err.code = status
    err.details = details
    err.response = type("R", (), {"headers": headers or {}})()
    return err


def test_transient_errors_are_retried_with_the_server_hint():
    slept = []
    client = Scripted(failures=[http_error(429, headers={"retry-after": "7"}),
                                http_error(503, details={"error": {"details": [{"retryDelay": "3s"}]}}),
                                http_error(500)])
    out = judge.judge_one(client, "x", sleep=slept.append)
    assert out["choice"] == "payment" and client.decisions.calls == 4
    assert slept[:2] == [7.0, 3.0] and slept[2] > 0  # hints first, then our own backoff


def test_network_errors_are_retried():
    class ConnectError(Exception):  # same name as httpx's, no status
        pass

    slept = []
    out = judge.judge_one(Scripted(failures=[ConnectError("reset"), TimeoutError()]), "x", sleep=slept.append)
    assert out["choice"] == "payment" and len(slept) == 2


def test_retries_give_up_with_an_error_row():
    slept = []
    out = judge.judge_one(Scripted(failures=[http_error(429)] * 10), "x", retries=2, sleep=slept.append)
    assert out["error"].startswith("429") and len(slept) == 2


@pytest.mark.parametrize("status", [401, 403, 404, 422, 501])
def test_errors_that_would_repeat_stop_at_once(status):
    with pytest.raises(RuntimeError):
        judge.judge_one(Scripted(failures=[http_error(status)]), "x", sleep=lambda s: None)


def test_programming_errors_are_not_retried():
    with pytest.raises(KeyError):
        judge.judge_one(Scripted(failures=[KeyError("bug")]), "x", sleep=lambda s: None)


def test_unexpected_options_are_an_error_not_wrong_columns():
    probs = {k: 1 / 23 for k in judge.criteria()}
    renamed = {("none" if k == "other" else k): v for k, v in probs.items()}
    bad_keys = {"answers": {"topic": {"choice": "payment", "probabilities": renamed}}, "usage": {"total_input_tokens": 5}}
    assert "unexpected options" in judge.judge_one(Scripted(answer=bad_keys), "x")["error"]
    bad_choice = {"answers": {"topic": {"choice": "nonsense", "probabilities": probs}}, "usage": {"total_input_tokens": 5}}
    assert "not an option" in judge.judge_one(Scripted(answer=bad_choice), "x")["error"]


def test_many_failures_in_a_row_stop_the_run_and_keep_the_answers(tmp_path):
    texts = ["zahlung"] + [f"blocked {i}" for i in range(6)]
    client = FakeClient(fail_on={f"blocked {i}" for i in range(6)})
    with pytest.raises(RuntimeError, match="in a row"):
        judge.judge_clauses(frame(texts), tmp_path, "t", client=client, tpm=10**9, rpm=10**6, max_consecutive_errors=3)
    assert len(client.decisions.calls) == 4  # 1 answer + 3 failures, then stop
    saved = pd.read_csv(judge.results_path(tmp_path, "t"))
    assert len(saved) == 4 and saved["judge"].iloc[0] == "payment"


def test_changed_clause_text_is_judged_again(tmp_path):
    client = FakeClient()
    judge.judge_clauses(frame(["zahlung", "kündigung"]), tmp_path, "t", client=client, tpm=10**9, rpm=10**6)
    out = judge.judge_clauses(frame(["zahlung", "zahlung neu"]), tmp_path, "t", client=client, tpm=10**9, rpm=10**6)
    assert client.decisions.calls[-1] == "zahlung neu" and len(client.decisions.calls) == 3
    assert out["judge"].tolist() == ["payment", "payment"]  # the stale "other" answer is not returned


def test_files_without_input_hash_are_still_reused(tmp_path):
    """Answers saved before the input_hash column existed must not be judged (and paid) again."""
    client = FakeClient()
    judge.judge_clauses(frame(["zahlung", "kündigung"]), tmp_path, "t", client=client, limit=1, tpm=10**9, rpm=10**6)
    path = judge.results_path(tmp_path, "t")
    old = pd.read_csv(path).drop(columns="input_hash")
    old.to_csv(path, index=False)
    out = judge.judge_clauses(frame(["zahlung anders", "kündigung"]), tmp_path, "t", client=client, tpm=10**9, rpm=10**6)
    assert len(client.decisions.calls) == 2  # only the missing clause
    assert out["id"].tolist() == ["c0", "c1"]
    assert list(pd.read_csv(path, nrows=0).columns) == list(old.columns)  # header unchanged, rows aligned
    assert pd.read_csv(path)["judge"].tolist() == ["payment", "other"]


def test_an_empty_results_file_does_not_break_resume(tmp_path):
    path = judge.results_path(tmp_path, "t")
    path.write_text("")
    out = judge.judge_clauses(frame(["zahlung"]), tmp_path, "t", client=FakeClient(), tpm=10**9, rpm=10**6)
    assert out["judge"].tolist() == ["payment"]


def test_nothing_to_do_and_no_file_returns_empty(tmp_path):
    out = judge.judge_clauses(frame([]), tmp_path, "t", client=FakeClient())
    assert out.empty


def test_retry_errors_rewrites_the_file_atomically(tmp_path, monkeypatch):
    texts = ["zahlung", "blocked text"]
    judge.judge_clauses(frame(texts), tmp_path, "t", client=FakeClient(fail_on={"blocked text"}), tpm=10**9, rpm=10**6)
    replaced = []
    real_replace = judge.os.replace
    monkeypatch.setattr(judge.os, "replace", lambda a, b: (replaced.append((a, b)), real_replace(a, b)))
    judge.judge_clauses(frame(texts), tmp_path, "t", client=FakeClient(), retry_errors=True, tpm=10**9, rpm=10**6)
    assert replaced and str(replaced[0][1]).endswith(".csv")
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_requests_do_not_shrink_the_overhead_estimate():
    pacer = judge.TokenPacer(tpm=10**6, rpm=10**6)
    before = pacer.overhead
    pacer.record("x" * 300, 0)
    assert pacer.overhead == before


@pytest.mark.parametrize("line, value", [
    ("GEMINI_API_KEY=abc", "abc"),
    ("export GEMINI_API_KEY=abc", "abc"),
    ('GEMINI_API_KEY="abc # not a comment"', "abc # not a comment"),
    ("GEMINI_API_KEY=abc  # my key", "abc"),
    ("# GEMINI_API_KEY=abc", None),
    ("OTHER=abc", None),
    ("GEMINI_API_KEY=", None),
])
def test_env_lines(line, value):
    assert judge._env_value(line, "GEMINI_API_KEY") == value


def test_a_per_day_429_stops_the_judge_cleanly(tmp_path):
    """Same clean stop as the labeller (shared ``run_resumable``): no retries, no error row, no raise."""
    per_day = http_error(429, details={"error": {"details": [{"violations": [
        {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}})

    class QuotaAfterOne(FakeDecisions):
        def create(self, model, input, questions):
            if self.calls:
                self.calls.append(input)
                raise per_day
            return super().create(model, input, questions)

    client = FakeClient()
    client.decisions = QuotaAfterOne()
    slept = []
    out = judge.judge_clauses(frame(["zahlung", "zahlung 2", "zahlung 3"]), tmp_path, "t", client=client,
                              tpm=10**9, rpm=10**6, sleep=slept.append)
    assert len(client.decisions.calls) == 2 and slept == []
    assert out["judge"].tolist() == ["payment"] and out.attrs["stopped_for_the_day"]
    assert len(pd.read_csv(judge.results_path(tmp_path, "t"))) == 1
