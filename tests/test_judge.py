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
