"""Tests for the ONNX path and the desktop app, with a tiny random BERT (``tiny_bert.py``).

The whole pipeline runs offline in seconds: export to ONNX fp32, int8 quantization, the
``OnnxClassifier`` (tokenizers + onnxruntime, no torch), the in-process server of the
desktop app and its self-test with the network guard on. The real model is never loaded.

Needs the dependency groups app, encoder, export and desktop; skipped otherwise.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from clause_xray import netguard
from clause_xray.app import classifier as clf_mod

sys.path.insert(0, str(Path(__file__).parent))
from tiny_bert import CORPUS

TEXTS = CORPUS + [
    "Kurz.",
    "Zahlung " * 700,  # longer than 512 tokens: truncation must match
    "Widerruf Lieferung Gewährleistung Datenschutz Gerichtsstand Eigentumsvorbehalt",
]


@pytest.fixture(scope="module")
def tiny_dirs(tmp_path_factory) -> tuple[Path, Path]:
    """(torch model folder, ONNX folder) of the tiny model, exported once per module."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("onnx")
    from tiny_bert import make_tiny_bert

    from clause_xray import onnx_export

    base = tmp_path_factory.mktemp("tiny")
    torch_dir = make_tiny_bert(base / "torch")
    onnx_dir = base / "onnx"
    # Run from an empty folder: the export must not leave files in the working directory
    # (onnxruntime's quantization pre-processing once left "<uuid>.data" files there).
    cwd = base / "cwd"
    cwd.mkdir()
    with contextlib.chdir(cwd):
        onnx_export.export(torch_dir, onnx_dir)
    assert list(cwd.iterdir()) == []
    return torch_dir, onnx_dir


# ---------------------------------------------------------------------------------------
# Export and the ONNX classifier
# ---------------------------------------------------------------------------------------


def test_export_writes_models_side_files_and_manifest(tiny_dirs):
    torch_dir, onnx_dir = tiny_dirs
    manifest = json.loads((onnx_dir / "export.json").read_text(encoding="utf-8"))
    assert set(manifest["files"]) >= {
        clf_mod.ONNX_FP32, clf_mod.ONNX_INT8, "config.json", "tokenizer.json"
    }
    assert manifest["max_length"] == 512
    for name, info in manifest["files"].items():
        assert (onnx_dir / name).stat().st_size == info["bytes"]
    # int8 weights are smaller (on the tiny model the graph overhead dominates, so only <).
    assert (onnx_dir / clf_mod.ONNX_INT8).stat().st_size < (onnx_dir / clf_mod.ONNX_FP32).stat().st_size
    config = json.loads((onnx_dir / "config.json").read_text(encoding="utf-8"))
    assert config["_clause_xray_source"] == torch_dir.name


def test_tokenizers_library_gives_the_same_ids_as_transformers(tiny_dirs):
    """The desktop app tokenizes without transformers; the ids must be the training ids."""
    from transformers import AutoTokenizer

    torch_dir, onnx_dir = tiny_dirs
    hf = AutoTokenizer.from_pretrained(torch_dir)(TEXTS, truncation=True, max_length=512)
    ours = clf_mod.OnnxClassifier(onnx_dir).encode(TEXTS)
    assert [ids for ids, _ in ours] == hf["input_ids"]
    assert [types for _, types in ours] == hf["token_type_ids"]
    assert max(len(ids) for ids, _ in ours) == 512


def _real_model_dir() -> Path | None:
    """The real gbert folder if it is on this machine (repo, or the main checkout of a worktree)."""
    here = clf_mod.DEFAULT_MODEL_DIR
    candidates = [here, here.parents[3] / "models" / here.name] if ".worktrees" in here.parts else [here]
    return next((c for c in candidates if (c / "tokenizer.json").is_file()), None)


@pytest.mark.skipif(_real_model_dir() is None, reason="real model not on this machine")
def test_real_gbert_tokenizer_matches_too():
    """Tokenizer only (no model is loaded): gbert's tokenizer.json read both ways."""
    from tokenizers import Tokenizer

    from clause_xray.finetune import load_tokenizer

    real = _real_model_dir()
    hf = load_tokenizer(str(real))(TEXTS, truncation=True, max_length=512)
    tok = Tokenizer.from_file(str(real / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(512)
    assert [e.ids for e in tok.encode_batch(TEXTS)] == hf["input_ids"]


def test_onnx_fp32_gives_the_same_labels_as_pytorch(tiny_dirs):
    torch_dir, onnx_dir = tiny_dirs
    pt = clf_mod.GbertClassifier(torch_dir)
    ox = clf_mod.OnnxClassifier(onnx_dir, model_file=clf_mod.ONNX_FP32)
    assert ox.labels == pt.labels
    p_pt, p_ox = pt.predict_proba(TEXTS), ox.predict_proba(TEXTS)
    assert p_ox.shape == (len(TEXTS), len(pt.labels))
    np.testing.assert_allclose(p_ox.sum(axis=1), 1.0, atol=1e-5)
    assert (p_ox.argmax(axis=1) == p_pt.argmax(axis=1)).all()
    np.testing.assert_allclose(p_ox, p_pt, atol=1e-4)


def test_onnx_result_does_not_depend_on_batching(tiny_dirs):
    """Padding is masked: a clause gets the same result alone and in a mixed batch."""
    _, onnx_dir = tiny_dirs
    batched = clf_mod.OnnxClassifier(onnx_dir, model_file=clf_mod.ONNX_FP32, batch_size=4)
    alone = clf_mod.OnnxClassifier(onnx_dir, model_file=clf_mod.ONNX_FP32, batch_size=1)
    np.testing.assert_allclose(batched.predict_proba(TEXTS), alone.predict_proba(TEXTS), atol=1e-5)
    assert batched.predict_proba([]).shape == (0, len(batched.labels))


def test_onnx_int8_is_close_to_pytorch(tiny_dirs):
    """Quantization changes the numbers a little; clear decisions stay the same.

    A random tiny model is often undecided (two topics within a few hundredths), and there
    int8 rounding may legitimately swap the top two. So: every probability within 0.05, and
    the same top topic wherever PyTorch's lead over the runner-up is larger than that error.
    How often the real model's decisions change is measured by `clause-xray eval-onnx`.
    """
    torch_dir, onnx_dir = tiny_dirs
    p_pt = clf_mod.GbertClassifier(torch_dir).predict_proba(TEXTS)
    p_q = clf_mod.OnnxClassifier(onnx_dir).predict_proba(TEXTS)
    err = np.abs(p_q - p_pt).max()
    assert err < 0.05
    top2 = np.sort(p_pt, axis=1)[:, -2:]
    clear = (top2[:, 1] - top2[:, 0]) > 2 * err
    assert (p_q.argmax(axis=1) == p_pt.argmax(axis=1))[clear].all()


def test_compare_backends_table(tiny_dirs):
    from clause_xray import onnx_export

    torch_dir, onnx_dir = tiny_dirs
    pt = clf_mod.GbertClassifier(torch_dir)
    gold = [pt.labels[i] for i in pt.predict_proba(TEXTS).argmax(axis=1)]
    table = onnx_export.compare_backends(torch_dir, onnx_dir, TEXTS, gold)
    assert list(table.index) == ["PyTorch fp32", "ONNX fp32", "ONNX int8"]
    assert list(table.columns) == [
        "Accuracy", "Macro-F1", "Agreement with PyTorch (%)", "Max. probability difference",
        "ms per clause", "Model size (MB)",
    ]
    assert table.loc["PyTorch fp32", "Accuracy"] == 1.0
    assert table.loc["ONNX fp32", "Agreement with PyTorch (%)"] == 100.0


def test_backend_and_model_dir_resolution(tiny_dirs, tmp_path, monkeypatch):
    torch_dir, onnx_dir = tiny_dirs
    monkeypatch.delenv(clf_mod.BACKEND_ENV, raising=False)
    assert clf_mod.resolve_backend() == "torch"
    monkeypatch.setenv(clf_mod.BACKEND_ENV, " ONNX ")
    assert clf_mod.resolve_backend() == "onnx"
    with pytest.raises(ValueError, match="not a backend"):
        clf_mod.resolve_backend("onxx")
    assert clf_mod.resolve_model_dir(onnx_dir, backend="onnx") == onnx_dir.resolve()
    with pytest.raises(FileNotFoundError, match="export-onnx"):
        clf_mod.resolve_model_dir(torch_dir, backend="onnx")  # no .onnx file there
    clf = clf_mod.load_classifier(onnx_dir, backend="onnx")
    assert clf.model_file.name == clf_mod.ONNX_INT8 and clf.name.endswith("(ONNX int8)")


# ---------------------------------------------------------------------------------------
# Network guard
# ---------------------------------------------------------------------------------------


def test_network_guard_blocks_external_and_allows_loopback():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    with netguard.NetworkGuard() as guard:
        with pytest.raises(netguard.ExternalConnectionBlocked):
            socket.create_connection(("192.0.2.1", 443), timeout=1)  # TEST-NET, never routed
        with pytest.raises(netguard.ExternalConnectionBlocked):
            socket.getaddrinfo("example.org", 443)  # a DNS lookup is a request too
        with pytest.raises(netguard.ExternalConnectionBlocked):
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("192.0.2.1", 53))
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            pass
        socket.getaddrinfo("localhost", port)
        assert guard.blocked == ["192.0.2.1:443", "example.org:443", "192.0.2.1:53"]
    srv.close()
    assert socket.getaddrinfo is not None and not guard.installed


@pytest.mark.parametrize(
    ("host", "loopback"),
    [("127.0.0.1", True), ("127.5.0.1", True), ("::1", True), ("[::1]", True), ("localhost", True),
     ("0.0.0.0", True), ("10.0.0.1", False), ("example.org", False), ("2001:db8::1", False)],
)
def test_is_loopback(host, loopback):
    assert netguard.is_loopback(host) is loopback


# ---------------------------------------------------------------------------------------
# The desktop app, offline
# ---------------------------------------------------------------------------------------


@pytest.fixture
def desktop_env(tmp_path, monkeypatch):
    """App data in tmp_path; environment, logging and guard restored afterwards."""
    from clause_xray import desktop

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    saved_env = dict(os.environ)
    saved_hooks = (sys.excepthook, __import__("threading").excepthook)
    yield tmp_path / "appdata"
    if desktop.GUARD is not None:
        desktop.GUARD.uninstall()
        desktop.GUARD = None
    os.environ.clear()
    os.environ.update(saved_env)
    sys.excepthook, __import__("threading").excepthook = saved_hooks
    for name in ("clause_xray", "uvicorn"):
        lg = logging.getLogger(name)
        for h in list(lg.handlers):
            h.close()
        lg.handlers.clear()
        lg.propagate = True


def test_desktop_self_test_classifies_offline_and_logs_no_text(tiny_dirs, desktop_env, tmp_path, monkeypatch):
    """The packaged-mode app: ONNX model, in-process server, real HTTP, network guard on.

    An independent spy on top of the guard records every connection target the process
    tries, so the "0 external requests" does not rest on the guard's own bookkeeping.
    """
    from clause_xray import desktop

    _, onnx_dir = tiny_dirs
    frontend = tmp_path / "frontend"
    frontend.mkdir()
    (frontend / "index.html").write_text('<!doctype html><div id="root"></div>', encoding="utf-8")

    attempts: list[object] = []
    real_install = netguard.NetworkGuard.install

    def install_with_spy(self):
        real_install(self)
        guarded = socket.socket.connect

        def spy(sock, address):
            attempts.append(address)
            return guarded(sock, address)

        monkeypatch.setattr(socket.socket, "connect", spy)
        return self

    monkeypatch.setattr(netguard.NetworkGuard, "install", install_with_spy)
    rc = desktop.main(["--self-test", "--model-dir", str(onnx_dir), "--frontend-dir", str(frontend)])
    assert rc == 0
    assert desktop.GUARD is not None and desktop.GUARD.blocked == []
    assert attempts, "the self-test talks to its own server, so the spy must have seen that"
    external = [a for a in attempts if not netguard.is_loopback(a[0])]
    assert external == []
    assert os.environ["CLAUSE_XRAY_DEPLOYMENT"] == "local" and os.environ["HF_HUB_OFFLINE"] == "1"

    logs = list((desktop_env / desktop.APP_NAME / "logs").glob("*-desktop.log"))
    assert len(logs) == 1
    content = logs[0].read_text(encoding="utf-8")
    assert "Self-test passed" in content and "external connection attempts: 0" in content
    for word in ("vierzehn", "Lastschrift", "Onlineshop", "Werktagen"):
        assert word not in content


def test_desktop_needs_a_model_when_run_from_source(desktop_env):
    from clause_xray import desktop

    assert desktop.main(["--self-test"]) == 2


def test_uncaught_errors_are_logged_without_their_message(caplog):
    from clause_xray import desktop

    try:
        raise ValueError("Geheime Klausel über Okapi")
    except ValueError as e:
        with caplog.at_level(logging.ERROR, logger="clause_xray.desktop"):
            desktop._safe_excepthook(type(e), e, e.__traceback__)
    assert "ValueError" in caplog.text and "Okapi" not in caplog.text


def test_log_files_are_capped(tmp_path):
    from clause_xray.log import setup_logging

    for i in range(5):
        (tmp_path / f"2026010{i}-000000-desktop.log").write_text("x")
    setup_logging(command="desktop", log_dir=tmp_path, keep=3)
    lg = logging.getLogger("clause_xray")
    for h in list(lg.handlers):
        h.close()
    lg.handlers.clear()
    lg.propagate = True
    assert len(list(tmp_path.glob("*-desktop.log"))) == 3


def test_release_model_source_refuses_placeholders_and_branches(tmp_path):
    """The release build fails clearly unless the model is pinned (repo, commit, SHA-256)."""
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("fetch_release_model", root / "scripts" / "fetch_release_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # The committed file is pinned (model published 2026-12-20) and must stay valid.
    committed = mod.load_config()
    assert committed["repo"] == "clause-x-ray/gbert-base-agb-onnx"
    assert len(committed["revision"]) == 40
    placeholder = {"repo": "someone/model", "revision": "REPLACE-ME", "files": {"model.int8.onnx": "REPLACE-ME-sha256"}}
    (tmp_path / "src.json").write_text(json.dumps(placeholder), encoding="utf-8")
    with pytest.raises(SystemExit, match="placeholders"):
        mod.load_config(tmp_path / "src.json")
    cfg = {"repo": "someone/model", "revision": "main", "files": {"model.int8.onnx": "ab" * 32}}
    (tmp_path / "src.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(SystemExit, match="40-character"):
        mod.load_config(tmp_path / "src.json")
    cfg["revision"] = "0" * 40
    (tmp_path / "src.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert mod.load_config(tmp_path / "src.json")["repo"] == "someone/model"
