"""Tests for clause_xray.hf_publish: staging is offline; uploads go to a fake HfApi."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from clause_xray import cli, hf_publish


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A tiny git repo shaped like this one, with untracked private files next to it."""
    r = tmp_path / "repo"
    (r / "src" / "pkg").mkdir(parents=True)
    (r / "frontend" / "src").mkdir(parents=True)
    (r / "deploy" / "hf-space").mkdir(parents=True)
    (r / "docs").mkdir()
    (r / "Dockerfile").write_text("FROM scratch\n")
    (r / "pyproject.toml").write_text("[project]\n")
    (r / "uv.lock").write_text("lock\n")
    (r / "README.md").write_text("# GitHub readme\n")
    (r / "src" / "pkg" / "a.py").write_text("x = 1\n")
    (r / "frontend" / "src" / "App.tsx").write_text("app\n")
    (r / "deploy" / "hf-space" / "README.md").write_text("---\nsdk: docker\n---\n")
    (r / "docs" / "notes.md").write_text("docs\n")
    _git(r, "init", "-q")
    _git(r, "add", ".")
    _git(r, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "init")
    # Untracked and private: must never reach the Space.
    (r / ".env").write_text("SECRET=1\n")
    (r / "src" / "pkg" / "scratch.py").write_text("uncommitted\n")
    return r


def test_stage_space_takes_only_committed_app_sources(repo: Path, tmp_path: Path):
    out = hf_publish.stage_space(tmp_path / "out", repo_root=repo)
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == [
        "Dockerfile", "README.md", "frontend/src/App.tsx", "pyproject.toml", "src/pkg/a.py",
        "uv.lock",
    ]
    # The repo README is replaced by the Space card (Hugging Face reads settings from it).
    assert (out / "README.md").read_text() == "---\nsdk: docker\n---\n"


def test_stage_space_empties_an_old_staging_folder(repo: Path, tmp_path: Path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale.txt").write_text("old")
    hf_publish.stage_space(out, repo_root=repo)
    assert not (out / "stale.txt").exists()


def test_stage_model_copies_the_model_files_and_writes_the_card(tmp_path: Path):
    model = tmp_path / "model"
    model.mkdir()
    for name in hf_publish.MODEL_FILES:
        (model / name).write_text(name)
    (model / "optimizer.pt").write_text("not for upload")
    out = hf_publish.stage_model(model, tmp_path / "out")
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted([*hf_publish.MODEL_FILES, "README.md"])
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "license: cc-by-sa-4.0" in card and "AGB-DE" in card and "Braun" in card


def test_stage_model_names_missing_files(tmp_path: Path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        hf_publish.stage_model(model, tmp_path / "out")
    assert not (tmp_path / "out").exists()


class FakeApi:
    def __init__(self):
        self.calls = []

    def create_repo(self, repo_id, **kw):
        self.calls.append(("create_repo", repo_id, kw))

    def upload_folder(self, **kw):
        self.calls.append(("upload_folder", kw["repo_id"], kw))
        return SimpleNamespace(commit_url="https://example.invalid/commit/1")


def test_upload_space_creates_a_docker_space_and_replaces_only_its_own_files(tmp_path: Path):
    api = FakeApi()
    url = hf_publish.upload_space(tmp_path, "abc1234", "org/space", api=api)
    assert url.endswith("/commit/1")
    (_, _, create), (_, repo_id, upload) = api.calls
    assert create == {"repo_type": "space", "space_sdk": "docker", "exist_ok": True}
    assert repo_id == "org/space" and upload["repo_type"] == "space"
    assert ".gitattributes" not in upload["delete_patterns"]
    assert "abc1234" in upload["commit_message"]


def test_upload_model_goes_to_a_model_repo(tmp_path: Path):
    api = FakeApi()
    hf_publish.upload_model(tmp_path, "org/model", api=api)
    assert api.calls[0][2]["repo_type"] == "model"
    assert api.calls[1][2]["repo_type"] == "model"


def test_cli_without_upload_is_a_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def no_upload(*a, **kw):
        raise AssertionError("dry run must not upload")

    monkeypatch.setattr(hf_publish, "upload_space", no_upload)
    monkeypatch.setattr(hf_publish, "upload_model", no_upload)
    out = tmp_path / "space"
    assert cli.main(["--no-log-file", "deploy-space", "--out", str(out)]) == 0
    assert (out / "Dockerfile").is_file() and (out / "README.md").is_file()
    assert not (out / "docs").exists() and not (out / "tests").exists()

    model = tmp_path / "model"
    model.mkdir()
    for name in hf_publish.MODEL_FILES:
        (model / name).write_text(name)
    assert cli.main(["--no-log-file", "publish-model", "--model-dir", str(model),
                     "--out", str(tmp_path / "m")]) == 0


def _onnx_export(folder: Path) -> Path:
    """A fake export-onnx folder: the files plus an export.json with their real hashes."""
    import json

    from clause_xray.onnx_export import sha256

    folder.mkdir()
    for name in hf_publish.ONNX_FILES:
        if name != "export.json":
            (folder / name).write_text(f"content of {name}")
    (folder / "model.fp32.onnx").write_text("four times larger, stays local")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in folder.iterdir()}
    (folder / "export.json").write_text(json.dumps({"files": files}))
    return folder


def test_stage_onnx_copies_the_int8_files_and_writes_the_card(tmp_path: Path):
    out = hf_publish.stage_onnx(_onnx_export(tmp_path / "onnx"), tmp_path / "out")
    assert sorted(p.name for p in out.iterdir()) == sorted([*hf_publish.ONNX_FILES, "README.md"])
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "license: cc-by-sa-4.0" in card and "library_name: onnx" in card


def test_stage_onnx_refuses_files_that_do_not_match_export_json(tmp_path: Path):
    onnx = _onnx_export(tmp_path / "onnx")
    (onnx / "tokenizer.json").write_text("changed after the export")
    with pytest.raises(ValueError, match="tokenizer.json"):
        hf_publish.stage_onnx(onnx, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_publish_onnx_without_upload_is_a_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(hf_publish, "upload_model", lambda *a, **kw: pytest.fail("dry run must not upload"))
    onnx = _onnx_export(tmp_path / "onnx")
    out = tmp_path / "staged"
    assert cli.main(["--no-log-file", "publish-onnx", "--onnx-dir", str(onnx), "--out", str(out)]) == 0
    assert (out / "model.int8.onnx").is_file() and not (out / "model.fp32.onnx").exists()
    assert cli.main(["--no-log-file", "publish-onnx", "--onnx-dir", str(tmp_path / "none"),
                     "--out", str(out)]) == 1
