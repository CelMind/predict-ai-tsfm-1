"""Verify documentation links, CLI commands, and sample data consistency."""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from predictai_tsfm.cli import _build_parser

REPO = Path(__file__).resolve().parents[1]
DOCUMENTS = [REPO / "README.md", REPO / "MODEL_CARD.md", REPO / "docs" / "USAGE.md"]
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#][^)]*)\)")
SHELL_FENCE = re.compile(r"```(?:bash|sh|shell)\n(.*?)\n```", re.DOTALL)


def test_core_documents_exist() -> None:
    for path in DOCUMENTS:
        assert path.is_file(), f"missing {path}"


@pytest.mark.parametrize("path", DOCUMENTS, ids=[str(p.relative_to(REPO)) for p in DOCUMENTS])
def test_relative_links_resolve(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for target in LINK_RE.findall(text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        clean = target.split("#", 1)[0]
        if not clean:
            continue
        resolved = (path.parent / clean).resolve()
        assert resolved.exists(), f"{path.relative_to(REPO)}: broken link {target!r}"


@pytest.mark.parametrize("path", DOCUMENTS, ids=[str(p.relative_to(REPO)) for p in DOCUMENTS])
def test_documented_cli_commands_parse(path: Path) -> None:
    parser = _build_parser()
    text = path.read_text(encoding="utf-8")
    for match in SHELL_FENCE.finditer(text):
        body = match.group(1).replace("\\\n", " ")
        for raw in body.splitlines():
            line = raw.strip().removeprefix("$ ").strip()
            if not line or line.startswith("#"):
                continue
            words = shlex.split(line, comments=True)
            while words and "=" in words[0] and not words[0].startswith("-"):
                words = words[1:]
            if not words:
                continue
            if words[0] == "predictai-tsfm":
                args = words[1:]
                if {"--help", "-h", "--version"}.intersection(args):
                    continue
                parser.parse_args(args)


def test_sample_data_matches_generator() -> None:
    result = subprocess.run(
        [sys.executable, "examples/data/make_sample_data.py", "--check"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
