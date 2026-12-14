#!/usr/bin/env python3
"""Lightweight stdlib-only repository integrity checks for comfy_colab."""

from __future__ import annotations

import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

MAX_FILE_BYTES = 2048 * 1024

TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".svg",
    ".txt",
    ".html",
}

TEXT_FILENAMES = {
    ".gitignore",
    ".gitattributes",
    ".gitleaksignore",
    "LICENSE",
}

WORKSPACE_DIRS = (
    "assets",
    "images",
    "videos",
    "train_data",
    "trained_loras",
    "manga_projects",
)

README_FILES = ("README.md", "README.zh-CN.md")

# Construct forbidden terms dynamically so this script never matches itself.
FORBIDDEN_EN = "head" + "less"
FORBIDDEN_ZH = "\u65e0" + "\u5934"

MD_REL_LINK_RE = re.compile(r"\]\((\./[^)\s]+)")
HTML_REL_LINK_RE = re.compile(r"""(?:src|href)=["'](\./[^"']+)["']""")


def get_tracked_files() -> list[str]:
    """Return sorted POSIX-style relative paths of git-tracked files."""
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    raw = proc.stdout.decode("utf-8")
    return sorted(p for p in raw.split("\x00") if p)


def is_text_file(rel_path: str) -> bool:
    p = Path(rel_path)
    return p.suffix.lower() in TEXT_EXTENSIONS or p.name in TEXT_FILENAMES


def check_py_compile(tracked: list[str]) -> tuple[bool, str, list[str]]:
    """Check 1: py_compile.compile(path, doraise=True) on all tracked .py files."""
    py_files = [p for p in tracked if p.endswith(".py")]
    errors: list[str] = []
    if not py_files:
        errors.append("No tracked .py files found.")
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, rel in enumerate(py_files):
            abs_path = REPO_ROOT / rel
            cfile = os.path.join(tmpdir, f"mod_{idx}.pyc")
            try:
                py_compile.compile(str(abs_path), cfile=cfile, doraise=True)
            except (py_compile.PyCompileError, OSError) as exc:
                errors.append(f"{rel}: {exc}")
    return (not errors), f"{len(py_files)} Python file(s) compiled", errors


def check_colab_ascii(tracked: list[str]) -> tuple[bool, str, list[str]]:
    """Check 2: 100% pure ASCII gate on all colab/*.py (every byte <= 127)."""
    colab_py = [p for p in tracked if p.startswith("colab/") and p.endswith(".py")]
    errors: list[str] = []
    if not colab_py:
        errors.append("No tracked colab/*.py files found.")
    for rel in colab_py:
        data = (REPO_ROOT / rel).read_bytes()
        bad_offsets = [i for i, b in enumerate(data) if b > 127]
        if bad_offsets:
            first = bad_offsets[0]
            line_no = data[:first].count(b"\n") + 1
            errors.append(
                f"{rel}: {len(bad_offsets)} non-ASCII byte(s); "
                f"first at line {line_no} (byte 0x{data[first]:02x})"
            )
    return (not errors), f"{len(colab_py)} colab/*.py file(s) verified pure ASCII", errors


def check_structured_assets(tracked: list[str]) -> tuple[bool, str, list[str]]:
    """Check 3: Validate JSON, .gitleaks.toml (Python 3.11+), and docs/images/*.svg."""
    errors: list[str] = []

    json_files = [p for p in tracked if p.endswith(".json")]
    for rel in json_files:
        try:
            json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{rel}: invalid JSON ({exc})")

    toml_status = "skipped on Python < 3.11"
    if ".gitleaks.toml" not in tracked:
        errors.append(".gitleaks.toml is not tracked.")
    elif sys.version_info >= (3, 11):
        import tomllib

        try:
            tomllib.loads((REPO_ROOT / ".gitleaks.toml").read_text(encoding="utf-8"))
            toml_status = ".gitleaks.toml valid"
        except Exception as exc:
            errors.append(f".gitleaks.toml: invalid TOML ({exc})")
            toml_status = ".gitleaks.toml invalid"

    svg_files = [p for p in tracked if p.startswith("docs/images/") and p.endswith(".svg")]
    if not svg_files:
        errors.append("No tracked docs/images/*.svg files found.")
    for rel in svg_files:
        try:
            ET.parse(REPO_ROOT / rel)
        except Exception as exc:
            errors.append(f"{rel}: invalid SVG/XML ({exc})")

    detail = f"{len(json_files)} JSON, {toml_status}, {len(svg_files)} SVG"
    return (not errors), detail, errors


def check_size_and_hygiene(tracked: list[str]) -> tuple[bool, str, list[str]]:
    """Check 4: Max 2 MiB size, LF-only, single trailing LF, zero trailing whitespace."""
    errors: list[str] = []
    text_count = 0

    for rel in tracked:
        abs_path = REPO_ROOT / rel
        if not abs_path.is_file():
            errors.append(f"{rel}: tracked file missing on disk")
            continue

        data = abs_path.read_bytes()
        if len(data) > MAX_FILE_BYTES:
            errors.append(
                f"{rel}: file size {len(data)} bytes exceeds limit {MAX_FILE_BYTES} bytes"
            )

        if not is_text_file(rel):
            continue
        text_count += 1

        if b"\r\n" in data:
            errors.append(f"{rel}: contains CRLF (\\r\\n) line endings")
        elif b"\r" in data:
            errors.append(f"{rel}: contains stray CR (\\r) characters")

        if len(data) > 0:
            if not data.endswith(b"\n"):
                errors.append(f"{rel}: missing trailing LF")
            elif data.endswith(b"\n\n"):
                errors.append(f"{rel}: multiple trailing blank lines (expected single trailing LF)")

        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"{rel}: not valid UTF-8 ({exc})")
            continue

        for line_no, line in enumerate(text.split("\n"), 1):
            if line != line.rstrip(" \t"):
                errors.append(f"{rel}:{line_no}: trailing whitespace")
                break

    detail = f"{len(tracked)} tracked file(s) <= 2 MiB; {text_count} text file(s) LF/whitespace clean"
    return (not errors), detail, errors


def check_forbidden_terms(tracked: list[str]) -> tuple[bool, str, list[str]]:
    """Check 5: Zero forbidden terminology hits across tracked docs, SVGs, and scripts."""
    errors: list[str] = []
    scanned = 0

    for rel in tracked:
        if not is_text_file(rel):
            continue
        scanned += 1
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), 1):
            if FORBIDDEN_EN in line.lower():
                errors.append(f"{rel}:{line_no}: contains forbidden English term")
            if FORBIDDEN_ZH in line:
                errors.append(f"{rel}:{line_no}: contains forbidden Chinese term")

    return (not errors), f"{scanned} text file(s) scanned for forbidden terminology", errors


def check_readme_links(tracked: list[str]) -> tuple[bool, str, list[str]]:
    """Check 6: Verify every relative './' link in README.md and README.zh-CN.md exists."""
    errors: list[str] = []
    checked_links = 0

    for rel in README_FILES:
        if rel not in tracked:
            errors.append(f"{rel}: not tracked")
            continue
        doc_path = REPO_ROOT / rel
        text = doc_path.read_text(encoding="utf-8")

        raw_targets: list[str] = []
        raw_targets.extend(MD_REL_LINK_RE.findall(text))
        raw_targets.extend(HTML_REL_LINK_RE.findall(text))

        if not raw_targets:
            errors.append(f"{rel}: no relative './' links found")
            continue

        for raw in raw_targets:
            target = raw.split("#", 1)[0].split("?", 1)[0]
            if not target:
                continue
            checked_links += 1
            resolved = (doc_path.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"{rel}: broken relative link '{raw}'")

    detail = f"{checked_links} relative link(s) verified across {len(README_FILES)} READMEs"
    return (not errors), detail, errors


def check_workspace_privacy(tracked: list[str]) -> tuple[bool, str, list[str]]:
    """Check 7: Confirm 6 workspace dirs track only .gitkeep and no user files."""
    errors: list[str] = []
    tracked_set = set(tracked)

    for folder in WORKSPACE_DIRS:
        keep = f"{folder}/.gitkeep"
        if keep not in tracked_set:
            errors.append(f"Missing tracked placeholder: {keep}")
        else:
            keep_path = REPO_ROOT / keep
            if not keep_path.is_file():
                errors.append(f"Missing placeholder on disk: {keep}")
            elif keep_path.stat().st_size != 0:
                errors.append(f"Expected 0-byte placeholder: {keep}")

        prefix = f"{folder}/"
        extras = [p for p in tracked if p.startswith(prefix) and p != keep]
        for extra in extras:
            errors.append(f"Unexpected tracked file in private workspace dir: {extra}")

    detail = f"{len(WORKSPACE_DIRS)} workspace dir(s) contain only .gitkeep"
    return (not errors), detail, errors


def main() -> int:
    tracked = get_tracked_files()
    print(f"Repository check ({len(tracked)} git-tracked files)")
    print("-" * 60)

    checks = [
        ("1. Python syntax (py_compile)", check_py_compile),
        ("2. Pure ASCII gate (colab/*.py)", check_colab_ascii),
        ("3. Structured assets (JSON/TOML/SVG)", check_structured_assets),
        ("4. Size, LF-only, EOF LF & whitespace", check_size_and_hygiene),
        ("5. Forbidden terminology check", check_forbidden_terms),
        ("6. README relative links", check_readme_links),
        ("7. Workspace .gitkeep & privacy", check_workspace_privacy),
    ]

    failed = 0
    for name, fn in checks:
        ok, detail, errors = fn(tracked)
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")
        for err in errors:
            print(f"       - {err}")
        if not ok:
            failed += 1

    print("-" * 60)
    if failed:
        print(f"FAILED: {failed}/{len(checks)} check(s) failed.")
        return 1
    print(f"PASSED: All {len(checks)}/{len(checks)} checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
