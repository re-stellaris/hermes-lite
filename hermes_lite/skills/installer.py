"""Isolated installation of third-party skills.

The install path is deliberately conservative: **scan first, write second**.
Nothing is copied into ``user_root/<name>`` until every byte of the candidate
(``SKILL.md`` plus all reference files) has passed a ``strict`` ThreatScanner.
A high-severity finding is not installed at all; the candidate is copied to a
quarantine directory so a human can inspect what was blocked.

Writes are staged under ``user_root/.staging/<uuid>`` and committed with
``os.replace``.  Replacing an existing skill first creates a ``.tar.gz``
snapshot of the old directory, so ``force=True`` is always recoverable.  The
provenance file written alongside the content records the source tier, a
content digest, and the install time; the loader refuses user-root skills
without it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..governance.threats import HIGH, ThreatScanner
from .loader import _coerce_meta, _iter_files, split_frontmatter

# Lowercase only, no separators, no leading dot/dash, at most 64 characters.
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_SOURCES = frozenset({"builtin", "trusted", "user", "agent", "community"})
_PROVENANCE_FILE = ".provenance.json"


@dataclass
class InstallResult:
    """Outcome of one install attempt.

    Failure results carry no ``path``; blocked content additionally carries the
    ``findings`` that triggered the block and the ``quarantined`` directory
    holding the rejected candidate.
    """

    ok: bool
    name: str
    path: Path | None
    reason: str = ""
    findings: list[str] = field(default_factory=list)
    quarantined: Path | None = None


def _normalise_source(source: str) -> str:
    """Map an arbitrary provenance label onto the allowed source tiers."""

    value = str(source or "").strip().lower()
    return value if value in _SOURCES else "community"


def _valid_name(name: str) -> bool:
    """Return True only for a safe, lowercase single path component."""

    return bool(name) and _NAME_RE.fullmatch(name) is not None


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _quote(value: str) -> str:
    """Quote a frontmatter scalar for the hand-written loader parser."""

    text = str(value)
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _render_skill_md(
    name: str,
    description: str,
    body: str,
    *,
    license: str = "",
    environments: list[str] | None = None,
) -> str:
    """Build the canonical SKILL.md written into the target directory."""

    lines = [
        "---",
        f"name: {_quote(name)}",
        f"description: {_quote(description)}",
    ]
    if license:
        lines.append(f"license: {_quote(license)}")
    if environments:
        rendered = ", ".join(_quote(env) for env in environments)
        lines.append(f"environments: [{rendered}]")
    lines.append("---")
    return "\n".join(lines) + "\n" + body


def _digest(root: Path) -> str:
    """SHA-256 over every content file, keyed by relative path.

    The provenance file is excluded because it is written after the digest; the
    digest therefore depends only on what the skill actually contains.  Adding
    the relative path to the hash makes a rename or a file swap change the
    digest even when byte content is identical.
    """

    hasher = hashlib.sha256()
    for path in _iter_files(root):
        rel = path.relative_to(root)
        if rel == Path(_PROVENANCE_FILE):
            continue
        hasher.update(rel.as_posix().encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


class SkillInstaller:
    """Install skills into ``user_root`` with scanning, staging, and snapshots."""

    def __init__(
        self,
        user_root: Path,
        *,
        scanner: ThreatScanner | None = None,
        snapshot_dir: Path | None = None,
        quarantine_root: Path | None = None,
    ) -> None:
        self.user_root = Path(user_root)
        # The default is strict even if a caller never supplies a scanner.
        self.scanner = scanner if scanner is not None else ThreatScanner(scope="strict")
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir is not None else self.user_root / ".snapshots"
        self.quarantine_root = (
            Path(quarantine_root)
            if quarantine_root is not None
            else self.user_root / ".quarantine"
        )
        self._staging_root = self.user_root / ".staging"
        # Convenience for callers/tests that want to know where the last
        # force-install snapshot went; the InstallResult schema stays minimal.
        self.last_snapshot: Path | None = None

    # -- public API ----------------------------------------------------------
    def install_text(
        self,
        name: str,
        description: str,
        body: str,
        *,
        source: str = "agent",
        force: bool = False,
    ) -> InstallResult:
        """Install a single in-memory skill body (used by agent-created skills)."""

        raw_name = str(name or "")
        if not _valid_name(raw_name):
            return InstallResult(False, raw_name, None, reason=f"invalid skill name: {name!r}")
        name = raw_name
        source = _normalise_source(source)
        target = self.user_root / name

        exists = target.exists()
        if exists and not force:
            return InstallResult(
                False,
                name,
                None,
                reason=f"skill {name!r} already exists; use force=True to replace it",
            )

        skill_md = _render_skill_md(name, str(description or ""), str(body or ""))
        blocked, findings = self._scan_candidate(skill_md, None)
        if blocked:
            quarantined = self._quarantine(name, skill_md, None)
            return InstallResult(
                False,
                name,
                None,
                reason=f"threat scan blocked install: {', '.join(findings)}",
                findings=findings,
                quarantined=quarantined,
            )

        staging = None
        try:
            staging = self._new_staging()
            self._materialize(staging, skill_md, None)
            self._write_provenance(staging, source)
            return self._commit(staging, target, name, force, findings)
        except OSError as exc:
            return InstallResult(False, name, None, reason=f"install failed: {exc}", findings=findings)
        finally:
            if staging is not None and staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def install_dir(
        self,
        src: Path,
        *,
        source: str = "community",
        force: bool = False,
    ) -> InstallResult:
        """Install a directory that contains a ``SKILL.md`` plus references."""

        src = Path(src)
        if not src.is_dir():
            return InstallResult(False, src.name, None, reason=f"source is not a directory: {src}")
        return self._install_from_dir(src, source=source, force=force)

    def install_file(
        self,
        src: Path,
        *,
        source: str = "community",
        force: bool = False,
    ) -> InstallResult:
        """Install from a ``SKILL.md`` path, treating its parent as the source dir."""

        src = Path(src)
        if not src.is_file():
            return InstallResult(False, src.name, None, reason=f"source is not a file: {src}")
        parent = src.parent
        if not (parent / "SKILL.md").is_file():
            return InstallResult(
                False,
                parent.name,
                None,
                reason=f"parent directory has no SKILL.md: {parent}",
            )
        return self._install_from_dir(parent, source=source, force=force)

    # -- internals -----------------------------------------------------------
    def _install_from_dir(self, src: Path, *, source: str, force: bool) -> InstallResult:
        skill_md_path = src / "SKILL.md"
        if not skill_md_path.is_file():
            return InstallResult(False, src.name, None, reason=f"missing SKILL.md in {src}")
        try:
            text = skill_md_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return InstallResult(False, src.name, None, reason=f"cannot read SKILL.md: {exc}")

        values, body = split_frontmatter(text)
        front = _coerce_meta(values)
        raw_name = str(front.get("name") or "").strip()
        name = raw_name or src.name.strip()
        description = str(front.get("description") or "").strip()
        if not _valid_name(name):
            return InstallResult(False, name, None, reason=f"invalid skill name: {name!r}")
        if not description:
            return InstallResult(
                False,
                name,
                None,
                reason="SKILL.md is missing a description; the catalog would not show it",
            )

        source = _normalise_source(source)
        target = self.user_root / name
        if target.exists() and not force:
            return InstallResult(
                False,
                name,
                None,
                reason=f"skill {name!r} already exists; use force=True to replace it",
            )
        try:
            src_resolved = src.resolve()
            target_resolved = target.resolve()
        except OSError as exc:
            return InstallResult(False, name, None, reason=f"cannot resolve paths: {exc}")
        if (
            src_resolved == target_resolved
            or src_resolved.is_relative_to(target_resolved)
            or target_resolved.is_relative_to(src_resolved)
        ):
            # Copying a tree over itself (or into its own child) would either
            # loop or silently truncate the source, so reject it outright.
            return InstallResult(
                False,
                name,
                None,
                reason="source directory and install target overlap",
            )

        if raw_name and description:
            # The source already satisfies the skill contract; install it byte
            # for byte so comments/extra frontmatter keys survive the copy.
            skill_md = text
        else:
            # Name fell back to the directory name: write canonical frontmatter
            # so the loader can find the skill after installation.
            skill_md = _render_skill_md(
                name,
                description,
                body,
                license=str(front.get("license", "")),
                environments=list(front.get("environments", [])),
            )
        blocked, findings = self._scan_candidate(skill_md, src)
        if blocked:
            quarantined = self._quarantine(name, skill_md, src)
            return InstallResult(
                False,
                name,
                None,
                reason=f"threat scan blocked install: {', '.join(findings)}",
                findings=findings,
                quarantined=quarantined,
            )

        staging = None
        try:
            staging = self._new_staging()
            self._materialize(staging, skill_md, src)
            self._write_provenance(staging, source)
            return self._commit(staging, target, name, force, findings)
        except OSError as exc:
            return InstallResult(False, name, None, reason=f"install failed: {exc}", findings=findings)
        finally:
            if staging is not None and staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def _strict_scanner(self) -> ThreatScanner:
        """Return a strict scanner, preserving custom rules from an injected one."""

        if isinstance(self.scanner, ThreatScanner) and self.scanner.scope != "strict":
            return ThreatScanner(scope="strict", rules=self.scanner.rules)
        return self.scanner

    def _scan_candidate(self, skill_md: str, src: Path | None) -> tuple[bool, list[str]]:
        """Scan the canonical SKILL.md and every reference file.

        Returns ``(blocked, findings)`` where findings are deduplicated rule ids.
        A scanner failure is treated as a block (fail closed) because installing
        content that could not be inspected is exactly the risk this layer is
        meant to remove.
        """

        scanner = self._strict_scanner()
        texts = [skill_md]
        if src is not None:
            for path in _iter_files(src):
                rel = path.relative_to(src)
                if rel == Path("SKILL.md") or rel == Path(_PROVENANCE_FILE):
                    continue
                try:
                    texts.append(path.read_bytes().decode("utf-8", errors="replace"))
                except OSError:
                    continue

        findings: list[str] = []
        blocked = False
        try:
            for text in texts:
                result = scanner.scan(text)
                if getattr(result, "blocked", False):
                    blocked = True
                for finding in getattr(result, "findings", []):
                    # Support both real Finding objects and simple test doubles.
                    rule = getattr(finding, "rule", None) or str(finding)
                    if rule not in findings:
                        findings.append(rule)
                    if getattr(finding, "severity", "") == HIGH:
                        blocked = True
        except Exception as exc:  # noqa: BLE001 - fail closed on scanner failure
            return True, [f"scanner_error: {exc}"]
        return blocked, findings

    def _new_staging(self) -> Path:
        self._staging_root.mkdir(parents=True, exist_ok=True)
        staging = self._staging_root / uuid.uuid4().hex
        staging.mkdir()
        return staging

    def _materialize(self, dest: Path, skill_md: str, src: Path | None) -> None:
        """Write the canonical SKILL.md and copy reference files into *dest*."""

        dest.mkdir(parents=True, exist_ok=True)
        (dest / "SKILL.md").write_text(skill_md, encoding="utf-8", newline="\n")
        if src is None:
            return
        for path in _iter_files(src):
            rel = path.relative_to(src)
            if rel == Path("SKILL.md") or rel == Path(_PROVENANCE_FILE):
                continue
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)

    def _write_provenance(self, dest: Path, source: str) -> None:
        payload = {
            "source": source,
            "scanned": True,
            "installed_at": _now_iso(),
            "sha256": _digest(dest),
        }
        (dest / _PROVENANCE_FILE).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    def _snapshot(self, target: Path, name: str) -> Path | None:
        """Archive the old target before replacement; None means do not install."""

        path: Path | None = None
        try:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            path = self.snapshot_dir / f"{name}-{_timestamp()}.tar.gz"
            suffix = 1
            while path.exists():
                path = self.snapshot_dir / f"{name}-{_timestamp()}-{suffix}.tar.gz"
                suffix += 1
            with tarfile.open(path, "w:gz") as archive:
                archive.add(str(target), arcname=name)
        except (OSError, tarfile.TarError):
            if path is not None:
                try:
                    path.unlink()
                except OSError:
                    pass
            return None
        self.last_snapshot = path
        return path

    def _commit(
        self,
        staging: Path,
        target: Path,
        name: str,
        force: bool,
        findings: list[str] | None = None,
    ) -> InstallResult:
        """Atomically move the staged tree into place, snapshotting on force."""

        warnings = list(findings or [])
        try:
            if target.exists():
                if not force:
                    return InstallResult(
                        False,
                        name,
                        None,
                        reason=f"skill {name!r} already exists; use force=True to replace it",
                        findings=warnings,
                    )
                snapshot = self._snapshot(target, name)
                if snapshot is None:
                    return InstallResult(
                        False,
                        name,
                        None,
                        reason="could not snapshot the existing skill; refusing to replace it",
                        findings=warnings,
                    )
                trash = self._staging_root / f"trash-{uuid.uuid4().hex}"
                os.replace(target, trash)
                replaced = False
                try:
                    os.replace(staging, target)
                    replaced = True
                finally:
                    if not replaced:
                        # Best-effort rollback of the original directory.
                        try:
                            os.replace(trash, target)
                        except OSError:
                            pass
                    else:
                        shutil.rmtree(trash, ignore_errors=True)
            else:
                os.replace(staging, target)
        except OSError as exc:
            return InstallResult(
                False, name, None, reason=f"install failed: {exc}", findings=warnings
            )
        return InstallResult(True, name, target, findings=warnings)

    def _new_quarantine_dir(self, name: str) -> Path | None:
        try:
            self.quarantine_root.mkdir(parents=True, exist_ok=True)
            path = self.quarantine_root / f"{name}-{_timestamp()}"
            suffix = 1
            while path.exists():
                path = self.quarantine_root / f"{name}-{_timestamp()}-{suffix}"
                suffix += 1
            path.mkdir()
            return path
        except OSError:
            return None

    def _quarantine(self, name: str, skill_md: str, src: Path | None) -> Path | None:
        """Copy the rejected candidate to quarantine for human inspection."""

        path = self._new_quarantine_dir(name)
        if path is None:
            return None
        try:
            self._materialize(path, skill_md, src)
        except OSError:
            return None
        return path


__all__ = ["InstallResult", "SkillInstaller"]
