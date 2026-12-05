"""Semantic memory: ``MEMORY.md`` + ``USER.md`` with frozen snapshots.

Design notes
------------
* **Write-through, read-frozen.** A session begins by reading both files once
  and keeping an in-memory snapshot. Later writes hit the disk immediately, but
  the snapshot is immutable until the next ``begin_session()``. This is what
  preserves the provider's prefix cache: the system prompt prefix never changes
  mid-session just because the agent learned something.
* **Character budgets, not tokens.** ``2200`` / ``1375`` are character counts,
  so switching models never silently changes how much memory fits.
* **Two independent guards.** The threat scanner blocks high-severity writes;
  medium findings are still shown in the snapshot as ``[BLOCKED: rule]`` while
  the on-disk file keeps the original text for a human to inspect.
* **External edits are sacred.** If another process changed the file after our
  baseline hash was taken, we back it up to ``*.bak`` and refuse to overwrite
  until ``accept_external()`` is called. Parsing failures follow the same rule.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

from ..governance.threats import ThreatScanner

_MEMORY = "MEMORY"
_USER = "USER"
_TARGETS = (_MEMORY, _USER)
_TITLES = {
    _MEMORY: ("Agent memory", "MEMORY.md"),
    _USER: ("User profile", "USER.md"),
}


@dataclass
class WriteResult:
    """Outcome of a semantic-memory write.

    ``chars`` is the size of the content that was written *or attempted*.
    ``limit`` is the active budget for the target.
    """

    ok: bool
    target: str
    chars: int
    limit: int
    reason: str = ""
    blocked_findings: list[str] = field(default_factory=list)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` via a same-directory temp file + os.replace.

    Same-directory matters: ``os.replace`` is only atomic within one filesystem.
    On any failure the temp file is removed so a half-written memory file can
    never be left behind.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


class SemanticMemory:
    """Read/Write ``MEMORY.md`` and ``USER.md`` with frozen session snapshots."""

    def __init__(
        self,
        memory_file: Path,
        user_file: Path,
        *,
        memory_limit: int = 2200,
        user_limit: int = 1375,
        scanner: ThreatScanner | None = None,
    ) -> None:
        self.memory_file = Path(memory_file)
        self.user_file = Path(user_file)
        self.memory_limit = int(memory_limit)
        self.user_limit = int(user_limit)
        # A strict scanner is the safe default: memory writes are the highest
        # leverage place for a prompt injection to persist itself.
        self.scanner = scanner if scanner is not None else ThreatScanner(scope="strict")
        self._lock = threading.RLock()
        self._begun = False
        self._snapshots: dict[str, str] = {}
        self._snapshot_errors: dict[str, str] = {}
        self._baselines: dict[str, str] = {}
        self._parse_errors: dict[str, str] = {}
        self._external_conflicts: set[str] = set()

    # ------------------------------------------------------------------
    # Targets
    # ------------------------------------------------------------------
    def _normalize(self, target: str) -> str:
        if not isinstance(target, str):
            raise ValueError(f"unknown memory target {target!r}; expected 'MEMORY' or 'USER'")
        key = target.strip().upper()
        if key not in _TARGETS:
            raise ValueError(f"unknown memory target {target!r}; expected 'MEMORY' or 'USER'")
        return key

    def _path(self, target: str) -> Path:
        return self.memory_file if target == _MEMORY else self.user_file

    def _limit(self, target: str) -> int:
        return self.memory_limit if target == _MEMORY else self.user_limit

    def _load(self, target: str) -> tuple[bytes, str, str | None, bool]:
        """Return ``(raw_bytes, text, error, backupable)`` for a target.

        Missing files are treated as empty memory. Decode failures keep the raw
        bytes so they can be copied to ``.bak``; they must never be overwritten
        silently.
        """
        path = self._path(target)
        # Read bytes so the baseline hash and any .bak copy are byte-exact;
        # decode explicitly as UTF-8 (never rely on the platform locale).
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return b"", "", None, False
        except OSError as exc:
            return b"", "", f"read failed: {exc}", False
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return data, "", f"invalid utf-8: {exc}", True
        return data, text, None, False

    def _backup(self, target: str, data: bytes) -> None:
        path = self._path(target)
        bak = path.with_name(path.name + ".bak")
        _atomic_write(bak, data)

    def _bak_path(self, target: str) -> Path:
        path = self._path(target)
        return path.with_name(path.name + ".bak")

    # ------------------------------------------------------------------
    # Session snapshot
    # ------------------------------------------------------------------
    def begin_session(self) -> None:
        """Freeze the current files into a read-only snapshot for this session.

        This is the only place the files are read for prompt injection. Writes
        that happen later deliberately do not refresh the snapshot (prefix
        cache), so callers must call this again at the next session boundary.
        """
        with self._lock:
            self._snapshots.clear()
            self._snapshot_errors.clear()
            self._parse_errors.clear()
            self._external_conflicts.clear()
            for target in _TARGETS:
                data, text, error, backupable = self._load(target)
                self._baselines[target] = _sha256(data)
                if error is None:
                    self._snapshots[target] = text
                    continue
                self._parse_errors[target] = error
                self._snapshots[target] = ""
                self._snapshot_errors[target] = error
                if backupable:
                    try:
                        self._backup(target, data)
                    except OSError:
                        pass
            self._begun = True

    def snapshot(self) -> str:
        """Return the frozen, sanitised prompt block; ``""`` before a session."""
        with self._lock:
            if not self._begun:
                return ""
            lines: list[str] = []
            for target in _TARGETS:
                title, filename = _TITLES[target]
                raw_text = self._snapshots.get(target, "")
                limit = self._limit(target)
                lines.append(f"## {title} ({filename}, {len(raw_text)}/{limit} chars)")
                error = self._snapshot_errors.get(target)
                if error is not None:
                    lines.append(f"（无法解析：{filename}.bak 已备份）")
                    continue
                if not raw_text:
                    lines.append("（空）")
                    continue
                # Sanitise every finding, including medium-severity ones:
                # the model should see the redaction, the human keeps the file.
                lines.append(self.scanner.scan(raw_text).sanitize())
            return "\n".join(lines)

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------
    def raw(self, target: str) -> str:
        """Return the current on-disk content (not the frozen snapshot)."""
        key = self._normalize(target)
        with self._lock:
            _, text, error, _ = self._load(key)
            return "" if error is not None else text

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    def _precheck(self, target: str, content: str, limit: int) -> WriteResult | None:
        """Shared guards for write/append; returns a rejection or ``None``."""
        path = self._path(target)
        if target in self._parse_errors:
            return WriteResult(
                False,
                target,
                len(content),
                limit,
                f"cannot parse {path.name}: {self._parse_errors[target]}; refusing to overwrite "
                f"(original backed up to {path.name}.bak)",
            )
        if target in self._external_conflicts:
            return WriteResult(
                False,
                target,
                len(content),
                limit,
                f"external modification detected in {path.name}; current contents backed up to "
                f"{path.name}.bak; call accept_external() before writing",
            )

        # Compare the live file with the hash frozen at begin_session. This is
        # the only way to notice another process (or a human editor) touching
        # the file while we hold a stale in-memory view.
        if target in self._baselines:
            data, _, error, _ = self._load(target)
            if error is not None:
                self._parse_errors[target] = error
                if error.startswith("invalid utf-8"):
                    try:
                        self._backup(target, data)
                    except OSError:
                        pass
                return WriteResult(
                    False,
                    target,
                    len(content),
                    limit,
                    f"cannot read {path.name}: {error}; refusing to overwrite",
                )
            if _sha256(data) != self._baselines[target]:
                self._external_conflicts.add(target)
                try:
                    self._backup(target, data)
                except OSError:
                    pass
                return WriteResult(
                    False,
                    target,
                    len(content),
                    limit,
                    f"external modification detected in {path.name}; current contents backed up to "
                    f"{path.name}.bak; call accept_external() before writing",
                )

        scan = self.scanner.scan(content)
        if scan.blocked:
            # High-severity findings never reach disk. Medium findings are
            # allowed on disk but redacted in the frozen snapshot.
            return WriteResult(
                False,
                target,
                len(content),
                limit,
                f"threat scan blocked: {scan.summary()}",
                [finding.rule for finding in scan.findings],
            )

        if len(content) > limit:
            return WriteResult(
                False,
                target,
                len(content),
                limit,
                f"budget exceeded: {len(content)}/{limit} chars (limit {limit}); not written",
            )
        return None

    def write(self, target: str, content: str, *, source: str = "agent") -> WriteResult:
        """Replace a target file atomically, if it passes every guard.

        ``source`` is provenance for callers; rejection reasons are returned in
        the :class:`WriteResult` rather than raised so the agent loop can react.
        """
        key = self._normalize(target)
        text = "" if content is None else str(content)
        limit = self._limit(key)
        path = self._path(key)
        with self._lock:
            rejection = self._precheck(key, text, limit)
            if rejection is not None:
                return rejection
            try:
                _atomic_write(path, text.encode("utf-8"))
            except OSError as exc:
                return WriteResult(
                    False,
                    key,
                    len(text),
                    limit,
                    f"write failed for {path.name}: {exc}; previous contents preserved",
                )
            # Our own write becomes the new baseline, otherwise the next write
            # would look like an external edit.
            self._baselines[key] = _sha256(text.encode("utf-8"))
            self._parse_errors.pop(key, None)
            self._external_conflicts.discard(key)
            return WriteResult(True, key, len(text), limit)

    def append(self, target: str, text: str, *, source: str = "agent") -> WriteResult:
        """Append ``text`` literally to the live file and persist it.

        No newline is inserted: the caller decides the formatting, keeping
        character-budget accounting predictable.
        """
        key = self._normalize(target)
        addition = "" if text is None else str(text)
        limit = self._limit(key)
        with self._lock:
            _, current, error, _ = self._load(key)
            if error is not None:
                # Delegate to write() so parse/external guards produce one
                # consistent rejection message.
                return self.write(key, addition, source=source)
            return self.write(key, current + addition, source=source)

    # ------------------------------------------------------------------
    # External edits
    # ------------------------------------------------------------------
    def accept_external(self) -> None:
        """Accept on-disk changes, rebuild baselines, and remove stale ``.bak``.

        The frozen prompt snapshot is intentionally left alone; only the next
        ``begin_session()`` refreshes what the model sees.
        """
        with self._lock:
            for target in _TARGETS:
                data, _, error, backupable = self._load(target)
                self._baselines[target] = _sha256(data)
                self._external_conflicts.discard(target)
                bak = self._bak_path(target)
                if error is not None:
                    self._parse_errors[target] = error
                    if backupable:
                        try:
                            self._backup(target, data)
                        except OSError:
                            pass
                    continue
                self._parse_errors.pop(target, None)
                try:
                    bak.unlink(missing_ok=True)
                except OSError:
                    pass
