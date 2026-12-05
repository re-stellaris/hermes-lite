"""Three-level skill loading from directories containing ``SKILL.md``.

The Hermes playbook calls for a progressive-disclosure catalog, not a pile of
prompts:

* **Level 0** (:meth:`SkillCatalog.catalog_text`) exposes only ``name`` and
  ``description`` under a hard character budget.  With a hundred skills installed
  the system prompt grows by a few thousand characters, never by the size of the
  skill bodies.
* **Level 1** (:meth:`SkillCatalog.load`) reads the full ``SKILL.md`` plus the
  list of reference files so the agent can decide whether to open them.
* **Level 2** (:meth:`SkillCatalog.read_reference`) reads one referenced file on
  demand and refuses every path that escapes the skill directory.

Frontmatter is parsed by hand instead of PyYAML: the project is stdlib-only and
the skill format needs only five scalar/list keys.  Unknown keys are ignored on
purpose so community skills can carry editor metadata without breaking loading.

Provenance is part of the trust boundary.  The first root passed to the catalog
is the bundled/builtin root and is trusted by default; every later root (the
user/agent skills directory) must carry a ``.provenance.json`` with
``"scanned": true``.  A missing or malformed provenance file means *not
scanned*, which makes the skill invisible and unloadable.  Failing closed is the
whole point: a skill that was dropped into the directory behind the installer's
back must never reach the model.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterator

from ..errors import SkillError
from ..governance.threats import ThreatScanner

# Only these frontmatter keys are consumed.  Everything else is deliberately
# dropped instead of being carried around as arbitrary metadata.
_META_KEYS = ("name", "description", "license", "environments")
_PROVENANCE_SOURCES = frozenset({"builtin", "trusted", "user", "agent", "community"})


@dataclass
class SkillMeta:
    """Metadata for one installed skill.

    ``name`` is the *frontmatter* name, not the directory name: the directory is
    only an on-disk implementation detail and may have been renamed by a user.
    ``root`` records which catalog root produced the entry so callers (the
    Curator) can put an archived skill back where it came from.
    """

    name: str
    description: str
    dir: Path
    path: Path
    root: Path
    provenance: str = "unknown"  # builtin | user | agent | community (trusted allowed too)
    license: str = ""
    environments: list[str] = field(default_factory=list)
    scanned: bool = True
    installed_at: str = ""
    status: str = "active"  # active | stale | archived


@dataclass
class SkillContent:
    """Level-1 content: frontmatter-derived metadata, body, and reference paths."""

    meta: SkillMeta
    body: str
    # Relative POSIX paths, recursive and sorted, excluding SKILL.md itself and
    # the provenance file.  Callers use these with read_reference().
    references: list[str]


def _strip_quotes(value: str) -> str:
    """Remove one layer of matching quotes and unescape the common sequences."""

    value = value.strip()
    if len(value) < 2 or value[0] != value[-1] or value[0] not in {'"', "'"}:
        return value
    quote = value[0]
    inner = value[1:-1]
    if quote == "'":
        return inner.replace("\\'", "'").replace("\\\\", "\\")
    out: list[str] = []
    i = 0
    escapes = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
    while i < len(inner):
        char = inner[i]
        if char == "\\" and i + 1 < len(inner):
            nxt = inner[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
                continue
        out.append(char)
        i += 1
    return "".join(out)


def _split_inline_list(raw: str) -> list[str]:
    """Split ``[a, "b, c", d]`` without being fooled by commas in quotes."""

    inner = raw.strip()[1:-1].strip()
    if not inner:
        return []
    items: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    escaped = False
    for char in inner:
        if escaped:
            buf.append(char)
            escaped = False
            continue
        if quote == '"' and char == "\\":
            buf.append(char)
            escaped = True
            continue
        if quote is not None:
            buf.append(char)
            if char == quote:
                quote = None
            continue
        if char in {'"', "'"}:
            quote = char
            buf.append(char)
            continue
        if char == ",":
            items.append("".join(buf))
            buf = []
            continue
        buf.append(char)
    items.append("".join(buf))
    out: list[str] = []
    for item in items:
        cleaned = _strip_quotes(item)
        if cleaned:
            out.append(cleaned)
    return out


def _parse_frontmatter_lines(lines: list[str]) -> dict[str, Any]:
    """Parse the small YAML subset used by SKILL.md files.

    Supported: ``key: value``, quoted scalars, inline lists, and block lists
    introduced by an empty value followed by ``- item`` lines.  Nested maps and
    multi-line scalars are intentionally unsupported; a skill that needs them
    can put that material in a reference file.
    """

    values: dict[str, Any] = {}
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if ":" not in raw:
            i += 1
            continue
        key, _, rest = raw.partition(":")
        key = key.strip().lower()
        rest = rest.strip()

        if rest == "":
            # A block list: consume following "- item" lines.  Blank lines are
            # tolerated between items, and the scan stops at the first key.
            items: list[str] = []
            j = i + 1
            while j < len(lines):
                candidate = lines[j]
                candidate_stripped = candidate.strip()
                if not candidate_stripped:
                    j += 1
                    continue
                if candidate_stripped.startswith("-") and (
                    len(candidate_stripped) == 1 or candidate_stripped[1].isspace()
                ):
                    item = _strip_quotes(candidate_stripped[1:].strip())
                    if item:
                        items.append(item)
                    j += 1
                    continue
                break
            if items:
                values[key] = items
                i = j
                continue
            values[key] = ""
            i += 1
            continue

        if rest.startswith("[") and rest.endswith("]"):
            values[key] = _split_inline_list(rest)
        else:
            values[key] = _strip_quotes(rest)
        i += 1
    return values


def _coerce_meta(values: dict[str, Any]) -> dict[str, Any]:
    """Reduce parsed frontmatter to the five keys the catalog understands."""

    out: dict[str, Any] = {}
    for key in _META_KEYS:
        if key not in values:
            continue
        value = values[key]
        if key == "environments":
            if isinstance(value, list):
                envs = [str(item).strip() for item in value if str(item).strip()]
            else:
                text = str(value).strip()
                # Also accept a plain comma-separated scalar; it is a common
                # shorthand even though the documented form is a list.
                envs = [part.strip() for part in text.split(",") if part.strip()] if text else []
            out[key] = envs
        elif isinstance(value, list):
            # A accidentally-listy scalar is flattened rather than dropped.
            out[key] = ", ".join(str(item) for item in value)
        else:
            out[key] = str(value).strip()
    return out


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split ``---`` frontmatter from the body, hand-parsed and stdlib-only.

    Returns ``({}, text)`` when there is no complete frontmatter block, which
    naturally makes such a directory fail the name/description requirement.
    The parser is intentionally forgiving: malformed lines are ignored rather
    than raising, because a broken community skill must not break the catalog.
    """

    text = text.lstrip("\ufeff")
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, text

    closing: int | None = None
    for index in range(1, len(lines)):
        if lines[index].strip() in {"---", "..."}:
            closing = index
            break
    if closing is None:
        return {}, text

    raw_lines = [line.rstrip("\r\n") for line in lines[1:closing]]
    body = "".join(lines[closing + 1 :])
    # Drop exactly one separator newline; preserve the rest of the body as-is.
    if body.startswith("\r\n"):
        body = body[2:]
    elif body.startswith(("\n", "\r")):
        body = body[1:]
    return _parse_frontmatter_lines(raw_lines), body


def _iter_files(base: Path) -> Iterator[Path]:
    """Yield regular files under *base*, never following symlinked directories.

    Shared with the installer so scanning, copying, and digesting all agree on
    the exact set of files that make up a skill.  Symlinks are skipped to avoid
    silently pulling a file from outside the skill directory into a scan or a
    package.
    """

    if not base.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = sorted(
            name for name in dirnames if not (Path(dirpath) / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if path.is_file() and not path.is_symlink():
                yield path


def _one_line(text: str) -> str:
    """Collapse whitespace so one skill can never inject extra catalog lines."""

    return " ".join(str(text).split())


def _read_provenance(skill_dir: Path) -> dict[str, Any] | None:
    """Read ``.provenance.json``; return None when it is missing/unreadable."""

    path = skill_dir / ".provenance.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_skill(root: Path, skill_dir: Path, *, builtin: bool) -> tuple[SkillMeta, str] | None:
    """Load metadata + body for one directory, or ``None`` if it is not a skill."""

    path = skill_dir / "SKILL.md"
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    values, body = split_frontmatter(text)
    front = _coerce_meta(values)
    name = str(front.get("name", "")).strip()
    description = str(front.get("description", "")).strip()
    if not name or not description:
        # The playbook's minimum contract is name + description.  A directory
        # missing either is skipped, not reported, so a half-written skill does
        # not spam every refresh.
        return None

    provenance = "builtin" if builtin else "unknown"
    scanned = builtin
    installed_at = ""
    payload = _read_provenance(skill_dir)
    if payload is not None:
        # A provenance file is authoritative even in the builtin root: an
        # explicitly unscanned file makes the skill invisible everywhere.
        scanned = payload.get("scanned") is True
        source = str(payload.get("source") or "").strip().lower()
        if source in _PROVENANCE_SOURCES:
            provenance = source
        elif source:
            provenance = "unknown"
        installed_at = str(payload.get("installed_at") or "")

    meta = SkillMeta(
        name=name,
        description=description,
        dir=skill_dir,
        path=path,
        root=root,
        provenance=provenance,
        license=str(front.get("license", "")),
        environments=list(front.get("environments", [])),
        scanned=scanned,
        installed_at=installed_at,
    )
    return meta, body


class SkillCatalog:
    """Catalog over one or more skill roots, scanned lazily and disclosed in levels.

    ``roots`` is ordered: the first root is the bundled/builtin root, later roots
    are user/agent/community installs.  A later root wins on a name collision and
    its provenance is recorded on the resulting :class:`SkillMeta`.
    """

    def __init__(
        self,
        roots: list[Path],
        *,
        scanner: ThreatScanner | None = None,
        catalog_char_budget: int = 6000,
        environment: str = "",
    ) -> None:
        self._roots = [Path(root) for root in roots]
        self.scanner = scanner
        self._budget = max(0, int(catalog_char_budget))
        self.environment = (environment or "").strip()
        self._entries: dict[str, SkillMeta] = {}
        # Scan immediately so a freshly constructed catalog is useful; explicit
        # refresh() is still how callers pick up installs made after this point.
        self.refresh()

    @property
    def roots(self) -> list[Path]:
        """Return a copy of the configured roots (first one is builtin)."""

        return list(self._roots)

    def refresh(self) -> int:
        """Rescan every root and return the number of usable (scanned) skills.

        Directories that are hidden (dot-prefixed), symlinked, lack a valid
        ``SKILL.md``, or carry no provenance in a non-builtin root are ignored.
        Entries hidden only by environment gating are still counted: they are
        scanned and known, just not advertised in this environment.
        """

        entries: dict[str, SkillMeta] = {}
        for index, root in enumerate(self._roots):
            if not root.is_dir():
                continue
            try:
                children = sorted(root.iterdir(), key=lambda child: child.name)
            except OSError:
                continue
            for child in children:
                if not child.is_dir() or child.is_symlink():
                    continue
                if child.name.startswith("."):
                    # .staging/.quarantine/.snapshots are installer internals,
                    # never skills.
                    continue
                loaded = _read_skill(root, child, builtin=(index == 0))
                if loaded is None:
                    continue
                meta, _body = loaded
                # Later roots override earlier roots on the same frontmatter name.
                entries[meta.name] = meta
        self._entries = entries
        return sum(1 for meta in entries.values() if meta.scanned)

    def list(self, *, include_hidden: bool = False) -> list[SkillMeta]:
        """Return usable skills sorted by name.

        Environment-gated skills are omitted unless *include_hidden* is true.
        Unscanned skills are never returned, even when hidden entries are
        requested: they are unavailable rather than merely filtered.
        """

        visible: list[SkillMeta] = []
        for meta in self._entries.values():
            if not meta.scanned:
                continue
            if not self._environment_allows(meta):
                if include_hidden:
                    visible.append(meta)
                continue
            visible.append(meta)
        visible.sort(key=lambda meta: meta.name)
        return visible

    def get(self, name: str) -> SkillMeta | None:
        """Look up a scanned skill by its frontmatter name.

        Environment-gated skills are returned (``load`` then explains why they
        cannot be used).  Unscanned skills return ``None``.
        """

        meta = self._entries.get(name)
        if meta is None or not meta.scanned:
            return None
        return meta

    def catalog_text(self) -> str:
        """Render Level 0: ``- name: description`` lines under the char budget.

        The body is never read or concatenated here.  When the full catalog
        exceeds the budget, whole lines are kept from the front and a single
        ``… (N more skills)`` marker replaces the tail, so the result stays
        bounded and the model still knows the catalog was truncated.
        """

        metas = self.list()
        if not metas:
            return ""
        lines = [f"- {meta.name}: {_one_line(meta.description)}" for meta in metas]
        full = "\n".join(lines)
        if len(full) <= self._budget:
            return full

        # Find the largest prefix that fits together with the "more" marker.
        for keep in range(len(lines), -1, -1):
            more = len(lines) - keep
            if more == 0:
                candidate = "\n".join(lines[:keep])
            else:
                candidate = "\n".join(lines[:keep] + [f"… ({more} more skills)"])
            if len(candidate) <= self._budget:
                return candidate
        # Budget smaller than the marker itself: still return a bounded string.
        return f"… ({len(lines)} more skills)"[: self._budget]

    def load(self, name: str) -> SkillContent:
        """Read Level 1: full body and the recursive list of reference files."""

        meta = self._require_usable(name)
        try:
            text = meta.path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise SkillError(f"cannot read SKILL.md for {name!r}: {exc}") from exc
        _values, body = split_frontmatter(text)
        references = self._references(meta)
        if self.scanner is not None:
            # Defense in depth: installation is the primary choke point, but a
            # caller that supplies a scanner gets a second chance before the
            # body is handed to the model.
            result = self.scanner.scan(body)
            if result.blocked:
                raise SkillError(
                    f"skill {name!r} failed threat scan: {result.summary()}"
                )
        return SkillContent(meta=meta, body=body, references=references)

    def read_reference(self, name: str, rel_path: str) -> str:
        """Read Level 2: one file inside the skill directory, on demand.

        Absolute paths, any ``..`` component, Windows drive/UNC paths, and
        symlink escapes are rejected with :class:`SkillError` before touching
        the filesystem.  Files in subdirectories such as ``references/foo.md``
        are allowed; the path is normalised to POSIX form first.
        """

        meta = self._require_usable(name)
        raw = (rel_path or "").strip()
        if not raw:
            raise SkillError("reference path must not be empty")

        normalised = raw.replace("\\", "/")
        posix = PurePosixPath(normalised)
        if (
            posix.is_absolute()
            or posix.anchor
            or PureWindowsPath(raw).drive
            or PureWindowsPath(raw).is_absolute()
        ):
            raise SkillError(f"reference path must be relative: {rel_path!r}")
        if any(part == ".." for part in posix.parts):
            raise SkillError(f"reference path may not contain '..': {rel_path!r}")

        try:
            base = meta.dir.resolve()
            target = (base / Path(*posix.parts)).resolve()
        except (OSError, ValueError) as exc:
            raise SkillError(f"cannot resolve reference {rel_path!r}: {exc}") from exc
        if not target.is_relative_to(base):
            raise SkillError(f"reference path escapes skill {name!r}: {rel_path!r}")
        if not target.is_file():
            raise SkillError(f"reference not found in skill {name!r}: {rel_path!r}")
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise SkillError(f"cannot read reference {rel_path!r}: {exc}") from exc
        if self.scanner is not None:
            result = self.scanner.scan(text)
            if result.blocked:
                raise SkillError(
                    f"reference {rel_path!r} failed threat scan: {result.summary()}"
                )
        return text

    # -- internals -----------------------------------------------------------
    def _environment_allows(self, meta: SkillMeta) -> bool:
        if not meta.environments:
            return True
        current = self.environment.casefold()
        if not current:
            return False
        return any(str(env).strip().casefold() == current for env in meta.environments)

    def _require_usable(self, name: str) -> SkillMeta:
        meta = self._entries.get(name)
        if meta is None:
            raise SkillError(f"unknown skill: {name!r}")
        if not meta.scanned:
            raise SkillError(f"skill {name!r} has not been scanned and is unavailable")
        if not self._environment_allows(meta):
            envs = ", ".join(meta.environments)
            raise SkillError(
                f"skill {name!r} is unavailable in environment {self.environment!r} "
                f"(supports: {envs})"
            )
        return meta

    def _references(self, meta: SkillMeta) -> list[str]:
        provenance_path = (meta.dir / ".provenance.json").resolve()
        skill_path = meta.path.resolve()
        refs: list[str] = []
        for path in _iter_files(meta.dir):
            if path.resolve() in {skill_path, provenance_path}:
                continue
            try:
                rel = path.relative_to(meta.dir)
            except ValueError:
                continue
            refs.append(rel.as_posix())
        refs.sort()
        return refs


__all__ = ["SkillCatalog", "SkillContent", "SkillMeta", "split_frontmatter"]
