"""Skill Curator: a conservative, reversible maintenance state machine.

The Curator only *maintains*; it never learns.  Its first stage is a pure
function of recorded timestamps:

    active --(stale_days unused)--> stale --(archive_days unused)--> archived
    mark_used()                           --(any used skill)--> active

Pinned skills never move.  A skill that has never been used is measured from
its ``created_at`` and is not archived before ``min_age_days``.  Freshly
installed skills get a seven-day grace period regardless of thresholds.

Archiving is deliberately non-destructive: the whole skill directory is moved
under ``archive_root/<name>-<timestamp>/`` and the catalog is refreshed.  Before
the first move of a maintenance run the affected skill roots are packed into a
``.tar.gz`` snapshot.  ``dry_run=True`` (the default) computes the same plan,
changes nothing, and writes no state, so operators can preview a run.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tarfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .loader import SkillCatalog, SkillMeta

_IDLE_MIN = timedelta(hours=2)
_NEW_SKILL_GRACE_DAYS = 7.0
_VALID_STATUS = frozenset({"active", "stale", "archived"})


@dataclass
class CuratorReport:
    """Result of one :meth:`Curator.tick` run."""

    scanned: int = 0
    stale: list[str] = field(default_factory=list)
    archived: list[str] = field(default_factory=list)
    restored: list[str] = field(default_factory=list)
    skipped_pinned: list[str] = field(default_factory=list)
    snapshot: str | None = None
    dry_run: bool = False
    notes: list[str] = field(default_factory=list)


def _utc(value: datetime) -> datetime:
    """Normalise a datetime to aware UTC; naive values are assumed UTC."""

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt(value: object) -> datetime | None:
    """Parse an ISO-8601 timestamp from JSON, or return None when unusable."""

    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return _utc(value)
    text = str(value).strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        return _utc(datetime.fromisoformat(text))
    except ValueError:
        return None


class Curator:
    """Maintain skill activity state, archive unused skills, and restore them."""

    def __init__(
        self,
        catalog: SkillCatalog,
        *,
        state_file: Path,
        archive_root: Path,
        snapshot_dir: Path,
        stale_days: int = 14,
        archive_days: int = 30,
        min_age_days: int = 14,
        min_run_interval_days: int = 7,
    ) -> None:
        self.catalog = catalog
        self.state_file = Path(state_file)
        self.archive_root = Path(archive_root)
        self.snapshot_dir = Path(snapshot_dir)
        self.stale_days = int(stale_days)
        self.archive_days = int(archive_days)
        self.min_age_days = int(min_age_days)
        self.min_run_interval_days = int(min_run_interval_days)
        # Remember where an archive came from for same-process restores; after
        # a restart restore() falls back to the last catalog root (the user
        # skills root) so archived agent skills still come home.
        self._archive_origins: dict[str, Path] = {}
        self.last_snapshot: Path | None = None
        self._state = self._load_state()

    # -- public API ----------------------------------------------------------
    def mark_used(self, name: str, when: datetime | None = None) -> None:
        """Record use and immediately revive the skill to ``active``.

        Reviving an archived skill also tries to move its directory back so the
        recorded ``active`` status is not a lie; if that fails the state remains
        active and :meth:`restore` can be retried.
        """

        used_at = _utc(when) if when is not None else _now()
        entry = self._ensure_entry(name, now=used_at)
        was_archived = entry.get("status") == "archived"
        # Keep the caller's wall-clock representation in the JSON file; only
        # arithmetic is normalised to UTC.  This makes timestamps round-trip for
        # callers that pass naive datetimes.
        entry["last_used_at"] = (when.isoformat() if when is not None else used_at.isoformat())
        entry["status"] = "active"
        self._save_state()
        if was_archived and self._restore_dir(name):
            self.catalog.refresh()

    def should_run(
        self,
        *,
        now: datetime | None = None,
        idle_since: datetime | None = None,
    ) -> tuple[bool, str]:
        """Return ``(due, reason)`` for the 7-day + 2-hour maintenance gate.

        Order matches the playbook: never-run wins (the first run is always
        allowed), then the minimum interval, then the idle requirement.
        """

        current = _utc(now) if now is not None else _now()
        last_run = _parse_dt(self._state.get("last_run_at"))
        if last_run is None:
            return True, "curator has never run"
        elapsed = current - last_run
        if elapsed < timedelta(days=self.min_run_interval_days):
            days = elapsed.total_seconds() / 86400.0
            return (
                False,
                f"last curator run was {days:.1f} days ago; "
                f"minimum interval is {self.min_run_interval_days} days",
            )
        if idle_since is not None:
            idle = current - _utc(idle_since)
            if idle < _IDLE_MIN:
                hours = idle.total_seconds() / 3600.0
                return False, f"agent has only been idle for {hours:.1f}h; need at least 2h"
        return True, "curator is due"

    def tick(
        self,
        *,
        now: datetime | None = None,
        dry_run: bool = True,
    ) -> CuratorReport:
        """Run one maintenance pass.

        ``dry_run=True`` is the default and guarantees no filesystem or state
        changes.  The first ever non-dry run only records ``last_run_at``: this
        gives freshly installed or upgraded skills a full cycle before any
        maintenance decision can touch them.
        """

        raw_now = now if now is not None else _now()
        current = _utc(raw_now)
        report = CuratorReport(dry_run=bool(dry_run))

        # A tick is also a cheap place to notice skills installed since the last
        # run; refresh reads only SKILL.md/frontmatter, not full bodies.
        self.catalog.refresh()
        metas: dict[str, SkillMeta] = {meta.name: meta for meta in self.catalog.list()}
        report.scanned = len(metas)

        # Work on a copy for dry runs so the in-memory state cannot drift.
        state = copy.deepcopy(self._state) if dry_run else self._state
        state.setdefault("skills", {})
        state.setdefault("last_run_at", None)
        for name, meta in metas.items():
            self._ensure_entry_in(state, name, meta=meta, now=current)

        if _parse_dt(state.get("last_run_at")) is None and not dry_run:
            state["last_run_at"] = raw_now.isoformat()
            self._state = state
            self._save_state()
            report.notes.append(
                "first curator run: recorded the timestamp only; no skills were changed"
            )
            young = [
                name
                for name, entry in state.get("skills", {}).items()
                if isinstance(entry, dict)
                and _parse_dt(entry.get("created_at")) is not None
                and (current - _parse_dt(entry["created_at"])).total_seconds() / 86400.0
                < _NEW_SKILL_GRACE_DAYS
            ]
            if young:
                report.notes.append(self._grace_note(young))
            return report

        stale_plan: list[str] = []
        archive_plan: list[str] = []
        grace_skipped: list[str] = []
        pinned_skipped: list[str] = []
        idle_days: dict[str, float] = {}

        for name in sorted(metas):
            meta = metas[name]
            entry = state["skills"][name]
            status = str(entry.get("status", "active"))
            if status not in _VALID_STATUS:
                status = "active"
                entry["status"] = status
            if status == "archived":
                # The directory should not be in the catalog anymore; leave the
                # archived record alone until restore() is called.
                continue

            created = _parse_dt(entry.get("created_at")) or current
            last_used = _parse_dt(entry.get("last_used_at"))
            anchor = last_used or created
            age_days = (current - created).total_seconds() / 86400.0
            unused_days = (current - anchor).total_seconds() / 86400.0
            idle_days[name] = unused_days

            would_stale = unused_days >= self.stale_days
            would_archive = unused_days >= self.archive_days
            if last_used is None and age_days < self.min_age_days:
                # A brand-new, never-used skill cannot be archived early even if
                # archive_days is configured aggressively.
                would_archive = False

            if bool(entry.get("pinned", False)):
                if would_stale or would_archive:
                    pinned_skipped.append(name)
                continue

            archive_allowed = would_archive
            if archive_allowed and age_days < _NEW_SKILL_GRACE_DAYS:
                # New installs/upgrades get one quiet week so a first tick can
                # never quietly remove something the user just installed.  The
                # skill is left untouched rather than merely un-archived.
                grace_skipped.append(name)
                continue

            if archive_allowed:
                archive_plan.append(name)
            elif would_stale and status != "stale":
                stale_plan.append(name)

        report.skipped_pinned = pinned_skipped

        if dry_run:
            report.stale = stale_plan
            report.archived = archive_plan
            report.notes.append("dry run: no files or curator state were changed")
            if grace_skipped:
                report.notes.append(self._grace_note(grace_skipped))
            if pinned_skipped:
                report.notes.append(self._pinned_note(pinned_skipped))
            return report

        snapshot_path: Path | None = None
        if archive_plan:
            snapshot_path = self._snapshot_roots(metas, archive_plan, current)
            if snapshot_path is None:
                # No snapshot, no archive: reversible or nothing.
                report.notes.append("snapshot failed; archiving was aborted for this run")
                for name in archive_plan:
                    if idle_days.get(name, 0.0) >= self.stale_days:
                        stale_plan.append(name)
                archive_plan = []
            else:
                report.snapshot = str(snapshot_path)

        archived: list[str] = []
        for name in archive_plan:
            meta = metas[name]
            entry = state["skills"][name]
            try:
                destination = self._archive_skill(meta, current)
            except OSError as exc:
                report.notes.append(f"could not archive {name!r}: {exc}")
                if idle_days.get(name, 0.0) >= self.stale_days:
                    entry["status"] = "stale"
                    stale_plan.append(name)
                else:
                    entry["status"] = "active"
                continue
            entry["status"] = "archived"
            archived.append(name)
            self._archive_origins[destination.name] = Path(meta.root)

        stale: list[str] = []
        for name in stale_plan:
            if name in archived:
                continue
            state["skills"][name]["status"] = "stale"
            stale.append(name)

        state["last_run_at"] = raw_now.isoformat()
        self._state = state
        self._save_state()

        report.stale = stale
        report.archived = archived
        if grace_skipped:
            report.notes.append(self._grace_note(grace_skipped))
        if pinned_skipped:
            report.notes.append(self._pinned_note(pinned_skipped))
        if not metas:
            report.notes.append("no skills found")

        # Drop archived directories from the in-memory catalog immediately.  A
        # refresh also picks up installs made during the maintenance pass.
        self.catalog.refresh()
        for name in archived:
            self.catalog._entries.pop(name, None)
        return report

    def restore(self, name: str) -> bool:
        """Move the newest archive for *name* back and mark it active.

        Returns False when there is no archive, the destination already exists,
        or the move fails.  The catalog is refreshed on success so
        ``catalog.load(name)`` works immediately.
        """

        if not name:
            return False
        if not self._restore_dir(name):
            return False
        self.catalog.refresh()
        meta = self.catalog.get(name)
        entry = self._ensure_entry(name, meta=meta)
        entry["status"] = "active"
        self._save_state()
        return True

    def pin(self, name: str, pinned: bool = True) -> None:
        """Pin or unpin a skill; pinned skills are never staled or archived."""

        entry = self._ensure_entry(name)
        entry["pinned"] = bool(pinned)
        self._save_state()

    # -- state file ----------------------------------------------------------
    def _empty_state(self) -> dict:
        return {"skills": {}, "last_run_at": None}

    def _load_state(self) -> dict:
        """Load state; missing state is initialised from installed_at/mtime.

        A corrupt JSON file is copied to ``<state>.bak`` and replaced with a
        clean empty state.  Maintenance must never turn a bad state file into a
        crashed agent.
        """

        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.state_file.is_file():
            state = self._empty_state()
            for meta in self.catalog.list():
                state["skills"][meta.name] = self._entry_for_meta(meta)
            try:
                self._state = state
                self._save_state()
            except OSError:
                pass
            return state

        try:
            payload = json.loads(self.state_file.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("skills"), dict):
                raise ValueError("state file must contain a skills object")
            skills: dict[str, dict] = {}
            for name, entry in payload["skills"].items():
                if isinstance(name, str) and name:
                    skills[name] = self._normalise_entry(entry)
            return {"skills": skills, "last_run_at": payload.get("last_run_at")}
        except (OSError, ValueError, UnicodeDecodeError):
            self._backup_corrupt_state()
            state = self._empty_state()
            try:
                self._state = state
                self._save_state()
            except OSError:
                pass
            return state

    def _backup_corrupt_state(self) -> None:
        backup = Path(str(self.state_file) + ".bak")
        try:
            shutil.copy2(self.state_file, backup)
        except OSError:
            try:
                backup.write_bytes(self.state_file.read_bytes())
            except OSError:
                pass

    def _save_state(self) -> None:
        """Write state atomically via a temporary file + ``os.replace``."""

        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._state, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        temporary = self.state_file.with_name(
            f".{self.state_file.name}.{uuid.uuid4().hex}.tmp"
        )
        try:
            temporary.write_text(payload, encoding="utf-8", newline="\n")
            os.replace(temporary, self.state_file)
        finally:
            if temporary.exists():
                try:
                    temporary.unlink()
                except OSError:
                    pass

    def _normalise_entry(self, entry: object) -> dict:
        now = _now()
        if not isinstance(entry, dict):
            return {
                "created_at": now.isoformat(),
                "last_used_at": None,
                "pinned": False,
                "status": "active",
            }
        created = entry.get("created_at")
        if _parse_dt(created) is None:
            created = now.isoformat()
        last_used = entry.get("last_used_at")
        if last_used is not None and _parse_dt(last_used) is None:
            last_used = None
        status = str(entry.get("status", "active")).lower()
        if status not in _VALID_STATUS:
            status = "active"
        return {
            "created_at": created,
            "last_used_at": last_used,
            "pinned": bool(entry.get("pinned", False)),
            "status": status,
        }

    def _entry_for_meta(self, meta: SkillMeta, now: datetime | None = None) -> dict:
        installed = _parse_dt(meta.installed_at)
        if installed is not None:
            # Preserve the provenance string verbatim (including a trailing Z);
            # parsing is only needed for the age arithmetic.
            created_value = meta.installed_at.strip()
        else:
            try:
                created = datetime.fromtimestamp(meta.dir.stat().st_mtime, tz=timezone.utc)
                created_value = created.isoformat()
            except OSError:
                created = _utc(now) if now is not None else _now()
                created_value = created.isoformat()
        return {
            "created_at": created_value,
            "last_used_at": None,
            "pinned": False,
            "status": "active",
        }

    def _ensure_entry(
        self,
        name: str,
        *,
        meta: SkillMeta | None = None,
        now: datetime | None = None,
    ) -> dict:
        return self._ensure_entry_in(self._state, name, meta=meta, now=now)

    def _ensure_entry_in(
        self,
        state: dict,
        name: str,
        *,
        meta: SkillMeta | None = None,
        now: datetime | None = None,
    ) -> dict:
        skills = state.setdefault("skills", {})
        current = _utc(now) if now is not None else _now()
        entry = skills.get(name)
        if entry is None:
            resolved = meta if meta is not None else self.catalog.get(name)
            entry = (
                self._entry_for_meta(resolved, current)
                if resolved is not None
                else {
                    "created_at": current.isoformat(),
                    "last_used_at": None,
                    "pinned": False,
                    "status": "active",
                }
            )
            skills[name] = entry
            return entry
        if not isinstance(entry, dict):
            entry = {
                "created_at": current.isoformat(),
                "last_used_at": None,
                "pinned": False,
                "status": "active",
            }
            skills[name] = entry
            return entry
        entry.setdefault("created_at", current.isoformat())
        entry.setdefault("last_used_at", None)
        entry.setdefault("pinned", False)
        if entry.get("status") not in _VALID_STATUS:
            entry["status"] = "active"
        return entry

    # -- archive / restore ---------------------------------------------------
    def _snapshot_roots(
        self,
        metas: dict[str, SkillMeta],
        names: list[str],
        now: datetime,
    ) -> Path | None:
        """Tar every affected skill root before the first archive of a run."""

        roots: list[Path] = []
        for name in names:
            root = Path(metas[name].root)
            if root not in roots and root.is_dir():
                roots.append(root)
        if not roots:
            return None
        try:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None

        stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
        path = self.snapshot_dir / f"skills-{stamp}.tar.gz"
        suffix = 1
        while path.exists():
            path = self.snapshot_dir / f"skills-{stamp}-{suffix}.tar.gz"
            suffix += 1

        arcs: list[tuple[Path, str]] = []
        for index, root in enumerate(roots):
            arc = root.name or f"root-{index}"
            if sum(1 for other in roots if (other.name or "") == arc) > 1:
                arc = f"root-{index}-{arc}"
            arcs.append((root, arc))

        # If the snapshot directory happens to live inside a skill root, do not
        # include the half-written snapshot inside itself.
        excluded: set[str] = set()
        snapshot_resolved = path.resolve()
        for root, arc in arcs:
            try:
                rel = snapshot_resolved.relative_to(root.resolve())
            except (OSError, ValueError):
                continue
            excluded.add(f"{arc}/{rel.as_posix()}")

        def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
            return None if info.name in excluded else info

        try:
            with tarfile.open(path, "w:gz") as archive:
                for root, arc in arcs:
                    archive.add(str(root), arcname=arc, filter=keep)
        except (OSError, tarfile.TarError):
            try:
                path.unlink()
            except OSError:
                pass
            return None
        self.last_snapshot = path
        return path

    def _archive_skill(self, meta: SkillMeta, now: datetime) -> Path:
        """Move the skill directory under ``archive_root``; return the new path."""

        self.archive_root.mkdir(parents=True, exist_ok=True)
        stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
        destination = self.archive_root / f"{meta.name}-{stamp}"
        suffix = 1
        while destination.exists():
            destination = self.archive_root / f"{meta.name}-{stamp}-{suffix}"
            suffix += 1
        shutil.move(str(meta.dir), str(destination))
        return destination

    def _latest_archive(self, name: str) -> Path | None:
        if not self.archive_root.is_dir():
            return None
        prefix = f"{name}-"
        candidates: list[Path] = []
        try:
            for path in self.archive_root.iterdir():
                if (
                    path.is_dir()
                    and not path.is_symlink()
                    and path.name.startswith(prefix)
                    and len(path.name) > len(prefix)
                ):
                    candidates.append(path)
        except OSError:
            return None
        if not candidates:
            return None
        candidates.sort(key=lambda path: path.name)
        return candidates[-1]

    def _restore_root(self, archive_dir: Path) -> Path | None:
        origin = self._archive_origins.get(archive_dir.name)
        if origin is not None:
            return Path(origin)
        roots = self.catalog.roots
        if not roots:
            return None
        return roots[-1]

    def _restore_dir(self, name: str) -> bool:
        archive_dir = self._latest_archive(name)
        if archive_dir is None:
            return False
        root = self._restore_root(archive_dir)
        if root is None:
            return False
        destination = root / name
        if destination.exists():
            return False
        try:
            root.mkdir(parents=True, exist_ok=True)
            shutil.move(str(archive_dir), str(destination))
        except OSError:
            return False
        self._archive_origins.pop(archive_dir.name, None)
        return True

    @staticmethod
    def _grace_note(names: list[str]) -> str:
        return (
            f"{len(names)} skill(s) created within the last "
            f"{int(_NEW_SKILL_GRACE_DAYS)} days were not archived"
        )

    @staticmethod
    def _pinned_note(names: list[str]) -> str:
        return f"{len(names)} pinned skill(s) were skipped"


__all__ = ["Curator", "CuratorReport"]
