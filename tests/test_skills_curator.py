"""Tests for the reversible Curator state machine."""

from __future__ import annotations

import json
import tarfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from hermes_lite.errors import SkillError
from hermes_lite.skills.curator import Curator
from hermes_lite.skills.loader import SkillCatalog

NOW = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def _md(name: str, description: str = "A test skill.", body: str = "Body.") -> str:
    """Smallest useful SKILL.md: frontmatter name + description and one body line."""

    return f"---\nname: {name}\ndescription: {description}\n---\n{body}\n"


def _add_skill(
    root: Path,
    name: str,
    *,
    installed_at: datetime | None = None,
    body: str = "Body.",
) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(_md(name, f"{name} description", body), encoding="utf-8")
    if installed_at is not None:
        (skill_dir / ".provenance.json").write_text(
            json.dumps(
                {
                    "source": "agent",
                    "scanned": True,
                    "installed_at": installed_at.isoformat(),
                    "sha256": "x",
                }
            ),
            encoding="utf-8",
        )
    return skill_dir


def _seed_state(
    state_file: Path,
    *,
    last_run: datetime | None,
    entries: dict[str, dict],
) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {"skills": {}, "last_run_at": last_run.isoformat() if last_run else None}
    for name, config in entries.items():
        payload["skills"][name] = {
            "created_at": config["created"].isoformat(),
            "last_used_at": config["used"].isoformat() if config.get("used") else None,
            "pinned": bool(config.get("pinned", False)),
            "status": config.get("status", "active"),
        }
    state_file.write_text(json.dumps(payload), encoding="utf-8")


def _make_curator(
    catalog: SkillCatalog,
    base: Path,
    *,
    stale_days: int = 14,
    archive_days: int = 30,
    min_age_days: int = 14,
    min_run_interval_days: int = 7,
) -> Curator:
    return Curator(
        catalog,
        state_file=base / "state" / "curator.json",
        archive_root=base / "archive",
        snapshot_dir=base / "snapshots",
        stale_days=stale_days,
        archive_days=archive_days,
        min_age_days=min_age_days,
        min_run_interval_days=min_run_interval_days,
    )


class StateInitialisationTests(unittest.TestCase):
    def test_state_file_is_initialised_from_installed_at_and_directory_mtime(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "skills"
            _add_skill(root, "alpha", installed_at=NOW - timedelta(days=100))
            _add_skill(root, "beta")
            catalog = SkillCatalog([root])
            curator = _make_curator(catalog, base)

            self.assertTrue(curator.state_file.is_file())
            data = json.loads(curator.state_file.read_text(encoding="utf-8"))
            self.assertIsNone(data["last_run_at"])
            alpha = data["skills"]["alpha"]
            self.assertEqual(alpha["created_at"], (NOW - timedelta(days=100)).isoformat())
            self.assertIsNone(alpha["last_used_at"])
            self.assertFalse(alpha["pinned"])
            self.assertEqual(alpha["status"], "active")
            # beta has no provenance, so its directory mtime is the fallback.
            self.assertTrue(data["skills"]["beta"]["created_at"])
            self.assertEqual(curator.should_run(now=NOW)[0], True)

    def test_corrupt_state_is_backed_up_and_rebuilt(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "skills"
            root.mkdir()
            catalog = SkillCatalog([root])
            state_file = base / "state" / "curator.json"
            state_file.parent.mkdir(parents=True)
            state_file.write_text("{ definitely not json", encoding="utf-8")

            curator = _make_curator(catalog, base)

            backup = Path(str(state_file) + ".bak")
            self.assertTrue(backup.is_file())
            self.assertEqual(backup.read_text(encoding="utf-8"), "{ definitely not json")
            rebuilt = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(rebuilt, {"skills": {}, "last_run_at": None})


class StateMachineTests(unittest.TestCase):
    def _seed_activity(self, base: Path) -> SkillCatalog:
        root = base / "skills"
        for name in ("old", "older", "fresh", "pinned"):
            _add_skill(root, name, installed_at=NOW - timedelta(days=100))
        catalog = SkillCatalog([root])
        _seed_state(
            base / "state" / "curator.json",
            last_run=NOW - timedelta(days=8),
            entries={
                "old": {"created": NOW - timedelta(days=100), "used": NOW - timedelta(days=20)},
                "older": {"created": NOW - timedelta(days=100), "used": NOW - timedelta(days=40)},
                "fresh": {"created": NOW - timedelta(days=2), "used": NOW - timedelta(days=1)},
                "pinned": {
                    "created": NOW - timedelta(days=100),
                    "used": NOW - timedelta(days=40),
                    "pinned": True,
                },
            },
        )
        return catalog

    def test_active_to_stale_to_archived_and_mark_used_revives(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            catalog = self._seed_activity(base)
            curator = _make_curator(catalog, base)

            report = curator.tick(now=NOW, dry_run=False)
            self.assertEqual(report.scanned, 4)
            self.assertIn("old", report.stale)
            self.assertIn("older", report.archived)
            self.assertNotIn("fresh", report.stale)
            self.assertIn("pinned", report.skipped_pinned)
            self.assertIsNotNone(report.snapshot)

            self.assertFalse((base / "skills" / "older").exists())
            self.assertTrue(list((base / "archive").glob("older-*")))
            self.assertIsNone(catalog.get("older"))

            data = json.loads(curator.state_file.read_text(encoding="utf-8"))
            self.assertEqual(data["last_run_at"], NOW.isoformat())
            self.assertEqual(data["skills"]["old"]["status"], "stale")
            self.assertEqual(data["skills"]["older"]["status"], "archived")
            self.assertEqual(data["skills"]["pinned"]["status"], "active")

            curator.mark_used("old", when=NOW)
            revived = json.loads(curator.state_file.read_text(encoding="utf-8"))
            self.assertEqual(revived["skills"]["old"]["status"], "active")
            self.assertEqual(revived["skills"]["old"]["last_used_at"], NOW.isoformat())

            later = NOW + timedelta(minutes=1)
            second = curator.tick(now=later, dry_run=False)
            self.assertNotIn("old", second.stale)
            self.assertEqual(second.archived, [])
            self.assertTrue((base / "skills" / "old").is_dir())

    def test_never_used_skill_needs_min_age_before_archiving(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "skills"
            _add_skill(root, "toddler", installed_at=NOW - timedelta(days=10))
            _add_skill(root, "grown", installed_at=NOW - timedelta(days=100))
            catalog = SkillCatalog([root])
            _seed_state(
                base / "state" / "curator.json",
                last_run=NOW - timedelta(days=8),
                entries={
                    "toddler": {"created": NOW - timedelta(days=10), "used": None},
                    "grown": {"created": NOW - timedelta(days=100), "used": None},
                },
            )
            # archive_days is aggressive on purpose; min_age must still protect.
            curator = _make_curator(catalog, base, stale_days=5, archive_days=7, min_age_days=14)
            report = curator.tick(now=NOW, dry_run=False)
            self.assertNotIn("toddler", report.archived)
            self.assertIn("toddler", report.stale)
            self.assertIn("grown", report.archived)


class ArchiveRestoreTests(unittest.TestCase):
    def test_archive_moves_and_restore_brings_skill_back(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "skills"
            _add_skill(root, "gone", installed_at=NOW - timedelta(days=100), body="Gone body")
            catalog = SkillCatalog([root])
            _seed_state(
                base / "state" / "curator.json",
                last_run=NOW - timedelta(days=8),
                entries={
                    "gone": {"created": NOW - timedelta(days=100), "used": NOW - timedelta(days=40)}
                },
            )
            curator = _make_curator(catalog, base)

            report = curator.tick(now=NOW, dry_run=False)
            self.assertIn("gone", report.archived)
            archived_dirs = list((base / "archive").glob("gone-*"))
            self.assertEqual(len(archived_dirs), 1)
            self.assertTrue((archived_dirs[0] / "SKILL.md").is_file())
            catalog.refresh()
            self.assertIsNone(catalog.get("gone"))
            with self.assertRaises(SkillError):
                catalog.load("gone")

            self.assertTrue(curator.restore("gone"))
            self.assertFalse(curator.restore("does-not-exist"))
            self.assertTrue((root / "gone" / "SKILL.md").is_file())
            self.assertEqual(list((base / "archive").glob("gone-*")), [])
            self.assertIn("Gone body", catalog.load("gone").body)
            state = json.loads(curator.state_file.read_text(encoding="utf-8"))
            self.assertEqual(state["skills"]["gone"]["status"], "active")

    def test_tick_snapshots_whole_skill_root_before_archiving(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "skills"
            _add_skill(root, "old", installed_at=NOW - timedelta(days=100))
            catalog = SkillCatalog([root])
            _seed_state(
                base / "state" / "curator.json",
                last_run=NOW - timedelta(days=8),
                entries={
                    "old": {"created": NOW - timedelta(days=100), "used": NOW - timedelta(days=40)}
                },
            )
            curator = _make_curator(catalog, base)
            report = curator.tick(now=NOW, dry_run=False)

            self.assertIsNotNone(report.snapshot)
            snapshot = Path(report.snapshot)  # type: ignore[arg-type]
            self.assertTrue(snapshot.is_file())
            self.assertEqual(snapshot.parent.name, "snapshots")
            with tarfile.open(snapshot, "r:gz") as archive:
                names = archive.getnames()
            self.assertTrue(any("old/SKILL.md" in name for name in names))

    def test_dry_run_changes_nothing_and_updates_no_state(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "skills"
            _add_skill(root, "old", installed_at=NOW - timedelta(days=100))
            catalog = SkillCatalog([root])
            _seed_state(
                base / "state" / "curator.json",
                last_run=NOW - timedelta(days=8),
                entries={
                    "old": {"created": NOW - timedelta(days=100), "used": NOW - timedelta(days=40)}
                },
            )
            curator = _make_curator(catalog, base)
            state_before = curator.state_file.read_text(encoding="utf-8")
            skill_before = (root / "old" / "SKILL.md").read_text(encoding="utf-8")

            report = curator.tick(now=NOW, dry_run=True)

            self.assertTrue(report.dry_run)
            self.assertIn("old", report.archived)
            self.assertIsNone(report.snapshot)
            self.assertTrue(any("dry run" in note for note in report.notes))
            self.assertTrue((root / "old" / "SKILL.md").is_file())
            self.assertEqual(
                (root / "old" / "SKILL.md").read_text(encoding="utf-8"), skill_before
            )
            self.assertEqual(curator.state_file.read_text(encoding="utf-8"), state_before)
            self.assertFalse((base / "snapshots").exists())


class GateTests(unittest.TestCase):
    def _curator(self, base: Path, catalog: SkillCatalog) -> Curator:
        return _make_curator(catalog, base)

    def test_should_run_interval_never_run_and_idle_gate(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "skills"
            root.mkdir()
            catalog = SkillCatalog([root])
            curator = self._curator(base, catalog)

            due, reason = curator.should_run(now=NOW)
            self.assertTrue(due)
            self.assertIn("never", reason.lower())

            state_file = curator.state_file
            state = json.loads(state_file.read_text(encoding="utf-8"))
            state["last_run_at"] = (NOW - timedelta(days=3)).isoformat()
            state_file.write_text(json.dumps(state), encoding="utf-8")
            curator = self._curator(base, catalog)
            due, reason = curator.should_run(now=NOW)
            self.assertFalse(due)
            self.assertIn("7", reason)

            state = json.loads(state_file.read_text(encoding="utf-8"))
            state["last_run_at"] = (NOW - timedelta(days=8)).isoformat()
            state_file.write_text(json.dumps(state), encoding="utf-8")
            curator = self._curator(base, catalog)
            self.assertFalse(curator.should_run(now=NOW, idle_since=NOW - timedelta(hours=1))[0])
            self.assertIn(
                "idle", curator.should_run(now=NOW, idle_since=NOW - timedelta(hours=1))[1]
            )
            self.assertTrue(curator.should_run(now=NOW, idle_since=NOW - timedelta(hours=3))[0])

            # Exactly seven days is allowed (the gate is "< interval").
            state = json.loads(state_file.read_text(encoding="utf-8"))
            state["last_run_at"] = (NOW - timedelta(days=7)).isoformat()
            state_file.write_text(json.dumps(state), encoding="utf-8")
            curator = self._curator(base, catalog)
            self.assertTrue(curator.should_run(now=NOW)[0])


class FirstRunAndGraceTests(unittest.TestCase):
    def test_first_tick_only_records_time(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "skills"
            _add_skill(root, "old", installed_at=NOW - timedelta(days=100))
            catalog = SkillCatalog([root])
            curator = _make_curator(catalog, base)

            report = curator.tick(now=NOW, dry_run=False)
            self.assertEqual(report.archived, [])
            self.assertTrue(any("first" in note.lower() for note in report.notes))
            self.assertTrue((root / "old").is_dir())
            state = json.loads(curator.state_file.read_text(encoding="utf-8"))
            self.assertEqual(state["last_run_at"], NOW.isoformat())

            second = curator.tick(now=NOW, dry_run=False)
            self.assertIn("old", second.archived)
            self.assertFalse((root / "old").exists())

    def test_freshly_created_skill_gets_seven_day_grace(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "skills"
            _add_skill(root, "young", installed_at=NOW - timedelta(days=5))
            _add_skill(root, "grown", installed_at=NOW - timedelta(days=10))
            catalog = SkillCatalog([root])
            _seed_state(
                base / "state" / "curator.json",
                last_run=NOW - timedelta(days=8),
                entries={
                    "young": {"created": NOW - timedelta(days=5), "used": None},
                    "grown": {"created": NOW - timedelta(days=10), "used": None},
                },
            )
            curator = _make_curator(
                catalog, base, stale_days=2, archive_days=3, min_age_days=1
            )
            report = curator.tick(now=NOW, dry_run=False)

            self.assertNotIn("young", report.archived)
            self.assertNotIn("young", report.stale)
            self.assertIn("grown", report.archived)
            self.assertTrue((root / "young").is_dir())
            self.assertTrue(any("7" in note for note in report.notes))
            state = json.loads(curator.state_file.read_text(encoding="utf-8"))
            self.assertEqual(state["skills"]["young"]["status"], "active")


if __name__ == "__main__":
    unittest.main()
