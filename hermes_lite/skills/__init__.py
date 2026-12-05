"""Skill system: progressive loading, isolated installation, and maintenance.

Public entry points:

* :class:`SkillCatalog` — scan roots and disclose skills in three levels.
* :class:`SkillInstaller` — scan-then-write installation with quarantine and
  force-install snapshots.
* :class:`Curator` — reversible activity state machine that archives, never
  deletes, unused skills.
"""

from .curator import Curator, CuratorReport
from .installer import InstallResult, SkillInstaller
from .loader import SkillCatalog, SkillContent, SkillMeta

__all__ = [
    "Curator",
    "CuratorReport",
    "InstallResult",
    "SkillCatalog",
    "SkillContent",
    "SkillInstaller",
    "SkillMeta",
]
