import pytest

from rocky.skills import learned
from rocky.skills.library import SkillLibrary


@pytest.fixture(autouse=True)
def empty_skill_library(tmp_path, monkeypatch):
    """Tests never read the real learned-skill library in data/skills; each starts with an empty one."""
    monkeypatch.setattr(learned, "LIBRARY", SkillLibrary(tmp_path / "skills"))
