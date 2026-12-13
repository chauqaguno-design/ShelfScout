"""Read the local skill index without exposing playbooks in the static prompt."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str


def _read_skill(path: Path) -> Skill:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "---":
        raise ValueError(f"Missing skill frontmatter: {path}")
    end = lines.index("---", 1)
    fields = {}
    for line in lines[1:end]:
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip()
    if fields["name"] != path.parent.name:
        raise ValueError(f"Skill name does not match directory: {path}")
    return Skill(fields["name"], fields["description"], "\n".join(lines[end + 1:]).strip())


_ROOT = Path(__file__).parent / "skills"
SKILLS = {s.name: s for s in map(_read_skill, sorted(_ROOT.glob("*/SKILL.md")))}
SKILL_NAMES = tuple(sorted(SKILLS))


def get_skill(name: str) -> Skill | None:
    return SKILLS.get(name)


def skill_index_prompt() -> str:
    return (
        "多品类搭配共用预算或凑满减时，先调用 load_skill 加载 planning-goals。\n"
        "需要多指标深入研究并权衡取舍时，先调用 load_skill 加载 purchase-research。\n"
        "普通单品检索、简单问答和常规报价直接调用现有工具，不要调用 load_skill；同一轮已加载技能不重复加载。"
    )
