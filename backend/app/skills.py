"""Read the local skill index without exposing playbooks in the static prompt."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    body_zh: str | None = None

    def render(self, locale: str = "en") -> str:
        if locale == "zh" and self.body_zh:
            return self.body_zh
        return self.body


def _split_locale_sections(raw_body: str) -> tuple[str, str | None]:
    zh_m = re.search(r"<!--\s*locale:zh\s*-->(.*?)(?=<!--\s*locale:|\Z)", raw_body, re.S)
    en_m = re.search(r"<!--\s*locale:en\s*-->(.*?)(?=<!--\s*locale:|\Z)", raw_body, re.S)
    if zh_m or en_m:
        body_en = en_m.group(1).strip() if en_m else raw_body.strip()
        body_zh = zh_m.group(1).strip() if zh_m else None
        return body_en, body_zh
    return raw_body.strip(), None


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
    body_en, body_zh = _split_locale_sections("\n".join(lines[end + 1:]))
    return Skill(fields["name"], fields["description"], body_en, body_zh)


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
