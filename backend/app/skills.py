"""Dynamic disk-backed skill discovery and bilingual progressive disclosure."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    description_zh: str | None = None
    body_zh: str | None = None

    def render(self, locale: str = "en") -> str:
        if locale == "zh" and self.body_zh:
            return self.body_zh
        return self.body

    def summary(self, locale: str = "zh") -> str:
        if locale == "zh" and self.description_zh:
            return self.description_zh
        return self.description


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
    fields: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip()
    if fields.get("name") != path.parent.name:
        raise ValueError(f"Skill name does not match directory: {path}")
    body_en, body_zh = _split_locale_sections("\n".join(lines[end + 1 :]))
    return Skill(
        name=fields["name"],
        description=fields["description"],
        body=body_en,
        description_zh=fields.get("description_zh"),
        body_zh=body_zh,
    )


def load_skills(root: Path | None = None) -> dict[str, Skill]:
    """Discover all valid `*/SKILL.md` bundles under `root` dynamically."""
    base = root or (Path(__file__).parent / "skills")
    if not base.exists():
        return {}
    discovered = [_read_skill(p) for p in sorted(base.glob("*/SKILL.md"))]
    return {s.name: s for s in discovered}


_ROOT = Path(__file__).parent / "skills"
SKILLS = load_skills(_ROOT)
SKILL_NAMES = tuple(sorted(SKILLS))


def get_skill(name: str) -> Skill | None:
    return SKILLS.get(name)


def skill_index_prompt(locale: str = "zh", *, registry: dict[str, Skill] | None = None) -> str:
    """Dynamically render the compact on-disk skill index without embedding playbooks."""
    source = SKILLS if registry is None else registry
    lines = [
        f"- 调用 load_skill(\"{s.name}\")：{s.summary(locale)}"
        for _, s in sorted(source.items())
    ]
    lines.append(
        "普通单品检索、简单问答和常规报价直接调用现有工具，不要调用 load_skill；同一轮已加载技能不重复加载。"
    )
    return "\n".join(lines)
