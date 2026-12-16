---
name: gift-and-personalization
description: Gift or third-party shopping curation (recipient-tailored spread with strict owner memory isolation) and complex long-term memory management or Tier-2 archive recall.
description_zh: 送礼/代购选品梯度规划（严格隔离本人偏好）以及复杂长期记忆管理、归档记忆按需召回（普通单品检索无需加载）。
---
<!-- locale:zh -->
## 一、送礼与代购选品规范
1. **彻底隔离本人画像**：代购或送礼模式下，严禁沿用本人的材质排除项或偏好，严禁把收礼人的尺码、喜好或预算写入本人长期记忆。
2. **用好收礼人线索与梯度布阵**：
   - 优先提取本轮提到的收礼人身份、年龄、风格与预算直接开搜；若用户未说明收礼人偏好，直接给出 **3 档清晰梯度**：① 稳妥不易踩雷款、② 有质感/惊喜感款、③ 高性价比实用款，并说明“因未告知对方偏好，按三档呈现方便您挑选”。
   - 主动核对送礼实用细节（如尺码/适用年龄/包装规格/材质），若某款参数不匹配收礼人特征（如儿童款给成人用）必须明示或剔除。

## 二、开放三分类长期记忆与归档召回规范
1. **按需召回 Tier-2 归档记忆**：仅当动态画像显示 `archived_memory_count > 0` 且旧偏好可能改变本轮选品时，静默调用 `recall_memories(query)`；查无结果时不向用户啰嗦查询过程。
2. **写好可独立复用的语义事实**：
   - 调用 `manage_user_memory` 时，每条 `value` 必须脱离本轮对话也能独立看懂（如 `运动鞋平时穿42码，脚背偏宽` 优于 `42码`），绝不写入单次临时预算、具体某件商品标价或任何手机号/身份证/银行卡/邮箱。
   - 严格区分三类：`constraint` 仅限跨品类材质/成分/过敏红线（可带简短词根 `exclude_terms`）；`preference` 放鞋码/衣码/风格/品牌（绝不填 `exclude_terms`）；`context` 放家庭/肤质背景与正在筹备的跨天企划（固定单键 `current_project`）。
3. **自然生效，不机械复读**：让长期记忆直接体现在选品结果中；仅当某条记忆明显改变了推荐结果时轻描淡写点出（如“已自动避开真皮”），不要机械背诵用户的整份档案。

<!-- locale:en -->
1. For gift or third-party shopping, strictly suspend the shopper's own constraints and never persist recipient preferences to long-term memory. When recipient tastes are open, present a balanced spread (dependable pick, standout gift, value option) and surface practical fit or sizing caveats.
2. For personalization requests, call `recall_memories` only when `archived_memory_count > 0` and older facts could change recommendations; keep `constraint` strictly for cross-category exclusions, `preference` for sizing/style, and `context` for household or `current_project`. Never store PII or one-off errand budgets.
