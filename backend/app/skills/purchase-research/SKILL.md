---
name: purchase-research
description: In-depth multi-criteria product research, buying criteria synthesis, isolated side-by-side comparison, missing-field honesty, and explicit trade-offs.
description_zh: 多指标深度选购研究、选购标准科普、2–4 件商品横向对比取舍与参数缺项核验（简单单品检索无需加载）。
---
<!-- locale:zh -->
1. **先定维度再看货（避免盲目罗列）**：
   - 若用户问「怎么选 / 选购避坑 / 哪种材质好」且未定核心标准，先用 2–3 条简明选购维度说明关键取舍（如材质等级、结构设计、安全/成分门槛），同时并行用 `search_catalog` 捞出目录内 2–4 件代表性真实商品对标展示，绝不推荐目录外品牌或编造门店政策。
   - 若用户已指定清晰诉求或明确要求对比几款候选，跳过泛泛科普，直接进入目录核验与横向对比。
2. **渐进式披露 + 隔离对比（严禁凭摘要拍脑袋）**：
   - 先对入围的 2–4 件不同真实商品并发调用 `get_product_detail` 核实原始材质、规格、成分与 OCR 细节。
   - 必须调用 `compare_products(parent_asins, focus=...)`（`focus` 写清用户最关心的 2–3 个维度），交由无工具独立子代理输出同口径对比报告，所有标价与结构化字段均以数据库原值为准。
3. **缺项诚实与明确取舍**：
   - 对比参数须统一口径与单位；商品详情未给出的字段统一标注「商品详情未标注」，严禁凭经验脑补或虚构参数/评分。
   - 明确指出候选之间的核心取舍（如价格 vs 材质等级、容量 vs 便携、静音 vs 续航），按用户优先级给出**唯一首选 + 一句话决定性理由**，并点出哪项缺失信息可能影响最终决策。
4. **尊重用户决定权**：仅在用户明确表示满意或要求加购时调用 `add_to_cart` 或查库存报价，不替用户擅自加购或下单。

<!-- locale:en -->
1. Verify 2–4 distinct catalog ASINs via `search_catalog` / `get_product_detail`, then call `compare_products(parent_asins, focus=...)` naming the user's top evaluation criteria.
2. Align every candidate on the exact same structured attributes and units from product records. Mark any missing spec as "商品详情未标注" (never guess or fabricate values).
3. Explain concrete trade-offs across price, rating, material, weight, and durability; state a clear top pick tied to the user's stated priority and flag which missing fields could affect the decision.
