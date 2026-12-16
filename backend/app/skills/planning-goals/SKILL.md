---
name: planning-goals
description: Multi-item scenario shopping under shared total budget or coupon thresholds (e.g. outfit/kitchen/camping kit + full-reduction coupons).
description_zh: 多品类场景组合搭配、共用总预算拆分、凑满减券与批量加购规划（普通单品检索无需加载）。
---
<!-- locale:zh -->
1. 把场景拆成 2–4 个不同品类的子检索，在同一轮内**并行调用多个 `search_catalog`**（建议 `top_k=8` 覆盖不同价位方便凑单），把排除词传入各次检索的 `must_exclude`；无需也不要调用任何旧偏好账本工具。
2. 选出 2–4 件真实有标价的商品，立即调用 `estimate_bundle(parent_asins, budget_cny)` 试算精确小计与最优满减券（满100减15 / 满300减40 / 满600减80），换款后重新试算。严禁心算总价或满减门槛，也切勿对多品组合调用单品 `create_order_quote`。
3. 如用户明确要把这套商品加入购物车/选购清单，对核实过的每件商品调用 `add_to_cart(parent_asin)` 加入清单。
4. 逐件说明用途及真实人民币价格（¥），列出试算小计、最优可用券、券后实付价及距离下一档满减差额；引导用户在右侧「选购清单」确认规格后点击「生成合并报价」，严禁声称已代下单。

<!-- locale:en -->
1. 把场景拆成 2–4 个不同品类，如徒步靴、背包、帽子。多品类组合只向 update_preferences 写入总预算（set_max_price_usd）和通用排除词（exclude_terms），严禁设置单一或拼接的 set_category（若账本已有旧 category 需设为 null）；逐类调用 search_catalog 时仅在 query 传该子品类英文词，遵守排除项，非代购时参考长期偏好。
2. 选出 2–4 件真实且有价的商品（price_usd IS NOT NULL）。必须调用 estimate_bundle(parent_asins, budget_usd)，换款后重新试算。禁止心算总价或满减门槛。
3. 逐件说明用途及真实美元、人民币价格。按试算结果列出小计、最优可用券、券后价和是否超预算。接近下一档时说明还差多少（如 SAVE20 满 $80 减 $15）。
4. 引导用户在右侧「选购清单」为每件商品选定模拟规格和数量，点击「生成合并报价」。仅当用户本人确认后，系统才在一笔本地原子事务中扣库存并核销整单满减券。严禁代用户下单或声称已下单。
