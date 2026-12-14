---
name: planning-goals
description: Multi-item scenario shopping under shared total budget or coupon thresholds (e.g. outfit/hiking kit + SAVE20).
---
1. 把场景拆成 2–4 个不同品类，如徒步靴、背包、帽子。多品类组合只向 update_preferences 写入总预算（set_max_price_usd）和通用排除词（exclude_terms），严禁设置单一或拼接的 set_category（若账本已有旧 category 需设为 null）；逐类调用 search_catalog 时仅在 query 传该子品类英文词，遵守排除项，非代购时参考长期偏好。
2. 选出 2–4 件真实且有价的商品（price_usd IS NOT NULL）。必须调用 estimate_bundle(parent_asins, budget_usd)，换款后重新试算。禁止心算总价或满减门槛。
3. 逐件说明用途及真实美元、人民币价格。按试算结果列出小计、最优可用券、券后价和是否超预算。接近下一档时说明还差多少（如 SAVE20 满 $80 减 $15）。
4. 引导用户在右侧「选购清单」为每件商品选定模拟规格和数量，点击「生成合并报价」。仅当用户本人确认后，系统才在一笔本地原子事务中扣库存并核销整单满减券。严禁代用户下单或声称已下单。
