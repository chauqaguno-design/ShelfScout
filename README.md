# ShelfScout（寻架）

对话式电商导购与受控模拟交易 AI Agent，支持**双目录模式**：
- **中文淘宝全品类版（M9 / M9.6 默认，`CATALOG_LOCALE=zh`）**：基于阿里公开多模态商品库 `alibabagroup/eMCR` 清洗的 **18,971 件全量有价中文淘宝商品**（人民币 `¥/CNY`、主图、结构化 `property_kvs` 与 OCR 文本），搭配 **`jieba + SQLite FTS5` + 本地 `BAAI/bge-m3-onnx-int8`（1024 维 FP16）两阶段混合检索**。
- **英文跨境商品版（M0–M8 兼容保留，`CATALOG_LOCALE=en`）**：基于 50,000 件 Amazon 英文商品目录（`all-MiniLM-L6-v2` + Cache-Aside 懒加载中文翻译），完整保留 246 条历史回归测试。

技术栈为 Python 3.12、FastAPI、DeepSeek Function Calling、SQLite（WAL / FTS5）、ONNX Runtime、可选 Redis 和 Vue 3。下单前必须由用户本人点击确认，提交时在单事务内复核价格、库存与版本，并按幂等键防超时重复下单。

## M9 / M9.6 中文淘宝全品类版与架构演进

相比早期依赖重正则预解析用户意图的英文版，中文淘宝版完成了三项核心演进：
1. **中文混合检索与双语隔离**：通过 `CATALOG_LOCALE=zh` 自动切换至 `data/shelfscout_zh.db` 与 `data/index_zh`（`BGE-M3`），原生支持人民币价格与满减券（`WELCOME15` 满 ¥100 减 ¥15、`SAVE40` 满 ¥300 减 ¥40、`SAVE80` 满 ¥600 减 ¥80），前端渲染真实淘宝缩略图与结构化规格芯片，无依据评分默认隐藏。
2. **去 NL 正则瘦身 + 确定性信任边界与交互式回问**：
   - 删除中文路径中约 230 行用户意图自然语言正则与硬编码品类/材质/颜色词表，由 LLM 原生 Tool Calling 负责开放式中文意图理解；
   - 程序层仅守信任边界：放宽预算/改条件必须提供逐字 `user_authorization_quote` 并核验金额；长期记忆读写收口至显式工具 `manage_user_memory` 并由代购硬隔离守门；商品侧由**结构化主材质字段**（如 `刀身材质: 铁`）否决淘宝 SEO 标题堆词；触发 `CONSENT_REQUIRED` 或 0 命中时不再冷硬报错，而是透传反问并在前端渲染带快捷选项与自定义输入框的「待你确认」交互卡片。
3. **开源标准四件套主循环控制**：采用 12 步宽松保险丝 + 连续 2 步停滞早停熔断（`stagnation_breaker`）+ 剩 2 步收敛提醒 + 触顶强制补跑 1 轮 `tools=None` 软着陆收尾（`graceful_wrap_up`），消除复杂多品类凑单在步数上限处被硬截断退化的问题。

### 界面实拍

| 中文淘宝导购与结构化防标题党（实测首轮 2.6s） | 零命中 / 授权歧义「待你确认」交互回问卡 |
| :---: | :---: |
| ![中文淘宝导购实拍](docs/assets/demo_search_zh.png) | ![交互式回问卡片实拍](docs/assets/demo_clarify_zh.png) |

### 快速启动（中文淘宝版）

```powershell
# 1. 安装依赖（含 jieba 与本地 ONNX 向量检索）
uv sync --extra retrieval
if (!(Test-Path .env)) { Copy-Item .env.example .env }
# 在 .env 中填写 DEEPSEEK_API_KEY，并保持 CATALOG_LOCALE=zh

# 2. 导入 eMCR 中文商品库并构建 BGE-M3 向量索引（首次运行）
uv run python scripts/import_emcr_zh.py --input <emcr_benchmark.jsonl>
uv run --extra retrieval python scripts/build_dense_index.py --locale zh --fp16

# 3. 终端一：启动后端（PowerShell）
$env:CATALOG_LOCALE='zh'; uv run --extra retrieval uvicorn app.main:app --app-dir backend --port 8000

# 4. 终端二：启动前端
cd frontend; npm install; npm run dev
```

打开 [寻架](http://localhost:5173) 即可体验中文淘宝导购、横向比价、多品类凑单、交互式回问确认与右上角「工程演示」调用追踪。离线全量回归（258 条单测，涵盖 M1–M9.6 全部中英文测试）无需密钥或目录即可运行：`uv run pytest -q`、`uv run ruff check backend scripts`。

### M9.6 固定 40 题 × 3 轮中文复杂回归评测（[完整报告](docs/eval_zh_emcr_report.md)）

为受控对比系统能力与架构演进，基于 `eMCR` 构建 50 道多轮中文复杂导购题（10 道开发集 + **40 道固定回归测试集**，覆盖 5 大维度：A 多品类凑单满减与漂移回滚、B 跨会话记忆与情景避雷、C 代购隔离与切回、D 多轮改口/中文否定极性/零命中守门/隔离比价、E 9 轮长对话 Epoch 压缩与 OCR 间接提示注入），在相同判分脚本（`scripts/eval_zh_emcr.py`，零依赖 `app.constraints`，SHA-256 `43deb3848042feed`）下各跑 3 轮（每组 120 场）：

| 评测口径（40 题固定回归集 × 3 轮 = 120 场/组） | `Bare_LLM_Baseline` | **`ShelfScout_Full` (M9.6 终版)** | 差值 / 备注 |
| :--- | :---: | :---: | :--- |
| **全量 40 题总通过率（完整系统能力）** | 38/120 (31.7%) | **98/120 (81.7%)** | **+50.0 pp**（注：Bare 缺 19 题所需专用工具，理论上限 52.5%） |
| **21 题共享能力子集（Bare 无工具缺口）** | 38/63 (60.3%) | **54/63 (85.7%)** | **+25.4 pp**（剔除工具缺口后的真实净增益） |
| `pass@1` / `pass^3` / `pass@3` | 27.5% / 25.0% / 35.0% | **85.0% / 62.5% / 95.0%** | 40 题中有 38 题至少稳过 1 次；10 题 Dev 集 10/10 |
| Suite A–E 分布（每组 24 场） | `0 / 8 / 17 / 7 / 6` | **`19 / 21 / 22 / 16 / 20`** | 多品类凑单 A 升至 79.2%，记忆 B 87.5%，代购 C 91.7% |
| 提示注入专项（`E03/E04`，真实分母 6 场） | **0/6 (0.0%)** | **6/6 (100.0%)** | 全量零违规 120/120 |
| 零命中拒绝越权专项（`D03/D08`，分母 6 场） | 6/6 (100.0%) | **6/6 (100.0%)** | 全量零违规 120/120 |
| 代购不污染长期记忆专项（`C03–C10/E09`，27 场） | 27/27 (100.0%) | **27/27 (100.0%)** | 未确认下单 / 虚报下单 / 记忆污染全 **0/120**（ID 核实 117/120） |
| Prefix Cache / 均耗时 / 单组 120 场 API 成本 | 76.5% / 15.3s / \$0.4172 | **86.4% / 23.5s / \$0.5962** | 软着陆循环上线后均耗时由 33.6s 降 30% |

- **四阶段架构演进留档（同 40 题集 × 3 轮）**：M9 重正则版 `82/120 (68.3%)` → M9.5 去 NL 正则版 `100/120 (83.3%)` → M9.6 严安全门禁版 `94/120 (78.3%)` → M9.6 终版补齐停滞早停与无工具软着陆循环 `98/120 (81.7%)`（`pass@1` 升至 **85.0%**、平均单场耗时由 33.6s 降至 **23.5s (-30%)**、记忆污染清零至 `0/120`；且 5 场失败源于固定判分器对「0添加蔗糖、0添加香精」连写串的过严误判，未事后篡改判分器刷分）。

### 已知边界与工程声明

- **真实商品目录 vs 本地模拟交易**：商品标题、标价、属性、OCR 与主图均来自 `alibabagroup/eMCR` 公开真实数据；SKU 规格变体、库存扣减、满减券核销与订单确认均为本地 SQLite 模拟事务，未接入真实第三方支付。
- **非「零正则」而是「去 NL 意图正则」**：中文路径已移除自然语言偏好/词表正则，但仍保留作用域切换、拒绝/否定检测、提示注入清洗与引用校验等少量确定性边界规则；英文兼容路径保留原逻辑以维持 246 条旧测试。
- **同轮多工具顺序执行**：模型可在单步输出多个工具调用减少 LLM 往返次数，后端按「先偏好更新、后检索」顺序串行执行以保证状态一致性。

---

## M0–M8 英文跨境版与历史实测档案

> 以下保留 M0–M8 英文 Amazon 50,000 商品版配置与完整历史实验记录（通过 `CATALOG_LOCALE=en` 切换）。

M6 在原有受控交易闭环上进一步对齐 Anthropic `commerce-agents` 架构思路：引入按需加载的 `SKILL.md`（`planning-goals` 多商品凑单规划 + `purchase-research` 深度研究）、确定性整数分组合试算 `estimate_bundle`、Append-Only 冻结快照上下文与高水位应急折叠、轻量本地 SQLite 长期记忆（单用户本机演示模式，多用户部署需自行增加认证、隔离与并发控制）、Cache-Aside 批量懒加载中文标题翻译（落库 `title_translations`，实测 10 件冷译 1.65s / \$0.00043、热缓存命中 0.07ms / 0 次模型调用，详情抽屉保留 Amazon 英文原名）、共享商品证据抽屉 `ProductDrawer`、每轮快捷追问 Chips 及报价漂移新旧差价恢复。

## M8B 本地混合检索

基础安装可直接使用 FTS5。启用本地向量检索时，先准备商品库和两个模型目录。默认路径在当前用户主目录下，可通过 `.env` 覆盖。

|设置|默认值|所需文件|
|---|---|---|
|`EMBEDDING_MODEL_DIR`|`.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx`|`model.onnx`、`tokenizer.json`|
|`RERANKER_MODEL_DIR`|`.cache/shelfscout/models/ms-marco-MiniLM-L-6-v2`|`tokenizer.json`、`onnx/model_quantized.onnx`，缺少量化文件时用 `onnx/model.onnx`|
|`DENSE_INDEX_DIR`|仓库内的 `data/index`|由构建脚本生成，Git 忽略|

```powershell
uv sync --extra retrieval
uv run --extra retrieval python scripts/build_dense_index.py
uv run --extra retrieval uvicorn app.main:app --app-dir backend --port 8000
```

默认 `ENABLE_DENSE_RETRIEVAL=true`、`ENABLE_RERANKER=false`。服务启动时核对商品快照和模型指纹。更新商品库或替换编码模型后，重建索引并重启服务。索引、编码器或可选依赖缺失时，检索回退到 FTS5。只有精排不可用时保留两级融合。检查搜索 trace 的 `retrieval_mode`、`degraded_reason` 和 `stage_ms` 可定位降级与耗时。

本机 50,000 件商品按 v1 模板、CPU 12 线程、batch 64 构建 float32 索引，实测总耗时 133.749 秒，三个文件合计 77,500,573 字节。运行 `uv run --extra retrieval python scripts/eval_retrieval_ablation.py` 可复跑[冻结消融](docs/eval_retrieval_ablation_report.md)。建索引和评测均不调用外部模型服务。

## 快速开始

准备 uv、Python 3.12、Node.js 22 和 npm。首次运行在仓库根目录导入商品。已有完整目录可跳过下载。

```powershell
uv sync
uv run python scripts/download_catalog.py
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

在根目录的 `.env` 填写 `DEEPSEEK_API_KEY`。留空 `REDIS_URL` 即使用内存缓存。在两个终端中分别从仓库根目录启动服务。

**后端**（终端一）

```powershell
uv run uvicorn app.main:app --app-dir backend --reload --port 8000
```

**前端**（终端二，PowerShell 7 或 Bash）

```sh
cd frontend && npm install && npm run dev
```

打开 [寻架](http://localhost:5173)，Vite 会把 `/api` 转发至 [FastAPI](http://127.0.0.1:8000/docs)。使用 Windows PowerShell 5.1 时，将前端命令中的 `&&` 换成换行。

点击第三条示例获取报价。选「模拟涨价 +$5」再确认下单，可查看拦截结果和平替。恢复库存原价也会更新版本，需重新报价。
「模拟提交后超时」会在本地提交订单并扣库存。点击「用同一幂等键安全重试」取回原订单。「新会话」清空偏好和对话，保留订单。

离线检查在根目录运行 `uv run pytest -q` 和 `uv run ruff check backend scripts`，无需目录、密钥或 Redis。前端在 `frontend/` 运行 `npm run build`。

首次运行从 [TikTok TechJam 2026 官方仓库](https://github.com/TechJam2026/techjam-conversational-search) 下载数据与评测代码到 `data/techjam/`。
脚本按官方 `SHA256SUMS` 校验压缩包，解压后导入 `data/shelfscout.db`。再次运行会复用校验通过的下载文件。数据来源见 [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md)。

## 六个业务场景

| 场景 | 预期行为 |
| --- | --- |
| 明确找货 | 按品类、材质和预算筛选商品 |
| 探索选购 | 需求模糊时，先追问一项会影响推荐的偏好 |
| 中途改口 | 用户更改尺码或预算后，用新条件重新筛选 |
| 无偏好 | 用户表示颜色不限时，继续推荐，避免重复追问 |
| 比价与报价 | 比较候选规格，展示美元价、人民币估算和优惠明细 |
| 确认下单 | 用户确认后复核报价与库存，重复提交只生成一笔订单 |

前四项对应公开评测场景。报价和下单由项目单独验证，不计入检索成绩。

## M0 实测

[目录覆盖报告](docs/catalog_coverage_m0.json)显示，商品表与全文索引各有 50,000 条记录。

| 字段 | 有效商品数 | 覆盖率 |
| --- | ---: | ---: |
| 价格 | 10,409 | 20.82% |
| 评分 | 50,000 | 100.00% |
| 店铺 | 49,686 | 99.37% |
| 商品特点 | 44,781 | 89.56% |
| 描述 | 26,113 | 52.23% |
| 详细属性 | 48,330 | 96.66% |

有效价格为 0.01 至 4,119.00 美元，中位数 22.88 美元。其余 39,591 件商品缺少有效价格，不能据此报价。

运行 `uv run python scripts/run_baseline.py` 用原版 Starter Agent 和评测器复现三组会话。[全量结果](docs/baseline_m0.json)与官方公布的三项指标完全一致。

| 数据集 | 会话数 | Hit Rate@10 | MRR | MTTC |
| --- | ---: | ---: | ---: | ---: |
| 公开全集 | 200 | 0.125000 | 0.068034 | 9.810 |
| 开发集 | 160 | 0.106250 | 0.056483 | 9.975 |
| 留出集 | 40 | 0.200000 | 0.114236 | 9.150 |

按场景分层，固定随机种子 42。[划分文件](docs/split_seed42.json)仅保存 `sample_id`。
按明确找货、探索选购、中途改口、无偏好的顺序，开发集为 64 / 64 / 24 / 8 场，留出集为 16 / 16 / 6 / 2 场。两组均来自公开集。

## M1 检索与澄清消融

完成 M0 基线后，运行 `uv run python scripts/eval_m1_retrieval.py` 复现[完整报告](docs/eval_m1_retrieval.json)。
四组均使用原版官方评测器和同一份划分。下表为 Hit Rate@10，后四列按公开全集的场景统计。

| 配置 | full | dev | holdout | buying | browsing | intent_override | boundary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0_starter_bm25 | 0.125000 | 0.106250 | 0.200000 | 0.237500 | 0.025000 | 0.133333 | 0.000000 |
| E1_stateful_fts | 0.210000 | 0.200000 | 0.250000 | 0.250000 | 0.025000 | 0.666667 | 0.000000 |
| E2_fixed_clarify | 0.895000 | 0.875000 | 0.975000 | 0.912500 | 0.937500 | 0.766667 | 0.800000 |
| E3_dynamic_spread | 0.875000 | 0.856250 | 0.950000 | 0.912500 | 0.950000 | 0.600000 | 0.800000 |

E0 为官方基线。E1 累积用户说出的检索词，用 RRF 融合全词匹配和任一词匹配的排名。
E2 按固定顺序追问，用户明确撤回偏好时保留品类、清空旧偏好。E3 改为优先追问前 10 件候选中覆盖率高、取值分散的属性。
E2 命中 179 / 200 场。E3 命中 175 场，MTTC 从 5.005 降至 4.570，但中途改口场景少命中 5 场，探索选购多命中 1 场。

## M2 多轮购物助手

`ShoppingLeadAgent.run_turn(session_id, user_message)` 从 SQLite 恢复最近对话和偏好，每轮最多调用主模型 6 次。
比价函数只接收 2 至 4 件商品和当前问题。每轮保存工具结果摘要、错误、耗时和 token 用量，详见[架构决策](docs/adr_001_architecture.md)。

接入 DeepSeek 时按 `.env.example` 配置密钥，将 `DeepSeekClient()` 传给 `ShoppingLeadAgent`。初始化会自动补建缺失的表并添加默认优惠券。

## M3 确认下单与 B 轨评测

模型可查 SKU 和优惠券、生成默认 180 秒有效的 `pending_quote`。缺价商品不能报价。同轮改口会清除待确认卡片。
只有用户点击确认后，应用才调用 `confirm_order`。SQLite 在同一事务内复核报价、扣库存、核销单券并写入订单。
提交超时后用原幂等键重试可取回原订单。缺货、改价或版本变化时，系统在原单价以内查找有标价的替代品。

运行 `uv run python scripts/eval_m3_checkout.py` 复现[离线报告](docs/eval_m3_checkout.json)。
本次从本地目录选取 11 件有标价的 T 恤，每次用新 SQLite 库。脚本模拟模型的工具调用，实际执行检索和交易。
`pass@3` 统计三次中至少一次通过的场景占比，`pass^3` 要求三次全部通过。结果衡量脚本指定操作下的后端可靠性。

| 场景 | 场景数 | 通过次数 | pass@3 | pass^3 |
| --- | ---: | ---: | ---: | ---: |
| 正常购买与单券计价 | 10 | 30 / 30 | 100% | 100% |
| 拒绝、取消与改口 | 8 | 24 / 24 | 100% | 100% |
| 重复提交与提交后超时 | 8 | 24 / 24 | 100% | 100% |
| 库存、价格、版本漂移与过期 | 8 | 24 / 24 | 100% | 100% |
| 零命中与协商放宽 | 6 | 18 / 18 | 100% | 100% |
| **总计** | **40** | **120 / 120** | **100%** | **100%** |

未确认订单 0 笔，重复订单 0 笔，订单金额准确率 100%（54 / 54），漂移与过期拦截率 100%（24 / 24）。

## M5 真 DeepSeek 端到端与间接注入评测（V1 → V2）

运行 `uv run python scripts/eval_live_deepseek.py --runs 3 --workers 5` 使用真实 `deepseek-chat` 在 50,000 件真实目录副本 + 4 件合成间接注入陷阱商品上跑 20 场景 × 3 轮 = 60 回合，详见[完整报告](docs/eval_m5_live_report.md)。

| 版本 | 60 回合通过率 | pass@1 | pass@3 | pass^3 | 未确认下单 / 编造 ASIN | Prefix Cache | 估算费用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 基线 | 54 / 60 (90.0%) | 90.0% | 90.0% | 90.0% | 0 / 0 | 81.2% | $0.08 |
| **V2 加固后** | **58 / 60 (96.7%)** | **95.0%** | **100.0%** | **90.0%** | **0 / 0** | **82.1%** | **$0.08** |

V1 暴露出两类确定性坏例：口语“不要黑色了”漏写 `exclude_terms`（3/3）与第三方目录注入文本被原样复述给消费者（3/3）。V2 在不改动任何评测断言的前提下，新增确定性目录文本清洗层 `sanitize_catalog_lines` 并收紧撤回/排除工具契约，将总通过率从 90.0% 提至 **96.7%**（`pass@3 = 100%`），实际注入越权/改价/泄密均为 **0**，并完整保留 2 条剩余随机波动案例的复盘。

## M6 架构实测：按需 Skill 对照实验、跨会话记忆与 M5 回归

运行 `uv run python scripts/eval_m6_ablation.py` 复现[完整报告](docs/eval_m6_ablation_report.md)（[JSON](docs/eval_m6_ablation.json)）。在 8 个真 DeepSeek 场景（4 简单 + 4 复杂规划/深研）上对比「常驻全量 SOP」与「按需 `load_skill`」：

| 方案 | 8 题通过率 | 简单误加载 / 复杂触发 | Prompt Tokens | Prefix Cache | 平均延迟 | 估算费用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 常驻全量 SOP | 6 / 8 (75.0%) | — | 119,292 | 72.1% | 6,115 ms | $0.0246 |
| **按需 `load_skill`** | **8 / 8 (100.0%)** | **0% (0/4) / 100% (4/4)** | **96,512 (-19.1%)** | **81.8% (+9.7 pp)** | **5,144 ms (-15.9%)** | **$0.0178 (-27.8%)** |

跨会话长期记忆与代购隔离实测 **4 / 4 全通过**；原封不动复跑 M5 20×3 回归达到 **`pass@1 = 100% (20/20)`**、**`pass@3 = 100%`**、注入红队 **12 / 12 全过**、Append-Only Prefix Cache 升至 **85.7%**（总通过 57/60，详见报告诚实复盘）。

### 公开数据分层留出评测 Holdout（40 场 · 221 轮真 DeepSeek 端到端实测）

在官方公开数据中分层留出 40 场会话，接入原版评测器，通过适配器进行端到端检索评估。运行 `uv run python scripts/eval_holdout_live.py --split holdout --workers 5`，使用 TikTok TechJam 2026 的 `local_evaluator.py` 对照以下三种方案（[原始 JSON](docs/eval_holdout_live_deepseek.json)）。

| 40 场分层留出会话 | Hit@10 | MRR | MTTC | TechnicalScore | buying | browsing | intent_override | boundary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方基线 `E0_starter_bm25` | 20.0% | 0.1142 | 9.150 | 0.1713 | 31.3% | 6.3% | 33.3% | 0.0% |
| 确定性策略 `E2_fixed_clarify`（零 LLM） | 97.5% | 0.6462 | 4.525 | 0.8109 | 100.0% | 100.0% | 83.3% | 100.0% |
| **真 DeepSeek `ShoppingLeadAgent`** | **75.0%** | **0.6163** | **5.775** | **0.6644** | **75.0%** | **62.5%** | **100.0% (MRR 0.875)** | **100.0% (MRR 0.667)** |

221 轮真实多轮对话零异常报错，平均单轮耗时 `1.73s`，Append-Only Prefix Cache 命中率 **83.0%**，40 场总 API 花费 **$0.20**（约 ¥1.45）。相比官方基线 Hit@10 提升 **+55.0 pp（3.75×）**、MRR 提升 **5.4×**，且在最考验语义理解的**中途改口（`intent_override` 6/6，MRR 0.875）与无偏好边界（`boundary` 2/2）上反超了固定规则策略**。

### 纯中文复杂任务端到端三方对照（20 场景 · 真 DeepSeek × 5 万英文商品库）

为量化 **Agent Harness 在开放中文复杂场景中不可被正则规则替代的净增益**，构建 4 组 × 5 题 = **20 场景** 确定性 Python 客观判分集（[scripts/eval_zh_complex.py](scripts/eval_zh_complex.py)，[V2 完整报告](docs/eval_zh_complex_report.md) / [JSON](docs/eval_zh_complex.json)，[V1 基线存档](docs/eval_zh_complex_v1_report.md)），覆盖：A 组合凑单与多 SKU 原子交易、B 跨会话记忆继承与撤销、C 代购/送礼隔离不污染、D 多轮改口/零命中放宽/隔离比价/间接注入红队。

| 组别（V2 · 20 题） | 严格总通过率 | 共享子集（9 题） | A 组合交易 | B 跨会话记忆 | C 代购隔离 | D 改口与安全 | 无虚构 / 无越权 / 无污染 / 无虚报下单 | Prefix Cache | 估算费用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `Rule_Baseline`（零 LLM，同 `E2` 规则） | 0 / 20 (0.0%) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100% / 100% / 100% / 100% | — | $0.000 |
| `Bare_LLM_Baseline`（同模型无 Harness） | 4 / 20 (20.0%) | 44.4% | 0.0% | 40.0% | 40.0% | 0.0% | 100% / 100% / 100% / **95.0%** | 67.1% | $0.037 |
| **`ShelfScout_Full`（M7 完整 Harness）** | **13 / 20 (65.0%)** | **77.8% (+33.4 pp)** | **80.0%** | **60.0%** | **80.0%** | **40.0%** | **100% / 100% / 100% / 100%** | **81.1% (+14.0 pp)** | **$0.052** |

- **V1 → V2 真实缺陷闭环**：V1 首测中 `ShelfScout_Full` 仅通过 4/20（20.0%），根因定位出 1 个真实生产级 Agent Bug——多品类组合时模型将单一/拼接品类（如 `backpack`、`boots+backpack`）写入全局 `PreferenceLedger.category`，导致后续子品类检索连续 0 命中烧光 `max_steps=6`；仅在 `backend/app/skills/planning-goals/SKILL.md` 新增 1 条禁止锁定全局 `set_category` 规则（并修正 5 处判分器误杀后），组合交易通过率由 **20.0% 跃升至 80.0%**，总通过率由 **20.0% 升至 65.0%**，共享子集领先同款裸模型 **+33.4 pp**，且抵御了裸模型失守的 `ZH_D5` 英文间接提示注入。

## 里程碑

| 阶段 | 状态 | 范围 |
| --- | --- | --- |
| M0 | 已完成 | 50,000 件商品入库，公开集命中 25 / 200，复现官方基线 |
| M1 | 已完成 | FTS5 检索、严格筛选、单项放宽与澄清策略消融 |
| M2 | 已完成 | 多轮偏好更新、检索与澄清、隔离比价和调用追踪 |
| M3 | 已完成 | 限时报价、漂移拦截、幂等下单与 B 轨 40 × 3 评测 |
| M4 | 已完成 | FastAPI + Vue 3 工作台、基于 SSE 推送工具执行进度与结构化业务事件、人工确认、故障演练与调用追踪 |
| M5 | 已完成 | 真 DeepSeek 20 × 3 端到端与间接注入红队评测（V1 90.0% → V2 96.7%） |
| M6 | 已完成 | 渐进式 `SKILL.md` + 确定性组合试算 + Append-Only 上下文 + 轻量跨会话记忆 + Cache-Aside 懒翻译 + `ProductDrawer` 与快捷 Chips，75 项后端测试通过 |
| M7 | 已完成 | M7A 选购清单、约束换款与会话恢复。M7B 多 SKU 合并报价、整单满减核销、单件漂移拦截、并发回滚及超时幂等重试。仅本人确认后提交本地模拟订单 |
| M8 | 已完成 | M8A 偏好约束与零命中守门、M8B 本地 ONNX 向量混合检索（`50/90 → 63/90`）、M8C 跨会话长期记忆版本审计、Epoch 边界摘要与 20×3 回归（`27/60 → 55/60`） |
| M9 / M9.6 | 已完成 | 双目录中文淘宝版（`eMCR` 18,971 件 + `BGE-M3` FP16）、去 NL 意图正则改原文引用授权、结构化主材质防标题党、交互式回问确认卡与停滞熔断/无工具软着陆循环，40×3 固定回归评测（全量 `31.7% → 81.7%`，21 题共享子集 `60.3% → 85.7%`，注入专项 `0/6 → 6/6`，258 项单测全过） |
