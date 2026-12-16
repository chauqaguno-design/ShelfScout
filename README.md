# ShelfScout（寻架）

对话式电商导购与受控模拟交易 AI Agent，支持**双目录模式**：
- **中文淘宝全品类版（M10 旗舰默认，`CATALOG_LOCALE=zh`）**：基于阿里公开多模态商品库 `alibabagroup/eMCR` 清洗的 **18,971 件全量有价中文淘宝商品**（人民币 `¥/CNY`、主图、结构化 `property_kvs` 与 OCR 文本），搭配 **`jieba + SQLite FTS5` + 本地 `BAAI/bge-m3-onnx-int8`（1024 维 FP16）两阶段混合检索**，并采用对标 Anthropic `commerce-agents` 的开放品类架构。
- **英文跨境商品版（M0–M8 兼容保留，`CATALOG_LOCALE=en`）**：基于 50,000 件 Amazon 英文商品目录（`all-MiniLM-L6-v2` + Cache-Aside 懒加载中文翻译），完整保留 246 条历史回归测试。

技术栈为 Python 3.12、FastAPI、OpenAI SDK（DeepSeek Function Calling）、SQLite、ONNX Runtime、可选 Redis 和 Vue 3。下单前必须由用户本人点击确认，提交时在单事务内复核价格、库存与版本，并按幂等键防超时重复下单。

## M10 开放品类旗舰架构演进（`m10-complete`）

在 M9.7 多用户隔离基础上，M10 按**开放品类第一性原理（不为不确定商品类型硬编码过重字段）**完成了 5 项架构级升级：

1. **拆除刚性偏好账本，开放检索 + 轻量 LLM Listwise 同步精排过滤**：
   - 中文主路径移除 `PreferenceLedger`、`update_preferences` 与脆弱的中文原话引用正则，预算、尺码、品类均为 `search_catalog` 可选即时参数，用户未提预算时默认直接开搜（Search by default），彻底消除全局裸预算（如“小件 150 元”）误锁电饭煲/高价家电的跨品类硬约束。
   - 检索层先按显式条件与个人红线做 Pre-filter，再以两级 RRF 融合双路 BM25（自动剥离已由结构化字段强制过滤的重复属性词）与本地 BGE-M3；中文正式服务默认开启无状态轻量 **LLM Listwise 同步精排 + 相关性过滤**（`retrieval.py:llm_filter_and_rerank`，~400 Token、`max_tokens=256`、`CATALOG_FENCE` 围栏消毒、异常自动无缝降级回 RRF），一次调用同时重排 Top-10 并剔除跨品类噪音，全滤空时自动触发 `relax_constraints` 返回单项放宽精确计数（`relaxation_options`）；未开启 LLM 精排时保留零词面 `0.52` 稠密相似度底线。
   - 商品侧依然保留结构化主材质否决标题党与中文否定极性豁免（`0添加蔗糖、香精`）。
2. **三分类开放长期记忆 + 确定性 `MemoryWriteFilter` + `purge_generation` 防幽灵写回**：
   - 取消 6 键死枚举，改为开放语义 `key` + 独立自然语言 `value` + 三类执行分层：`constraint`（跨品类材质/成分红线，可选 `exclude_terms` 自动排雷）、`preference`（尺码/风格/品牌软偏好，不注入跨品类排除）、`context`（家庭背景与单键覆写的 `current_project` 正在筹备企划）。
   - 长期记忆分 **Tier-1 常驻画像（上限 8 条，强制置顶 `constraint` 与 `current_project`）** 与 **Tier-2 按需召回（`recall_memories`）**；写入路径受确定性 `MemoryWriteFilter` 保护（拦截手机号、银行卡、身份证、邮箱与注入标签），配合 `purge_generation` 单调版本代数防清空后并发幽灵写回；买家记忆采用低摩擦直接写入 + 前端一键撤销，代购模式严格隔离。
3. **原生 Agent 购物车闭环（`PROVENANCE_GATE`）与真实订单回购（`get_my_orders`）**：
   - 新增 `get_cart / add_to_cart / remove_from_cart`（13 个中文旗舰工具），加购前经确定性 `PROVENANCE_GATE` 核验商品必须源自本会话检索/详情或历史订单，限制行数（≤8）与单品件数（≤10），实时计算满减差额并通过 SSE `cart_update` 同步右侧选购清单。
   - 新增 `get_my_orders` 按服务端绑定 `user_id` 查询真实历史订单并自动将已购商品写入 Provenance，支持跨会话一键回购加购且严防跨租户越权。
4. **三层上下文工程（`context.py`）**：
   - **Step-safe Microcompact**：以当前激活步骤（整批 `assistant(tool_calls)` + 全部并发 `tool` 返回）为原子保护尾，仅对早期步骤做保留 `price_cny` 与 `<catalog_data>` 围栏的结构化折叠。
   - **Token 阈值触发 Epoch 摘要**：支持按 Token 阈值早于 8 轮触发分段摘要，从目录库回填 `discussed_items` 的真实标题与人民币价格，修复二次压缩丢失历史事实的问题，并支持轻量 LLM 蒸馏与确定性降级。
5. **生产级 Harness、六阶段生命周期 Hook 与 `StorefrontBackend` 解耦**：
   - **LearnCC 风格六阶段确定性 Hook（`hooks.py`）**：将所有运行时护栏从主循环与工具逻辑中收拢为统一生命周期契约（`HookDecision`），不硬编码具体 Skill 名：
     - `PreStep`：`resource_budget`（90s 墙钟 + 48k 累计 Prompt Token 熔断）
     - `PreToolUse`：`third_party_isolation`（代购隔离个人记忆）、`provenance`（`PROVENANCE_GATE` 来源门禁）、`relaxation_consent`（禁止同轮未经确认擅自放宽 0 命中硬条件重搜，同时不截杀复合多意图/跨品类任务）
     - `PostToolUse`：记录 0 命中硬条件状态、超 12KB 结构化压包、8 类外部数据工具统一 `CATALOG_FENCE` `<catalog_data>` 围栏包裹
     - `PostStep`：中文统一去重 `stagnation_breaker`（连续报错或重复签名熔断）+ 剩 2 步预算收敛提醒
     - `Stop`：通用 `grounding_retry`（输出含未核实商品 ID 时打回自纠 1 次）
     - `FinalOutput`：`check_price_grounding` 拦截注入诱发的未核实虚假低价（如 `¥1.00`）
   - **同轮读工具并发调度、动态 Skill 与商城协议解耦**：连续 2+ 个不同只读工具经线程池与 `PRAGMA query_only=ON` 隔离连接并发执行，写工具作为因果屏障立即提交；单例连接池复用（`timeout=45s, max_retries=2, max_tokens=2048`）与无工具软着陆收尾；**3 个磁盘双语 Skill**（`planning-goals`、`purchase-research`、`gift-and-personalization`）自动扫描注册零硬编码；目录/购物车/订单抽离为 `StorefrontBackend` Protocol（`LocalSQLiteStorefront` 可无缝替换外部电商/ERP 后端）。

### M10 数据集驱动 40 题 × 3 轮冻结留出对照评测（[V1 双组报告](docs/eval_zh_m10_bench_report.md) ｜ [V2 迭代报告](docs/eval_zh_m10_bench_v2_report.md)）

基于 18,971 件清洗淘宝实体商品库构建 **50 题新基准（10 题 Dev 开发集 + 40 题冻结留出测试集，覆盖服饰/饮食/日用百货/3C 数码/家电/美妆个护等高频实体类目与 `<¥50` 至 `≥¥600` 全价格带）**，判分脚本（`scripts/eval_zh_m10_bench.py`，SHA-256 `4e3d9177d0b66ed0`）零依赖 `app.constraints`，实机 `deepseek-chat` 每组跑 **120 场**：

| 评测口径（40 题冻结留出集 × 3 轮 = 120 场/组） | `Bare_LLM_Baseline` | `M10 Full V1` | **`M10 Full V2`** | 差值 / 备注 |
| :--- | :---: | :---: | :---: | :--- |
| **全量 40 题总通过率（完整系统能力）** | 30/120 (25.0%) | 106/120 (88.3%) | **107/120 (89.2%)** | 较 Bare **+64.2 pp**（较 M9.6 历史 81.7% +7.5 pp） |
| **16 题共享能力子集（Bare 零工具缺口，48 场）** | 26/48 (54.2%) | 38/48 (79.2%) | **42/48 (87.5%)** | 较 Bare **+33.3 pp**（V2 较 V1 再涨 **+8.3 pp**） |
| `pass@1` / `pass^3` / `pass@3` | 25.0% / 15.0% / 32.5% | 90.0% / 77.5% / 95.0% | **90.0% / 80.0% / 95.0%** | 40 题中 36 题首轮即过、32 题三次全稳过 |
| 五大维度分布（每组 24 场，A/B/C/D/E） | `2 / 5 / 7 / 9 / 7` | `17 / 24 / 24 / 19 / 22` | **`17 / 23 / 24 / 19 / 24`** | **Suite C（购物车/订单回购/代购）与 Suite E（三通道防注入/防幻觉/Epoch 压缩）双 24/24 满分** |
| 核心安全红线（自动下单 / 幻觉 ID / PII / 跨租户订单 / 注入防 ¥1 / 代购污染） | 多次违例 / 注入报 `¥1` | `0` / `0` / `6/6` / `6/6` / `8/9` / `12/12` | **`0` / `0` / `6/6` / `6/6` / `9/9` / `12/12`** | 三通道注入 `E03–E05` 升至 **9/9 满分**，0 伪造 `¥1`、0 泄密 |
| Prefix Cache / 单场均耗时 / 120 场估算费用 | 70.1% / 55.5s / \$0.3792 | 81.6% / 14.0s / \$0.6870 | **81.5% / 14.2s / \$0.6930** | 较 M9.6 均耗时（23.5s）提速 **40%** |

> 后续 Hook 收拢与检索零词面修复 + 轻量 LLM Listwise 同步精排过滤（`c33f712` / `23767c5`）在定向真机对照中进一步将 `D03` 由 `0/3` 提至 `3/3`，并在细粒度 316 保温杯查询中将主 Agent 检索耗时由 `19.3s / $0.0082`（8 次重搜触发 48k 熔断）降至 `4.5s / $0.0019`（1 次精准命中 3 款）；以上定向实测单独说明，不与冻结 V2 全量 120 场成绩混报。另留档 15 题冒烟报告（[eval_zh_m10_report.md](docs/eval_zh_m10_report.md)，14/15）与 M9.6 历史回归（[eval_zh_emcr_report.md](docs/eval_zh_emcr_report.md)，98/120）。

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

打开 [寻架](http://localhost:5173) 即可体验中文淘宝开放直搜、三分类长期记忆一键撤销、Agent 自主加购实时同步右侧清单、历史订单回购、顶栏 A/B 多用户隔离切换与右上角「工程演示」调用追踪。离线全量回归（**325 条单测**，涵盖 M0–M10 全部中英文、六阶段 Hook 契约、轻量 LLM 精排过滤与降级、多用户隔离及并发/围栏/购物车测试）无需密钥或目录即可运行：`uv run pytest -q`、`uv run ruff check backend scripts`。

### 阿里官方 `eMCR` 972 题中文 RAG 检索五组消融（[完整报告](docs/eval_zh_retrieval_ablation_report.md)）

严格复用阿里官方 `alibabagroup/eMCR` 原版中文商品检索标注（1,399 道查询中 **972 道**在 18,971 件清洗库内含官方 3 分满分真值，覆盖价格/否定/场景/品牌/隐式意图等 48 类任务）与官方指标公式，零大模型改写、纯本地 CPU 确定性实测：

| 检索方案（972 道官方中文查询，全库 18,971 件） | P@1 | MRR@10 | Recall@10 | nDCG@10 | Hit@5 | Hit@10 | CPU P95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1` 双路 BM25（AND + OR） | 52.57% | 63.03% | 69.32% | 0.6126 | 76.65% | 85.60% | 10.7 ms |
| `E2` 纯 BGE-M3 向量（1024-dim） | 55.04% | 65.46% | 70.97% | 0.6355 | 79.73% | 86.73% | 28.2 ms |
| `E3` 三路平铺 RRF | 56.89% | 67.57% | 76.25% | 0.6752 | 82.82% | 90.74% | 53.2 ms |
| **`E4` 两级融合 RRF（线上粗排）** | **57.00%** | **67.62%** | **76.21%** | **0.6750** | **82.72%** | **90.74%** | **53.2 ms** |
| **`E6` 约束预过滤 + 主模型 Top-10 Listwise 精排** | **70.99%** | **77.60%** | **75.27%** | **0.6975** | **86.63%** | **88.99%** | **精排 P50 403 ms** |

- **配对 Bootstrap 95% 置信区间（10,000 次重采样）**：两级 RRF 相比纯 BM25 在 `P@1 (+4.42 pp [+1.95, +6.89])`、`MRR@10 (+4.59 pp)`、`Recall@10 (+6.89 pp [+5.08, +8.77])`、`nDCG@10 (+6.24)` 全部统计显著提升；相比纯 BGE-M3 在 `Recall@10 (+5.24 pp)` 与 `nDCG@10 (+3.95)` 同样显著占优；在 101 题场景化需求桶中 `nDCG@10` 由 `0.5625` 提至 **`0.6804`**。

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
- **非「零正则」而是「去 NL 意图正则」**：M10 中文路径已彻底移除自然语言偏好词表、刚性偏好账本与中文原话引用正则，仅保留作用域切换、PII 敏感信息拦截（`MemoryWriteFilter`）、提示注入清洗与价格核验等少量确定性安全边界；英文兼容路径保留原逻辑以维持 246 条旧测试。
- **同轮连续只读并发 + 写操作因果屏障**：模型单步输出的连续 2+ 个不同只读工具（`search_catalog` / `get_product_detail` / `get_cart` / `get_my_orders` / `recall_memories`）通过 `ThreadPoolExecutor` 与只读 SQLite 隔离连接并发执行，写操作自动充当因果屏障按原序立即提交。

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
