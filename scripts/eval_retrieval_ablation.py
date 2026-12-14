"""Local CPU-only retrieval evaluation. Run --pool before judging, then run without flags."""

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import settings  # noqa: E402
from app.constraints import validate_candidate  # noqa: E402
from app.db import row_to_product  # noqa: E402
from app.dense import DenseCatalogIndex, OnnxCrossEncoder, OnnxEmbedder, digest  # noqa: E402
from app.retrieval import search_products  # noqa: E402
from app.schemas import SearchFilters  # noqa: E402

DATA = ROOT / "data/eval"
BENCH = DATA / "retrieval_benchmark.json"
QRELS = DATA / "retrieval_qrels.json"
FROZEN = "077241303e316c4356d172317e441c86b33a64832c7ad9e4acc49ecb3c5231b5"
ARMS = {
    "E0": "bm25",
    "E1": "lexical",
    "E2": "dense",
    "E3": "hybrid",
    "E4": "hybrid",
    "flat": "hybrid",
}
ZERO = "verified_zero_hit"


def read(path):
    return json.loads(path.read_text("utf8"))


def checksum(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf8")


def request(case):
    return SearchFilters(query=case["query"], **case["filters"])


def load_arm(conn, arm):
    index = ce = None
    if arm not in ("E0", "E1"):
        index = DenseCatalogIndex(
            settings.dense_index_dir, OnnxEmbedder(settings.embedding_model_dir)
        ).load(conn)
        if index.degraded_reason:
            raise RuntimeError(index.degraded_reason)
    if arm == "E4":
        ce = OnnxCrossEncoder(settings.reranker_model_dir).load()
    return index, ce


def run(conn, case, arm, index, ce):
    filters = request(case)
    start = perf_counter()
    r = search_products(
        conn,
        filters,
        top_k=20,
        channels=ARMS[arm],
        retriever=index,
        reranker=ce,
        fusion_mode="three_way_flat" if arm == "flat" else "two_stage",
    )
    elapsed = 1000 * (perf_counter() - start)
    if r.degraded_reason or (
        r.eligible_count and arm == "E4" and r.retrieval_mode != "hybrid_rerank"
    ):
        raise RuntimeError((arm, case["id"], r.degraded_reason))
    violations = [
        i.product.parent_asin
        for i in r.items
        if validate_candidate(i.product, filters).status != "PASS"
    ]
    return dict(
        ids=[i.product.parent_asin for i in r.items],
        eligible_count=r.eligible_count,
        violations=violations,
        ms=round(elapsed, 4),
        stages={k: round(v, 4) for k, v in r.stage_ms.items()},
    )


def verify_zero(conn, cases):
    checks = {q["id"]: request(q) for q in cases if q["bucket"] == ZERO}
    counts = dict.fromkeys(checks, 0)
    n = 0
    for row in conn.execute("SELECT * FROM products"):
        product = row_to_product(row)
        n += 1
        for key, filters in checks.items():
            if validate_candidate(product, filters).status == "PASS":
                counts[key] += 1
    if n != 50000 or any(counts.values()):
        raise RuntimeError((n, counts))
    return dict(scanned_per_query=n, passes=counts)


def pool_ids(cases, results):
    return {
        q["id"]: sorted(
            {
                a
                for arm in results
                if q["id"] in results[arm]
                for a in results[arm][q["id"]]["ids"][:10]
            }
        )
        for q in cases
    }


def blind_pool(conn, cases):
    index, ce = load_arm(conn, "E4")
    results = {a: {} for a in ARMS}
    for i, q in enumerate(cases):
        for arm in ARMS:
            if arm == "flat" and q["split"] != "dev":
                continue
            results[arm][q["id"]] = run(conn, q, arm, index, ce if arm == "E4" else None)
        if i % 10 == 9:
            print(i + 1, flush=True)
    pool = pool_ids(cases, results)
    blind = {}
    for q in cases:
        key = q["id"]
        blind[key] = [
            row_to_product(
                conn.execute("SELECT * FROM products WHERE parent_asin=?", (asin,)).fetchone()
            ).model_dump(exclude={"description", "title_zh", "summary_zh", "price_cny"})
            for asin in pool[key]
        ]
    save(DATA / "blind_pool.json", blind)
    print("Pooled pairs", sum(map(len, pool.values())), flush=True)
    print(verify_zero(conn, cases))


def metrics(run, labels, zero):
    ids = run["ids"]
    values = [labels.get(a, 0) for a in ids]

    def dcg(grades):
        return sum((2**v - 1) / np.log2(i + 2) for i, v in enumerate(grades[:5]))

    ideal = dcg(sorted(labels.values(), reverse=True))
    relevant = sum(v == 2 for v in labels.values())
    m = dict(hard_violations=len(run["violations"]), returned=len(ids))
    if zero:
        return dict(m, zero_fp=int(bool(ids)))
    return dict(
        m,
        hit5=int(2 in values[:5]),
        p1=int(values[:1] == [2]),
        recall20=values.count(2) / max(1, relevant),
        ndcg5=float(dcg(values) / ideal) if ideal else 0.0,
    )


def mean(rows, key):
    vals = [row[key] for row in rows if key in row]
    return round(float(np.mean(vals)), 6) if vals else None


def pct(values):
    return {f"p{p}": round(float(np.percentile(values, p)), 3) for p in (50, 95)}


def summary(rows):
    result = {k: mean(rows, k) for k in ("hit5", "recall20", "ndcg5", "p1", "zero_fp")}
    result["returned"] = sum(r["returned"] for r in rows)
    result["gate_failures"] = sum(len(r["gate_violations"]) for r in rows)
    result["audited_failures"] = sum(r["hard_violations"] for r in rows)
    result["hard_violation_rate"] = sum(r["hard_violations"] for r in rows) / max(
        1, result["returned"]
    )
    result["latency_ms"] = pct([r["ms"] for r in rows])
    result["stage_ms"] = {
        key: pct([r["stages"].get(key, 0) for r in rows])
        for key in sorted(set().union(*(r["stages"] for r in rows)))
    }
    return result


def paired(left, right):
    rng = np.random.default_rng(42)
    result = {}
    for key in ("hit5", "recall20", "ndcg5", "p1", "zero_fp", "ms"):
        diff = np.array([a[key] - b[key] for a, b in zip(left, right) if key in a])
        if diff.size:
            samples = rng.choice(diff, (10000, len(diff))).mean(axis=1)
            result[key] = dict(
                delta=round(float(diff.mean()), 6),
                ci95=np.round(np.percentile(samples, [2.5, 97.5]), 6).tolist(),
            )
    # Resample whole queries, keeping each arm's number of returned items.
    idx = rng.integers(len(left), size=(10000, len(left)))

    def rates(rows):
        failed = np.array([r["hard_violations"] for r in rows])
        total = np.array([r["returned"] for r in rows])
        return failed[idx].sum(axis=1) / np.maximum(1, total[idx].sum(axis=1))

    def p95(rows):
        return np.percentile(np.array([r["ms"] for r in rows])[idx], 95, axis=1)

    for key, statistic in (("hard_violation_rate", rates), ("p95_ms", p95)):
        result[key] = dict(
            ci95=np.percentile(statistic(left) - statistic(right), [2.5, 97.5]).tolist()
        )
    return result


def wins(left, right, key):
    delta = [a[key] - b[key] for a, b in zip(left, right)]
    if key == "zero_fp":
        delta = [-d for d in delta]
    return [sum(v > 0 for v in delta), delta.count(0), sum(v < 0 for v in delta)]


def aggregate(cases, runs, split):
    keys = [q["id"] for q in cases if q["split"] == split]
    rows = {arm: [rows[key] for key in keys] for arm, rows in runs.items() if keys[0] in rows}
    pairs = [("E1", "E0"), ("E2", "E1"), ("E3", "E1"), ("E4", "E3"), ("E4", "E1")]
    if split == "dev":
        pairs.append(("E3", "flat"))
    buckets = {}
    for bucket in dict.fromkeys(q["bucket"] for q in cases):
        sub = [q["id"] for q in cases if q["split"] == split and q["bucket"] == bucket]
        by_arm = {arm: [runs[arm][key] for key in sub] for arm in rows}
        compare = "zero_fp" if bucket == ZERO else "ndcg5"
        buckets[bucket] = dict(
            n=len(sub),
            metric=compare,
            arms={a: summary(r) for a, r in by_arm.items()},
            wins={f"{a}-{b}": wins(by_arm[a], by_arm[b], compare) for a, b in pairs},
        )
    return dict(
        arms={a: summary(r) for a, r in rows.items()},
        buckets=buckets,
        paired={f"{a}-{b}": paired(rows[a], rows[b]) for a, b in pairs},
    )


def evaluate(conn, cases):
    labels = read(QRELS)
    manifest = read(settings.dense_index_dir / "manifest.json")
    if (
        labels["benchmark_sha256"] != FROZEN
        or manifest["catalog_fingerprint"] != labels["catalog_fingerprint"]
    ):
        raise ValueError("judgment version mismatch")
    runs = {a: {} for a in ARMS}
    cold = {}
    engines = {}
    for arm in ARMS:
        start = perf_counter()
        engines[arm] = load_arm(conn, arm)
        run(conn, cases[0], arm, *engines[arm])
        cold[arm] = round(1000 * (perf_counter() - start), 3)
        print(arm, "init + first dev query", cold[arm], flush=True)

    rng = np.random.default_rng(42)
    for i, q in enumerate(cases):
        key = q["id"]
        for arm in rng.permutation(list(ARMS)).tolist():
            if arm == "flat" and q["split"] != "dev":
                continue
            row = run(conn, q, arm, *engines[arm])
            if (q["bucket"] == ZERO) != (row["eligible_count"] == 0):
                raise ValueError(("unexpected eligible count", key))
            row["gate_violations"] = row["violations"]
            row["violations"] = sorted(
                set(row["gate_violations"])
                | set(labels["evidence_exceptions"].get(key, {})).intersection(row["ids"])
            )
            row.update(metrics(row, labels["judgments"][key], q["bucket"] == ZERO))
            runs[arm][key] = row
        if i % 10 == 9:
            print(i + 1, flush=True)
    pool = pool_ids(cases, runs)
    for key, ids in pool.items():
        if sorted(labels["judgments"][key]) != ids:
            raise ValueError(("Blind pool changed. Review required.", key))
    ce = engines["E4"][1]
    result = dict(
        benchmark_sha256=FROZEN,
        qrels_sha256=checksum(QRELS),
        manifest=manifest,
        index_bytes=index_bytes(),
        reranker=dict(
            file=ce.model.name,
            sha256_prefix=digest(ce.model),
            tokenizer_sha256_prefix=digest(ce.tokenizer),
        ),
        cold_ms=cold,
        dev=aggregate(cases, runs, "dev"),
        test=aggregate(cases, runs, "test"),
        runs=runs,
        mask_ms=benchmark_mask(),
        zero_check=verify_zero(conn, cases),
    )
    test = result["test"]["arms"]
    result["enable_reranker"] = bool(
        test["E4"]["p1"] - test["E3"]["p1"] >= 0.03 and test["E4"]["latency_ms"]["p95"] <= 400
    )
    save(ROOT / "docs/eval_retrieval_ablation.json", result)
    print(test)
    report(result)


def index_bytes():
    return {
        key: (settings.dense_index_dir / key).stat().st_size
        for key in ("embeddings.npy", "asins.json", "manifest.json")
    }


def benchmark_mask():
    """Real 50k matrix, randomized row masks, interleaved methods, same stable top-k."""
    matrix = np.load(settings.dense_index_dir / "embeddings.npy").astype(np.float32, copy=False)
    rng = np.random.default_rng(48)
    out = {}
    for k in [100, 1000, 2500, 5000, 10000, 25000, 45000]:
        times = {"slice": [], "full": []}
        for i in range(35):
            mask = np.zeros(len(matrix), bool)
            mask[rng.choice(len(matrix), k, replace=False)] = True
            v = matrix[i].copy()
            for method in list(times) if i % 2 else reversed(times):
                start = perf_counter()
                if method == "slice":
                    idx = np.flatnonzero(mask)
                    scores = matrix[idx] @ v
                    top = idx[np.argsort(-scores, kind="stable")[:100]]
                else:
                    scores = matrix @ v
                    scores[~mask] = -np.inf
                    top = np.argsort(-scores, kind="stable")[:100]
                times[method].append((perf_counter() - start) * 1000)
                if not mask[top].all():
                    raise AssertionError("ineligible item")
        out[str(k)] = {key: round(float(np.median(val[5:])), 4) for key, val in times.items()}
    return out


def report(data):
    test = data["test"]["arms"]
    delta = data["test"]["paired"]["E4-E3"]["p1"]
    decision = "开启" if data["enable_reranker"] else "关闭"
    lines = [
        "# ShelfScout M8B 检索消融",
        "",
        f"**默认{decision} Cross-Encoder。** E4 对 E3 的 P@1 变化为 {100 * delta['delta']:+.2f} 个百分点，"
        f"配对 95% 区间为 [{100 * delta['ci95'][0]:+.2f}, {100 * delta['ci95'][1]:+.2f}]。"
        f"E4 预热后 CPU P95 为 {test['E4']['latency_ms']['p95']:.2f} ms。"
        "预设门槛要求 P@1 至少提高 3 个百分点，且 P95 不超过 400 ms。",
        "",
        f"E3 对 E1 的 P@1 变化为 {100 * data['test']['paired']['E3-E1']['p1']['delta']:+.2f} 个百分点。"
        f"E4 对 E3 的 nDCG@5 变化为 {test['E4']['ndcg5'] - test['E3']['ndcg5']:+.4f}，"
        f"中位耗时增加 {test['E4']['latency_ms']['p50'] - test['E3']['latency_ms']['p50']:.2f} ms。"
        "重排只改变前 20 名的次序，因而不改变相对 Recall@20。"
        "开发集 flat 与两级融合的 P@1 持平，flat 的 nDCG@5 略高，不能据此宣称两级融合全面占优。",
        "",
        f"**证据风险**　E3 返回 {test['E3']['returned']} 次，程序资格校验失败 {test['E3']['gate_failures']} 次，"
        f"合并盲审后发现 {test['E3']['audited_failures']} 次违规。"
        "Q104 包含合成漆皮，Q107 用金色作比较，Q109 的两双鞋只提到了搭配的黑色连衣裙。"
        "这些商品均已判 0 分，ASIN 与理由见 qrels 的 evidence_exceptions。"
        "本轮保留 M8A 门禁口径。终端用户仍可能看到词面匹配、实物属性缺证的结果。",
        "",
        "另一个限制是主商品与配件的方向判断。Q087 鞋撑、Q094 鞋拔都未召回满分商品。"
        "M8A 对 shoe 等类型词会排除部分护理配件，且需扫描标题和类目。"
        "Q044、Q087、Q094 的 E3 耗时分别为 "
        + "、".join(f"{data['runs']['E3'][q]['ms']:.1f}" for q in ("Q044", "Q087", "Q094"))
        + " ms，单次慢查询仍可能超过 400 ms。",
        "",
        "## 实验设计与审计边界",
        "",
        "对照中文 20 题与 split_seed42 的 40 个官方目标商品，排除其具体购物意图。"
        "冻结文件包含英文 query、判定目标 target 和独立的结构化 filters。检索不会读取 target。"
        "多约束和无解题以 query 与 filters 的组合为完整请求。30 条开发题每桶 5 条，冻结测试共 100 条。",
        "",
        f"查询 SHA-256 `{data['benchmark_sha256']}`，标注 SHA-256 `{data['qrels_sha256']}`。"
        "按 ASIN 对各路 Top-10 取并集，测试集只合并 E0–E4，开发集另含 flat。"
        "按 ASIN 排序隐藏来源、名次和分数，依据商品标题、类目、属性与必要的特征证据逐项判读。"
        "这是模型盲审，尚无人类评审员独立复核。可运行 --pool 导出本地商品卡与公开 qrels 对照。",
        "",
        "2 分表示商品身份和关键要求均有证据，含明确可选款式或包含目标商品的套装。"
        "1 分表示同类但缺少软属性、功能部分符合或有可用替代。错误主商品、相反配件或硬条件缺乏证据计 0。"
        "目录声称的材质和颜色不代表已核实具体 SKU。候选池之外按未判处理，未判项无增益。",
        "",
        "E0 为单路 FTS5 OR 加权 BM25。E1 保留 M8A 的 AND、OR 两路和原权重，单词只跑 OR。"
        "E2 只用本地 MiniLM 余弦检索。E3 先融合词法两路，再以单列词法名次与向量名次融合。"
        "每路均在资格集合内取前 100，RRF k=60。E4 对 E3 前 20 个按 MS MARCO logits 稳定重排。"
        "flat 在开发集把三路直接融合。所有方法共用 SQLite 条件、M8A 校验及零命中建议，计时包括建议生成。",
        "",
        "Hit@5、P@1 和已判候选池相对 Recall@20 仅认 2 分。nDCG@5 的增益为 2^grade − 1。"
        "这四项在无解桶外逐题等权平均，测试 90 题、开发 25 题。没有已判满分项时 Recall 记 0，IDCG 为 0 时 nDCG 记 0。"
        "Zero FP 是全库无解题中实际返回商品的比例，不将单独列出的放宽建议算作商品。"
        "违规率分母为全部返回的 Top-20 商品次数，分子含程序资格失败及盲审发现的证据冲突。"
        "未被任何方法排进前十的尾部商品只做程序校验，实际违规率可能更高。",
        "",
    ]
    labels = read(QRELS)["judgments"]
    cases = read(BENCH)
    for split, name in [("test", "冻结测试"), ("dev", "开发集")]:
        lines.append("")
        arms = data[split]["arms"]
        keys = [q["id"] for q in cases if q["split"] == split and q["bucket"] != ZERO]
        missed = [k for k in keys if 2 not in labels[k].values()]
        lines.extend(
            [
                f"## {name}",
                "",
                f"共判读 {sum(len(labels[k]) for k in keys)} 对。"
                f"未见满分候选的题目为 {', '.join(missed) or '无'}。保留全部题目。",
                "",
                "|组别|Hit@5|相对 R@20|nDCG@5|P@1|硬违规|Zero FP|P50 ms|P95 ms|冷启动 ms|",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a, r in arms.items():
            lines.append(
                f"|{a}|{r['hit5']:.2%}|{r['recall20']:.2%}|{r['ndcg5']:.4f}|"
                f"{r['p1']:.2%}|{r['hard_violation_rate']:.3%}|{r['zero_fp']:.2%}|"
                f"{r['latency_ms']['p50']:.2f}|{r['latency_ms']['p95']:.2f}|{data['cold_ms'][a]:.2f}|"
            )
    lines.extend(
        [
            "",
            "## 分桶结果与胜负",
            "",
            "前五桶显示 nDCG@5，越高越好。最后一桶显示 Zero FP，越低越好。末两列依次为逐题胜 / 平 / 负。"
            "开发 5 条和冻结 10 条无解题分别独立扫描 50,000 件商品，通过资格校验的商品数均为 0。",
            "",
            "|桶|题数|E0|E1|E2|E3|E4|E3 对 E1|E4 对 E3|",
            "|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for name, b in data["test"]["buckets"].items():
        vals = [f"{r[b['metric']]:.3f}" for r in b["arms"].values()]
        vals += [" / ".join(map(str, b["wins"][k])) for k in ("E3-E1", "E4-E3")]
        lines.append(f"|{name}|{b['n']}|" + "|".join(vals) + "|")
    lines.extend(
        [
            "",
            "## 配对 Bootstrap 95% 区间",
            "",
            "固定种子 42，按查询成对有放回抽样 10,000 次，表中为前者减后者的均值和百分位区间，单位为百分点。"
            "零命中率差与耗时差见 JSON。",
            "",
            "|对照|Hit@5|相对 R@20|nDCG@5 × 100|P@1|",
            "|---|---|---|---|---|",
        ]
    )
    for pair, r in data["test"]["paired"].items():
        vals = []
        for k in ("hit5", "recall20", "ndcg5", "p1"):
            lo, hi = r[k]["ci95"]
            vals.append(f"{r[k]['delta'] * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]")
        lines.append(f"|{pair}|" + "|".join(vals) + "|")
    lines.extend(
        [
            "",
            "## CPU 分阶段耗时",
            "",
            "ONNX Runtime CPU 单会话 4 线程。冷启动为同进程各组新实例初始化加首条开发查询，含索引核验，"
            "未清空操作系统文件缓存。预热后每题每组一次，种子 42 打乱每题执行顺序。"
            "各阶段按冻结 100 条统计 P50 / P95 ms，未运行记 0。总耗时还含融合、取商品与特征统计，各分位数不可直接相加。",
            "",
            "|组别|过滤|FTS|编码|向量|重排|放宽建议|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a, r in test.items():
        vals = []
        for key in ("filter_ms", "fts_ms", "embed_ms", "dense_ms", "rerank_ms", "relax_ms"):
            v = r["stage_ms"].get(key, dict(p50=0, p95=0))
            vals.append(f"{v['p50']:.2f} / {v['p95']:.2f}")
        lines.append(f"|{a}|" + "|".join(vals) + "|")
    lines.extend(
        [
            "",
            "## 掩码策略与复现",
            "",
            "真实 50,000 × 384 矩阵，随机掩码，交替执行 35 次，舍弃前 5 次。"
            "下表为点积至稳定 Top-100 的中位毫秒数，不含公共的 ASIN 映射。"
            "低于 10% 走切片，其余全矩阵打分后将掩码外分值置为负无穷。空集直接返回。",
            "",
            "|合格行数|切片|全矩阵|",
            "|---:|---:|---:|",
        ]
    )
    for n, v in data["mask_ms"].items():
        lines.append(f"|{n}|{v['slice']:.4f}|{v['full']:.4f}|")
    lines.extend(
        [
            "",
            f"v1 索引构建至写清单前用时 {data['manifest']['build_seconds']} 秒。"
            + "、".join(f"{k} 为 {n:,} 字节" for k, n in data["index_bytes"].items())
            + "。JSON 保留逐题 ASIN、时间、违规、零命中全库扫描及模型指纹。"
            "相同数据库和模型下，先执行构建命令，再执行消融命令。--pool 只生成盲审材料并检查无解题，不覆盖标注。",
            "",
            "```powershell",
            r".venv\Scripts\python.exe scripts/build_dense_index.py",
            r".venv\Scripts\python.exe scripts/eval_retrieval_ablation.py",
            "```",
            "",
        ]
    )
    (ROOT / "docs/eval_retrieval_ablation_report.md").write_text("\n".join(lines), "utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", action="store_true")
    args = parser.parse_args()
    if checksum(BENCH) != FROZEN:
        raise ValueError("Benchmark changed")
    cases = read(BENCH)
    conn = sqlite3.connect(settings.database_path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        if args.pool:
            blind_pool(conn, cases)
        else:
            evaluate(conn, cases)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
