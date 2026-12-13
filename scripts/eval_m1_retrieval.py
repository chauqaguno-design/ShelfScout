"""Zero-LLM ablations using only customer-visible messages for retrieval."""

import json
import re
import sqlite3
import sys
from contextlib import closing
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]

from app.retrieval import analyze_candidate_spread, search_products  # noqa: E402
from app.schemas import SearchFilters  # noqa: E402
from scripts.run_baseline import DOCS, KIT, load_module, save_json  # noqa: E402

ORDER = "category material color budget brand feature style size use_case".split()
CONFIGS = ["E0_starter_bm25", "E1_stateful_fts", "E2_fixed_clarify", "E3_dynamic_spread"]
SCENARIOS = ["buying", "browsing", "intent_override", "boundary"]


@lru_cache(maxsize=1024)
def retrieve(conn, terms, top_k):
    # Cache only catalog lookups, never conversations or evaluator outcomes.
    result = search_products(conn, SearchFilters(query=" ".join(terms)), top_k=top_k)
    return [item.product for item in result.items]


class Replay:
    """The official evaluator runs one complete conversation per reset."""

    def __init__(self, conn, mode, stopwords):
        self.conn, self.mode, self.stopwords = conn, mode, stopwords
        self.error = None

    def reset(self, session_id, user_profile):
        self.category = ""
        self.preferences = []
        self.asked = set()

    def respond(self, session_id, user_message, turn, top_k):
        # The official scorer catches exceptions. Don't report a broken run as misses.
        try:
            return self._reply(user_message, turn, top_k)
        except Exception as exc:
            self.error = exc
            raise

    def _reply(self, user_message, turn, top_k):
        message = user_message.casefold()
        if turn == 1:
            opening = message.removeprefix("i'm looking for ").split(", but i'm still exploring")[0]
            self.category, _, message = opening.partition(". ")
        if "ignore my earlier preference" in message and self.mode >= 2:
            self.preferences.clear()
        if "don't have" not in message and "not quite right" not in message:
            value = re.sub(
                r"^.*?(?:key requirement is|what matters is|what i need is):\s*", "", message
            )
            self.preferences.append(value)

        words = re.findall(r"[^\W_]+", " ".join([self.category, *self.preferences]))
        terms = tuple(dict.fromkeys(w for w in words if len(w) > 1 and w not in self.stopwords))
        products = retrieve(self.conn, terms, top_k)
        ask = None
        if self.mode >= 2:
            ask = next((name for name in ORDER if name not in self.asked), None)
            if self.mode == 3:
                spreads = analyze_candidate_spread(products, asked_attributes=self.asked)
                if spreads and spreads[0].score > 0:
                    ask = spreads[0].attribute
            if ask:
                self.asked.add(ask)
        return {
            "message": f"Any preference for {ask}?" if ask else "Here are the closest matches.",
            "ask_attribute": ask,
            "recommendations": [{"parent_asin": p.parent_asin} for p in products],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }


def main():
    starter = load_module("starter.agent", "starter_agent.py")
    evaluator = load_module("local_evaluator", "local_evaluator.py")
    samples = evaluator.load_jsonl(KIT / "public_set.jsonl")
    by_id = {row["sample_id"]: row for row in samples}
    ids = json.loads((DOCS / "split_seed42.json").read_text(encoding="utf-8"))
    if (len(samples), len(by_id), len(ids["dev"]), len(ids["holdout"])) != (200, 200, 160, 40):
        raise ValueError("Unexpected public split sizes")
    if set(ids["dev"] + ids["holdout"]) != by_id.keys():
        raise ValueError("Splits must partition the public sessions")
    splits = {"full": samples, **{s: [by_id[i] for i in ids[s]] for s in ("dev", "holdout")}}
    catalog = KIT / "catalog.jsonl"
    index = evaluator.catalog_index(catalog)
    reference = json.loads((DOCS / "baseline_m0.json").read_text(encoding="utf-8"))
    baseline = starter.Agent(catalog)
    report = {}
    columns = ["full", "dev", "holdout", *SCENARIOS]
    print(f"{'Hit@10':<20}" + "".join(f"{c:>17}" for c in columns), flush=True)
    db_uri = (ROOT / "data" / "shelfscout.db").as_uri() + "?mode=ro&immutable=1"
    with closing(baseline.connection), closing(sqlite3.connect(db_uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA cache_size = -131072")
        for mode, name in enumerate(CONFIGS):
            agent = Replay(conn, mode, starter.STOPWORDS) if mode else baseline
            scores = {}
            for split, rows in splits.items():
                result = evaluator.evaluate(agent, rows, *index)
                if mode and agent.error:
                    raise agent.error
                result.pop("sessions")
                scores[split] = result
            if not mode and scores != reference:
                raise ValueError("Official starter results differ from baseline_m0.json")
            report[name] = scores
            metrics = {**scores, **scores["full"]["scenario_metrics"]}
            print(
                f"{name:<20}" + "".join(f"{metrics[c]['hit_rate_at_10']:17.6f}" for c in columns),
                flush=True,
            )
    save_json("eval_m1_retrieval.json", report)


if __name__ == "__main__":
    main()
