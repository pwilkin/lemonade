import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from lemonade_api import Lemonade, StreamResult

DATASET_REPO = "nvidia/SPEED-Bench"
DEPTHS = {"d0": "throughput_1k", "d32k": "throughput_32k"}
MIN_CHARS = {"throughput_1k": 2000, "throughput_32k": 60000}
PLACEHOLDER = "FULL BENCHMARK DATA SHOULD BE FETCHED"


def load_prompts(split: str, per_category: int) -> List[Dict[str, Any]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        DATASET_REPO, f"{split}/test-00000-of-00001.parquet", repo_type="dataset"
    )
    df = pd.read_parquet(path)
    picked: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    for _, row in df.iterrows():
        cat = str(row["category"])
        if counts.get(cat, 0) >= per_category:
            continue
        turns = [str(t) for t in row["turns"] if str(t).strip()]
        if not turns or PLACEHOLDER in turns[0]:
            continue
        if len(turns[0]) < MIN_CHARS.get(split, 0):
            continue
        counts[cat] = counts.get(cat, 0) + 1
        picked.append(
            {"id": str(row["question_id"]), "category": cat, "prompt": turns[0]}
        )
    return picked


def median(values: List[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None and v > 0]
    return statistics.median(vals) if vals else None


def backend_stats(api: Lemonade) -> Dict[str, Any]:
    try:
        return api.stats()
    except Exception:
        return {}


def measure(
    api: Lemonade, model: str, prompt: str, osl: int, extra: Dict[str, Any]
) -> Dict[str, Any]:
    res: StreamResult = api.chat_stream(
        model, [{"role": "user", "content": prompt}], max_tokens=osl, extra=extra
    )
    stats = backend_stats(api) if res.ok else {}
    row: Dict[str, Any] = {
        "ok": res.ok,
        "error": res.error,
        "prompt_tokens": res.prompt_tokens,
        "cached_tokens": res.cached_tokens,
        "completion_tokens": res.output_tokens,
        "finish_reason": res.finish_reason,
        "latency_s": res.latency,
        "ttft_s": res.ttft,
        "decode_tps_client": res.client_decode_tps,
    }
    if res.ok and res.prompt_tokens and res.ttft:
        row["prefill_tps_client"] = res.prompt_tokens / res.ttft
    t = res.timings
    if t.get("prompt_per_second"):
        row["prefill_tps_backend"] = t["prompt_per_second"]
    elif stats.get("time_to_first_token") and res.prompt_tokens:
        processed = res.prompt_tokens - (stats.get("cache_tokens") or 0)
        if processed > 0:
            row["prefill_tps_backend"] = processed / stats["time_to_first_token"]
    if t.get("predicted_per_second"):
        row["decode_tps_backend"] = t["predicted_per_second"]
    elif stats.get("tokens_per_second"):
        row["decode_tps_backend"] = stats["tokens_per_second"]
    for key in ("draft_n", "draft_n_accepted"):
        if key in t:
            row[key] = t[key]
    return row


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in rows if r["ok"]]
    out: Dict[str, Any] = {"samples": len(rows), "ok": len(ok)}
    if not ok:
        return out
    out["prompt_tokens"] = median([r.get("prompt_tokens") for r in ok])
    out["completion_tokens"] = median([r.get("completion_tokens") for r in ok])
    out["ttft_s"] = median([r.get("ttft_s") for r in ok])
    pp_backend = median([r.get("prefill_tps_backend") for r in ok])
    pp_client = median([r.get("prefill_tps_client") for r in ok])
    tg_backend = median([r.get("decode_tps_backend") for r in ok])
    tg_client = median([r.get("decode_tps_client") for r in ok])
    out["prefill_tps"] = pp_backend or pp_client
    out["prefill_source"] = "backend" if pp_backend else "client"
    out["prefill_tps_client"] = pp_client
    out["decode_tps"] = tg_backend or tg_client
    out["decode_source"] = "backend" if tg_backend else "client"
    out["decode_tps_client"] = tg_client
    drafted = sum(r.get("draft_n") or 0 for r in ok)
    if drafted:
        accepted = sum(r.get("draft_n_accepted") or 0 for r in ok)
        out["draft_accept_rate"] = accepted / drafted
    return out


def concurrent_run(
    api: Lemonade,
    model: str,
    prompts: List[Dict[str, Any]],
    osl: int,
    extra: Dict[str, Any],
    concurrency: int,
) -> Dict[str, Any]:
    jobs = [prompts[i % len(prompts)]["prompt"] for i in range(concurrency * 2)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(
            pool.map(
                lambda p: api.chat_stream(
                    model,
                    [{"role": "user", "content": p}],
                    max_tokens=osl,
                    extra=extra,
                ),
                jobs,
            )
        )
    wall = time.perf_counter() - t0
    ok = [r for r in results if r.ok]
    total_out = sum(r.output_tokens for r in ok)
    return {
        "concurrency": concurrency,
        "requests": len(jobs),
        "ok": len(ok),
        "wall_s": wall,
        "output_tokens": total_out,
        "aggregate_tps": total_out / wall if wall > 0 else None,
        "per_request_decode_tps": median([r.client_decode_tps for r in ok]),
        "errors": [r.error for r in results if not r.ok][:5],
    }


def run(args: argparse.Namespace) -> Dict[str, Any]:
    api = Lemonade(args.base_url)
    extra = json.loads(args.extra)
    warm = api.chat_stream(
        args.model,
        [{"role": "user", "content": "Say hello in five words."}],
        max_tokens=32,
        extra=extra,
    )
    report: Dict[str, Any] = {
        "dataset": DATASET_REPO,
        "osl": args.osl,
        "per_category": args.per_category,
        "extra": extra,
        "warmup_ok": warm.ok,
        "warmup_error": warm.error,
        "depths": {},
    }
    prompts_by_depth: Dict[str, List[Dict[str, Any]]] = {}
    for depth, split in DEPTHS.items():
        prompts = load_prompts(split, args.per_category)
        prompts_by_depth[depth] = prompts
        rows = []
        for p in prompts:
            row = measure(api, args.model, p["prompt"], args.osl, extra)
            row.update({"id": p["id"], "category": p["category"]})
            rows.append(row)
            print(
                f"[speed] {depth} {p['category']:<12} ok={row['ok']} "
                f"pp={row.get('prefill_tps_backend') or row.get('prefill_tps_client')} "
                f"tg={row.get('decode_tps_backend') or row.get('decode_tps_client')} "
                f"ptok={row.get('prompt_tokens')} err={row.get('error')}",
                flush=True,
            )
        report["depths"][depth] = {
            "split": split,
            "summary": summarize(rows),
            "rows": rows,
        }
    if args.concurrency > 1:
        report["concurrent"] = concurrent_run(
            api,
            args.model,
            prompts_by_depth["d0"],
            args.osl,
            extra,
            args.concurrency,
        )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Engine-agnostic speed bench")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--osl", type=int, default=1024)
    ap.add_argument("--per-category", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--extra", default='{"temperature": 0}')
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    report = run(args)
    args.output.write_text(json.dumps(report, indent=2))
    ok = all(d["summary"].get("ok") for d in report["depths"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
