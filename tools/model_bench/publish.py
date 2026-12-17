import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List


def stub(
    matrix: Dict[str, Any],
    model_key: str,
    engine_id: str,
    run_id: str,
    run_url: str,
    profile: str,
) -> Dict[str, Any]:
    engine = matrix["engines"][engine_id]
    model = matrix["models"][model_key]
    variant = model["variants"].get(engine_id, {})
    return {
        "schema": 1,
        "profile": profile,
        "missing": True,
        "run": {"id": run_id, "url": run_url},
        "engine": {
            "id": engine_id,
            "label": engine["label"],
            "recipe": engine["recipe"],
            "backend": engine.get("backend"),
        },
        "model": {
            "key": model_key,
            "label": model["label"],
            "family": model.get("family"),
            "lemonade_model": variant.get("model")
            or variant.get("register", {}).get("name"),
            "quant": variant.get("quant"),
            "experimental": bool(variant.get("experimental")),
        },
        "status": {
            s: "job failed before writing results"
            for s in ("speed", "sacb", "humanevalplus", "hle")
        },
        "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Merge benchmark results into the static site"
    )
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--site", type=Path, required=True)
    ap.add_argument("--site-src", type=Path, required=True)
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--run-url", required=True)
    ap.add_argument("--profile", default="full")
    ap.add_argument("--model", default=None)
    ap.add_argument("--engine", default=None)
    args = ap.parse_args()

    matrix = json.loads(args.matrix.read_text())
    planned = (
        [{"model": args.model, "engine": args.engine}]
        if args.model and args.engine
        else []
    )
    run_dir = args.site / "data" / "results" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    seen = set()
    for path in sorted(args.results.glob("*/result.json")):
        res = json.loads(path.read_text())
        res.setdefault("profile", args.profile)
        run = res.setdefault("run", {})
        run["id"] = run.get("id") or args.run_id
        run["url"] = run.get("url") or args.run_url
        key = f"{res['model']['key']}__{res['engine']['id']}"
        seen.add(key)
        (run_dir / f"{key}.json").write_text(json.dumps(res, indent=1))
    stubs = 0
    for item in planned:
        key = f"{item['model']}__{item['engine']}"
        if key not in seen:
            stubs += 1
            (run_dir / f"{key}.json").write_text(
                json.dumps(
                    stub(
                        matrix,
                        item["model"],
                        item["engine"],
                        args.run_id,
                        args.run_url,
                        args.profile,
                    ),
                    indent=1,
                )
            )
    if not any(run_dir.iterdir()):
        run_dir.rmdir()

    results: List[Dict[str, Any]] = []
    for path in sorted((args.site / "data" / "results").glob("*/*.json")):
        try:
            res = json.loads(path.read_text())
        except ValueError:
            continue
        res["path"] = str(path.relative_to(args.site))
        results.append(res)

    unsupported = [
        {"model": mk, "engine": ek, "reason": v["unsupported"]}
        for mk, m in matrix["models"].items()
        for ek, v in m["variants"].items()
        if v.get("unsupported")
    ]
    index = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "models": [
            {"key": k, "label": m["label"], "family": m.get("family")}
            for k, m in matrix["models"].items()
        ],
        "engines": [
            {
                "id": k,
                "label": e["label"],
                "recipe": e["recipe"],
                "backend": e.get("backend"),
            }
            for k, e in matrix["engines"].items()
        ],
        "defaults": matrix["defaults"],
        "judge": matrix["judge"].get("label") or matrix["judge"].get("model"),
        "unsupported": unsupported,
        "results": results,
    }
    sample_src = args.matrix.parent / matrix["hle_sample"]
    if sample_src.exists():
        sample = json.loads(sample_src.read_text())
        shutil.copy2(sample_src, args.site / "data" / "hle_sample.json")
        index["hle_sample"] = {
            k: sample[k]
            for k in ("name", "dataset", "revision", "size", "sha256", "seed")
        }
        index["hle_sample"]["smoke_cases"] = matrix["profiles"]["smoke"]["hle_cases"]
        index["hle_sample"]["full_cases"] = matrix["profiles"]["full"]["hle_cases"]
    (args.site / "data" / "index.json").write_text(json.dumps(index))
    for item in args.site_src.iterdir():
        if item.is_file():
            shutil.copy2(item, args.site / item.name)
    (args.site / ".nojekyll").write_text("")
    print(
        f"site has {len(results)} results; this run added {len(seen)} and {stubs} placeholders for failed jobs"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
