import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pick(requested: str, pilot: list, everything: list, kind: str) -> list:
    requested = requested.strip()
    if requested in ("", "pilot"):
        return pilot
    if requested == "all":
        return everything
    items = [s.strip() for s in requested.split(",") if s.strip()]
    unknown = [s for s in items if s not in everything]
    if unknown:
        raise SystemExit(f"unknown {kind}: {unknown}; known: {everything}")
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", type=Path, default=HERE / "matrix.json")
    ap.add_argument("--models", default="pilot")
    ap.add_argument("--engines", default="pilot")
    ap.add_argument("--include-experimental", default="true")
    args = ap.parse_args()
    m = json.loads(args.matrix.read_text())
    models = pick(args.models, m["pilot"]["models"], list(m["models"]), "models")
    engines = pick(args.engines, m["pilot"]["engines"], list(m["engines"]), "engines")
    with_exp = args.include_experimental.lower() in ("1", "true", "yes")
    include, unsupported = [], []
    for mk in models:
        for ek in engines:
            v = m["models"][mk]["variants"].get(ek)
            if v is None:
                v = {
                    "unsupported": "No 4-bit build of this model is known for this engine."
                }
            if v.get("unsupported"):
                unsupported.append(
                    {"model": mk, "engine": ek, "reason": v["unsupported"]}
                )
                continue
            if v.get("experimental") and not with_exp:
                continue
            include.append(
                {
                    "model": mk,
                    "engine": ek,
                    "install": m["engines"][ek]["install"],
                    "name": f"{m['models'][mk]['label']} / {m['engines'][ek]['label']}",
                }
            )
    if not include:
        raise SystemExit("no supported (model, engine) pairs selected")
    print(json.dumps({"include": include}, indent=1))
    print(json.dumps(unsupported, indent=1))
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as fh:
            fh.write(f"matrix={json.dumps({'include': include})}\n")
            fh.write(f"unsupported={json.dumps(unsupported)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
