import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Check one (model, engine) pair against the matrix"
    )
    ap.add_argument("--matrix", type=Path, default=HERE / "matrix.json")
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True)
    args = ap.parse_args()
    m = json.loads(args.matrix.read_text())
    if args.model not in m["models"]:
        print(f"::error::unknown model '{args.model}'; known: {', '.join(m['models'])}")
        return 1
    if args.engine not in m["engines"]:
        print(
            f"::error::unknown engine '{args.engine}'; known: {', '.join(m['engines'])}"
        )
        return 1
    model = m["models"][args.model]
    engine = m["engines"][args.engine]
    variant = model["variants"].get(args.engine) or {
        "unsupported": "No 4-bit build of this model is known for this engine."
    }
    if variant.get("unsupported"):
        print(
            f"::error::{model['label']} cannot run on {engine['label']}: {variant['unsupported']}"
        )
        return 1
    out = {
        "install": engine["install"],
        "label": f"{model['label']} on {engine['label']}",
        "lemonade_model": variant.get("model") or variant["register"]["name"],
        "experimental": "true" if variant.get("experimental") else "false",
    }
    print(json.dumps(out, indent=1))
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as fh:
            for k, v in out.items():
                fh.write(f"{k}={v}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
