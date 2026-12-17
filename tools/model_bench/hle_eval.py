import argparse
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from lemonade_api import Lemonade

DATASET_REPO = "cais/hle"
DATASET_FILE = "data/test-00000-of-00001.parquet"

SYSTEM_EXACT_ANSWER = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your final answer}\n"
    "Exact Answer: {your succinct, final answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}"
)

SYSTEM_MC = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your answer choice}\n"
    "Answer: {your chosen answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}"
)

JUDGE_PROMPT = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available.

Reply with exactly these four fields, one per line:
extracted_final_answer: ...
reasoning: ...
correct: yes|no
confidence: <number>"""

JUDGE_MAX_RESPONSE_CHARS = 24000


def load_questions(n_cases: Optional[int], seed: int) -> List[Dict[str, Any]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or None
    path = hf_hub_download(
        DATASET_REPO,
        DATASET_FILE,
        repo_type="dataset",
        token=token,
        endpoint=os.environ.get("HLE_HF_ENDPOINT") or None,
    )
    df = pd.read_parquet(
        path, columns=["id", "question", "image", "answer", "answer_type", "category"]
    )
    df = df[df["image"].fillna("").astype(str).str.len() == 0]
    rows = [
        {
            "id": str(r["id"]),
            "question": str(r["question"]),
            "answer": str(r["answer"]),
            "answer_type": str(r["answer_type"]),
            "category": str(r["category"]),
        }
        for _, r in df.iterrows()
    ]
    rows.sort(key=lambda r: r["id"])
    if not n_cases or n_cases >= len(rows):
        return rows
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    rng = random.Random(seed)
    for items in by_cat.values():
        rng.shuffle(items)
    total = len(rows)
    quotas = {c: n_cases * len(v) / total for c, v in by_cat.items()}
    take = {c: int(math.floor(q)) for c, q in quotas.items()}
    left = n_cases - sum(take.values())
    for c in sorted(quotas, key=lambda c: quotas[c] - take[c], reverse=True)[:left]:
        take[c] += 1
    picked = [r for c, items in sorted(by_cat.items()) for r in items[: take[c]]]
    picked.sort(key=lambda r: r["id"])
    return picked


def parse_confidence(text: str) -> Optional[float]:
    m = re.findall(r"confidence\s*[:：]\s*\**\s*([0-9]+(?:\.[0-9]+)?)\s*%?", text, re.I)
    if not m:
        return None
    try:
        return max(0.0, min(100.0, float(m[-1])))
    except ValueError:
        return None


def parse_judge(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"raw": text[-4000:]}
    correct = re.findall(r"correct\s*[:：]\s*\**\s*(yes|no)\b", text, re.I)
    out["correct"] = correct[-1].lower() == "yes" if correct else None
    ext = re.findall(r"extracted_final_answer\s*[:：]\s*(.+)", text, re.I)
    out["extracted_final_answer"] = ext[-1].strip() if ext else None
    out["confidence"] = parse_confidence(text)
    return out


def calib_err(
    confidence: List[float], correct: List[bool], beta: int = 100
) -> Optional[float]:
    import numpy as np

    if len(confidence) < beta:
        return None
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=float)
    idxs = np.argsort(conf)
    conf = conf[idxs]
    corr = corr[idxs]
    bins = [[i * beta, (i + 1) * beta] for i in range(len(conf) // beta)]
    bins[-1] = [bins[-1][0], len(conf)]
    cerr = 0.0
    total = len(conf)
    for i in range(len(bins) - 1):
        bc = conf[bins[i][0] : bins[i][1]]
        bk = corr[bins[i][0] : bins[i][1]]
        if len(bc) > 0:
            diff = abs(float(np.nanmean(bc)) - float(np.nanmean(bk)))
            cerr += len(bc) / total * diff * diff
    return math.sqrt(cerr)


class State:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.data: Dict[str, Any] = {"cases": {}}
        if path.exists():
            self.data = json.loads(path.read_text())

    def case(self, qid: str) -> Dict[str, Any]:
        with self.lock:
            return self.data["cases"].setdefault(qid, {})

    def update(self, qid: str, values: Dict[str, Any]) -> None:
        with self.lock:
            self.data["cases"].setdefault(qid, {}).update(values)

    def save(self) -> None:
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1))
            tmp.replace(self.path)


def generate(args: argparse.Namespace) -> int:
    api = Lemonade(args.base_url)
    questions = load_questions(args.n_cases, args.seed)
    state = State(args.state)
    state.data["questions"] = [q["id"] for q in questions]
    state.data["meta"] = {
        "dataset": DATASET_REPO,
        "text_only": True,
        "n_cases": len(questions),
        "seed": args.seed,
        "model": args.model,
        "sampling": json.loads(args.extra),
        "max_tokens": args.max_tokens,
    }
    state.save()
    extra = json.loads(args.extra)
    for q in questions:
        state.case(q["id"])
    todo = [q for q in questions if "response" not in state.case(q["id"])]
    print(
        f"[hle] {len(questions)} questions, {len(todo)} to generate, concurrency {args.concurrency}",
        flush=True,
    )
    done = 0
    t0 = time.time()

    def one(q: Dict[str, Any]) -> None:
        system = SYSTEM_EXACT_ANSWER if q["answer_type"] == "exactMatch" else SYSTEM_MC
        res = api.chat(
            args.model,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": q["question"]},
            ],
            max_tokens=args.max_tokens,
            extra=extra,
            timeout=args.timeout,
        )
        state.update(
            q["id"],
            {
                "category": q["category"],
                "answer_type": q["answer_type"],
                "response": res.content,
                "ok": res.ok,
                "error": res.error,
                "finish_reason": res.finish_reason,
                "completion_tokens": res.output_tokens,
                "reasoning_chars": len(res.reasoning),
                "latency_s": round(res.latency, 2),
            },
        )

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(one, q) for q in todo]
        for f in as_completed(futures):
            f.result()
            done += 1
            if done % 10 == 0 or done == len(todo):
                state.save()
                rate = done / max(1e-9, time.time() - t0) * 3600
                print(f"[hle] generated {done}/{len(todo)} ({rate:.0f}/h)", flush=True)
    state.save()
    return 0


def judge(args: argparse.Namespace) -> int:
    api = Lemonade(args.base_url, chat_prefix=args.api_prefix)
    questions = {q["id"]: q for q in load_questions(args.n_cases, args.seed)}
    state = State(args.state)
    extra = json.loads(args.judge_extra)
    todo = [
        qid
        for qid in state.data.get("questions", [])
        if "judge" not in state.case(qid) and qid in questions
    ]
    print(f"[hle] judging {len(todo)} responses with {args.model}", flush=True)

    def one(qid: str) -> None:
        q = questions[qid]
        response = state.case(qid).get("response") or ""
        if not response.strip():
            state.update(
                qid,
                {
                    "judge": {
                        "correct": False,
                        "extracted_final_answer": None,
                        "confidence": None,
                        "raw": "empty response",
                    }
                },
            )
            return
        if len(response) > JUDGE_MAX_RESPONSE_CHARS:
            response = response[-JUDGE_MAX_RESPONSE_CHARS:]
        prompt = JUDGE_PROMPT.format(
            question=q["question"], response=response, correct_answer=q["answer"]
        )
        verdict: Dict[str, Any] = {"correct": None}
        for _ in range(3):
            res = api.chat(
                args.model,
                [{"role": "user", "content": prompt}],
                max_tokens=args.max_tokens,
                extra=extra,
                timeout=args.timeout,
            )
            verdict = parse_judge(res.content or "")
            if verdict["correct"] is not None:
                break
        if verdict["correct"] is None:
            verdict["correct"] = False
            verdict["unparsed"] = True
        state.update(qid, {"judge": verdict})

    done = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(one, qid) for qid in todo]
        for f in as_completed(futures):
            f.result()
            done += 1
            if done % 25 == 0 or done == len(todo):
                state.save()
                print(f"[hle] judged {done}/{len(todo)}", flush=True)
    state.data["judge_model"] = args.judge_label or args.model
    state.save()
    return 0


def summarize(state_path: Path) -> Dict[str, Any]:
    data = json.loads(state_path.read_text())
    cases = [data["cases"][q] for q in data.get("questions", []) if q in data["cases"]]
    judged = [c for c in cases if "judge" in c]
    if not judged:
        return {"n": len(cases), "judged": 0}
    correct = [bool(c["judge"].get("correct")) for c in judged]
    conf = []
    for c in judged:
        v = c["judge"].get("confidence")
        if v is None:
            v = parse_confidence(c.get("response") or "")
        conf.append((v if v is not None else 100.0) / 100.0)
    acc = sum(correct) / len(correct)
    half = 1.96 * math.sqrt(acc * (1 - acc) / len(correct))
    by_cat: Dict[str, List[bool]] = {}
    by_type: Dict[str, List[bool]] = {}
    for c, ok in zip(judged, correct):
        by_cat.setdefault(c.get("category", "?"), []).append(ok)
        by_type.setdefault(c.get("answer_type", "?"), []).append(ok)
    cerr = calib_err(conf, correct)
    return {
        "n": len(cases),
        "judged": len(judged),
        "accuracy": acc,
        "ci95": half,
        "calibration_error": cerr,
        "empty_responses": sum(
            1 for c in judged if not (c.get("response") or "").strip()
        ),
        "length_truncated": sum(
            1 for c in judged if c.get("finish_reason") == "length"
        ),
        "unparsed_judgements": sum(1 for c in judged if c["judge"].get("unparsed")),
        "mean_completion_tokens": sum(c.get("completion_tokens") or 0 for c in judged)
        / len(judged),
        "by_category": {
            k: {"n": len(v), "accuracy": sum(v) / len(v)}
            for k, v in sorted(by_cat.items())
        },
        "by_answer_type": {
            k: {"n": len(v), "accuracy": sum(v) / len(v)}
            for k, v in sorted(by_type.items())
        },
        "judge_model": data.get("judge_model"),
        "meta": data.get("meta"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Humanity's Last Exam (text-only) through Lemonade"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--base-url", required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--state", type=Path, required=True)
        p.add_argument("--n-cases", type=int, default=0)
        p.add_argument("--seed", type=int, default=1234)
        p.add_argument("--concurrency", type=int, default=1)
        p.add_argument("--timeout", type=float, default=7200)
        p.add_argument("--max-tokens", type=int, default=None)
        p.add_argument("--extra", default="{}")
        p.add_argument(
            "--judge-extra", default='{"temperature": 0, "reasoning_effort": "low"}'
        )
        p.add_argument("--api-prefix", default="/api/v1")
        p.add_argument("--judge-label", default=None)

    p = sub.add_parser("summary")
    p.add_argument("--state", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "generate":
        return generate(args)
    if args.cmd == "judge":
        return judge(args)
    print(json.dumps(summarize(args.state), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
