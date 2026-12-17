import argparse
import datetime as dt
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from lemonade_api import Lemonade

HERE = Path(__file__).resolve().parent
SUITES = ("speed", "sacb", "humanevalplus", "hle")
DRAFT_REPORTING_RECIPES = ("llamacpp", "llamacpp-hrx", "rocmfpx")
EVAL_PROMPT_ROOM = 2048

HEP_BROKEN = "assert _poly(*candidate(*inp), inp) <= 0.0001"
HEP_FIXED = (
    "_out = candidate(*inp); assert abs(_poly(*inp, _out)) <= max(0.0001, 1e-9 * "
    "sum(abs(_c) * abs(_out) ** _i for _i, _c in enumerate(inp[0])))"
)


def log(msg: str) -> None:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def load_matrix(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def resolve(matrix: Dict[str, Any], model_key: str, engine_id: str) -> Dict[str, Any]:
    engine = matrix["engines"][engine_id]
    model = matrix["models"][model_key]
    variant = model["variants"].get(engine_id)
    if variant is None or variant.get("unsupported"):
        reason = (variant or {}).get("unsupported", "no variant for this engine")
        raise SystemExit(f"{model_key} on {engine_id} is not supported: {reason}")
    name = variant.get("model") or variant["register"]["name"]
    return {"engine": engine, "model": model, "variant": variant, "name": name}


def lemonade_cli(*args: str, timeout: float = 4 * 3600) -> None:
    cmd = ["lemonade", *args]
    log("$ " + " ".join(shlex.quote(a) for a in cmd))
    subprocess.run(cmd, check=True, timeout=timeout)


def pull(spec: Dict[str, Any]) -> None:
    reg = spec["variant"].get("register")
    if reg:
        args = ["pull", reg["name"], "--recipe", reg["recipe"]]
        for role, ckpt in reg["checkpoints"].items():
            args += ["--checkpoint", role, ckpt]
        for label in reg.get("labels", []):
            args += ["--label", label]
        lemonade_cli(*args)
    else:
        lemonade_cli("pull", spec["name"])


def load_options(spec: Dict[str, Any], ctx: int, parallel: int) -> Dict[str, Any]:
    engine = spec["engine"]
    opts: Dict[str, Any] = dict(engine.get("load", {}))
    opts.update(spec["variant"].get("load", {}))
    mode = engine.get("parallel", "parallel_requests")
    n = max(1, min(parallel, engine.get("max_parallel", parallel)))
    if engine.get("ctx", "option") == "option":
        opts["ctx_size"] = ctx * n if mode == "args" else ctx
    if mode == "parallel_requests":
        opts["parallel_requests"] = n
    elif mode == "args":
        key = engine["args_key"]
        extra = engine["args"].format(n=n)
        opts[key] = (opts.get(key, "") + " " + extra).strip()
    elif mode != "none":
        opts[mode] = n
    return opts


def effective_parallel(
    api: Lemonade, model: str, engine: Dict[str, Any], requested: int
) -> Dict[str, Any]:
    entry = api.loaded_entry(model) or {}
    par = entry.get("parallel") or {}
    mode = engine.get("parallel", "parallel_requests")
    fallback = (
        1
        if mode == "none"
        else max(1, min(requested, engine.get("max_parallel", requested)))
    )
    slots = par.get("requests") or fallback
    if engine.get("eval_concurrency"):
        slots = engine["eval_concurrency"]
    launch = entry.get("launch_command") or []
    return {
        "slots": int(slots),
        "reported": par or None,
        "context_tokens": par.get("context_tokens") or entry.get("max_context_window"),
        "recipe_options": entry.get("recipe_options"),
        "launch_command": launch,
        "mtp": (any("mtp" in str(a).lower() for a in launch) if launch else None),
        "checkpoint": entry.get("checkpoint"),
    }


def run_phase(
    cmd: List[str],
    log_path: Path,
    budget_s: Optional[float],
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    log("$ " + " ".join(shlex.quote(c) for c in cmd))
    t0 = time.time()
    timed_out = False
    with log_path.open("a") as fh:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env={**os.environ, **(env or {})},
            start_new_session=True,
        )

        def pump() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                fh.write(line)

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        try:
            proc.wait(timeout=budget_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            log(f"phase budget of {budget_s / 3600:.1f} h reached; stopping")
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        reader.join(timeout=30)
    return {
        "returncode": proc.returncode,
        "seconds": round(time.time() - t0, 1),
        "budget_exhausted": timed_out,
    }


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_judge(
    judge: Dict[str, Any],
    api: Lemonade,
    base_url: str,
    common: List[str],
    out: Path,
    phase_log: Path,
    budget: Optional[float],
    result: Dict[str, Any],
) -> Dict[str, Any]:
    py = sys.executable
    base = [
        py,
        str(HERE / "hle_eval.py"),
        "judge",
        "--judge-extra",
        json.dumps(judge["extra"]),
    ]
    base += [
        "--max-tokens",
        str(judge.get("max_tokens", 4096)),
        "--judge-label",
        judge["label"],
        *common,
    ]
    if judge.get("kind", "lemonade") == "lemonade":
        lemonade_cli("pull", judge["model"])
        api.load(judge["model"], judge["load"])
        jpar = effective_parallel(
            api,
            judge["model"],
            {"parallel": "parallel_requests"},
            judge["load"].get("parallel_requests", 1),
        )
        result["judge"] = {
            "label": judge["label"],
            "kind": "lemonade",
            "model": judge["model"],
            "load": judge["load"],
        }
        cmd = base + [
            "--base-url",
            base_url,
            "--model",
            judge["model"],
            "--concurrency",
            str(jpar["slots"]),
        ]
        return run_phase(cmd, phase_log, budget)

    from huggingface_hub import hf_hub_download

    binary = os.environ.get("JUDGE_LLAMA_SERVER") or judge.get("binary")
    if not binary or not Path(binary).exists():
        raise RuntimeError(
            "the judge's llama-server is missing; set JUDGE_LLAMA_SERVER to its path"
        )
    model_path = hf_hub_download(judge["repo"], judge["file"])
    version = subprocess.run(
        [binary, "--version"], capture_output=True, text=True, timeout=60
    )
    port = free_port()
    server_cmd = [
        binary,
        "-m",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *judge["server_args"],
    ]
    result["judge"] = {
        "label": judge["label"],
        "kind": "llama-server",
        "repo": judge["repo"],
        "file": judge["file"],
        "server_args": judge["server_args"],
        "build": os.environ.get("JUDGE_LLAMA_BUILD"),
        "version": (version.stdout + version.stderr).strip()[-300:],
    }
    log("$ " + " ".join(shlex.quote(c) for c in server_cmd))
    with (out / "judge-server.log").open("w") as fh:
        server = subprocess.Popen(
            server_cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        deadline = time.time() + 900
        while True:
            if server.poll() is not None:
                raise RuntimeError(
                    f"judge llama-server exited with {server.returncode}; see judge-server.log"
                )
            try:
                if (
                    requests.get(
                        f"http://127.0.0.1:{port}/health", timeout=5
                    ).status_code
                    == 200
                ):
                    break
            except requests.RequestException:
                pass
            if time.time() > deadline:
                raise RuntimeError("judge llama-server did not become ready in 900 s")
            time.sleep(3)
        cmd = base + [
            "--base-url",
            f"http://127.0.0.1:{port}",
            "--api-prefix",
            "/v1",
            "--model",
            judge["label"],
            "--concurrency",
            str(judge.get("slots", 1)),
        ]
        return run_phase(cmd, phase_log, budget)
    finally:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()


def summarize_llama_eval(state_path: Path, kind: str) -> Dict[str, Any]:
    if not state_path.exists():
        return {}
    data = json.loads(state_path.read_text())
    cases = list(data["task_states"].get("cases", {}).values())
    done = [c for c in cases if c.get("status") not in (None, "pending")]
    graded = [
        c
        for c in done
        if c.get("status") == "ok"
        or str(c.get("status")).startswith("error: finish_reason")
    ]
    errors = [c for c in done if c not in graded]
    out: Dict[str, Any] = {
        "planned": len(data.get("tasks", [])),
        "completed": len(graded),
        "errors": len(errors),
        "truncated": sum(
            1 for c in graded if str(c.get("status")).startswith("error: finish_reason")
        ),
        "sampling": data.get("sampling_config"),
    }
    if not graded:
        return out
    score = sum(1 for c in graded if c.get("correct")) / len(graded)
    out["score"] = score
    out["ci95"] = 1.96 * (score * (1 - score) / len(graded)) ** 0.5
    if kind == "sacb":
        logs = [c.get("grader_log") or {} for c in graded]
        eps = [g.get("episode") or {} for g in logs]

        def mean(vals: List[Optional[float]]) -> Optional[float]:
            v = [x for x in vals if isinstance(x, (int, float))]
            return sum(v) / len(v) if v else None

        out["partial_mean"] = mean([g.get("partial") for g in logs])
        out["mean_turns"] = mean([e.get("turns") for e in eps])
        out["mean_tool_calls"] = mean([e.get("tool_calls") for e in eps])
        out["mean_peak_context"] = mean([e.get("peak_context") for e in eps])
        out["mean_completion_tokens"] = mean([e.get("completion_tokens") for e in eps])
        out["bad_tool_json"] = sum(e.get("bad_tool_json") or 0 for e in eps)
        out["regressions"] = sum(g.get("n_regressions") or 0 for g in logs)
        stops: Dict[str, int] = {}
        for e in eps:
            stops[str(e.get("stop_reason"))] = (
                stops.get(str(e.get("stop_reason")), 0) + 1
            )
        out["stop_reasons"] = stops
        for key in ("lang", "category"):
            groups: Dict[str, List[bool]] = {}
            for c, g in zip(graded, logs):
                groups.setdefault(str(g.get(key)), []).append(bool(c.get("correct")))
            out[f"by_{key}"] = {
                k: {"n": len(v), "resolved": sum(v) / len(v)}
                for k, v in sorted(groups.items())
            }
    else:
        toks = [
            c.get("tokens") for c in graded if isinstance(c.get("tokens"), (int, float))
        ]
        if toks:
            out["mean_completion_tokens"] = sum(toks) / len(toks)
    return out


def prepare_humanevalplus(dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    src = hf_hub_download("evalplus/humanevalplus", "test.jsonl", repo_type="dataset")
    lines = []
    patched = 0
    for line in Path(src).read_text().splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        if q["task_id"] == "HumanEval/32" and HEP_BROKEN in q["test"]:
            q["test"] = q["test"].replace(HEP_BROKEN, HEP_FIXED)
            patched += 1
        lines.append(json.dumps(q))
    if patched != 1:
        log(
            "warning: HumanEval/32 oracle was not patched; the upstream test may have changed"
        )
    dest.write_text("\n".join(lines) + "\n")
    return dest


def sampling_args(sampling: Dict[str, Any]) -> List[str]:
    args: List[str] = []
    for key, flag in (
        ("temperature", "--temperature"),
        ("top_p", "--top-p"),
        ("top_k", "--top-k"),
        ("min_p", "--min-p"),
    ):
        if key in sampling:
            args += [flag, str(sampling[key])]
    return args


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Benchmark one (model, engine) pair through Lemonade"
    )
    ap.add_argument("--matrix", type=Path, default=HERE / "matrix.json")
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--llama-eval", type=Path, required=True)
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--profile", default="full")
    ap.add_argument("--skip-pull", action="store_true")
    args = ap.parse_args()

    matrix = load_matrix(args.matrix)
    spec = resolve(matrix, args.model_key, args.engine)
    profile = {**matrix["profiles"]["full"], **matrix["profiles"].get(args.profile, {})}
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    base_url = (
        args.base_url or f"http://127.0.0.1:{os.environ.get('LEMONADE_PORT', '13305')}"
    )
    api = Lemonade(
        base_url,
        os.environ.get("LEMONADE_ADMIN_API_KEY") or os.environ.get("LEMONADE_API_KEY"),
    )
    api.wait_ready()
    args.out.mkdir(parents=True, exist_ok=True)
    phase_log = args.out / "phases.log"
    name = spec["name"]
    engine = spec["engine"]
    sampling = spec["model"].get("sampling", {})
    defaults = matrix["defaults"]
    result: Dict[str, Any] = {
        "schema": 1,
        "profile": args.profile,
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "run": {
            "id": os.environ.get("GITHUB_RUN_ID"),
            "attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "url": (
                f"{os.environ.get('GITHUB_SERVER_URL')}/{os.environ.get('GITHUB_REPOSITORY')}/actions/runs/{os.environ.get('GITHUB_RUN_ID')}"
                if os.environ.get("GITHUB_RUN_ID")
                else None
            ),
            "sha": os.environ.get("GITHUB_SHA"),
            "ref": os.environ.get("GITHUB_REF_NAME"),
            "runner": os.environ.get("RUNNER_NAME"),
        },
        "engine": {
            "id": args.engine,
            "label": engine["label"],
            "recipe": engine["recipe"],
            "backend": engine.get("backend"),
        },
        "model": {
            "key": args.model_key,
            "label": spec["model"]["label"],
            "family": spec["model"].get("family"),
            "lemonade_model": name,
            "quant": spec["variant"].get("quant"),
            "experimental": bool(spec["variant"].get("experimental")),
        },
        "config": {
            "ctx_eval": defaults["ctx_eval"],
            "ctx_agentic": defaults["ctx_agentic"],
            "parallel_requested": defaults["parallel"],
            "sampling": sampling,
            "speed_sampling": defaults["speed_extra"],
        },
        "status": {s: "skipped" for s in SUITES},
        "phases": {},
    }
    out_file = args.out / "result.json"

    def save() -> None:
        result["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat(
            timespec="seconds"
        )
        out_file.write_text(json.dumps(result, indent=2))

    try:
        health = api.health()
        result["lemonade_version"] = health.get("version")
        info = api.system_info()
        backend = (
            (info.get("recipes") or {}).get(engine["recipe"], {}).get("backends") or {}
        ).get(engine.get("backend"), {})
        result["engine"]["version"] = backend.get("version")
        result["hardware"] = {
            "processor": info.get("Processor"),
            "memory": info.get("Physical Memory"),
            "os": info.get("OS Version"),
        }
    except Exception as e:
        log(f"could not read server info: {e}")
    save()

    if not args.skip_pull:
        pull(spec)

    budgets = {k: v * 3600 for k, v in profile["budget_hours"].items()}
    needs_agentic_load = "speed" in suites or "sacb" in suites
    needs_eval_load = "humanevalplus" in suites or "hle" in suites
    eval_env = {
        "LLAMA_EVAL_CACHE": str(
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            / "llama-eval"
        )
    }
    le = str(args.llama_eval / "llama-eval.py")
    py = sys.executable

    def do_load(ctx: int, tag: str) -> Dict[str, Any]:
        api.unload_all()
        opts = load_options(spec, ctx, defaults["parallel"])
        log(f"loading {name} for {tag}: {json.dumps(opts)}")
        t0 = time.time()
        api.load(name, opts)
        par = effective_parallel(api, name, engine, defaults["parallel"])
        par["load_seconds"] = round(time.time() - t0, 1)
        par["options"] = opts
        result["phases"][f"load_{tag}"] = par
        log(
            f"loaded: slots={par['slots']} context={par['context_tokens']} mtp={par['mtp']}"
        )
        save()
        return par

    if needs_agentic_load:
        try:
            par = do_load(defaults["ctx_agentic"], "agentic")
        except Exception as e:
            log(f"load failed: {e}")
            for s in ("speed", "sacb"):
                if s in suites:
                    result["status"][s] = f"load failed: {str(e)[:500]}"
            par = None
            save()
        if par and "speed" in suites:
            speed_out = args.out / "speed.json"
            cmd = [
                py,
                str(HERE / "speed_bench.py"),
                "--base-url",
                base_url,
                "--model",
                name,
                "--osl",
                str(profile["speed_osl"]),
                "--per-category",
                str(profile["speed_per_category"]),
                "--concurrency",
                str(par["slots"]),
                "--extra",
                json.dumps(defaults["speed_extra"]),
                "--output",
                str(speed_out),
            ]
            ph = run_phase(cmd, phase_log, budgets.get("speed"))
            result["phases"]["speed"] = ph
            if speed_out.exists():
                rep = json.loads(speed_out.read_text())
                result["speed"] = {
                    "d0": rep["depths"]["d0"]["summary"],
                    "d32k": rep["depths"]["d32k"]["summary"],
                    "concurrent": rep.get("concurrent"),
                    "osl": rep.get("osl"),
                }
                drafted = any(
                    (result["speed"].get(d) or {}).get("draft_accept_rate") is not None
                    for d in ("d0", "d32k")
                )
                if drafted or par.get("mtp"):
                    result["config"]["speculative"] = True
                elif engine["recipe"] in DRAFT_REPORTING_RECIPES:
                    result["config"]["speculative"] = False
                else:
                    result["config"]["speculative"] = None
                result["status"]["speed"] = "ok" if ph["returncode"] == 0 else "partial"
            else:
                result["status"]["speed"] = f"failed (exit {ph['returncode']})"
            save()
        if par and "sacb" in suites:
            state = args.out / "sacb-state.json"
            ctx_limit = (
                min(
                    defaults["ctx_agentic"],
                    par["context_tokens"] or defaults["ctx_agentic"],
                )
                - 4096
            )
            cmd = [
                py,
                le,
                "--server",
                base_url,
                "--model",
                name,
                "--dataset",
                "agentic",
                "--threads",
                str(par["slots"]),
                "--output",
                str(state),
                "--agentic-transcripts",
                str(args.out / "sacb-transcripts"),
                "--agentic-context-limit",
                str(ctx_limit),
                "--seed",
                "1234",
                *sampling_args(sampling),
            ]
            if profile.get("sacb_cases"):
                cmd += ["--n_cases", str(profile["sacb_cases"])]
            ph = run_phase(cmd, phase_log, budgets.get("sacb"), eval_env)
            result["phases"]["sacb"] = ph
            result["sacb"] = summarize_llama_eval(state, "sacb")
            result["sacb"]["context_limit"] = ctx_limit
            result["status"]["sacb"] = (
                "ok"
                if ph["returncode"] == 0 and not ph["budget_exhausted"]
                else (
                    "partial"
                    if result["sacb"].get("completed")
                    else f"failed (exit {ph['returncode']})"
                )
            )
            save()

    if needs_eval_load:
        try:
            par = do_load(defaults["ctx_eval"], "eval")
        except Exception as e:
            log(f"load failed: {e}")
            for s in ("humanevalplus", "hle"):
                if s in suites:
                    result["status"][s] = f"load failed: {str(e)[:500]}"
            par = None
            save()
        gen_cap: Optional[int] = None
        if par and (
            not par["context_tokens"] or par["context_tokens"] > defaults["ctx_eval"]
        ):
            gen_cap = defaults["ctx_eval"] - EVAL_PROMPT_ROOM
            result["config"]["generation_cap"] = gen_cap
            log(
                f"engine context is {par['context_tokens']}; capping generation at {gen_cap} tokens"
            )
        if par and "humanevalplus" in suites:
            state = args.out / "humanevalplus-state.json"
            data = prepare_humanevalplus(args.out / "humanevalplus.jsonl")
            cmd = [
                py,
                le,
                "--server",
                base_url,
                "--model",
                name,
                "--dataset",
                "humaneval",
                "--dataset-source",
                str(data),
                "--threads",
                str(par["slots"]),
                "--output",
                str(state),
                "--exec-timeout",
                "60",
                "--seed",
                "1234",
                *sampling_args(sampling),
            ]
            if profile.get("humanevalplus_cases"):
                cmd += ["--n_cases", str(profile["humanevalplus_cases"])]
            if gen_cap:
                cmd += ["--n_predict", str(gen_cap)]
            ph = run_phase(cmd, phase_log, budgets.get("humanevalplus"), eval_env)
            result["phases"]["humanevalplus"] = ph
            result["humanevalplus"] = summarize_llama_eval(state, "humanevalplus")
            result["status"]["humanevalplus"] = (
                "ok"
                if ph["returncode"] == 0 and not ph["budget_exhausted"]
                else (
                    "partial"
                    if result["humanevalplus"].get("completed")
                    else f"failed (exit {ph['returncode']})"
                )
            )
            save()
        if par and "hle" in suites:
            state = args.out / "hle-state.json"
            common = [
                "--state",
                str(state),
                "--n-cases",
                str(profile["hle_cases"]),
                "--sample",
                str(HERE / matrix["hle_sample"]),
            ]
            cmd = [
                py,
                str(HERE / "hle_eval.py"),
                "generate",
                "--base-url",
                base_url,
                "--model",
                name,
                "--concurrency",
                str(par["slots"]),
                "--extra",
                json.dumps(sampling),
                *common,
            ]
            if gen_cap:
                cmd += ["--max-tokens", str(gen_cap)]
            ph = run_phase(cmd, phase_log, budgets.get("hle"))
            result["phases"]["hle_generate"] = ph
            try:
                api.unload_all()
                jph = run_judge(
                    matrix["judge"],
                    api,
                    base_url,
                    common,
                    args.out,
                    phase_log,
                    budgets.get("hle_judge"),
                    result,
                )
                result["phases"]["hle_judge"] = jph
            except Exception as e:
                log(f"judge failed: {e}")
                result["phases"]["hle_judge"] = {"error": str(e)[:500]}
            sys.path.insert(0, str(HERE))
            from hle_eval import summarize as hle_summarize

            if state.exists():
                result["hle"] = hle_summarize(state)
                complete = result["hle"].get("judged", 0) == result["hle"].get("n", -1)
                result["status"]["hle"] = (
                    "ok"
                    if complete and not ph["budget_exhausted"]
                    else ("partial" if result["hle"].get("judged") else "failed")
                )
            else:
                result["status"]["hle"] = f"failed (exit {ph['returncode']})"
            save()

    try:
        api.unload_all()
    except Exception:
        pass
    save()
    log("status: " + json.dumps(result["status"]))
    return 0 if all(v in ("ok", "skipped") for v in result["status"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
