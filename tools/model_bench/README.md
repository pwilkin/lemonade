# Model benchmark

`.github/workflows/model-benchmark.yml` benchmarks one model on one engine per run, through Lemonade, on a DevLab Dispatch Strix Halo runner (`[self-hosted, Linux, devlab-dispatch, strix-halo]`). Results land on the `gh-pages` branch and are shown at `https://<owner>.github.io/<repo>/`.

## Running it

```bash
gh workflow run model-benchmark.yml --ref <branch> \
  -f model=qwen4-35b-a3b -f engine=halobox            # full run
gh workflow run model-benchmark.yml --ref <branch> \
  -f model=inkling-2-mini -f engine=loom -f profile=smoke
```

Inputs:

| input | meaning |
|---|---|
| `model`, `engine` | keys in `matrix.json`; a pair marked `unsupported` there fails in the first job with the reason |
| `suites` | any of `speed,sacb,humanevalplus,hle` |
| `profile` | `full`, or `smoke` for a few cases per suite |
| `deb_run_id` | reuse the `lemonade-deb` artifact of an earlier run instead of building Lemonade again |
| `publish` | merge the result into `gh-pages` |

HLE needs a repository secret `HF_TOKEN` with access to the gated `cais/hle` dataset, and the HIP toolchain (`hipconfig`, cmake) on the runner to build the judge.

## What one run does

1. Builds Lemonade's `.deb` from the dispatched ref, installs it on the runner, starts `lemond` and installs the engine (`lemonade backends install`).
2. Pulls the model (custom checkpoints listed under `register` in `matrix.json` are registered with `lemonade pull --checkpoint`).
3. Loads it with a 64k context and up to 8 slots (`parallel_requests`, or the engine's own option), each slot with the full context, then:
   - **Speed**: `speed_bench.py` sends SPEED-Bench prompts one at a time, from the `throughput_1k` split (depth 0) and the `throughput_32k` split (depth 32k), two per category, 1024 output tokens, temperature 0. Prefill and decode rates come from the engine's own timings when it reports them, else from the client clock. A last pass runs one request per slot at once and reports the summed decode rate. MTP and other speculative decoding run whenever the engine enables them for the model; the launch command is saved with the result.
   - **SACB**: llama-eval's agentic suite (`ilintar/SACB`, 60 tasks), one task per slot, with the episode abandoned 4k tokens before the context limit.
4. Reloads with a 32k context and runs:
   - **HumanEval+**: llama-eval's HumanEval grader on `evalplus/humanevalplus`, pass@1. The published HumanEval/32 test calls `_poly(*candidate(*inp), inp)`, which fails every solution; it is replaced with a residual check scaled to the polynomial's terms, under which all 886 of EvalPlus's expected outputs pass.
   - **HLE**: the fixed sample `hle-text-100-s1234` in `hle_sample.json`: 100 of the 2,158 text-only questions of `cais/hle` at revision `5a81a4c7271a`, allocated across categories in proportion to their size and drawn with seed 1234 (45 Math, 11 Computer Science/AI, 10 Biology/Medicine, 9 Physics, 9 Humanities/Social Science, 8 Other, 5 Chemistry, 3 Engineering; 76 exact-answer, 24 multiple-choice). Every run asks the same questions in the file's order, which interleaves the categories, so the smoke profile's first 8 are spread across them too. The loader checks the list against its sha256 (`efcece77846c...`) and refuses ids that are not text-only questions at the pinned revision. Regenerate or resize it with `python hle_eval.py make-sample --size N --revision <sha>`; a new file is a new sample, so results across samples do not compare. The official system prompts are used. The model under test is then unloaded and [Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (`PTQ1_0`, medium reasoning effort) grades every answer with the official judge template, so every row shares one judge. `PTQ1_0` needs the CUDA/HIP kernels of llama.cpp PR #29676, which is not merged yet, so the job builds `llama-server` from that PR's head for gfx1151 (`JUDGE_LLAMA_SHA` in the workflow) and caches the binary under the runner's `XDG_CACHE_HOME`. The judge runs as a plain `llama-server` with 8 slots, outside Lemonade, because it is part of the grading rather than the system under test. Accuracy, its 95% interval and the RMS calibration error are reported.
5. Every phase has a time budget (`profiles` in `matrix.json`). A phase that runs out stops, keeps what it finished and is marked `partial`.
6. Uploads `bench-results` (result.json, per-case states, SACB transcripts) and the server log, then merges `result.json` into `gh-pages`.

Sampling for SACB, HumanEval+ and HLE is the model's recommended setting from its GGUF metadata (`sampling` in `matrix.json`), sent explicitly so every engine gets the same values.

## Files

| file | role |
|---|---|
| `matrix.json` | engines, models, per-engine variants, profiles, judge |
| `resolve_pair.py` | validates the requested pair, gives the install spec |
| `run_bench.py` | runs the phases against a running `lemond` and writes `result.json` |
| `speed_bench.py`, `hle_eval.py` | the speed bench and the HLE runner and judge |
| `lemonade_api.py` | minimal client for Lemonade's HTTP API |
| `publish.py` | merges results into the site and rebuilds `data/index.json` |
| `site/` | the static dashboard |

`run_bench.py` also runs outside CI against any `lemond`: set `LEMONADE_PORT`, point `--llama-eval` at `examples/llama-eval` of `pwilkin/llama.cpp` (commit in the workflow), and pass `--matrix` to use a different model list.
