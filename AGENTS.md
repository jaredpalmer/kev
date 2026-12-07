# Kev — small Jev-style decision models

Causal LM + LoRA run prefill-only with a block-causal mask (shared state prefix, isolated question branches) and a
pointer readout over option boundary tokens, trained with log loss on public datasets plus generated policy and rule
records. No text generation. The released family is Qwen3.5 (0.8B / 4B / 9B) plus Kev-27B on the post-trained Qwen3.8-27B;
`kev-0.5b` and the Qwen3 generation are superseded but still published.

This file is the short version. The full command reference, suite catalogue, Modal and release procedures and measured
numbers are in [`docs/agents-reference.md`](docs/agents-reference.md): read the section you need before touching that area.
Other docs: README.md (deep dive), PLAN.md (research state, standing rules, what is next; rounds 4-18 are frozen at git tag
`research-archive-2026-09-24`), docs/autoresearch.md (unattended research sessions), docs/model-cards/ (one card per checkpoint).

## Commands
- Env: `uv sync` (add `--extra serve` for FastAPI + the TypeSafe SDK; Apple Silicon also gets `mlx-lm`). Python 3.12 or 3.13
  (`.python-version` selects 3.13), `transformers>=5.17,<6`, `peft>=0.21`, `torch>=2.6,<2.9`.
- Smoke: `uv run python -m kev.train --n_per_source 40 --accum 4 --out runs/smoke` (~1 min).
- Train: `uv run python -m kev.train --suite evals/v7/decision-v7 --base Qwen/Qwen3.5-4B-Base --base_revision <sha> --epochs 2
  --lr 5e-5 --batch 4 --accum 2 --dtype bf16 --checkpointing 1 --p_none_pair 0.25 --device cuda --out runs/kev-4b`
  (the released 4B/9B recipe; 0.8B uses `--lr 1e-4 --batch 8`). `--help` lists every knob. Full-weight training
  (`--full_ft 1`), resume, snapshots, `--length_sort`, `--row_budget`, `--pass_tokens_max` and 27B throughput numbers: reference.
  Deltas: `--init_from <run | Hub id[@rev]>`, lr <= 2e-5.
- Benchmark (the eval path for everything current): `uv run python -m kev.benchmark --run <run dir | Hub id[@rev]>
  --suite evals/v4/transfer-v4 --out runs/<name>`; `--remote <url>` scores a System One endpoint, `--data x.jsonl` your own rows,
  `--allow-test` is the only way to read a locked test. Writes `rows.json` + `report.json`. `kev.calibrate`, `kev.compare`,
  `kev.jev`: reference.
- Studies and rounds: `kev.experiment` (config-only trials) and `kev.rounds {validate,launch,watch,launch-reads,readout,confirm}
  <spec>` (one spec per round in `experiments/rounds/r<N>.json`, committed before any training or read). Rounds 5-18 are
  recorded and archived; a new round is a new spec. Temperature pools, panel filters, spend caps and the lease protocol: reference.
- Modal (default for anything beyond smoke): `uv run modal run modal_app.py::{smoke,study,pull,resume,locked_test,benchmarks,...}`;
  `uv run modal deploy modal_app.py` once so studies survive a disconnect. `KEV_GPU` picks the GPU type. The how-to is the
  `kev-modal-study` skill.
- Serve: `uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009` (TypeSafe-compatible
  `POST /v1/systemone`, `GET /v1/models`; extra `/permute` and `/separate`). SDK: `TypeSafeClient(api_key="local",
  base_url="http://127.0.0.1:8009", model="kev-latest")`.
- Publish: `uv run python -m kev.publish --run runs/<run> --repo jaredpalmer/kev-<size> --card docs/model-cards/<name>.md`.
  Full-weight and public releases follow the staged procedure in the reference (Kev-27B v2 is the worked example).
- Web demo: `cd playground && npm run dev -- -p 3001`; read `playground/AGENTS.md` before writing app code.
- Unit tests (no weights; the CI `python` job): `uv run --extra serve python -m pytest tests/test_unit.py tests/test_research.py
  tests/test_generators.py tests/test_conventions.py tests/test_documents_tools.py tests/test_hard_v1.py tests/test_devtools_v1.py
  tests/test_breadth_v1.py tests/test_rounds.py tests/test_skill_scripts.py -q`. Weight-backed parity: `tests/test_model.py`,
  `tests/test_mlx.py` (local only). API tests need a running server: `KEV_BASE_URL=http://127.0.0.1:8009 uv run --extra serve
  python -m pytest tests/test_api.py -q`. CI also runs `npm ci && npm run lint && npx next typegen && npx tsc --noEmit -p .` in `playground`.

## Rules that bite
- Only one training process at a time (two on MPS slow each other ~10x).
- Never modify a frozen suite file; new data = new version (`evals/<version>/<suite>`). Partitions over ~10 MB live on the
  Hub mirror `jaredpalmer/kev-suites`; private suites keep only `manifest.json` in git. Eval-only datasets (breadth-v1,
  longdoc-v1, held-out and private suites, external suites) must never enter a training corpus.
- Select and record a candidate before evaluating it; do not reuse an inspected test partition as untouched confirmation.
  `evals/round3/transfer-r3/test.jsonl` is spent as confirmation.
- Do not remove checkpoints or snapshots from the Modal volume without asking. A 27B snapshot is ~51 GB; ask before mirroring those.
- Never commit weights, prediction dumps or regenerated `runs/leaderboard.*`. `runs/` is gitignored except ledgers, reports,
  provenance and training logs.
- All JSON/JSONL is UTF-8 with LF endings: read and write through `kev.suite.read_json/read_jsonl/write_json/write_jsonl`
  (`.gitattributes` pins LF so sha256-checked partitions survive a Windows checkout).
- Calibration lives in each checkpoint (`head.pt["temperature"]`). Ship a temperature fitted on held-out datasets, never on a
  training corpus's own rows (`scripts/calibrate_checkpoint.py` refuses unless `--allow-in-distribution`). Re-run it after any
  new checkpoint before publishing. `KEV_TEMPERATURE=1.0` overrides to raw.
- Serving changes must keep the parity tests in `tests/test_model.py` and `tests/test_mlx.py` passing; report numbers with the
  fp32 unmerged path. `KEV_*` variables are read only at CLI entry points, through `LoadOptions.from_env()`.
- Delimiters reuse existing Qwen special tokens; user text goes through `model.user_tokens()`, so callers cannot forge option or
  branch delimiter tokens. Training data goes through `api.to_record()` (`data.materialize`), so train and serve text are identical.
- `tests/test_conventions.py` is a table of "one canonical home" rules (head.pt via `kev.checkpoint`, `KEV_*` via
  `LoadOptions.from_env`, option keys via `api.question_keys`, context via `model.fits`/`MAX_PACKED`, device via `kev.device`);
  add a row when a helper becomes canonical. It also asserts every published number in `docs/claims.json` traces to a committed
  report (`scripts/verify_claims.py`).

## What fp32-exact guarantees
A read is bit-reproducible for a fixed kernel set: the same kev code, image (torch, transformers, flash-linear-attention,
Triton, causal-conv1d) and GPU type give identical logits run to run. A kernel change moves them, so pair reads from the same
kernel set and re-read a parent that is older than an image change. On CUDA, Qwen3.5 / Qwen3.8 Gated DeltaNet layers run fla's
Triton kernels with TF32 dots, so an fp32 read sits ~0.003 in p from true fp32; a bf16 backbone (Kev-27B) is bf16 in every
kernel. CPU / MPS reads differ from CUDA reads by the same terms. Long rows on CUDA (> `ROW_PASS_TOKENS`) run under SDPA's
efficient kernels and are labelled in `report.json`. Details and measurements: `runs/drift-v1/REPORT.md` and the reference.

## Skills
Repo skills (`.agents/skills`, tracked in git):
- `kev-verify`: prove a change has no regression and ship it as a stacked, reviewed, squash-merged PR.
- `kev-pr-description`: the PR title and body style. Read it before opening any PR.
- `kev-modal-study`: launch, monitor and pull Modal studies, base probes, remote benchmarks, new-base smoke checks.
- `thermonuclear-code-review`: the strict structural review and the table of canonical homes for shared rules.
- `kev-knowledge`: search the knowledge graph of earlier sessions (`jaredpalmer/kev-knowledge`) before re-deriving history.
Also installed: `deslop`, `unslop`, `grill-me` (pinned in `skills-lock.json`). Published from this repo: `skills/kev-deploy`
(serve a released checkpoint on Modal; bump its `KEV_REF` after a serving change) and `skills/kev-finetune` (user-facing
fine-tuning; stdlib scripts tested by `tests/test_skill_scripts.py`; `scripts/kev_modal.py` pins its own `KEV_REF`).

## Layout
- `kev/data.py` records, sources, augmentation. `kev/suite.py` frozen suites and admission. `kev/study_v3.py`, `kev/transfer_v9.py` suite builders.
- `kev/model.py` encode, masks, `PointerHead`, `DecisionModel`. `kev/checkpoint.py` checkpoint layouts and loader rule.
  `kev/mlx_model.py` Apple Silicon backend. `kev/device.py` device selection.
- `kev/train.py` LoRA / `--full_ft` training. `kev/full_ft.py` full-weight optimizer, FSDP2, snapshots. `kev/anchors.py` anchor targets.
- `kev/benchmark.py`, `kev/predictors.py`, `kev/metrics.py`, `kev/compare.py`, `kev/jev.py` evaluation.
- `kev/experiment.py`, `kev/rounds.py`, `kev/autoresearch.py` studies, registered rounds, spend-capped sessions.
- `kev/api.py` TypeSafe request/response models. `kev/serve.py` FastAPI server. `kev/publish.py` run -> Hub repo.
- `modal_app.py` every GPU entrypoint. `scripts/` one-off builders and read-outs. `playground/` Next 16 demo. `space/` HF Space.
- Full file-by-file layout: reference.

## Writing
- Use simple technical English. For README tone, use Jared's older Formik, TSDX, Razzle and Backpack READMEs as references:
  explain the developer's problem, address the reader directly, show code early. Avoid slogans, canned contrasts and repeated
  claims. Keep detailed experiment history in PLAN.md and the model cards.
- README order is progressive: what Kev is, Highlights and the Models table; Quick Start, Fine-Tune, Deploy, What to Expect;
  then Playground, API, How It Works, Training, Benchmarks, Serving Performance, Limitations. The README describes the current
  family only. A release updates its Models row, the `MODELS`/`LOCKED` lists in `scripts/plot_tweet.py` and
  `scripts/plot_family.py` (then regenerate) and `docs/claims.json`; the dated release paragraph and before/after numbers go in
  the model card and PLAN.md.
- Pull requests teach, in the style of Andrew Clark (`acdlite`) and Sebastian Markbåge (`sebmarkbage`) on facebook/react before
  2023: the problem as it exists today first, then the mechanism as an argument with one concrete artifact per idea, then what
  is uncertain and what was left out. Define the one term the change hinges on the first time it appears. Numbers carry their
  provenance (checkpoint, suite + partition, n, report path); the decision rule is written before the result. A list of files
  changed is the diff again, not a description. Length follows novelty. The title becomes the squash commit subject. The
  `kev-pr-description` skill has the reference PRs.
