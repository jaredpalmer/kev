"""Your own Kev endpoint on Modal: one file, one command. Speaks TypeSafe's System One protocol (POST /v1/systemone,
GET /v1/models), so existing Jev / TypeSafe clients only change their base URL.

    pip install modal==1.5.5 && modal setup                            # once: sign in to Modal (opens a browser)
    modal deploy kev_serve.py                                          # Kev-4B on an L40S -> https://<workspace>--kev-api.modal.run
    KEV_MODEL=jaredpalmer/kev-9b modal deploy kev_serve.py             # another model; the GPU follows the model
    KEV_API_KEY=$(openssl rand -hex 24) modal deploy kev_serve.py      # require Authorization: Bearer <key> (recommended)
    curl -L --max-time 900 https://<workspace>--kev-api.modal.run/v1/models -H "authorization: Bearer $KEV_API_KEY"   # wait for the cold start
    modal app stop kev                                                 # take it down

Settings are read when you deploy: KEV_MODEL (jaredpalmer/kev-0.8b, kev-4b, kev-9b or kev-27b, optionally `@revision`; default
kev-4b), KEV_GPU (override the GPU list, comma-separated), KEV_API_KEY (bearer auth; without it the URL is the only
secret), HF_TOKEN (only for a private checkpoint; if it is set in your shell it is uploaded as a Modal secret),
KEV_MIN_CONTAINERS (1 keeps one container warm; default 0 scales to zero after 5 idle minutes), KEV_REGION (e.g. "us" or
"us-east"; default anywhere with capacity, which can be another continent: Modal charges 1.15-1.75x for a pinned region),
KEV_FLASH=1 (direct HTTP through a Modal Server in KEV_REGION: bypasses the Function input plane and targets 64 concurrent
requests per container; keeps one paid GPU container up, since it cannot wake from zero quickly; the URL is
https://<workspace>--<app>-kev.<region>.modal.direct), KEV_APP_NAME (default "kev"; one app per
endpoint), KEV_TRUNCATE_STATES=1 (read the first 65,536 tokens of a longer state, and say so on every response, instead
of refusing it with a 422), KEV_MAX_PENDING_ADMISSIONS (positive limit on queued or running async request preparation,
default 64), and KEV_MAX_BODY_BYTES (HTTP request body limit, default 4 MiB; 0 disables it). The image installs the kev package at
KEV_REF; weights, compiled kernels and their autotuning results are cached on the `kev-hf-cache` volume, so only the first
cold start downloads and compiles them. A request that waits longer than 150 s for a cold start gets an HTTP 303 to a
result URL (Modal's web limit): follow redirects (`curl -L`) or warm the endpoint first.
"""
import os
import time

import modal

KEV_REF = "4f35de8bd3d90552eb02b69e78e6717b693e3616"   # github.com/jaredpalmer/kev commit whose kev package this endpoint runs
# GPU preference lists (Modal takes the first with capacity), from runs/serve-*/, runs/fused-27b-*/ and runs/serving-*/report.json in the repo.
# An L4 is enough for the 0.8B but runs out of compute on the 4B; the L40S is the cheapest GPU that answers the 4B in tens
# of milliseconds, the H100 the fastest for the 4B and 9B. The A100 is slower than the L40S here and costs more. Kev-27B
# (55 GB of weights, ~66 GB resident with the batching buffers) is compute-bound under load: a B200 serves it fastest, at
# about the same cost per request as an H200 or H100; an RTX PRO 6000 is slower and costs more per request.
GPU_FOR = {"jaredpalmer/kev-0.8b": ["L4", "L40S"], "jaredpalmer/kev-4b": ["L40S", "H100"], "jaredpalmer/kev-9b": ["H100", "H200", "L40S"],
           "jaredpalmer/kev-27b": ["B200", "H200", "H100"]}

# Deploy-time settings travel in the image env, so the container evaluates this file with the same values.
SETTINGS = {"KEV_MODEL": "jaredpalmer/kev-4b", "KEV_APP_NAME": "kev", "KEV_MIN_CONTAINERS": "0", "KEV_GPU": "", "KEV_REGION": "", "KEV_FLASH": "0",
            "KEV_TRUNCATE_STATES": "0"}   # read by kev.serve in the container (kev.serve.Server.truncate_states)
SETTINGS = {k: os.environ.get(k, v) for k, v in SETTINGS.items()}
SETTINGS.update({k: os.environ[k] for k in ("KEV_MAX_PENDING_ADMISSIONS", "KEV_MAX_BODY_BYTES") if k in os.environ})
MODEL = SETTINGS["KEV_MODEL"]
GPU = SETTINGS["KEV_GPU"].split(",") if SETTINGS["KEV_GPU"] else GPU_FOR.get(MODEL.split("@")[0])
if not GPU:
    raise SystemExit(f"no default GPU for {MODEL}; set KEV_GPU (e.g. KEV_GPU=H100)")
FLASH = SETTINGS["KEV_FLASH"] == "1"   # direct HTTP through a Modal Server; retained setting name for existing deploys
if FLASH and not SETTINGS["KEV_REGION"]:
    raise SystemExit("KEV_FLASH=1 serves through a regional proxy: set KEV_REGION (e.g. us-east) too")
# Direct servers reject requests with 503 while waking from zero: keep one up.
MIN_CONTAINERS = max(int(SETTINGS["KEV_MIN_CONTAINERS"]), 1 if FLASH else 0)
# Secret values never go into the image: they ride in a Modal secret (present in the container's env, so this stays equal there).
SECRET = {k: os.environ[k] for k in ("KEV_API_KEY", "HF_TOKEN") if os.environ.get(k)}

app = modal.App(SETTINGS["KEV_APP_NAME"])
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .run_commands(f"git clone https://github.com/jaredpalmer/kev.git /kev && git -C /kev checkout --quiet {KEV_REF}")
    .run_commands(
        "uv export --project /kev --frozen --no-dev --extra serve --no-hashes --no-emit-project -o /tmp/kev-requirements.txt",
        "uv pip install --system --compile-bytecode --no-deps -r /tmp/kev-requirements.txt /kev",
    )
    # The fused kernels need FLA 0.5.2 and Triton 3.8.0, overriding torch's locked Triton 3.4. Keep all other locked deps.
    .run_commands("uv pip install --system --compile-bytecode --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2 einops==0.8.2 triton==3.8.0")
    .env({"HF_HOME": "/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1",
          "TRITON_CACHE_DIR": "/hf/triton-cache", **SETTINGS})
)
cache = modal.Volume.from_name("kev-hf-cache", create_if_missing=True)
QUESTIONS = {"department": {"type": "choice", "instructions": "Which team should handle this?",
                            "criteria": {"returns": "Exchanges, refunds", "shipping": "Delivery, delays", "billing": "Charges, payments"}},
             "escalate": {"type": "noul", "instructions": "Does this need urgent human attention?"},
             "frustration": {"type": "score", "instructions": "How frustrated is the customer?", "criteria": ["Calm", "Frustrated", "Very angry"]}}
# Warm-up at start: compile the kernels and capture CUDA graphs for states of a sentence to a few paragraphs (the state-pass
# graphs do not depend on the questions). Other shapes run eagerly once (~50-90 ms), then replay graphs captured when idle.
TICKET = "Shoes arrived two weeks late and in the wrong size. Also I see two charges on my card. "
WARMUP = [{"state": TICKET * n, "model": "kev-latest", "questions": QUESTIONS} for n in (1, 4, 16)]


def with_serving(cls):
    """The web endpoint scales at 32; the direct server targets 64 requests per container."""
    options = dict(image=image, gpu=GPU, cpu=4, memory=(16384, 131072), volumes={"/hf": cache},
                   secrets=[modal.Secret.from_dict(SECRET)] if SECRET else [], min_containers=MIN_CONTAINERS,
                   scaledown_window=300, startup_timeout=1200)
    regions = SETTINGS["KEV_REGION"].split(",") if SETTINGS["KEV_REGION"] else None
    if FLASH:
        return app.server(**options, port=8000, routing_region=regions[0], compute_region=regions,
                          target_concurrency=64, unauthenticated=True, exit_grace_period=120)(cls)
    return app.cls(**options, region=regions, timeout=600)(modal.concurrent(max_inputs=64, target_inputs=32)(cls))


@with_serving
class Kev:
    @modal.enter()
    def load(self):
        import torch
        from kev.api import SystemOneRequest
        from kev.checkpoint import Checkpoint, LoadOptions
        from kev.serve import Server, app as api
        started = time.time()
        ck = Checkpoint(MODEL)                                                             # downloads from the Hub on the first cold start
        tok, model = ck.load("cuda", LoadOptions(dtype=torch.bfloat16, cuda_graphs=True, fused=True))   # the checkpoint's fitted temperature is applied automatically
        server = Server(ck, tok, model, "cuda")
        for req in WARMUP: server.answer(SystemOneRequest.model_validate(req))
        server.wait_idle()                                                                  # their CUDA graphs captured before any traffic
        cache.commit()
        api.state.server = server
        print(f"serving {MODEL} on {torch.cuda.get_device_name(0)} (temperature {model.head.temperature:.2f}, {model.graphs.stats()['captured']} CUDA graphs, "
              f"auth {'on' if os.environ.get('KEV_API_KEY') else 'off'}, {'direct server' if FLASH else 'web endpoint'}), ready in {time.time() - started:.0f}s", flush=True)
        self.api = api
        if FLASH:
            import threading, uvicorn
            threading.Thread(target=uvicorn.run, args=(api,), kwargs={"host": "0.0.0.0", "port": 8000, "log_level": "warning"}, daemon=True).start()

    if not FLASH:
        @modal.asgi_app(label=f"{SETTINGS['KEV_APP_NAME']}-api")
        def web(self):
            return self.api
