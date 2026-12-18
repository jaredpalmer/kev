"""Score kev.mlx_export builds of one checkpoint against each other on decision-v7's clean development records.

    uv run --extra mlx python scripts/mlx_builds.py score --build runs/mlx/kev-9b-8bit --n 300 --out runs/mlx/scores-8bit.json
    uv run --extra mlx python scripts/mlx_builds.py score --lora jaredpalmer/kev-9b@<sha> --n 300 --out runs/mlx/scores-lora.json
    uv run python scripts/mlx_builds.py compare runs/mlx/scores-bf16.json runs/mlx/scores-8bit.json ...

`score` loads one build (or, with --lora --torch, the torch path on MPS) in this process (run each in its own, so the peaks are that load's alone) and writes every
question's probabilities plus load seconds, seconds per record (after 5 warm-up records), MLX peak memory and peak RSS.
`compare` takes the first file as the reference: max / mean |dp| over every option, argmax flips, accuracy against the
labels, and the speed and memory of each.
"""
import argparse, json, resource, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kev.data import materialize  # noqa: E402
from kev.suite import load_split  # noqa: E402

WARM = 5


def records(suite, n):
    return [materialize(r) for r in load_split(suite, "development") if r["_meta"]["variant"] == "clean"][:n]


def score(a):
    import mlx.core as mx
    if a.torch and not a.lora: raise SystemExit("--torch needs --lora")
    t0 = time.time()
    if a.build:
        from kev.mlx_export import load
        tok, model = load(a.build)
    else:
        import torch
        from kev.checkpoint import Checkpoint, LoadOptions
        # --torch: the torch path as kev.serve runs it on Apple GPUs (bf16, SDPA), for the MLX-vs-torch speed comparison
        opts = LoadOptions(backend="torch", dtype=torch.bfloat16, attn="sdpa") if a.torch else LoadOptions(backend="mlx")
        tok, model = Checkpoint(a.lora).load(torch.device("mps"), opts)
    load_s = time.time() - t0
    recs = records(a.suite, a.n)
    probs, times = [], []
    for i, rec in enumerate(recs):
        t = time.perf_counter()
        ps = model.probs(model.encode(tok, rec))
        probs.append([[float(x) for x in p] for p in ps])
        if i >= WARM: times.append(time.perf_counter() - t)
    out = {"what": a.build or a.lora + (" (torch mps bf16)" if a.torch else ""), "n": len(recs), "labels": [[q["label"] for q in r["questions"]] for r in recs],
           "probs": probs, "load_seconds": round(load_s, 1), "seconds_per_record": sum(times) / max(1, len(times)),
           "mlx_peak_gb": mx.get_peak_memory() / 2**30, "rss_peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30}
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("probs", "labels")}), flush=True)


def compare(files):
    runs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    ref = runs[0]
    argmax = lambda p: max(range(len(p)), key=p.__getitem__)
    print(f"reference: {ref['what']}  ({ref['n']} records)")
    print(f"{'build':44} {'max|dp|':>8} {'mean|dp|':>9} {'flips':>6} {'acc':>6} {'s/rec':>6} {'load s':>7} {'MLX GB':>7} {'RSS GB':>7}")
    for r in runs:
        if r["n"] != ref["n"]: raise ValueError(f"{r['what']} scored {r['n']} records, the reference {ref['n']}")
        dps, flips, right, total = [], 0, 0, 0
        for pr, pq, ys in zip(ref["probs"], r["probs"], r["labels"]):
            for a_, b_, y in zip(pr, pq, ys):
                dps += [abs(x - z) for x, z in zip(a_, b_)]
                flips += argmax(a_) != argmax(b_); right += argmax(b_) == y; total += 1
        print(f"{Path(str(r['what'])).name[:44]:44} {max(dps):8.4f} {sum(dps) / len(dps):9.5f} {flips:6} {right / total:6.3f} "
              f"{r['seconds_per_record']:6.3f} {r['load_seconds']:7.1f} {r['mlx_peak_gb']:7.1f} {r['rss_peak_gb']:7.1f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--build"); g.add_argument("--lora")
    s.add_argument("--torch", action="store_true", help="with --lora: the torch path on MPS (bf16, SDPA) instead of MLX")
    s.add_argument("--n", type=int, default=300); s.add_argument("--suite", default="evals/v7/decision-v7"); s.add_argument("--out", required=True)
    c = sub.add_parser("compare"); c.add_argument("files", nargs="+")
    a = ap.parse_args()
    score(a) if a.cmd == "score" else compare(a.files)


if __name__ == "__main__":
    main()
