"""CUDA graphs for serving the hybrid (Qwen3.5) backbones on CUDA, batched across requests.

A served request is two kinds of forward pass: the state pass (the document, on a prefix-cache miss) and the row pass (one
causal row per question, continuing the cached state). At a few hundred tokens the GPU finishes a pass long before Python
finishes issuing it: a pass launches ~2,000 kernels, and the flash-linear-attention wrapper around every DeltaNet layer
costs ~1 ms of CPU. Replaying a captured graph issues the same kernels in one call. And because one request leaves most of
the GPU idle, kev.serve hands this module every request that is waiting when the GPU frees up: one state pass computes all
their new states, one row pass all their questions.

Two sets of buffers, shared by every graph:
- the state bank: per layer the attention keys/values [GRAPH_STATES, heads, BANK_WIDTH, dim], each state right-aligned at
  the end, and the DeltaNet conv/recurrent states. The state pass writes new states into it; cached states are copied in.
  One fixed layout, so a row pass reads any state the same way whatever state pass wrote it.
- the row buffers: [rows, heads, Sr + Lb, dim] per attention layer and the DeltaNet states per question row. The row pass
  starts by gathering each row's state from the bank (one index_select per tensor, inside the graph), then writes the
  row's own keys after it.
Both are flat buffers viewed at the graph's shape, so memory is fixed however many shapes appear. Graph keys are kept
coarse because a batch's shape changes with the traffic: state passes by (states, state bucket), row passes by (rows,
row bucket, Sr = the longest state rounded up to a power of two, which only lengthens attention).

A graph has fixed shapes, so passes are padded to buckets: token counts to bucket() (under a quarter more), row and state counts
to count_bucket() (empty entries are masked). The padding is masked exactly:
- the state pass is LEFT-padded. The DeltaNet layers see zeroed inputs at the pads (their padding mask), so keys, values
  and queries are zero and the recurrent state is still zero when the real tokens start; the causal convolution sees
  the same zeros its own padding supplies. The attention layers mask the pads as keys, and a pad query attends to itself
  so no row is fully masked (a NaN there would survive the zeroing: NaN * 0 = NaN). Real tokens keep their position ids.
- question rows are right-padded (after every real token, as the eager path already does); a state's keys are
  right-aligned in the bucket and the slots before them are masked.
So the results equal the eager passes up to floating-point reassociation (another chunking of the DeltaNet scan, other
GEMM shapes), not bit for bit, and a request's answers do not depend on what else shares its batch.

Capturing a graph costs ~0.4 s (an H100, Kev-4B), so the first pass of a new bucket runs the same code eagerly from the
same buffers and the bucket joins `pending`; capture_pending() captures them later (kev.serve does it when no request is
waiting). Replays run one at a time (kev.serve has one model thread), each refills what it reads, and its results are
copied out before the next replay; that is what makes the shared buffers and the shared memory pool safe.
"""
from collections import OrderedDict
from typing import NamedTuple

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer, LinearAttentionLayer

from .model import ROW_PASS_TOKENS

# Limits of the graphed passes (not the model's context: that is kev.model.MAX_STATE / SERVE_MAX_STATE)
GRAPH_TOKENS = 32768   # rows x positions one row pass may hold in the attention buffers (about 1 GB on Kev-4B and 9B)
GRAPH_STATE = 1024     # longest state bucket the state pass graphs. A longer state pass is compute-bound, and the padding plus
                       # the explicit mask (no causal flash attention) made a 2,200-token one slower as a graph (L40S, Kev-4B:
                       # 223 vs 208 ms per request), so it runs eagerly
GRAPH_ROW = 1024       # longest question-row bucket the row pass graphs
GRAPH_ROWS = 32        # question rows per graphed pass; more run as several replays
GRAPH_STATES = 16      # states per state pass: the bank's entries
BANK_WIDTH = 4096      # positions per bank entry (states are right-aligned in it; about 2 GB for 16 entries on Kev-4B and 9B)
EAGER_MASK_ELEMENTS = GRAPH_STATES * GRAPH_STATE * GRAPH_STATE   # 16M elements (~32 MiB bf16): batching limit for 4D
                       # eager attention masks, matching the largest graphed state pass (bounds how unequal states and
                       # cached rows are grouped together; a single item over the limit still runs alone, matching probs_one)
GRAPHS_KEPT = 256      # captured graphs kept, least recently used evicted (a busy server met ~160 on mixed traffic)
PASS_TOKENS = 256      # tokens a pass costs however few it holds: below about this many, a pass is bound by reading the
                       # weights, not by compute (bf16 GEMMs: peak FLOP/s over memory bandwidth is ~200-400 on H100, H200, B200, L40S)
HOT_BUCKET = 3         # eager passes after which a busy server captures a bucket's graph anyway (capture_due)


def bucket(n, steps=8, floor=16):
    """n rounded up to one of `steps` steps per power of two, in steps of at least `floor`: the padding adds less than
    2/steps of n (just past a power of two, one step is almost that), or less than `floor` tokens for short n."""
    step = max(floor, (1 << (n - 1).bit_length()) // steps)
    return -(-n // step) * step


def pow2(n):
    return 1 << (n - 1).bit_length()


def count_bucket(n):
    """A row or state count rounded up to 1, 2, 3, 4, 6, 8, 12, 16, 24, 32: the empty entries padding a pass add less than
    half, and a traffic mix meets few distinct counts."""
    return bucket(n, steps=4, floor=1)


def length_groups(lengths, cap, max_tokens=None, max_mask_elements=None):
    """Indices grouped into padded passes of at most `cap` items, in order of length, computing the fewest tokens.
    For CUDA graphs (max_tokens=None): each pass costs max(PASS_TOKENS, count_bucket(items) x bucket(longest)).
    For eager passes (max_tokens set): exact padding (no buckets), a fixed PASS_TOKENS weight-read cost per pass (so
    consecutive items merge while their padding stays under PASS_TOKENS), at most max_tokens per pass (or one
    over-budget item alone), and when max_mask_elements is set, unequal-length groups whose n * L^2 dense mask would
    exceed that batching limit stay split (falling back to single-item mask-free passes). Optimal among groupings of
    consecutive lengths (ties keep larger passes)."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    padded = [lengths[i] if max_tokens else bucket(lengths[i]) for i in order]
    counts = None if max_tokens else [0] + [count_bucket(n) for n in range(1, cap + 1)]
    best, cut = [0] + [float("inf")] * len(order), [0] * (len(order) + 1)
    for j in range(1, len(order) + 1):
        for i in range(max(0, j - cap), j):
            n, L = j - i, padded[j - 1]
            if max_tokens and n > 1 and n * L > max_tokens: continue
            if max_mask_elements and n > 1 and padded[i] < L and n * L * L > max_mask_elements: continue
            cost = best[i] + (PASS_TOKENS + n * L if max_tokens else max(PASS_TOKENS, counts[n] * L))
            if cost < best[j]: best[j], cut[j] = cost, i
    groups, j = [], len(order)
    while j: groups.append(order[cut[j]:j]); j = cut[j]
    return groups[::-1]


class Request(NamedTuple):
    """One request for run_batch."""
    state: list        # the state's token ids
    positions: list    # and their position ids
    rows: list         # its question rows, [(token ids, position ids)]
    cached: object     # the cached state (a DynamicCache) it continues, or None for a new state
    keep: bool         # return a new state's cache (to keep in the prefix cache)
    picks: list        # per row, the positions whose hidden states are wanted


class _Row(NamedTuple):
    """One question row of a batch: its tokens, its state's bank entry and length, and where its picks go in the output."""
    ids: list
    pos: list
    entry: int
    state_len: int
    picks: list
    at: int


class BufferKV(DynamicLayer):
    """An attention cache layer over preallocated [N, heads, T, dim] views: the first `filled` positions hold the cached
    state, a pass writes its keys/values after them instead of concatenating (no allocation, no Python state change,
    so one layer object serves the warm-up, the capture and every replay)."""

    def __init__(self, keys, values, filled):
        super().__init__()
        self.buffers, self.filled, self.is_initialized = (keys, values), filled, True
        self.keys, self.values = keys[..., :filled, :], values[..., :filled, :]

    def update(self, key_states, value_states, *args, **kwargs):
        end = self.filled + key_states.shape[-2]
        for buf, new in zip(self.buffers, (key_states, value_states)): buf[..., self.filled:end, :].copy_(new)
        return tuple(buf[..., :end, :] for buf in self.buffers)


def set_linear(layer, conv, recurrent, previous):
    """Point a DeltaNet cache layer at these conv/recurrent state tensors (transformers' LinearAttentionLayer fields)."""
    layer.conv_states[0], layer.recurrent_states[0] = conv, recurrent
    layer.is_conv_states_initialized[0] = layer.is_recurrent_states_initialized[0] = True
    layer.conv_kernel_size[0], layer.has_previous_state[0] = conv.shape[-1], previous
    layer.device, layer.dtype = conv.device, conv.dtype


def is_attention(layer):
    return isinstance(layer, DynamicLayer)


def layer_tensors(layer):
    """The two tensors a prefix-cache layer holds: attention keys/values, or DeltaNet conv/recurrent states."""
    return (layer.keys, layer.values) if is_attention(layer) else (layer.conv_states[0], layer.recurrent_states[0])


def _additive_mask(allow, dtype):
    """Additive attention mask [B, 1, Lq, Lk] from a boolean one [B, Lq, Lk], in `dtype`."""
    return torch.zeros(allow.shape, dtype=dtype, device=allow.device).masked_fill(~allow, torch.finfo(dtype).min)[:, None]


def _state_masks(lens, S, dtype):
    """Left-padded causal attention mask and DeltaNet token mask for a state pass of width S (lens: [B, 1] int64)."""
    pad = S - lens
    i = torch.arange(S, device=lens.device)
    q, k = i[None, :, None], i[None, None, :]
    allow = ((k <= q) & (k >= pad[:, :, None])) | (k == q)
    return {"full_attention": _additive_mask(allow, dtype), "linear_attention": (i[None] >= pad).long()}


def _row_masks(rowlen, plen, Sr, Lb, dtype):
    """Right-aligned state + right-padded causal row masks for a row pass (rowlen, plen: [N, 1] int64)."""
    q = torch.arange(Lb, device=rowlen.device)[None, :, None]
    k = torch.arange(Sr + Lb, device=rowlen.device)[None, None, :]
    allow = ((k < Sr) & (k >= Sr - plen[:, :, None])) | ((k >= Sr) & (k - Sr <= q) & (k - Sr < rowlen[:, :, None])) | (k - Sr == q)
    return {"full_attention": _additive_mask(allow, dtype), "linear_attention": (torch.arange(Lb, device=rowlen.device)[None] < rowlen).long()}


def _extract_state(config, pairs, j, S, dtype, device):
    """Clone state j (right-aligned, real length S) from per-layer (a, b) tensor pairs into a standalone DynamicCache."""
    cache = DynamicCache(config=config)
    for layer, (a, b) in zip(cache.layers, pairs):
        if is_attention(layer):
            layer.keys, layer.values = a[j:j + 1, :, a.shape[-2] - S:].clone(), b[j:j + 1, :, b.shape[-2] - S:].clone()
            layer.dtype, layer.device, layer.is_initialized = dtype, device, True
        else:
            set_linear(layer, a[j:j + 1].clone(), b[j:j + 1].clone(), True)
    return cache


def _copy_picks(h, rows, Lb, out, device):
    """Copy only each row's picked positions from h [N, Lb, d] straight into out [sum picks, d]."""
    src, dst = zip(*[(n * Lb + p, r.at + j) for n, r in enumerate(rows) for j, p in enumerate(r.picks)])
    src, dst = torch.tensor([src, dst]).to(device, non_blocking=True)
    out.index_copy_(0, dst, h.flatten(0, 1).index_select(0, src).float())


def _distinct_new(requests, group):
    """Distinct uncached states in `group` -> {state tuple: (ids, positions, keep)}."""
    new = {}
    for i in group:
        r = requests[i]
        if r.cached is None:
            k = tuple(r.state)
            new[k] = (r.state, r.positions, r.keep or new.get(k, (0, 0, False))[2])
    return new


@torch.no_grad()
def _eager_states(lm, pad_id, items, device, dtype):
    """One left-padded eager state pass for items = [(ids, pos), ...]. Equal-length passes skip the explicit mask so
    SDPA takes causal flash attention. -> DynamicCache with state j right-aligned at slot j."""
    S = max(len(ids) for ids, _ in items)
    ids = torch.tensor([[pad_id] * (S - len(x)) + list(x) for x, _ in items], dtype=torch.long, device=device)
    pos = torch.tensor([[0] * (S - len(p)) + list(p) for _, p in items], dtype=torch.long, device=device)
    lens = [len(x) for x, _ in items]
    masks = None if min(lens) == S else _state_masks(torch.tensor(lens, dtype=torch.long, device=device)[:, None], S, dtype)
    cache = DynamicCache(config=lm.config)
    lm(input_ids=ids, position_ids=pos, attention_mask=masks, past_key_values=cache, use_cache=True)
    return cache


@torch.no_grad()
def _run_eager_row_chunk(lm, pad_id, part, out, device, dtype):
    """Run one eager row chunk in its own scope so cache, layer buffers, masks, and hidden states drop before the next chunk."""
    N = len(part)
    Lb_p, Sr_p = max(len(r.ids) for r, _, _ in part), max(r.state_len for r, _, _ in part)
    cache = DynamicCache(config=lm.config)
    for l_idx, layer in enumerate(cache.layers):
        if is_attention(layer):
            k0, _ = part[0][1][l_idx]
            kb = torch.zeros((N, k0.shape[1], Sr_p + Lb_p, k0.shape[3]), dtype=k0.dtype, device=device)
            vb = torch.zeros_like(kb)
            for n, (r, pairs, slot) in enumerate(part):
                ks, vs = pairs[l_idx]
                kb[n, :, Sr_p - r.state_len:Sr_p].copy_(ks[slot, :, ks.shape[-2] - r.state_len:])
                vb[n, :, Sr_p - r.state_len:Sr_p].copy_(vs[slot, :, vs.shape[-2] - r.state_len:])
            cache.layers[l_idx] = BufferKV(kb, vb, Sr_p)
        else:
            # torch.cat always allocates a fresh tensor, so an unfused DeltaNet layer cannot mutate a cached prefix
            conv = torch.cat([pairs[l_idx][0][slot:slot + 1] for _, pairs, slot in part], 0)
            rec = torch.cat([pairs[l_idx][1][slot:slot + 1] for _, pairs, slot in part], 0)
            set_linear(layer, conv, rec, True)
    ids = torch.tensor([list(r.ids) + [pad_id] * (Lb_p - len(r.ids)) for r, _, _ in part], dtype=torch.long, device=device)
    pos = torch.tensor([list(r.pos) + [0] * (Lb_p - len(r.pos)) for r, _, _ in part], dtype=torch.long, device=device)
    rl, pl = [len(r.ids) for r, _, _ in part], [r.state_len for r, _, _ in part]
    # Equal-length rows and states have no padding, so we skip _row_masks and the DeltaNet padding mask
    # (with past_key_values, Transformers still builds a dense (N, 1, Lb_p, Sr_p + Lb_p) causal SDPA mask for Lq > 1).
    masks = None if (min(rl) == Lb_p and min(pl) == Sr_p) else _row_masks(
        torch.tensor(rl, dtype=torch.long, device=device)[:, None],
        torch.tensor(pl, dtype=torch.long, device=device)[:, None], Sr_p, Lb_p, dtype)
    h = lm(input_ids=ids, position_ids=pos, attention_mask=masks, past_key_values=cache, use_cache=True).last_hidden_state
    _copy_picks(h, [r for r, _, _ in part], Lb_p, out, device)


@torch.no_grad()
def _eager_rows(lm, pad_id, rows, out, device, dtype):
    """Batched eager row passes for rows = [(_Row, layer_pairs, slot), ...], grouped by length with ROW_PASS_TOKENS and
    EAGER_MASK_ELEMENTS as batching limits: the mask limit bounds how cached rows are grouped (including equal-length
    ones, because Transformers still builds a dense (N, 1, Lb, Sr + Lb) causal SDPA mask whenever Sr > 0 and Lb > 1),
    while any single row whose own mask exceeds EAGER_MASK_ELEMENTS runs alone (batch of one, matching probs_one)."""
    if not rows: return
    for idx in length_groups([len(r.ids) for r, _, _ in rows], GRAPH_ROWS, max_tokens=ROW_PASS_TOKENS):
        Lb, Sr = max(len(rows[i][0].ids) for i in idx), max(rows[i][0].state_len for i in idx)
        mask_step = EAGER_MASK_ELEMENTS // (Lb * (Sr + Lb))
        step = max(1, min(GRAPH_ROWS, ROW_PASS_TOKENS // (Sr + Lb), mask_step))
        for start in range(0, len(idx), step):
            _run_eager_row_chunk(lm, pad_id, [rows[i] for i in idx[start:start + step]], out, device, dtype)


@torch.no_grad()
def _run_eager_group(lm, pad_id, requests, g_reqs, at, out, caches, device, dtype):
    """Run one eager state+row group in its own scope so scratch state caches and layer views drop before the next group."""
    new = _distinct_new(requests, g_reqs)
    new_keys = list(new)
    bc = _eager_states(lm, pad_id, [(new[k][0], new[k][1]) for k in new_keys], device, dtype) if new_keys else None
    bc_pairs = [layer_tensors(l) for l in bc.layers] if bc is not None else None
    slot_of = {k: j for j, k in enumerate(new_keys)}
    made = {k: (bc if len(new_keys) == 1 else _extract_state(lm.config, bc_pairs, j, len(new[k][0]), dtype, device)) if new[k][2] else None
            for j, k in enumerate(new_keys)}
    rows = []
    for i in g_reqs:
        r = requests[i]
        if r.cached is None:
            slot = slot_of[tuple(r.state)]
            caches[i], pairs = (made[tuple(r.state)] if r.keep else None), bc_pairs
        else:
            caches[i], pairs, slot = r.cached, [layer_tensors(l) for l in r.cached.layers], 0
        offset = at[i]
        for (ids, pos), picks in zip(r.rows, r.picks):
            rows.append((_Row(ids, pos, slot, len(r.state), picks, offset), pairs, slot)); offset += len(picks)
    _eager_rows(lm, pad_id, rows, out, device, dtype)


@torch.no_grad()
def run_batch(lm, pad_id, requests, graphs=None):
    """Cross-request batched serving for hybrid backbones -> (picked hidden states [sum picks, d] fp32; per-request cache
    or None). Passes that fit `graphs` (when present) replay CUDA graphs; longer states/rows and graph-off runs batch
    eagerly with the same left-padded state and right-aligned row masks, using ROW_PASS_TOKENS and EAGER_MASK_ELEMENTS
    as batching limits (a single item over either limit runs alone)."""
    at = [0]
    for r in requests: at.append(at[-1] + sum(map(len, r.picks)))
    device, dtype = next(lm.parameters()).device, next(lm.parameters()).dtype
    out = torch.empty((at[-1], lm.config.hidden_size), dtype=torch.float32, device=device)
    caches = [None] * len(requests)
    bank_ids = [i for i, r in enumerate(requests) if graphs is not None and len(r.state) <= BANK_WIDTH]
    eager_ids = [i for i, r in enumerate(requests) if graphs is None or len(r.state) > BANK_WIDTH]

    for group in length_groups([len(requests[i].state) for i in bank_ids], GRAPH_STATES):
        g_reqs = [bank_ids[k] for k in group]
        new = _distinct_new(requests, g_reqs)
        short, long = [], []
        for k in new: (short if bucket(len(new[k][0])) <= GRAPH_STATE else long).append(k)
        made = dict(zip(short, graphs.states([new[k] for k in short], bucket(max(len(new[k][0]) for k in short))))) if short else {}
        entry, free = {k: j for j, k in enumerate(short)}, len(short)
        for sub in length_groups([len(new[k][0]) for k in long], GRAPH_STATES, max_tokens=ROW_PASS_TOKENS, max_mask_elements=EAGER_MASK_ELEMENTS):
            sub_keys = [long[j] for j in sub]
            bc = _eager_states(lm, pad_id, [(new[k][0], new[k][1]) for k in sub_keys], device, dtype)
            bc_pairs = [layer_tensors(l) for l in bc.layers]
            for j, k in enumerate(sub_keys):
                e, free = free, free + 1
                entry[k] = e
                graphs.load_state(e, bc, len(new[k][0]), slot=j)
                made[k] = (bc if len(sub_keys) == 1 else _extract_state(lm.config, bc_pairs, j, len(new[k][0]), dtype, device)) if new[k][2] else None
            del bc, bc_pairs
        g_rows, e_rows = [], []
        for i in g_reqs:
            r = requests[i]
            if r.cached is None: e, caches[i] = entry[tuple(r.state)], (made[tuple(r.state)] if r.keep else None)
            else: e, free, caches[i] = free, free + 1, r.cached; graphs.load_state(e, r.cached, len(r.state))
            offset = at[i]
            for (ids, pos), picks in zip(r.rows, r.picks):
                row = _Row(ids, pos, e, len(r.state), picks, offset); offset += len(picks)
                if bucket(len(ids)) <= GRAPH_ROW: g_rows.append(row)
                else: e_rows.append((row, graphs.bank_views, e))
        graphs.rows(g_rows, out)
        _eager_rows(lm, pad_id, e_rows, out, device, dtype)

    for group in length_groups([len(requests[i].state) for i in eager_ids], GRAPH_STATES, max_tokens=ROW_PASS_TOKENS, max_mask_elements=EAGER_MASK_ELEMENTS):
        _run_eager_group(lm, pad_id, requests, [eager_ids[k] for k in group], at, out, caches, device, dtype)

    return out, caches


class Buffers:
    """Per layer two flat buffers and the per-entry shape they hold: attention [heads, T, dim] (T set per view, `tokens`
    entries x positions in total), DeltaNet states (`entries` entries)."""

    def __init__(self, probe, tokens, entries, device):
        self.slots = []
        for layer in probe.layers:
            ts, attention = layer_tensors(layer), is_attention(layer)
            size = [tokens * t.shape[1] * t.shape[3] if attention else entries * t[0].numel() for t in ts]
            self.slots.append((attention, [torch.zeros(n, dtype=t.dtype, device=device) for n, t in zip(size, ts)], [t.shape[1:] for t in ts]))

    def views(self, n, length):
        """Per layer, its two buffers viewed for n entries: attention [n, heads, length, dim], DeltaNet [n, *state]."""
        def view(flat, shape, attention):
            shape = (n, shape[0], length, shape[2]) if attention else (n, *shape)
            return flat[:torch.Size(shape).numel()].view(shape)
        return [tuple(view(f, s, attention) for f, s in zip(flats, shapes)) for attention, flats, shapes in self.slots]


class CudaGraphs:
    def __init__(self, lm, pad_id):
        self.lm, self.pad_id = lm, pad_id
        self.device, self.dtype = next(lm.parameters()).device, next(lm.parameters()).dtype
        self.pool, self.stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()   # the graphs' shared memory pool, the capture stream
        self.graphs = OrderedDict()   # key -> (graph, input buffer)
        self.pending = {}             # key -> (pass body, input buffer): buckets that ran eagerly, not captured yet
        self.eager_runs = {}          # key -> how many passes of a pending bucket ran eagerly
        self.failed = {}              # key -> (why its capture failed, input buffer); the bucket keeps running eagerly
        self.captures = 0
        probe = DynamicCache(config=lm.config)   # learn the cache layout (layer kinds, state shapes, dtypes) from one eager pass
        with torch.no_grad():
            lm(input_ids=torch.full((1, 16), pad_id, device=self.device), past_key_values=probe, use_cache=True)
        # BufferKV and set_linear rely on this layout: plain attention layers and single-state DeltaNet layers that update
        # their states in place. Anything else (another cache layer type, record_past, which assigns instead of copying)
        # would leave the buffers stale and move probabilities silently, so refuse it here.
        if not all(type(l) is DynamicLayer or (type(l) is LinearAttentionLayer and l.number_of_states == 1 and not l.record_past) for l in probe.layers):
            raise ValueError(f"CUDA graphs support attention and single-state DeltaNet cache layers only; got {sorted({type(l).__name__ for l in probe.layers})}")
        self.bank = Buffers(probe, GRAPH_STATES * BANK_WIDTH, GRAPH_STATES, self.device)
        # the bank has one layout for every pass, so the state and row graphs agree on it: attention [GRAPH_STATES, heads,
        # BANK_WIDTH, dim] with states right-aligned at the end, DeltaNet [GRAPH_STATES, *state]
        self.bank_views = self.bank.views(GRAPH_STATES, BANK_WIDTH)
        self.rowbuf = Buffers(probe, GRAPH_TOKENS, GRAPH_ROWS, self.device)
        self.hidden = torch.zeros(GRAPH_ROWS * GRAPH_ROW * lm.config.hidden_size, dtype=self.dtype, device=self.device)

    def _cache(self, views, filled, previous):
        """A DynamicCache over buffer views: attention layers hold `filled` cached positions, DeltaNet layers the states."""
        cache = DynamicCache(config=self.lm.config)
        for i, (layer, v) in enumerate(zip(cache.layers, views)):
            if is_attention(layer): cache.layers[i] = BufferKV(*v, filled)
            else: set_linear(layer, *v, previous)
        return cache

    def _forward(self, ids, pos, masks, cache):
        return self.lm(input_ids=ids, position_ids=pos, attention_mask=masks, past_key_values=cache, use_cache=True).last_hidden_state

    def _replay(self, key, body, rows):
        """One pass for `key` on `rows` (token ids, positions, lengths, indices; int64): the graph's replay, or body() run
        eagerly when the bucket has no graph yet (it then waits in `pending`). body(buf) runs the pass reading the uploaded
        rows from buf. Every body for a key reads and writes the same buffer views, so the one kept in `pending` stands for
        all of them."""
        if key in self.graphs:
            self.graphs.move_to_end(key)
            graph, buf = self.graphs[key]
        elif key in self.failed:
            graph, buf = None, self.failed[key][1]
        else:
            graph, buf = None, self.pending.setdefault(key, (body, torch.zeros((len(rows), len(rows[0])), dtype=torch.long, device=self.device)))[1]
            self.eager_runs[key] = self.eager_runs.get(key, 0) + 1
        buf.copy_(torch.tensor(rows, dtype=torch.long), non_blocking=True)
        if graph is not None: graph.replay()
        else: body(buf)

    @torch.no_grad()
    def capture_pending(self, limit=None):
        """Capture graphs for up to `limit` (None = all) buckets that have run eagerly, the most-run first. The caller must
        keep other passes out (kev.serve captures on its model thread). Each capture overwrites the shared buffers, which is
        fine between passes: a pass refills them. On a side stream, a warm-up pass first (Triton autotuning and cuBLAS
        setup must not happen inside a capture), then the capture; not torch.cuda.graph, whose synchronize, gc.collect and
        empty_cache on entry would stall a busy server for each capture. thread_local: CUDA calls of other threads (a
        request tokenizing, a model card read) cannot invalidate the capture. A capture that fails leaves its bucket running
        eagerly, for good."""
        for _ in range(len(self.pending) if limit is None else min(limit, len(self.pending))):
            key = max(self.pending, key=self.eager_runs.get)
            (body, buf), _ = self.pending.pop(key), self.eager_runs.pop(key)
            current, graph = torch.cuda.current_stream(), torch.cuda.CUDAGraph()
            self.stream.wait_stream(current)
            try:
                with torch.cuda.stream(self.stream):
                    body(buf)                                       # warm-up: autotuning and lazy setup happen outside the capture
                    graph.capture_begin(pool=self.pool, capture_error_mode="thread_local")
                    try: body(buf)
                    finally: graph.capture_end()
            except Exception as e:   # e.g. out of memory for a new shape: serve it eagerly rather than stop serving
                # a failed capture_end leaves the allocator routing this thread's allocations into the graph pool, which
                # would fail every later capture and let eager passes allocate graph memory: end that explicitly
                try: getattr(torch._C, "_cuda_endAllocateToPool", lambda *a: None)(self.device.index, self.pool)   # private API: best effort
                except Exception: pass
                self.failed[key] = (f"{type(e).__name__}: {e}", buf)
                print(f"kev.cuda_graphs: capturing {key} failed, it runs eagerly: {self.failed[key][0]}", flush=True)
                continue
            finally:
                current.wait_stream(self.stream)
            self.graphs[key] = (graph, buf); self.captures += 1
            while len(self.graphs) > GRAPHS_KEPT: self.graphs.popitem(last=False)

    def capture_due(self, idle):
        """Capture one pending graph now? Always when idle; under load once a bucket keeps running eagerly (HOT_BUCKET
        eager passes), because a request arriving meanwhile waits for the capture (~0.4 s)."""
        runs = list(self.eager_runs.values())   # a snapshot: wait_idle and /v1/models call this off the model thread
        return bool(runs) and (idle or max(runs) >= HOT_BUCKET)

    def stats(self):
        return {"captured": self.captures, "kept": len(self.graphs), "pending": len(self.pending), "failed": len(self.failed)}

    @torch.no_grad()
    def states(self, items, Sb):
        """State pass for up to GRAPH_STATES states, items = [(ids, pos, keep)] each at most Sb <= GRAPH_STATE tokens.
        Leaves state i in bank entry i and returns, for each kept state, a DynamicCache equal to the eager prefix pass's
        (None for the others: copying every state of a batch cost more than the passes)."""
        Nb = count_bucket(len(items))

        def body(buf):   # buf rows = [ids | positions | real length], left-padded
            views = [(a[:Nb, :, BANK_WIDTH - Sb:], b[:Nb, :, BANK_WIDTH - Sb:]) if attention else (a[:Nb], b[:Nb])
                     for (attention, *_), (a, b) in zip(self.bank.slots, self.bank_views)]
            self._forward(buf[:, :Sb], buf[:, Sb:2 * Sb], _state_masks(buf[:, 2 * Sb:], Sb, self.dtype), self._cache(views, 0, False))

        rows = [[self.pad_id] * (Sb - len(ids)) + list(ids) + [0] * (Sb - len(ids)) + list(pos) + [len(ids)] for ids, pos, _ in items]
        self._replay(("states", Nb, Sb), body, rows + [[self.pad_id] * Sb + [0] * Sb + [0]] * (Nb - len(items)))
        return [_extract_state(self.lm.config, self.bank_views, j, len(ids), self.dtype, self.device) if keep else None
                for j, (ids, _, keep) in enumerate(items)]

    @torch.no_grad()
    def load_state(self, entry, cache, S, slot=0):
        """Copy state `slot` (length S <= BANK_WIDTH, right-aligned) from a DynamicCache into bank entry `entry`."""
        for layer, v in zip(cache.layers, self.bank_views):
            for buf, t in zip(v, layer_tensors(layer)):
                if is_attention(layer): buf[entry, :, BANK_WIDTH - S:].copy_(t[slot, :, t.shape[-2] - S:])
                else: buf[entry].copy_(t[slot])

    def rows(self, rows, out):
        """Row passes for question rows (_Row), each continuing its state in the bank; each row's picked hidden states land
        in out[row.at:]. The rows see the last Sr positions of the bank, Sr the longest state rounded up to a power of two
        (it only lengthens attention). Rows are grouped by length (length_groups), then split to fit the buffers."""
        for idx in length_groups([len(r.ids) for r in rows], GRAPH_ROWS):
            Lb, Sr = bucket(max(len(rows[i].ids) for i in idx)), pow2(max(16, max(rows[i].state_len for i in idx)))
            group = min(GRAPH_ROWS, GRAPH_TOKENS // (Sr + Lb))
            group = max(n for n in range(1, group + 1) if count_bucket(n) <= group)   # the most rows whose padded count fits
            for start in range(0, len(idx), group):
                part = [rows[i] for i in idx[start:start + group]]
                _copy_picks(self._row_pass(part, Sr, Lb), part, Lb, out, self.device)

    def _row_pass(self, rows, Sr, Lb):
        """One row pass; -> the pass buffer [rows, Lb, d] (valid until the next pass)."""
        Nb, T = count_bucket(len(rows)), Sr + Lb
        hidden = self.hidden[:Nb * Lb * self.lm.config.hidden_size].view(Nb, Lb, -1)

        def body(buf):   # buf rows = [ids | positions | row length | state length | bank entry]
            rowlen, plen, entry = buf[:, 2 * Lb:2 * Lb + 1], buf[:, 2 * Lb + 1:2 * Lb + 2], buf[:, 2 * Lb + 2]
            views = self.rowbuf.views(Nb, T)
            for (attention, *_), dst, src in zip(self.bank.slots, views, self.bank_views):   # each row's state, from the bank
                for d, s in zip(dst, src):
                    if attention: d[:, :, :Sr].copy_(s[:, :, BANK_WIDTH - Sr:].index_select(0, entry))
                    else: d.copy_(s.index_select(0, entry))
            hidden.copy_(self._forward(buf[:, :Lb], buf[:, Lb:2 * Lb], _row_masks(rowlen, plen, Sr, Lb, self.dtype), self._cache(views, Sr, True)))

        uploads = [list(r.ids) + [self.pad_id] * (Lb - len(r.ids)) + list(r.pos) + [0] * (Lb - len(r.pos)) + [len(r.ids), r.state_len, r.entry] for r in rows]
        self._replay(("rows", Nb, Lb, Sr), body, uploads + [[self.pad_id] * Lb + [0] * Lb + [0, 0, 0]] * (Nb - len(rows)))
        return hidden[:len(rows)]
