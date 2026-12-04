#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune the 2D prefill launch of the Triton unified attention kernel.

Writes the per-device config files proposed in
https://github.com/vllm-project/vllm/issues/59466. No vLLM code reads them yet.
A file covers one device, padded head size and KV cache dtype, and records the
settings it was tuned with. Inside it, a KV block size key and a total query
token key map to `(BLOCK_M, TILE_SIZE, num_warps, num_stages)`.

Each (block size, query tokens) bucket is tuned over shapes with that many query
tokens: every KV head count, GQA ratio and cached-prefix length, as one uniform
batch, as one chunk plus single-token decodes, and as spec-decode verify
sequences. Candidates are ranked by their worst speedup over today's launch on
three probe shapes: a large grid (most KV heads, median GQA ratio, longest
prefix), the fewest query rows, and a mixed batch. The `--top-k` best and any
`--baseline` launches are then timed against today's launch on every shape,
interleaved over `--rounds` rounds. A candidate qualifies if, on every shape,
its median time is at most 1 / `--min-speedup` of today's, its timing on its
worst shape varies by at most `--max-spread` across rounds, and its accuracy is
no worse than today's launch. Accuracy is the worst per-row error against fp32
attention on `--ref-rows` sampled output rows, relative to each row's magnitude,
and may be at most `--max-err-ratio` times today's (or `--err-floor`). Comparing
with fp32 rather than with today's output lets a launch that rounds differently,
as an fp8 query does with another tile size, still qualify, while a launch that
drops or doubles a tile does not. The qualifying candidate with the best
geometric-mean speedup gets the bucket if that speedup reaches `--min-gain`.
Otherwise the bucket has no entry and today's launch stays.

On a shape where a lookup would skip a candidate (BLOCK_M below the GQA ratio,
TILE_SIZE < 32 with an fp8 query or fp8 KV cache, or BLOCK_Q > 16 when the
average query is under 16 tokens), the candidate counts as today's launch. The
fp8 query and tensor descriptor settings, and the fp8 and bf16 capability limits,
follow the TRITON_ATTN backend on the current platform.

An entry is measured only at its own keys and settings. A floor lookup would
also apply it to larger block sizes and token counts up to the next key, a file
keyed by padded head size would cover smaller head sizes (e.g. 192 under 256),
GQA ratios outside `--gqa-ratios` (BLOCK_Q = BLOCK_M // ratio, so row use differs
between ratios such as 6 and 7), and KV cache dtype aliases (`fp8_e4m3`) are not
mapped.

Cost: one bucket with the default shapes (135) takes about 20 min on an RTX
5090, so the default grid of 96 buckets takes most of a day. Sweep only the head
sizes, KV cache dtypes, block sizes and token keys you need. Sinks, softcap and
sliding windows are not covered; `--sliding-window` runs cannot be saved.

Usage:
    python benchmarks/kernels/benchmark_triton_unified_attention.py \
        --head-sizes 256 --kv-cache-dtypes fp8 --block-sizes 16 \
        --results-file head256.md --save-configs
"""

import argparse
import bisect
import itertools
import json
import math
import os
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.platform_utils import get_device_name_as_file_name
from vllm.v1.attention.backends.utils import set_triton_ptr_range
from vllm.v1.attention.ops.triton_unified_attention import (
    MAX_3D_QUERY_LEN,
    unified_attention,
)
from vllm.v1.kv_cache_interface import KVQuantMode

Config = tuple[int, int, int, int]  # BLOCK_M, TILE_SIZE, num_warps, num_stages

FP8_DTYPE = current_platform.fp8_dtype()
_CONFIGS_DIR = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.realpath(__file__)),
        "../../vllm/v1/attention/ops/configs/triton_unified_attention",
    )
)
# Per-token-head caches store one float32 scale after each head's K and V data.
_PER_TOKEN_HEAD = {
    "int8_per_token_head": (torch.int8, KVQuantMode.INT8_PER_TOKEN_HEAD, 0.02),
    "fp8_per_token_head": (FP8_DTYPE, KVQuantMode.FP8_PER_TOKEN_HEAD, 1.0),
}
_SCALE_PAD = 4  # bytes of one float32 scale, in 1-byte cache elements


@dataclass(frozen=True)
class Shape:
    num_kv_heads: int
    gqa_ratio: int
    context_len: int
    kind: str  # "uniform" or "mixed"

    def __str__(self) -> str:
        return (
            f"kv{self.num_kv_heads}/gqa{self.gqa_ratio}/ctx{self.context_len}/"
            f"{self.kind}"
        )


@dataclass
class Run:
    """One launch on one shape: its error vs the fp32 reference rows, whether its
    output equals today's launch, and its per-round times."""

    error: float = 0.0
    bit_identical: bool = True
    times_us: list[float] = field(default_factory=list)

    @property
    def us(self) -> float:
        return statistics.median(self.times_us) if self.times_us else math.inf

    @property
    def spread(self) -> float:
        if not self.times_us or not all(map(math.isfinite, self.times_us)):
            return 0.0
        return max(self.times_us) / min(self.times_us) - 1


def backend_launch_options() -> tuple[bool, bool]:
    """(fp8 query with an fp8 KV cache, tensor descriptors), as
    TritonAttentionImpl.__init__ sets them on this platform."""
    fp8_query = current_platform.is_cuda()
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx11, on_gfx90a

        fp8_query = not (on_gfx90a() or on_gfx11())
    use_td = current_platform.is_xpu()
    if envs.VLLM_TRITON_USE_TD is not None:
        use_td = use_td and bool(envs.VLLM_TRITON_USE_TD)
    return fp8_query, use_td


def config_file_name(head_size_padded: int, kv_cache_dtype: str) -> str:
    device_name = get_device_name_as_file_name()
    return (
        f"device_name={device_name},head_size={head_size_padded},"
        f"kv_cache_dtype={kv_cache_dtype}.json"
    )


def query_lens(args: argparse.Namespace, kind: str, num_tokens: int) -> list[int]:
    """Per-sequence query lengths, or [] when no query is longer than
    MAX_3D_QUERY_LEN (such batches keep their split-K or default launch)."""
    if kind == "uniform":
        n = args.uniform_seqs
        lens = [num_tokens // n] * n
        lens[0] += num_tokens - sum(lens)
    elif kind == "verify":
        lens = [args.verify_len] * (num_tokens // args.verify_len)
        if not lens:
            return []
    else:
        lens = [num_tokens - args.mixed_decodes] + [1] * args.mixed_decodes
    return lens if max(lens) > MAX_3D_QUERY_LEN else []


def applicable(
    config: Config, shape: Shape, q_lens: list[int], tile32: bool, td_block: int
) -> bool:
    """Whether a lookup would use `config` for this batch. `td_block` is the KV
    block size when tensor descriptors are on (they need BLOCK_SIZE % TILE_SIZE
    == 0), else 0."""
    block_m, tile, _, _ = config
    # fp8 P @ V and fp8 KV tile dots need TILE_SIZE >= 32.
    if block_m < shape.gqa_ratio or (tile32 and tile < 32):
        return False
    if td_block and td_block % tile:
        return False
    # The mixed-batch guard proposed in #59466: keep today's launch when the
    # average query is short and BLOCK_Q > 16.
    return not (block_m // shape.gqa_ratio > 16 and sum(q_lens) < 16 * len(q_lens))


def kv_cache_bytes(
    args: argparse.Namespace,
    head_size: int,
    kv_cache_dtype: str,
    block_size: int,
    shape: Shape,
    q_lens: list[int],
) -> int:
    """Bytes of the KV cache `make_inputs` allocates for this shape."""
    blocks = sum(triton.cdiv(shape.context_len + n, block_size) for n in q_lens)
    if kv_cache_dtype in _PER_TOKEN_HEAD:
        content = 2 * (head_size + _SCALE_PAD)
    else:
        content = 2 * head_size * (1 if kv_cache_dtype == "fp8" else 2)
    return blocks * block_size * shape.num_kv_heads * content


def make_inputs(
    args: argparse.Namespace,
    head_size: int,
    kv_cache_dtype: str,
    block_size: int,
    shape: Shape,
    q_lens: list[int],
    fp8_q: bool,
    use_td: bool,
) -> dict[str, Any]:
    """`unified_attention` arguments, laid out as the TRITON_ATTN backend passes
    them: K and V views split from one packed buffer, inline scales for
    per-token-head caches, and each sequence on its own KV blocks."""
    torch.manual_seed(args.seed)
    device = current_platform.device_type
    dtype = getattr(torch, args.dtype)
    num_kv_heads = shape.num_kv_heads
    num_heads = num_kv_heads * shape.gqa_ratio
    seq_lens = [shape.context_len + n for n in q_lens]
    blocks_per_seq = [triton.cdiv(s, block_size) for s in seq_lens]
    num_blocks = sum(blocks_per_seq)
    block_ids = torch.randperm(num_blocks, dtype=torch.int32, device=device)
    block_table = torch.zeros(
        len(q_lens), max(blocks_per_seq), dtype=torch.int32, device=device
    )
    for i, (start, n) in enumerate(
        zip(itertools.accumulate([0, *blocks_per_seq]), blocks_per_seq)
    ):
        block_table[i, :n] = block_ids[start : start + n]

    per_token_head = kv_cache_dtype in _PER_TOKEN_HEAD
    if per_token_head:
        cache_dtype, kv_quant_mode, scale = _PER_TOKEN_HEAD[kv_cache_dtype]
        pad, buffer_dtype = _SCALE_PAD, torch.uint8
    else:
        cache_dtype = FP8_DTYPE if kv_cache_dtype == "fp8" else dtype
        kv_quant_mode = (
            KVQuantMode.FP8_PER_TENSOR if kv_cache_dtype == "fp8" else KVQuantMode.NONE
        )
        pad, buffer_dtype = 0, cache_dtype
    content = 2 * (head_size + pad)
    # Logical (blocks, heads, slots, content), physically NHD (vLLM's default
    # LBNHC layout) or HND.
    if args.kv_layout == "nhd":
        kv_cache = torch.empty(
            num_blocks,
            block_size,
            num_kv_heads,
            content,
            dtype=buffer_dtype,
            device=device,
        ).transpose(1, 2)
    else:
        kv_cache = torch.empty(
            num_blocks,
            num_kv_heads,
            block_size,
            content,
            dtype=buffer_dtype,
            device=device,
        )
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head_size + pad, dim=-1)
    key_cache, value_cache = key_cache.view(cache_dtype), value_cache.view(cache_dtype)
    # Fill in chunks of blocks: a float32 temporary for the whole cache may not fit.
    for cache in (key_cache, value_cache):
        for start in range(0, num_blocks, 4096):
            data = cache[start : start + 4096, ..., :head_size]
            if cache_dtype == torch.int8:
                data.copy_(
                    torch.randint(
                        -127, 128, data.shape, dtype=torch.int8, device=device
                    )
                )
            else:
                data.copy_(torch.randn(data.shape, device=device).to(cache_dtype))

    if current_platform.is_rocm():
        set_triton_ptr_range(kv_cache, key_cache, value_cache)
    k_scale_cache = v_scale_cache = None
    q_descale = k_descale = v_descale = None
    if per_token_head:
        # Same strided float32 views as TritonAttentionImpl._ensure_scale_caches.
        base = torch.tensor([], dtype=torch.float32, device=device).set_(
            kv_cache.untyped_storage()
        )
        block_f32, head_f32, slot_f32 = (s // 4 for s in kv_cache.stride()[:3])
        size = (num_blocks, block_size, num_kv_heads)
        stride = (block_f32, slot_f32, head_f32)
        k_scale_cache = torch.as_strided(base, size, stride, head_size // 4)
        v_scale_cache = torch.as_strided(base, size, stride, (2 * head_size + pad) // 4)
        k_scale_cache.fill_(scale)
        v_scale_cache.fill_(scale)
        if current_platform.is_rocm():
            set_triton_ptr_range(kv_cache, k_scale_cache, v_scale_cache)
    elif kv_cache_dtype == "fp8":
        k_descale = v_descale = torch.ones(len(q_lens), num_kv_heads, device=device)
        if fp8_q:
            q_descale = torch.tensor(1.0, device=device)

    num_tokens = sum(q_lens)
    q = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device=device)
    if q_descale is not None:
        q = q.to(FP8_DTYPE)
    window = args.sliding_window
    return dict(
        q=q,
        k=key_cache,
        v=value_cache,
        out=torch.empty(num_tokens, num_heads, head_size, dtype=dtype, device=device),
        cu_seqlens_q=torch.tensor(
            [0, *itertools.accumulate(q_lens)], dtype=torch.int32, device=device
        ),
        max_seqlen_q=max(q_lens),
        seqused_k=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        max_seqlen_k=max(seq_lens),
        softmax_scale=head_size**-0.5,
        causal=True,
        window_size=(window - 1, 0) if window > 0 else (-1, -1),
        block_table=block_table,
        softcap=0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        kv_quant_mode=kv_quant_mode,
        k_scale_cache=k_scale_cache,
        v_scale_cache=v_scale_cache,
        use_td=use_td,
    )


def launch(inputs: dict[str, Any], config: Config | None) -> Callable[[], None]:
    return lambda: unified_attention(**inputs, prefill_launch=config)


def capture(fn: Callable[[], None]) -> Any:
    """Run `fn` once (compiling it), then capture it in a device graph so the
    host-side launch code is not timed."""
    fn()
    torch.accelerator.synchronize()
    graph = (
        torch.cuda.CUDAGraph()
        if current_platform.is_cuda_alike()
        else torch.xpu.XPUGraph()
    )
    with current_platform.graph(graph):
        fn()
    torch.accelerator.synchronize()
    return graph


def bench_us(args: argparse.Namespace, graph: Any) -> float:
    """Median time of one graph replay; `do_bench` clears L2 before each rep."""
    ms = triton.testing.do_bench(
        graph.replay, warmup=args.warmup_ms, rep=args.rep_ms, return_mode="median"
    )
    return ms * 1000


Rows = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # tokens, heads, fp32 output


def reference_rows(
    args: argparse.Namespace, inputs: dict[str, Any], q_lens: list[int], gqa: int
) -> Rows:
    """fp32 attention, from the dequantized cache, for `--ref-rows` sampled
    (token, head) output rows: the first sequence's first token, every
    sequence's last token, and random others."""
    q, bt = inputs["q"], inputs["block_table"]
    num_tokens, num_heads, head_size = q.shape
    block_size = inputs["k"].shape[1]
    gen = torch.Generator().manual_seed(args.seed)
    starts = list(itertools.accumulate([0, *q_lens]))
    # Always check the first sequence's first token and every sequence's last
    # token (the longest context; every decode row of a mixed batch).
    fixed = torch.tensor([0, *(e - 1 for e in starts[1:])])[: args.ref_rows]
    tokens = torch.randint(num_tokens, (args.ref_rows,), generator=gen)
    tokens[: len(fixed)] = fixed
    heads = torch.randint(num_heads, (args.ref_rows,), generator=gen)
    seq_lens = inputs["seqused_k"].tolist()
    q_descale = inputs["q_descale"]

    def dequant(name: str, seq: int, kv_head: int, keys: torch.Tensor) -> torch.Tensor:
        cache = inputs[name]
        blocks, slots = bt[seq, keys // block_size], keys % block_size
        # Gather 1-byte caches as uint8: indexing is not implemented for fp8.
        raw = cache.view(torch.uint8) if cache.element_size() == 1 else cache
        x = raw[blocks, slots, kv_head, :head_size].view(cache.dtype).float()
        if (scales := inputs[f"{name}_scale_cache"]) is not None:
            x = x * scales[blocks, slots, kv_head, None]
        if (descale := inputs[f"{name}_descale"]) is not None:
            x = x * descale[seq, kv_head]
        return x

    refs = []
    for t, h in zip(tokens.tolist(), heads.tolist()):
        seq = bisect.bisect_right(starts, t) - 1
        pos = seq_lens[seq] - q_lens[seq] + t - starts[seq]
        lo = max(0, pos - args.sliding_window + 1) if args.sliding_window > 0 else 0
        keys = torch.arange(lo, pos + 1, device=q.device)
        k, v = (dequant(n, seq, h // gqa, keys) for n in ("k", "v"))
        query = q[t, h].float() * (1.0 if q_descale is None else q_descale)
        probs = torch.softmax(k @ query * inputs["softmax_scale"], dim=0)
        refs.append(probs @ v)
    return tokens.to(q.device), heads.to(q.device), torch.stack(refs)


def measure(
    inputs: dict[str, Any], config: Config | None, rows: Rows, today: torch.Tensor
) -> Run:
    """Run `config` once: its worst per-row error vs the fp32 reference rows,
    relative to each row's largest magnitude, and whether its output equals
    today's launch."""
    launch(inputs, config)()
    out = inputs["out"]
    if not torch.isfinite(out).all():
        return Run(math.inf, False)
    tokens, heads, ref = rows
    err = (out[tokens, heads].float() - ref).abs().amax(-1)
    err = (err / ref.abs().amax(-1).clamp_min(1e-6)).max().item()
    return Run(err, torch.equal(out, today))


def tune_bucket(
    args: argparse.Namespace,
    head_size: int,
    kv_cache_dtype: str,
    block_size: int,
    num_tokens: int,
    report: list[str],
) -> Config | None:
    fp8_query, use_td = backend_launch_options()
    fp8_q = kv_cache_dtype == "fp8" and fp8_query
    tile32 = fp8_q or kv_cache_dtype.startswith("fp8")
    td_block = block_size if use_td else 0
    shapes = [
        Shape(*dims)
        for dims in itertools.product(
            args.num_kv_heads, args.gqa_ratios, args.context_lens, args.batch_kinds
        )
        if query_lens(args, dims[-1], num_tokens)
    ]
    # A batch whose KV cache cannot fit is not one this GPU would run.
    budget = args.max_kv_gib * 2**30
    too_big = [
        s
        for s in shapes
        if kv_cache_bytes(
            args,
            head_size,
            kv_cache_dtype,
            block_size,
            s,
            query_lens(args, s.kind, num_tokens),
        )
        > budget
    ]
    shapes = [s for s in shapes if s not in too_big]
    if not shapes:
        return None
    ratios = sorted(args.gqa_ratios)
    heavy = (max(args.num_kv_heads), ratios[len(ratios) // 2], max(args.context_lens))
    light = (min(args.num_kv_heads), ratios[0], min(args.context_lens))
    probes = [
        Shape(*heavy, "uniform"),
        Shape(*light, "uniform"),
        Shape(*heavy, "mixed"),
    ]
    probes = list(dict.fromkeys(p for p in probes if p in shapes)) or shapes[:1]

    def inputs_for(shape: Shape) -> tuple[dict[str, Any], list[int]]:
        q_lens = query_lens(args, shape.kind, num_tokens)
        inputs = make_inputs(
            args, head_size, kv_cache_dtype, block_size, shape, q_lens, fp8_q, use_td
        )
        return inputs, q_lens

    def accurate(run: Run, today: Run) -> bool:
        return run.error <= max(args.max_err_ratio * today.error, args.err_floor)

    # Stage 1: score every candidate by its worst speedup over today's launch on
    # a few probe shapes, from the most query rows to the fewest, so configs that
    # only win on large grids do not crowd out ones that are safe everywhere.
    candidates = [
        c
        for c in itertools.product(
            args.block_m, args.tile_sizes, args.num_warps, args.num_stages
        )
        if not (tile32 and c[1] < 32)
    ]
    scores: dict[Config, list[float]] = {c: [] for c in candidates}
    timed: set[Config] = set()
    for probe in probes:
        inputs, q_lens = inputs_for(probe)
        graph = capture(launch(inputs, None))
        today_us = bench_us(args, graph)
        graph.reset()
        today_out = inputs["out"].clone()
        rows = reference_rows(args, inputs, q_lens, probe.gqa_ratio)
        today = measure(inputs, None, rows, today_out)
        for config in [c for c in candidates if c in scores]:
            if not applicable(config, probe, q_lens, tile32, td_block):
                scores[config].append(1.0)
                continue
            try:
                if not accurate(measure(inputs, config, rows, today_out), today):
                    del scores[config]
                    continue
                graph = capture(launch(inputs, config))
                scores[config].append(today_us / bench_us(args, graph))
                timed.add(config)
                graph.reset()
            except Exception as e:
                del scores[config]
                # Triton raises OutOfResources when a launch needs too much smem.
                if "OutOfResources" not in type(e).__name__:
                    print(f"    {config}: {type(e).__name__}: {e}")
        del inputs, today_out, rows
    # A candidate no probe could run would score as today's launch everywhere.
    ranked = sorted(
        (c for c in scores if c in timed),
        key=lambda c: (min(scores[c]), statistics.geometric_mean(scores[c])),
    )[::-1]
    survivors = ranked[: args.top_k] if args.top_k > 0 else ranked
    baselines = [b for b in args.baseline if b not in survivors]

    # Stage 2: today's launch, the survivors and the baselines on every shape,
    # timed interleaved over several rounds.
    results: dict[Config, dict[Shape, Run | None]] = {
        c: {} for c in survivors + baselines
    }
    default: dict[Shape, Run] = {}
    for shape in shapes:
        inputs, q_lens = inputs_for(shape)
        graphs: dict[Config | None, Any] = {None: capture(launch(inputs, None))}
        today_out = inputs["out"].clone()
        rows = reference_rows(args, inputs, q_lens, shape.gqa_ratio)
        runs: dict[Config | None, Run] = {None: measure(inputs, None, rows, today_out)}
        for config in results:
            results[config][shape] = None
            if not applicable(config, shape, q_lens, tile32, td_block):
                continue
            try:
                runs[config] = measure(inputs, config, rows, today_out)
                graphs[config] = capture(launch(inputs, config))
            except Exception as e:
                print(f"    {config} on {shape}: {type(e).__name__}: {e}")
                runs[config] = Run(math.inf, False, [math.inf])
            results[config][shape] = runs[config]
        order = list(graphs.items())
        for r in range(args.rounds):
            for config, graph in order[r % len(order) :] + order[: r % len(order)]:
                runs[config].times_us.append(bench_us(args, graph))
        for graph in graphs.values():
            graph.reset()
        default[shape] = runs[None]
        del inputs, today_out, rows, graphs

    def worst_shape(config: Config) -> Shape | None:
        """The shape where `config` is slowest relative to today's launch."""
        timed = [(s, r) for s, r in results[config].items() if r is not None]
        if not timed:
            return None
        return min(timed, key=lambda sr: default[sr[0]].us / sr[1].us)[0]

    def worst_spread(config: Config) -> float:
        """Round-to-round spread on `worst_shape`, the measurement the candidate's
        qualification rests on."""
        s = worst_shape(config)
        r = None if s is None else results[config][s]
        if s is None or r is None:
            return 0.0
        return max(r.spread, default[s].spread)

    def summary(config: Config) -> tuple[float, float, float, bool, bool, float]:
        """Min and geomean speedup, max error, accurate on every shape,
        bit-identical, max spread."""
        runs = results[config]
        speedups = [1.0 if r is None else default[s].us / r.us for s, r in runs.items()]
        timed = [(s, r) for s, r in runs.items() if r is not None]
        return (
            min(speedups),
            statistics.geometric_mean(speedups) if min(speedups) > 0 else 0.0,
            max((r.error for _, r in timed), default=0.0),
            all(accurate(r, default[s]) for s, r in timed),
            all(r.bit_identical for _, r in timed),
            max((max(r.spread, default[s].spread) for s, r in timed), default=0.0),
        )

    passing = [
        c
        for c in results
        if summary(c)[0] >= args.min_speedup
        and summary(c)[3]
        and worst_spread(c) <= args.max_spread
    ]
    best = max(passing, key=lambda c: summary(c)[1], default=None)
    if best is not None and summary(best)[1] < args.min_gain:
        best = None

    def name(config: Config) -> str:
        return ", ".join(map(str, config))

    lines = [
        (
            f"\n### head {head_size}, kv {kv_cache_dtype}, block {block_size}, "
            f"{num_tokens} query tokens\n"
        ),
        (
            f"Skipped, KV cache over {args.max_kv_gib:g} GiB: "
            f"{', '.join(map(str, too_big)) or 'none'}.\n"
        ),
        (
            f"Today's launch: max error vs fp32 "
            f"{max(r.error for r in default.values()):.1e}.\n"
        ),
        (
            "| BLOCK_M, TILE_SIZE, warps, stages | min speedup | geomean | "
            "max error | accurate | bit-identical | max spread | worst shape | "
            "worst-shape spread | |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for config in results:
        lo, gm, err, ok, same, spread = summary(config)
        tag = "baseline" if config in baselines else ""
        if config == best:
            tag = "**chosen**"
        lines.append(
            f"| {name(config)} | ×{lo:.2f} | ×{gm:.2f} | {err:.1e} | "
            f"{'yes' if ok else 'no'} | {'yes' if same else 'no'} | {spread:.1%} | "
            f"{worst_shape(config) or 'n/a'} | {worst_spread(config):.1%} | {tag} |"
        )
    shown = [c for c in [best, *baselines] if c is not None]
    header = "".join(f" {name(c)} (µs) |" for c in shown)
    lines += [f"\n| shape | today (µs) |{header}", "|---|---|" + "---|" * len(shown)]
    for shape in shapes:
        cells = "".join(
            " n/a |" if (r := results[c][shape]) is None else f" {r.us:.1f} |"
            for c in shown
        )
        lines.append(f"| {shape} | {default[shape].us:.1f} |{cells}")
    print("\n".join(lines), flush=True)
    report.extend(lines)
    return best


def save_configs(
    args: argparse.Namespace,
    head_size_padded: int,
    kv_cache_dtype: str,
    settings: dict[str, Any],
    winners: dict[tuple[int, int], Config | None],
) -> str:
    """Write every swept bucket: its winner, or no entry if none qualified. An
    existing file is kept only if it was tuned with the same Triton and settings."""
    os.makedirs(args.save_dir, exist_ok=True)
    path = os.path.join(
        args.save_dir, config_file_name(head_size_padded, kv_cache_dtype)
    )
    data: dict[str, Any] = {
        "triton_version": triton.__version__,
        "settings": settings,
        "block_size": {},
    }
    if os.path.exists(path):
        with open(path) as f:
            existing = json.load(f)
        if {k: existing.get(k) for k in ("triton_version", "settings")} == {
            "triton_version": data["triton_version"],
            "settings": settings,
        }:
            data = existing
        else:
            print(f"Replacing {path}: tuned with a different Triton or settings")
    for (block_size, num_tokens), config in winners.items():
        bucket = data["block_size"].setdefault(str(block_size), {})
        if config is None:
            bucket.pop(str(num_tokens), None)
        else:
            bucket[str(num_tokens)] = dict(
                zip(("BLOCK_M", "TILE_SIZE", "num_warps", "num_stages"), config)
            )
    data["block_size"] = {k: v for k, v in data["block_size"].items() if v}
    with open(path, "w") as f:
        json.dump(data, f, indent=4, sort_keys=True)
        f.write("\n")
    return path


def parse_config(value: str) -> Config:
    parts = tuple(int(x) for x in value.split(","))
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("expected BLOCK_M,TILE_SIZE,warps,stages")
    return parts  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--head-sizes", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument(
        "--kv-cache-dtypes",
        nargs="+",
        default=["auto", "fp8"],
        choices=["auto", "fp8", *_PER_TOKEN_HEAD],
    )
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[16, 512])
    parser.add_argument(
        "--num-tokens",
        type=int,
        nargs="+",
        default=[64, 128, 256, 512, 1024, 2048, 4096, 8192],
        help="Total query tokens per batch; each value is one lookup key.",
    )
    parser.add_argument(
        "--num-kv-heads",
        type=int,
        nargs="+",
        default=[1, 2, 8],
        help="KV heads per rank (e.g. 8 at TP=1, 1 at TP=8).",
    )
    parser.add_argument("--gqa-ratios", type=int, nargs="+", default=[1, 4, 6, 8, 16])
    parser.add_argument(
        "--context-lens",
        type=int,
        nargs="+",
        default=[0, 4096, 16384],
        help="Cached-prefix tokens per sequence.",
    )
    parser.add_argument(
        "--batch-kinds",
        nargs="+",
        default=["uniform", "mixed", "verify"],
        choices=["uniform", "mixed", "verify"],
        help="uniform: --uniform-seqs sequences; mixed: one chunk plus "
        "--mixed-decodes decodes; verify: sequences of --verify-len tokens, as in "
        "spec-decode verification above MAX_3D_QUERY_LEN.",
    )
    parser.add_argument(
        "--verify-len",
        type=int,
        default=9,
        help="Query tokens per sequence in a verify batch (> MAX_3D_QUERY_LEN).",
    )
    parser.add_argument(
        "--uniform-seqs",
        type=int,
        default=1,
        help="Sequences sharing the query tokens in a uniform batch.",
    )
    parser.add_argument(
        "--mixed-decodes",
        type=int,
        default=31,
        help="Single-token decodes next to the chunk in a mixed batch.",
    )
    parser.add_argument(
        "--sliding-window",
        type=int,
        default=0,
        help="For exploring sliding-window layers; cannot be saved.",
    )
    parser.add_argument("--kv-layout", default="nhd", choices=["nhd", "hnd"])
    parser.add_argument("--block-m", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--tile-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--num-warps", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--num-stages", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--top-k",
        type=int,
        default=6,
        help="Candidates timed on every shape after the probe ranking; 0 for all.",
    )
    parser.add_argument(
        "--baseline",
        type=parse_config,
        action="append",
        default=[],
        help="Extra launch BLOCK_M,TILE_SIZE,warps,stages to time on every shape; "
        "it can be chosen like the ranked candidates (repeatable).",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--min-speedup",
        type=float,
        default=0.98,
        help="Per-shape floor on speedup over today's launch.",
    )
    parser.add_argument(
        "--max-spread",
        type=float,
        default=0.02,
        help="Largest round-to-round spread allowed on the winner's worst shape; "
        "a noisier bucket gets no entry. Lock GPU clocks if buckets fail this.",
    )
    parser.add_argument("--min-gain", type=float, default=1.03)
    parser.add_argument(
        "--ref-rows",
        type=int,
        default=128,
        help="Output rows per shape checked against an fp32 reference.",
    )
    parser.add_argument(
        "--max-err-ratio",
        type=float,
        default=1.5,
        help="A candidate's error vs fp32 may be at most this times today's...",
    )
    parser.add_argument(
        "--err-floor", type=float, default=1e-2, help="...or at most this."
    )
    parser.add_argument("--warmup-ms", type=int, default=25)
    parser.add_argument("--rep-ms", type=int, default=50)
    parser.add_argument(
        "--max-kv-gib",
        type=float,
        help="Skip shapes whose KV cache exceeds this many GiB "
        "(default: 40%% of device memory).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-configs", action="store_true")
    parser.add_argument("--save-dir", default=_CONFIGS_DIR)
    parser.add_argument("--results-file", help="Write the Markdown report here.")
    args = parser.parse_args()

    if args.max_kv_gib is None:
        total = current_platform.get_device_total_memory()
        args.max_kv_gib = round(0.4 * total / 2**30, 1)
    padded = [triton.next_power_of_2(h) for h in args.head_sizes]
    if len(set(padded)) != len(padded):
        parser.error("--head-sizes must not share a padded (power of 2) size")
    if args.save_configs and args.sliding_window:
        parser.error("--save-configs covers full attention only")
    if args.verify_len <= MAX_3D_QUERY_LEN:
        parser.error(f"--verify-len must exceed MAX_3D_QUERY_LEN={MAX_3D_QUERY_LEN}")
    # Same limits as TritonAttentionImpl on CUDA.
    if current_platform.is_cuda():
        if not current_platform.has_device_capability(89):
            dropped = [d for d in args.kv_cache_dtypes if d.startswith("fp8")]
            if dropped:
                print(f"Skipping {dropped}: fp8 KV caches need SM89+")
            args.kv_cache_dtypes = [d for d in args.kv_cache_dtypes if d not in dropped]
        if args.dtype == "bfloat16" and not current_platform.has_device_capability(80):
            parser.error("bfloat16 needs SM80+; use --dtype float16")
    if envs.VLLM_BATCH_INVARIANT:
        parser.error("VLLM_BATCH_INVARIANT=1 ignores prefill_launch")
    for flag in ("block_m", "tile_sizes"):
        if any(x & (x - 1) for x in getattr(args, flag)):
            parser.error(f"--{flag.replace('_', '-')} must be powers of 2")

    fp8_query, use_td = backend_launch_options()
    settings = {
        "torch_version": torch.__version__,
        "dtype": args.dtype,
        "kv_layout": args.kv_layout,
        "candidates": {
            "block_m": args.block_m,
            "tile_sizes": args.tile_sizes,
            "num_warps": args.num_warps,
            "num_stages": args.num_stages,
            "top_k": args.top_k,
        },
        "rounds": args.rounds,
        "max_spread": args.max_spread,
        "verify_len": args.verify_len,
        "max_kv_gib": args.max_kv_gib,
        "fp8_query": fp8_query,
        "use_td": use_td,
        "num_kv_heads": args.num_kv_heads,
        "gqa_ratios": args.gqa_ratios,
        "context_lens": args.context_lens,
        "batch_kinds": args.batch_kinds,
        "uniform_seqs": args.uniform_seqs,
        "mixed_decodes": args.mixed_decodes,
        "min_speedup": args.min_speedup,
        "min_gain": args.min_gain,
        "ref_rows": args.ref_rows,
        "max_err_ratio": args.max_err_ratio,
        "err_floor": args.err_floor,
    }
    device_name = get_device_name_as_file_name()
    report = [
        f"# Triton unified attention prefill launch: {device_name}\n",
        (
            f"Triton {triton.__version__}, torch {torch.__version__}, "
            f"sliding window {args.sliding_window or 'none'}, settings: "
            f"`{json.dumps(settings)}`"
        ),
    ]
    for head_size, kv_cache_dtype in itertools.product(
        args.head_sizes, args.kv_cache_dtypes
    ):
        winners: dict[tuple[int, int], Config | None] = {}
        for block_size, num_tokens in itertools.product(
            args.block_sizes, args.num_tokens
        ):
            winners[(block_size, num_tokens)] = tune_bucket(
                args, head_size, kv_cache_dtype, block_size, num_tokens, report
            )
        if args.save_configs:
            path = save_configs(
                args,
                triton.next_power_of_2(head_size),
                kv_cache_dtype,
                {**settings, "head_size": head_size},
                winners,
            )
            print(f"Saved {path}")
    if args.results_file:
        with open(args.results_file, "w") as f:
            f.write("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
