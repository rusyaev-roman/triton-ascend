# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""PBarrier: a counting barrier in Global Memory.

``block_set_flag``/``block_wait_flag`` ride the hardware event counters, which
require the producing and consuming core types to differ. A pbarrier instead
synchronizes an arbitrary subset of cores with an arbitrary other subset --
including when both subsets are the same core type. That case is why it exists
and is not expressible any other way today.

Conventions these tests rely on:

* The host zero-initializes the counter buffer. A counter that starts nonzero
  releases its waiters early.
* All participating blocks must be co-resident. A spinning consumer occupies
  its core, so producers not yet scheduled never will be. The grids below stay
  at or below the physical core count.
* The barrier array is built with
  ``tla.view(..., strides=(PBARRIER_STRIDE,))`` so the one-counter-per-cache-
  line layout is visible in the kernel. Packing counters closer makes
  neighbouring cores' cache-line writebacks discard each other's updates.
* Results travel through UB and ``store_ub_to_gm``. A ``store_scalar`` straight
  to global memory is *not* host-visible here: measured 3-4 of 20 writes
  landing, with or without a pipe barrier, and with no pbarrier in the kernel
  at all. That is a property of the scalar store path, not of this primitive,
  but it means a test that used it would silently check nothing.
"""
import pytest

import triton.language as tl
import triton.language.extra.tla as tla

from utils.tla_test_utils import compile_offline, lower_offline

# Kernels may only read constexpr globals; the host needs a plain int.
STRIDE = tl.constexpr(tla.sync.PBARRIER_STRIDE)
STRIDE_PY = tla.sync.PBARRIER_STRIDE

MAGIC = tl.constexpr(7777)

NUM_PRODUCERS = 20
NUM_CONSUMERS = 8
GRID = NUM_PRODUCERS + NUM_CONSUMERS


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@tla.jit
def pbarrier_static(bar_ptr, payload_ptr, out_ptr, P: tl.constexpr):
    """Compile-time threshold, and the ordering the barrier is there to give.

    Each producer publishes a value only it could have written, then arrives. A
    consumer released by the barrier reads all of them back and counts
    mismatches: zero means every producer's write was visible by the time the
    barrier opened.
    """
    with tla.scope.vector():
        buf = tla.alloc((1, ), tl.int32, space="ub")
        bars = tla.view(bar_ptr, (1, ), strides=(STRIDE, ), offsets=(0, ))
        pid = tla.program_id(0)
        if pid < P:
            tla.store_scalar(buf, MAGIC + pid)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(payload_ptr, (1, ), strides=(1, ), offsets=(pid, )))
            tla.sync.pbarrier_arrive(bars, 0)
        else:
            tla.sync.pbarrier_wait(bars, 0, P)
            bad = 0
            for p in range(P):
                tla.load_gm_to_ub(tla.view(payload_ptr, (1, ), strides=(1, ), offsets=(p, )), buf)
                tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 1)
                tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 1)
                if tla.load_scalar(buf) != MAGIC + p:
                    bad += 1
            tla.store_scalar(buf, bad)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(out_ptr, (1, ), strides=(1, ), offsets=(pid, )))


@tla.jit
def pbarrier_dynamic(bar_ptr, expected_ptr, out_ptr, P: tl.constexpr):
    """Threshold read from global memory at run time.

    This is the MoE shape: the arrival count per expert is only known once
    routing has run, so it cannot be a compile-time constant.
    """
    with tla.scope.vector():
        buf = tla.alloc((1, ), tl.int32, space="ub")
        bars = tla.view(bar_ptr, (1, ), strides=(STRIDE, ), offsets=(0, ))
        pid = tla.program_id(0)
        if pid < P:
            tla.sync.pbarrier_arrive(bars, 0)
        else:
            tla.load_gm_to_ub(tla.view(expected_ptr, (1, ), strides=(1, ), offsets=(0, )), buf)
            tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 1)
            tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 1)
            need = tla.load_scalar(buf)
            tla.sync.pbarrier_wait(bars, 0, need)
            tla.store_scalar(buf, 1)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(out_ptr, (1, ), strides=(1, ), offsets=(pid, )))


@tla.jit
def pbarrier_array(bar_ptr, out_ptr, NPROD: tl.constexpr, NEXP: tl.constexpr, PER_EXP: tl.constexpr):
    """One barrier per expert.

    Exercises the stride: each consumer waits on its own expert and must not be
    released by a neighbouring counter.
    """
    with tla.scope.vector():
        buf = tla.alloc((1, ), tl.int32, space="ub")
        bars = tla.view(bar_ptr, (NEXP, ), strides=(STRIDE, ), offsets=(0, ))
        pid = tla.program_id(0)
        if pid < NPROD:
            tla.sync.pbarrier_arrive(bars, pid % NEXP)
        else:
            e = (pid - NPROD) % NEXP
            tla.sync.pbarrier_wait(bars, e, PER_EXP)
            tla.store_scalar(buf, e + 1)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(out_ptr, (1, ), strides=(1, ), offsets=(pid, )))


@tla.jit
def pbarrier_monotonic(bar_ptr, out_ptr, P: tl.constexpr, K: tl.constexpr):
    """Reuse one barrier across K iterations with rising thresholds.

    The counter is never reset: at iteration k the waiters expect
    ``(k + 1) * P``. One barrier covers the whole loop instead of an array
    indexed by iteration, there is no question of who resets it, and iterations
    may overlap because the counter only grows.
    """
    with tla.scope.vector():
        buf = tla.alloc((1, ), tl.int32, space="ub")
        bars = tla.view(bar_ptr, (1, ), strides=(STRIDE, ), offsets=(0, ))
        pid = tla.program_id(0)
        if pid < P:
            for _ in range(K):
                tla.sync.pbarrier_arrive(bars, 0)
        else:
            seen = 0
            for k in range(K):
                tla.sync.pbarrier_wait(bars, 0, (k + 1) * P)
                seen += 1
            tla.store_scalar(buf, seen)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(out_ptr, (1, ), strides=(1, ), offsets=(pid, )))


@tla.jit
def pbarrier_steal(bar_ptr, out_ptr, NPROD: tl.constexpr, NEXP: tl.constexpr, PER_EXP: tl.constexpr,
                   ROUNDS: tl.constexpr):
    """try_wait: do not block on a barrier that is not ready yet.

    A blocking wait pins the core to one expert. Probing lets the consumer move
    on and come back, which is what a dynamic MoE schedule needs.
    """
    with tla.scope.vector():
        buf = tla.alloc((1, ), tl.int32, space="ub")
        bars = tla.view(bar_ptr, (NEXP, ), strides=(STRIDE, ), offsets=(0, ))
        pid = tla.program_id(0)
        if pid < NPROD:
            tla.sync.pbarrier_arrive(bars, pid % NEXP)
        else:
            done = 0
            for e in range(NEXP):
                got = 0
                for _ in range(ROUNDS):
                    if got == 0:
                        if tla.sync.pbarrier_try_wait(bars, e, PER_EXP):
                            got = 1
                done += got
            tla.store_scalar(buf, done)
            tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(buf, tla.view(out_ptr, (1, ), strides=(1, ), offsets=(pid, )))


@tla.jit
def pbarrier_cube_on_cube(bar_ptr, out_ptr, P: tl.constexpr):
    """Cube producers releasing cube consumers.

    The motivating case, and the one the hardware event counters provably
    cannot express: sync_block_set/wait require the sender and receiver core
    types to differ.
    """
    with tla.scope.cube():
        bars = tla.view(bar_ptr, (1, ), strides=(STRIDE, ), offsets=(0, ))
        pid = tla.program_id(0)
        if pid < P:
            tla.sync.pbarrier_arrive(bars, 0)
        else:
            tla.sync.pbarrier_wait(bars, 0, P)


# ---------------------------------------------------------------------------
# Stage `ir`: IR shape and frontend rejections; no device needed
# ---------------------------------------------------------------------------
def _lowered(fn, signature, constexprs):
    module, ctx = compile_offline(fn, signature, constexprs)
    return str(lower_offline(module, ctx))


def test_ir(output_dir=None):
    static = _lowered(pbarrier_static, {
        "bar_ptr": "*i32",
        "payload_ptr": "*i32",
        "out_ptr": "*i32",
    }, {"P": NUM_PRODUCERS})
    assert "hivm.hir.pbarrier_arrive" in static
    # A compile-time threshold folds into the op as an attribute.
    assert f"threshold = {NUM_PRODUCERS}" in static
    # The stride must survive into the IR: it is what the verifier checks.
    assert f"strided<[{STRIDE_PY}]" in static

    dynamic = _lowered(pbarrier_dynamic, {
        "bar_ptr": "*i32",
        "expected_ptr": "*i32",
        "out_ptr": "*i32",
    }, {"P": NUM_PRODUCERS})
    # A runtime threshold stays an operand instead of becoming an attribute.
    assert "threshold = %" in dynamic

    probe = _lowered(pbarrier_steal, {
        "bar_ptr": "*i32",
        "out_ptr": "*i32",
    }, {"NPROD": 16, "NEXP": 4, "PER_EXP": 4, "ROUNDS": 8})
    assert "hivm.hir.pbarrier_try_wait" in probe
    assert "-> i1" in probe

    # An i64 counter is refused up front. Not a style rule: the i64 check in
    # HIVMDecomposeOp runs before the atomic-kind check, so a 64-bit atomic is
    # decomposed into a lock-protected critical section even for ADD, which
    # would put a mutex on the critical path of a single increment.
    with pytest.raises(Exception, match="i32"):
        _lowered(pbarrier_dynamic, {
            "bar_ptr": "*i64",
            "expected_ptr": "*i32",
            "out_ptr": "*i32",
        }, {"P": NUM_PRODUCERS})

    @tla.jit
    def zero_threshold(bar_ptr):
        with tla.scope.vector():
            bars = tla.view(bar_ptr, (1, ), strides=(STRIDE, ), offsets=(0, ))
            tla.sync.pbarrier_wait(bars, 0, 0)

    # A threshold of zero would release every waiter immediately.
    with pytest.raises(Exception, match="positive"):
        _lowered(zero_threshold, {"bar_ptr": "*i32"}, {})


# ---------------------------------------------------------------------------
# Stage `run`: execute on the NPU
# ---------------------------------------------------------------------------
def _barriers(n):
    """Counter array, zeroed: the host's side of the contract."""
    import torch
    return torch.zeros(n * STRIDE_PY, dtype=torch.int32, device="npu")


def _run_static_threshold():
    import torch
    bar = _barriers(1)
    payload = torch.zeros(GRID, dtype=torch.int32, device="npu")
    out = torch.full((GRID, ), -1, dtype=torch.int32, device="npu")

    pbarrier_static[(GRID, )](bar, payload, out, P=NUM_PRODUCERS)
    torch.npu.synchronize()

    assert bar[0].item() == NUM_PRODUCERS
    assert payload.cpu().tolist()[:NUM_PRODUCERS] == [7777 + i for i in range(NUM_PRODUCERS)]
    # Zero mismatches per consumer: everything published before the arrivals
    # was visible once the barrier opened.
    assert out.cpu().tolist()[NUM_PRODUCERS:] == [0] * NUM_CONSUMERS


def _run_dynamic_threshold(nprod):
    import torch
    bar = _barriers(1)
    expected = torch.tensor([nprod], dtype=torch.int32, device="npu")
    out = torch.zeros(GRID, dtype=torch.int32, device="npu")

    pbarrier_dynamic[(GRID, )](bar, expected, out, P=nprod)
    torch.npu.synchronize()

    assert bar[0].item() == nprod
    assert out.cpu().tolist()[nprod:] == [1] * (GRID - nprod)


def _run_barrier_array():
    import torch
    nexp, per_exp = 4, 4
    nprod = nexp * per_exp
    grid = nprod + nexp

    bar = _barriers(nexp)
    out = torch.zeros(grid, dtype=torch.int32, device="npu")

    pbarrier_array[(grid, )](bar, out, NPROD=nprod, NEXP=nexp, PER_EXP=per_exp)
    torch.npu.synchronize()

    host = bar.cpu().tolist()
    assert [host[e * STRIDE_PY] for e in range(nexp)] == [per_exp] * nexp
    # The rest of each cache line stays untouched: no cross-barrier bleed.
    filler = [v for e in range(nexp) for v in host[e * STRIDE_PY + 1:(e + 1) * STRIDE_PY]]
    assert not any(filler)
    assert out.cpu().tolist()[nprod:] == [e + 1 for e in range(nexp)]


def _run_monotonic_reuse():
    import torch
    iters = 4
    bar = _barriers(1)
    out = torch.zeros(GRID, dtype=torch.int32, device="npu")

    pbarrier_monotonic[(GRID, )](bar, out, P=NUM_PRODUCERS, K=iters)
    torch.npu.synchronize()

    assert bar[0].item() == NUM_PRODUCERS * iters
    assert out.cpu().tolist()[NUM_PRODUCERS:] == [iters] * NUM_CONSUMERS


def _run_try_wait():
    import torch
    nexp, per_exp = 4, 4
    nprod = nexp * per_exp
    grid = nprod + NUM_CONSUMERS

    bar = _barriers(nexp)
    out = torch.zeros(grid, dtype=torch.int32, device="npu")

    pbarrier_steal[(grid, )](bar, out, NPROD=nprod, NEXP=nexp, PER_EXP=per_exp, ROUNDS=4096)
    torch.npu.synchronize()

    host = bar.cpu().tolist()
    assert [host[e * STRIDE_PY] for e in range(nexp)] == [per_exp] * nexp
    # Each consumer eventually saw every expert ready.
    assert out.cpu().tolist()[nprod:] == [nexp] * NUM_CONSUMERS


def _run_cube_on_cube():
    import torch
    bar = _barriers(1)
    out = torch.zeros(GRID, dtype=torch.int32, device="npu")

    pbarrier_cube_on_cube[(GRID, )](bar, out, P=NUM_PRODUCERS)
    torch.npu.synchronize()

    # The counter is the observable: cube cores released cube cores, and the
    # kernel completed rather than deadlocking.
    assert bar[0].item() == NUM_PRODUCERS


def test_run():
    _run_static_threshold()
    for nprod in (20, 8, 1):
        _run_dynamic_threshold(nprod)
    _run_barrier_array()
    _run_monotonic_reuse()
    _run_try_wait()
    _run_cube_on_cube()
