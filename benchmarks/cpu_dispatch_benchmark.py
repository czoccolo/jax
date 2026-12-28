# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Benchmark for single-device CPU per-call dispatch and host transfer overhead.

Measures the fixed per-call overhead of `jax.device_put`, `jnp.asarray`,
`jnp.array`, `jax.jit`, and AOT `.lower().compile()` executables on CPU
relative to Python and NumPy controls, alongside small- and medium-array CPU
kernel workloads.

Usage:
  python benchmarks/cpu_dispatch_benchmark.py
  python benchmarks/cpu_dispatch_benchmark.py --dtype float32
  python benchmarks/cpu_dispatch_benchmark.py --json /tmp/cpu_bench.json
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import ExitStack
import json
import os
import platform
import statistics
import time
from typing import Any

import jax
from jax._src import config
from jax._src import core
from jax._src import sharding_impls
from jax._src import util
from jax._src.lib import xla_client as xc
import jax.numpy as jnp
import numpy as np


def _cpu_model_name() -> str:
  try:
    with open("/proc/cpuinfo", encoding="utf-8") as f:
      for line in f:
        if line.startswith("model name"):
          return line.split(":", 1)[1].strip()
  except OSError:
    pass
  return platform.processor() or platform.machine()


def _make_64b_aligned(src: np.ndarray) -> np.ndarray:
  """Returns a 64-byte-aligned C-contiguous view containing a copy of `src`."""
  dt = src.dtype
  n_elems = src.size
  pad = max(1, 64 // dt.itemsize) + 8
  raw = np.empty(n_elems + pad, dtype=dt)
  ptr = raw.__array_interface__["data"][0]
  offset = ((64 - (ptr % 64)) % 64) // dt.itemsize
  aligned = raw[offset : offset + n_elems].reshape(src.shape)
  aligned[...] = src
  return aligned


def _make_unaligned(src: np.ndarray) -> np.ndarray:
  """Returns a C-contiguous array guaranteed not to be 64-byte-aligned."""
  dt = src.dtype
  n_elems = src.size
  raw = np.empty(n_elems + 8, dtype=dt)
  ptr = raw.__array_interface__["data"][0]
  shift = 1 if (ptr % 64 == 0) else 0
  unaligned = raw[shift : shift + n_elems].reshape(src.shape)
  if unaligned.__array_interface__["data"][0] % 64 == 0:
    unaligned = raw[2 : 2 + n_elems].reshape(src.shape)
  unaligned[...] = src
  return unaligned


def _drain_result(val: Any) -> None:
  """Blocks on any in-flight JAX arrays without failing on NumPy/Python outs."""
  block = getattr(val, "block_until_ready", None)
  if callable(block):
    block()
  elif isinstance(val, (dict, list, tuple)):
    jax.block_until_ready(val)


def _bench_stats(
    fn: Callable[[], Any],
    *,
    iters: int = 1000,
    warmup: int = 200,
    repeats: int = 11,
) -> tuple[float, float, float]:
  """Returns (median, iqr, min) per-call latency in microseconds."""
  last: Any = None
  for _ in range(warmup):
    last = fn()
  _drain_result(last)

  samples: list[float] = []
  for _ in range(repeats):
    t0 = time.perf_counter_ns()
    for _ in range(iters):
      last = fn()
    t1 = time.perf_counter_ns()
    _drain_result(last)
    samples.append((t1 - t0) / iters / 1e3)
  samples.sort()
  med = statistics.median(samples)
  q1 = samples[len(samples) // 4]
  q3 = samples[(3 * len(samples)) // 4]
  return med, q3 - q1, samples[0]


def _bench_us(
    fn: Callable[[], Any],
    *,
    iters: int = 1000,
    warmup: int = 200,
    repeats: int = 11,
) -> float:
  """Returns median per-call latency in microseconds across `repeats` batches."""
  return _bench_stats(fn, iters=iters, warmup=warmup, repeats=repeats)[0]


def _get_direct_numpy_callable(obj: Any) -> Callable[..., Any] | None:
  """Probes optional experimental direct-NumPy entrypoint added in later PRs."""
  for attr in ("call_numpy", "_call_numpy"):
    fn = getattr(obj, attr, None)
    if callable(fn):
      return fn
  return None


def run_benchmarks(
    *,
    dtype_name: str = "float64",
    include_large: bool = True,
    repeats: int = 11,
    micro_only: bool = False,
    breakdown: bool = False,
) -> dict[str, Any]:
  use_x64 = dtype_name == "float64"
  np_dtype = np.dtype(np.float64 if use_x64 else np.float32)

  with ExitStack() as stack:
    stack.enter_context(jax.enable_x64(use_x64))
    cpu_dev = jax.devices("cpu")[0]
    if jax.default_backend() != "cpu":
      stack.enter_context(jax.default_device(cpu_dev))

    rng = np.random.default_rng(42)
    base_1024 = rng.standard_normal(1024).astype(np_dtype)
    arr_unaligned = _make_unaligned(base_1024)
    arr_aligned = _make_64b_aligned(base_1024)
    arr_big = _make_64b_aligned(rng.standard_normal(2048).astype(np_dtype))
    arr_strided = arr_big[::2]
    assert not arr_strided.flags.c_contiguous
    arr_64 = _make_64b_aligned(rng.standard_normal(64).astype(np_dtype))
    distinct_arrs = [
        _make_64b_aligned(rng.standard_normal(1024).astype(np_dtype))
        for _ in range(512)
    ]

    ja = jax.device_put(arr_aligned)
    ja_committed = jax.device_put(arr_aligned, device=cpu_dev)

    tree_np = {
        "a": arr_aligned,
        "b": _make_64b_aligned(rng.standard_normal(1024).astype(np_dtype)),
        "c": _make_64b_aligned(rng.standard_normal(1024).astype(np_dtype)),
    }
    tree_ja = jax.device_put(tree_np)

    # 8-leaf PyTree matching issue #16905 (batch_context of 8 arrays).
    tree8_np = {
        f"k{i}": _make_64b_aligned(rng.standard_normal(1024).astype(np_dtype))
        for i in range(8)
    }
    tree8_ja = jax.device_put(tree8_np)
    tree8_ja_committed = jax.device_put(tree8_np, device=cpu_dev)

    # Direct C++ batched_device_put controls isolating Python api.device_put.
    aval_1024 = core.ShapedArray((1024,), np_dtype)
    sds_cpu0 = sharding_impls.make_single_device_sharding(cpu_dev)
    dev_list_cpu0 = [cpu_dev]
    cpp_bdp = xc._xla.batched_device_put
    cpp_sdp = getattr(xc._xla, "single_device_put", None)

    py_noop: Callable[[Any, Any, Any], Any] = lambda a, b, c: a
    jit_noop = jax.jit(lambda x: x)
    jit_add1 = jax.jit(lambda x: x + np_dtype.type(1.0))
    jit_tree = jax.jit(lambda t: {"a": t["a"], "b": t["b"], "c": t["c"]})
    closed_bias = jax.device_put(
        _make_64b_aligned(np.ones(1024, dtype=np_dtype))
    )
    jit_with_const = jax.jit(lambda x: x + closed_bias)

    jit_noop(1.0).block_until_ready()
    jit_noop(arr_unaligned).block_until_ready()
    jit_noop(arr_aligned).block_until_ready()
    jit_noop(arr_strided).block_until_ready()
    jit_noop(ja).block_until_ready()
    jit_add1(ja).block_until_ready()
    jax.block_until_ready(jit_tree(tree_ja))

    compiled_noop = jit_noop.lower(arr_aligned).compile()
    compiled_noop(arr_unaligned).block_until_ready()
    compiled_noop(arr_aligned).block_until_ready()
    compiled_noop(ja).block_until_ready()

    compiled_const = jit_with_const.lower(ja).compile()
    compiled_const(ja).block_until_ready()

    compiled_tree = jit_tree.lower(tree_ja).compile()
    jax.block_until_ready(compiled_tree(tree_ja))

    idx = 0

    def put_distinct() -> Any:
      nonlocal idx
      out = jax.device_put(distinct_arrs[idx & 511])
      idx += 1
      return out

    elem_tag = "f64" if use_x64 else "f32"
    micro_specs: list[tuple[str, str, Callable[[], Any], int]] = [
        (
            "python_noop_3args",
            "Plain Python call (3 args)",
            lambda: py_noop(1, 2, 3),
            10000,
        ),
        (
            "numpy_asarray",
            "`np.asarray(np_arr)` (control)",
            lambda: np.asarray(arr_aligned),
            10000,
        ),
        (
            "numpy_copy_1024",
            f"`np_arr.copy()` (1024 {elem_tag} memcpy control)",
            arr_aligned.copy,
            5000,
        ),
        (
            "host_readback_cached",
            "`np.asarray(jax.Array)` (cached host buffer)",
            lambda: np.asarray(ja),
            5000,
        ),
        (
            "host_readback_fresh",
            "`np.asarray(jit_add1(jax.Array))` (fresh output)",
            lambda: np.asarray(jit_add1(ja)),
            1000,
        ),
        (
            "device_get_fresh",
            "`jax.device_get(jit_add1(jax.Array))`",
            lambda: jax.device_get(jit_add1(ja)),
            1000,
        ),
        (
            "cpp_batched_device_put_copy",
            "C++ `_xla.batched_device_put` direct (`force_copy=True`)",
            lambda: cpp_bdp(
                aval_1024, sds_cpu0, [arr_aligned], dev_list_cpu0, False, True
            ),
            2000,
        ),
        (
            "cpp_batched_device_put_zerocopy",
            "C++ `_xla.batched_device_put` direct (`force_copy=False`)",
            lambda: cpp_bdp(
                aval_1024, sds_cpu0, [arr_aligned], dev_list_cpu0, False, False
            ),
            2000,
        ),
        (
            "device_put_jax_array",
            "`jax.device_put(jax.Array)` (uncommitted, `device=None`)",
            lambda: jax.device_put(ja),
            2000,
        ),
        (
            "device_put_jax_array_uncomm_to_dev",
            "`jax.device_put(uncommitted_ja, device=cpu0)`",
            lambda: jax.device_put(ja, device=cpu_dev),
            1000,
        ),
        (
            "device_put_jax_array_comm_to_dev",
            "`jax.device_put(committed_ja, device=cpu0)`",
            lambda: jax.device_put(ja_committed, device=cpu_dev),
            2000,
        ),
        (
            "device_put_np_unaligned",
            "`jax.device_put(np_unaligned)` (copies for 64B align)",
            lambda: jax.device_put(arr_unaligned),
            1000,
        ),
        (
            "device_put_np_aligned",
            "`jax.device_put(np_aligned)` (default `may_alias=None`)",
            lambda: jax.device_put(arr_aligned),
            1000,
        ),
        (
            "device_put_np_aligned_may_alias_true",
            "`jax.device_put(np_aligned, may_alias=True)`",
            lambda: jax.device_put(arr_aligned, may_alias=True),
            1000,
        ),
        (
            "device_put_np_aligned_may_alias_false",
            "`jax.device_put(np_aligned, may_alias=False)`",
            lambda: jax.device_put(arr_aligned, may_alias=False),
            1000,
        ),
        (
            "device_put_np_aligned_explicit_dev",
            "`jax.device_put(np_aligned, device=cpu0)`",
            lambda: jax.device_put(arr_aligned, device=cpu_dev),
            1000,
        ),
        (
            "device_put_np_aligned_sharding",
            "`jax.device_put(np_aligned, SingleDeviceSharding)`",
            lambda: jax.device_put(arr_aligned, sds_cpu0),
            1000,
        ),
        (
            "device_put_np_distinct_aligned",
            "`jax.device_put(np_aligned)` (distinct buffer/call)",
            put_distinct,
            1000,
        ),
        (
            "device_put_np_strided",
            "`jax.device_put(np_strided)` (non-contiguous `[::2]`)",
            lambda: jax.device_put(arr_strided),
            1000,
        ),
        (
            "device_put_np_64",
            f"`jax.device_put(np_64)` (64 {elem_tag} elements)",
            lambda: jax.device_put(arr_64),
            1000,
        ),
        (
            "device_put_pytree_3leaf",
            "`jax.device_put(dict_3leaf)` (3 x 1024 PyTree)",
            lambda: jax.device_put(tree_np),
            500,
        ),
        (
            "jnp_asarray_jax_array",
            "`jnp.asarray(jax.Array)` (identity)",
            lambda: jnp.asarray(ja),
            2000,
        ),
        (
            "jnp_asarray_scalar",
            "`jnp.asarray(1.0)` (Python float scalar)",
            lambda: jnp.asarray(1.0),
            1000,
        ),
        (
            "jnp_asarray_np_unaligned",
            "`jnp.asarray(np_unaligned)` (`copy=None`)",
            lambda: jnp.asarray(arr_unaligned),
            1000,
        ),
        (
            "jnp_asarray_np_aligned",
            "`jnp.asarray(np_aligned)` (`copy=None`)",
            lambda: jnp.asarray(arr_aligned),
            1000,
        ),
        (
            "jnp_asarray_np_aligned_dtype",
            f"`jnp.asarray(np_aligned, dtype={dtype_name})`",
            lambda: jnp.asarray(arr_aligned, dtype=np_dtype),
            1000,
        ),
        (
            "jnp_array_np_aligned_copy_true",
            "`jnp.array(np_aligned, copy=True)` (default `copy=True`)",
            lambda: jnp.array(arr_aligned, copy=True),
            1000,
        ),
        (
            "jnp_array_np_aligned_copy_false",
            "`jnp.array(np_aligned, copy=False)`",
            lambda: jnp.array(arr_aligned, copy=False),
            1000,
        ),
        (
            "eager_neg_jax_array_block",
            "Eager `jnp.negative(jax.Array).block_until_ready()`",
            lambda: jnp.negative(ja).block_until_ready(),
            1000,
        ),
        (
            "jit_noop_scalar",
            "`jax.jit` no-op, Python float scalar (async)",
            lambda: jit_noop(1.0),
            1000,
        ),
        (
            "jit_noop_np_unaligned",
            "`jax.jit` no-op, `np_unaligned` (async)",
            lambda: jit_noop(arr_unaligned),
            1000,
        ),
        (
            "jit_noop_np_aligned",
            "`jax.jit` no-op, `np_aligned` (async)",
            lambda: jit_noop(arr_aligned),
            1000,
        ),
        (
            "jit_noop_jax_array",
            "`jax.jit` no-op, `jax.Array` (async)",
            lambda: jit_noop(ja),
            1000,
        ),
        (
            "jit_noop_np_unaligned_block",
            "`jax.jit` no-op + `block_until_ready()` (`np_unaligned`)",
            lambda: jit_noop(arr_unaligned).block_until_ready(),
            1000,
        ),
        (
            "jit_noop_np_aligned_block",
            "`jax.jit` no-op + `block_until_ready()` (`np_aligned`)",
            lambda: jit_noop(arr_aligned).block_until_ready(),
            1000,
        ),
        (
            "jit_noop_np_strided_block",
            "`jax.jit` no-op + `block_until_ready()` (`np_strided`)",
            lambda: jit_noop(arr_strided).block_until_ready(),
            1000,
        ),
        (
            "jit_noop_jax_array_block",
            "`jax.jit` no-op + `block_until_ready()` (`jax.Array`)",
            lambda: jit_noop(ja).block_until_ready(),
            1000,
        ),
        (
            "jit_pytree_3leaf_block",
            "`jax.jit` 3-leaf dict PyTree + `block_until_ready()`",
            lambda: jax.block_until_ready(jit_tree(tree_ja)),
            1000,
        ),
        (
            "aot_compiled_np_unaligned",
            "AOT `Compiled` no-op, `np_unaligned` (async)",
            lambda: compiled_noop(arr_unaligned),
            1000,
        ),
        (
            "aot_compiled_np_aligned",
            "AOT `Compiled` no-op, `np_aligned` (async)",
            lambda: compiled_noop(arr_aligned),
            1000,
        ),
        (
            "aot_compiled_jax_array",
            "AOT `Compiled` no-op, `jax.Array` (async)",
            lambda: compiled_noop(ja),
            1000,
        ),
        (
            "aot_compiled_np_unaligned_block",
            "AOT `Compiled` no-op + `block_until_ready()` (`np_unaligned`)",
            lambda: compiled_noop(arr_unaligned).block_until_ready(),
            1000,
        ),
        (
            "aot_compiled_np_aligned_block",
            "AOT `Compiled` no-op + `block_until_ready()` (`np_aligned`)",
            lambda: compiled_noop(arr_aligned).block_until_ready(),
            1000,
        ),
        (
            "aot_compiled_jax_array_block",
            "AOT `Compiled` no-op + `block_until_ready()` (`jax.Array`)",
            lambda: compiled_noop(ja).block_until_ready(),
            1000,
        ),
        (
            "aot_compiled_const_args_block",
            "AOT `Compiled` w/ closed-over `const_args` + block",
            lambda: compiled_const(ja).block_until_ready(),
            1000,
        ),
        (
            "aot_compiled_pytree_3leaf_block",
            "AOT `Compiled` 3-leaf dict PyTree + `block_until_ready()`",
            lambda: jax.block_until_ready(compiled_tree(tree_ja)),
            1000,
        ),
        (
            "device_put_pytree8_np_default",
            "`jax.device_put(pytree_8_np)` (#16905, device=None)",
            lambda: jax.device_put(tree8_np),
            500,
        ),
        (
            "device_put_pytree8_np_cpu0",
            "`jax.device_put(pytree_8_np, device=cpu0)` (#16905)",
            lambda: jax.device_put(tree8_np, device=cpu_dev),
            500,
        ),
        (
            "device_put_pytree8_ja_default",
            "`jax.device_put(pytree_8_ja)` (#16905, device=None)",
            lambda: jax.device_put(tree8_ja),
            1000,
        ),
        (
            "device_put_pytree8_ja_committed",
            "`jax.device_put(pytree_8_ja_comm, device=cpu0)` (#16905)",
            lambda: jax.device_put(tree8_ja_committed, device=cpu_dev),
            1000,
        ),
        (
            "device_put_pytree8_ja_uncommitted",
            "`jax.device_put(pytree_8_ja_uncomm, device=cpu0)` (#16905)",
            lambda: jax.device_put(tree8_ja, device=cpu_dev),
            1000,
        ),
        (
            "device_get_pytree8_ja",
            "`jax.device_get(pytree_8_ja)` (#16905)",
            lambda: jax.device_get(tree8_ja),
            1000,
        ),
    ]

    jit_cnp = _get_direct_numpy_callable(jit_noop)
    if jit_cnp is not None:
      jit_cnp_fn = jit_cnp
      jit_cnp_fn(arr_aligned)
      micro_specs.append((
          "jit_noop_call_numpy",
          "`jax.jit` direct NumPy output (`np_aligned`, sync)",
          lambda: jit_cnp_fn(arr_aligned),
          2000,
      ))
    aot_cnp = _get_direct_numpy_callable(compiled_noop)
    if aot_cnp is not None:
      aot_cnp_fn = aot_cnp
      aot_cnp_fn(arr_aligned)
      micro_specs.append((
          "aot_compiled_call_numpy",
          "AOT `Compiled` direct NumPy output (`np_aligned`, sync)",
          lambda: aot_cnp_fn(arr_aligned),
          2000,
      ))

    micro_results: dict[str, float] = {}
    micro_stats: dict[str, dict[str, float]] = {}
    ext_ver = jax._src.lib.jaxlib_extension_version
    env_info = {
        "cpu": _cpu_model_name(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "repeats": repeats,
    }
    print(
        f"JAX {jax.__version__} | jaxlib {jax.lib.__version__} "
        f"(ext v{ext_ver}) | dtype={dtype_name} | device={cpu_dev} | "
        f"Python {env_info['python']} | {env_info['cpu']} "
        f"({env_info['cpu_count']} CPUs) | repeats={repeats}"
    )
    print(
        "\n### 1. Per-call dispatch & host transfer overhead "
        "(median / IQR / min µs)"
    )
    print(
        f"| {'Operation':<58} | {'median µs':>9} | {'IQR µs':>7} | {'min µs':>7} |"
    )
    print(f"|{'-' * 60}|{'-' * 11}|{'-' * 9}|{'-' * 9}|")
    for key, label, fn, iters in micro_specs:
      med, iqr, lo = _bench_stats(
          fn, iters=iters, warmup=max(50, iters // 5), repeats=repeats
      )
      micro_results[key] = round(med, 3)
      micro_stats[key] = {
          "median_us": round(med, 3),
          "iqr_us": round(iqr, 3),
          "min_us": round(lo, 3),
      }
      print(f"| {label:<58} | {med:>9.2f} | {iqr:>7.2f} | {lo:>7.2f} |")

    breakdown_results: dict[str, dict[str, float]] = {}
    if breakdown:
      @util.cache(max_size=128, trace_context_in_key=False)
      def _bench_cached_sds(dev: xc.Device):
        return sharding_impls.make_single_device_sharding(dev), [dev]

      @util.cache(max_size=1024, trace_context_in_key=False)
      def _bench_cached_aval(dt: np.dtype, shape: tuple[int, ...], x64: bool):
        del x64
        return core.ShapedArray(shape, dt, sharding=None)

      def _bdp_plus_guard() -> Any:
        gs = config.guard_lib.thread_local_state()
        prev = gs.explicit_device_put
        gs.explicit_device_put = True
        try:
          return cpp_bdp(
              aval_1024, sds_cpu0, [arr_aligned], dev_list_cpu0, True, False,
              enable_x64=use_x64,
          )
        finally:
          gs.explicit_device_put = prev

      def _bdp_plus_guard_and_lookups() -> Any:
        x64 = config.enable_x64.value
        sh, dl = _bench_cached_sds(cpu_dev)
        av = _bench_cached_aval(arr_aligned.dtype, arr_aligned.shape, x64)
        gs = config.guard_lib.thread_local_state()
        prev = gs.explicit_device_put
        gs.explicit_device_put = True
        try:
          return cpp_bdp(av, sh, [arr_aligned], dl, True, False, enable_x64=x64)
        finally:
          gs.explicit_device_put = prev

      bd_specs: list[tuple[str, str, Callable[[], Any], int]] = [
          (
              "bdp_raw_prebuilt_list",
              "1. `_xla.batched_device_put` (prebuilt `[arr]`, `[dev]`)",
              lambda arr_list=[arr_aligned]: cpp_bdp(
                  aval_1024, sds_cpu0, arr_list, dev_list_cpu0, True, False,
                  enable_x64=use_x64,
              ),
              2000,
          ),
          (
              "bdp_new_list",
              "2. `_xla.batched_device_put` (fresh `[arr]` per call)",
              lambda: cpp_bdp(
                  aval_1024, sds_cpu0, [arr_aligned], dev_list_cpu0, True,
                  False, enable_x64=use_x64,
              ),
              2000,
          ),
          (
              "bdp_plus_guard",
              "3. + Python `guard_state.explicit_device_put` try/finally",
              _bdp_plus_guard,
              2000,
          ),
          (
              "bdp_plus_guard_and_lookups",
              "4. + `enable_x64` + cached aval/sharding lookups",
              _bdp_plus_guard_and_lookups,
              2000,
          ),
          (
              "api_device_put",
              "5. `jax.device_put(np_aligned, device=cpu0)` (full API)",
              lambda: jax.device_put(arr_aligned, device=cpu_dev),
              2000,
          ),
      ]
      if ext_ver >= 542:
        bd_specs.append((
            "cpp_bdp_extended_raw",
            "6. `_xla.batched_device_put(None, ..., explicit_scope=True)`",
            lambda: cpp_bdp(
                None, sds_cpu0, [arr_aligned], dev_list_cpu0, True, False,
                explicit_transfer_scope=True,
            ),
            2000,
        ))

      print("\n### PR 2 Breakdown: `device_put(np_aligned, device=cpu0)`")
      print(
          f"| {'Step':<58} | {'median µs':>9} | {'IQR µs':>7} | {'min µs':>7} |"
      )
      print(f"|{'-' * 60}|{'-' * 11}|{'-' * 9}|{'-' * 9}|")
      for key, label, fn, iters in bd_specs:
        med, iqr, lo = _bench_stats(
            fn, iters=iters, warmup=max(50, iters // 5), repeats=repeats
        )
        breakdown_results[key] = {
            "median_us": round(med, 3),
            "iqr_us": round(iqr, 3),
            "min_us": round(lo, 3),
        }
        print(f"| {label:<58} | {med:>9.2f} | {iqr:>7.2f} | {lo:>7.2f} |")

    if micro_only:
      return {
          "dtype": dtype_name,
          "env": env_info,
          "jax_version": jax.__version__,
          "jaxlib_version": jax.lib.__version__,
          "jaxlib_extension_version": ext_ver,
          "micro_us": micro_results,
          "micro_stats": micro_stats,
          "breakdown": breakdown_results,
          "kernels_us": {},
      }

    # Section 2: End-to-end CPU kernels across sizes
    @jax.jit
    def jax_sigmoid(x: Any) -> Any:
      return 1.0 / (1.0 + jnp.exp(-x))

    @jax.jit
    def jax_bce(p: Any, y: Any) -> Any:
      pc = jnp.clip(p, 1e-12, 1.0 - 1e-12)
      return -jnp.mean(y * jnp.log(pc) + (1.0 - y) * jnp.log(1.0 - pc))

    @jax.jit
    def jax_standardize(x: Any) -> Any:
      mu = jnp.mean(x)
      sigma = jnp.sqrt(jnp.mean((x - mu) ** 2) + 1e-12)
      return (x - mu) / sigma

    def np_sigmoid(x: np.ndarray) -> np.ndarray:
      return 1.0 / (1.0 + np.exp(-x))

    def np_bce(p: np.ndarray, y: np.ndarray) -> np.ndarray:
      pc = np.clip(p, 1e-12, 1.0 - 1e-12)
      return np.asarray(
          -np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))
      )

    def np_standardize(x: np.ndarray) -> np.ndarray:
      mu = np.mean(x)
      sigma = np.sqrt(np.mean((x - mu) ** 2) + 1e-12)
      return (x - mu) / sigma

    sizes = [(64, 1000), (1024, 800)]
    if include_large:
      sizes.append((1_000_000, 25))

    kernel_results: dict[str, dict[str, float]] = {}
    print("\n### 2. End-to-end CPU kernel latency (median µs/call)")
    for n_elems, iters in sizes:
      x_np = _make_64b_aligned(rng.standard_normal(n_elems).astype(np_dtype))
      p_np = _make_64b_aligned(
          rng.uniform(0.01, 0.99, size=n_elems).astype(np_dtype)
      )
      y_np = _make_64b_aligned(
          rng.integers(0, 2, size=n_elems).astype(np_dtype)
      )
      x_ja = jax.device_put(x_np)
      p_ja = jax.device_put(p_np)
      y_ja = jax.device_put(y_np)

      warmup_specs: list[
          tuple[Callable[..., Any], tuple[Any, ...], tuple[Any, ...]]
      ] = [
          (jax_sigmoid, (x_ja,), (x_np,)),
          (jax_bce, (p_ja, y_ja), (p_np, y_np)),
          (jax_standardize, (x_ja,), (x_np,)),
      ]
      for fn_j, args_ja, args_np in warmup_specs:
        fn_j(*args_ja).block_until_ready()
        fn_j(*args_np).block_until_ready()

      warmup = max(3, iters // 5)
      sig_cnp = _get_direct_numpy_callable(jax_sigmoid)
      bce_cnp = _get_direct_numpy_callable(jax_bce)
      std_cnp = _get_direct_numpy_callable(jax_standardize)
      has_cnp = (
          sig_cnp is not None and bce_cnp is not None and std_cnp is not None
      )

      print(f"\n#### N = {n_elems:,} ({dtype_name})")
      hdr = (
          f"| {'Kernel':<12} | {'NumPy':>10} | {'jit(ja)':>10} | "
          f"{'jit(np)':>10} | {'asarray(jit(np))':>16} | "
          f"{'dp+jit+asarray':>14} |"
      )
      sep = (
          f"|{'-' * 14}|{'-' * 12}|{'-' * 12}|"
          f"{'-' * 12}|{'-' * 18}|{'-' * 16}|"
      )
      if has_cnp:
        hdr += f" {'call_numpy':>12} |"
        sep += f"{'-' * 14}|"
      print(hdr)
      print(sep)

      def _bind_cnp(
          fn: Callable[..., Any] | None,
          *c_args: Any,
          wrap_asarray: bool = False,
      ) -> Callable[[], Any] | None:
        if fn is None:
          return None
        if wrap_asarray:
          return lambda: np.asarray(fn(*c_args))
        return lambda: fn(*c_args)

      kernel_rows: list[
          tuple[
              str,
              Callable[[], Any],
              Callable[[], Any],
              Callable[[], Any],
              Callable[[], Any],
              Callable[[], Any],
              Callable[[], Any] | None,
          ]
      ] = [
          (
              "sigmoid",
              lambda: np_sigmoid(x_np),
              lambda: jax_sigmoid(x_ja).block_until_ready(),
              lambda: jax_sigmoid(x_np).block_until_ready(),
              lambda: np.asarray(jax_sigmoid(x_np)),
              lambda: np.asarray(jax_sigmoid(jax.device_put(x_np))),
              _bind_cnp(sig_cnp, x_np),
          ),
          (
              "bce_loss",
              lambda: np_bce(p_np, y_np),
              lambda: jax_bce(p_ja, y_ja).block_until_ready(),
              lambda: jax_bce(p_np, y_np).block_until_ready(),
              lambda: np.asarray(jax_bce(p_np, y_np)),
              lambda: np.asarray(
                  jax_bce(jax.device_put(p_np), jax.device_put(y_np))
              ),
              _bind_cnp(bce_cnp, p_np, y_np, wrap_asarray=True),
          ),
          (
              "standardize",
              lambda: np_standardize(x_np),
              lambda: jax_standardize(x_ja).block_until_ready(),
              lambda: jax_standardize(x_np).block_until_ready(),
              lambda: np.asarray(jax_standardize(x_np)),
              lambda: np.asarray(jax_standardize(jax.device_put(x_np))),
              _bind_cnp(std_cnp, x_np),
          ),
      ]

      for kname, f_np, f_ja, f_jnp, f_idiom, f_dp_rt, f_cnp in kernel_rows:
        t_np = _bench_us(f_np, iters=iters, warmup=warmup)
        t_ja = _bench_us(f_ja, iters=iters, warmup=warmup)
        t_jnp = _bench_us(f_jnp, iters=iters, warmup=warmup)
        t_idiom = _bench_us(f_idiom, iters=iters, warmup=warmup)
        t_dp_rt = _bench_us(f_dp_rt, iters=iters, warmup=warmup)
        entry = {
            "numpy_us": round(t_np, 3),
            "jit_jax_array_us": round(t_ja, 3),
            "jit_np_us": round(t_jnp, 3),
            "idiomatic_roundtrip_us": round(t_idiom, 3),
            "explicit_dp_roundtrip_us": round(t_dp_rt, 3),
        }
        row = (
            f"| {kname:<12} | {t_np:>10.2f} | {t_ja:>10.2f} | "
            f"{t_jnp:>10.2f} | {t_idiom:>16.2f} | {t_dp_rt:>14.2f} |"
        )
        if f_cnp is not None:
          t_cnp = _bench_us(f_cnp, iters=iters, warmup=warmup)
          entry["call_numpy_us"] = round(t_cnp, 3)
          row += f" {t_cnp:>12.2f} |"
        kernel_results[f"{kname}_N{n_elems}"] = entry
        print(row)

    return {
        "dtype": dtype_name,
        "env": env_info,
        "jax_version": jax.__version__,
        "jaxlib_version": jax.lib.__version__,
        "jaxlib_extension_version": ext_ver,
        "micro_us": micro_results,
        "micro_stats": micro_stats,
        "breakdown": breakdown_results,
        "kernels_us": kernel_results,
    }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--dtype",
      choices=("float64", "float32"),
      default="float64",
      help="Floating-point dtype for array benchmarks (default: float64).",
  )
  parser.add_argument(
      "--json",
      type=str,
      default="",
      help="Optional output path for JSON benchmark results.",
  )
  parser.add_argument(
      "--skip-large",
      action="store_true",
      help="Skip N=1,000,000 kernel runs for faster iteration.",
  )
  parser.add_argument(
      "--micro-only",
      action="store_true",
      help="Run only Section 1 microbenchmarks (and optional --breakdown).",
  )
  parser.add_argument(
      "--breakdown",
      action="store_true",
      help="Also run the PR 2 device_put overhead breakdown table.",
  )
  parser.add_argument(
      "--repeats",
      type=int,
      default=11,
      help="Number of timed repeats per benchmark (default: 11).",
  )
  args = parser.parse_args()
  jax.config.update("jax_platforms", "cpu")
  results = run_benchmarks(
      dtype_name=args.dtype,
      include_large=not args.skip_large,
      repeats=args.repeats,
      micro_only=args.micro_only,
      breakdown=args.breakdown,
  )
  if args.json:
    with open(args.json, "w", encoding="utf-8") as f:
      json.dump(results, f, indent=2, sort_keys=True)


if __name__ == "__main__":
  main()
