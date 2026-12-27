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

from concurrent.futures import ThreadPoolExecutor
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax._src import config
from jax._src import pjit
from jax._src import stages
from jax._src import test_util as jtu
import jax.numpy as jnp
import ml_dtypes
import numpy as np

jax.config.parse_flags_with_absl()


def _aligned_array(shape, dtype=np.float32, seed=0):
  rng = np.random.default_rng(seed)
  nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
  raw = np.empty(nbytes + 64, dtype=np.uint8)
  offset = (-raw.ctypes.data) % 64
  view = raw[offset : offset + nbytes].view(dtype).reshape(shape)
  if np.issubdtype(dtype, np.bool_):
    view[...] = rng.integers(0, 2, size=shape, dtype=np.int8).astype(bool)
  elif np.issubdtype(dtype, np.integer):
    view[...] = rng.integers(1, 10, size=shape).astype(dtype)
  elif np.issubdtype(dtype, np.complexfloating):
    re = rng.standard_normal(shape)
    im = rng.standard_normal(shape)
    view[...] = (re + 1j * im).astype(dtype)
  else:
    view[...] = rng.standard_normal(shape).astype(np.float32).astype(dtype)
  return view


class CpuInlineExecutionTest(jtu.JaxTestCase):

  @parameterized.parameters(
      np.bool_,
      np.int8,
      np.int16,
      np.int32,
      np.int64,
      np.uint8,
      np.uint16,
      np.uint32,
      np.uint64,
      np.float16,
      ml_dtypes.bfloat16,
      np.float32,
      np.float64,
      np.complex64,
      np.complex128,
      ml_dtypes.float8_e4m3fn,
      ml_dtypes.float8_e5m2,
  )
  def test_all_dtypes_array_and_scalar_inputs(self, dtype):
    if not config.enable_x64.value and dtype in (
        np.int64,
        np.uint64,
        np.float64,
        np.complex128,
    ):
      self.skipTest("64-bit dtype test requires enable_x64=True")

    dtype = np.dtype(dtype)
    x_np = _aligned_array((16,), dtype=dtype, seed=1)
    y_np = _aligned_array((16,), dtype=dtype, seed=2)

    if dtype == np.dtype(np.bool_):
      fn = jax.jit(lambda a, b: jnp.logical_xor(a, b))
      expected = np.logical_xor(x_np, y_np)
    else:
      fn = jax.jit(lambda a, b: a + b)
      expected = (jnp.asarray(x_np) + jnp.asarray(y_np)).astype(dtype)

    # Warmup (cache miss) + cache hit with jax.Array and np.ndarray.
    x_ja = jax.device_put(x_np)
    y_ja = jax.device_put(y_np)
    _ = fn(x_ja, y_ja)
    out_ja = fn(x_ja, y_ja)
    out_np = fn(x_np, y_np)
    self.assertArraysEqual(out_ja, expected)
    self.assertArraysEqual(out_np, expected)

    # Scalar inputs (including ml_dtypes extension scalars).
    s_x = x_np[0]
    s_y = y_np[0]
    s_fn = (
        jax.jit(lambda a, b: jnp.logical_xor(a, b))
        if dtype == np.dtype(np.bool_)
        else jax.jit(lambda a, b: a + b)
    )
    s_expected = s_fn(jax.device_put(s_x), jax.device_put(s_y))
    _ = s_fn(s_x, s_y)
    self.assertArraysEqual(s_fn(s_x, s_y), s_expected)

  def test_zero_arg_and_closed_over_constants(self):
    c_np = np.arange(8, dtype=np.float32)
    c_ja = jnp.ones(8, dtype=np.float32) * 3.0

    f_zero = jax.jit(lambda: jnp.arange(8, dtype=np.float32) * 2.0 + 1.0)
    expected_zero = np.arange(8, dtype=np.float32) * 2.0 + 1.0
    self.assertAllClose(f_zero(), expected_zero)
    self.assertAllClose(f_zero(), expected_zero)

    f_closed = jax.jit(lambda x: x * c_np + c_ja + 2.5)
    x = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    expected = x * c_np + np.asarray(c_ja) + 2.5
    self.assertAllClose(f_closed(x), expected)
    self.assertAllClose(f_closed(x), expected)

  def test_deleted_closed_over_array_raises(self):
    c = jax.device_put(np.ones(1024, dtype=np.float32))
    f = jax.jit(lambda x: x + c)
    x = jax.device_put(np.ones(1024, dtype=np.float32))
    _ = f(x)
    c.delete()
    with self.assertRaisesRegex(ValueError, "Array has been deleted"):
      f(x)

  def test_identity_passthrough_and_duplicate_outputs(self):
    x_np = _aligned_array((32,), dtype=np.float32, seed=3)
    y_np = _aligned_array((32,), dtype=np.float32, seed=4)

    f_id = jax.jit(lambda x: x)
    _ = f_id(x_np)
    x_copy = x_np.copy()
    out = f_id(x_copy)
    # Mutating the caller's NumPy buffer after execution must not mutate out.
    x_copy[...] = -999.0
    self.assertAllClose(out, x_np)

    f_pass = jax.jit(lambda x, y: (x, x + y, y))
    _ = f_pass(x_np, y_np)
    o0, o1, o2 = f_pass(x_np, y_np)
    self.assertAllClose(o0, x_np)
    self.assertAllClose(o1, x_np + y_np)
    self.assertAllClose(o2, y_np)

    f_dup = jax.jit(lambda x: (x + 1.0, x + 1.0))
    _ = f_dup(x_np)
    d0, d1 = f_dup(x_np)
    self.assertAllClose(d0, x_np + 1.0)
    self.assertAllClose(d1, x_np + 1.0)

  def test_dce_static_args_and_output_pytrees(self):
    def fn(dead_a, x, y, dead_b, scale=2.0):
      del dead_a, dead_b
      z = x * scale + y
      return {"sum": z, "pair": (z - 1.0, (x,))}

    jfn = jax.jit(fn, static_argnames=("scale",))
    x = _aligned_array((16,), dtype=np.float32, seed=5)
    y = _aligned_array((16,), dtype=np.float32, seed=6)
    dead = np.zeros((4, 4), dtype=np.float32)

    out1 = jfn(dead, x, y, dead, scale=3.0)
    out2 = jfn(dead, x, y, dead, scale=3.0)
    self.assertAllClose(out1["sum"], x * 3.0 + y)
    self.assertAllClose(out2["sum"], x * 3.0 + y)
    self.assertAllClose(out2["pair"][0], x * 3.0 + y - 1.0)
    self.assertAllClose(out2["pair"][1][0], x)

    f_one_tuple = jax.jit(lambda a: (a + 1.0,))
    _ = f_one_tuple(x)
    res = f_one_tuple(x)
    self.assertIsInstance(res, tuple)
    self.assertLen(res, 1)
    self.assertAllClose(res[0], x + 1.0)

    f_empty = jax.jit(lambda a: ())
    _ = f_empty(x)
    self.assertEqual(f_empty(x), ())

  def test_unaligned_strided_negative_broadcast_and_nonnative_endian(self):
    base = np.arange(130, dtype=np.float32)
    unaligned_bytes = np.empty(64 * 4 + 7, dtype=np.uint8)
    # Force an odd byte offset that is guaranteed not to be 64B-aligned.
    off = 1 if (unaligned_bytes.ctypes.data % 4 == 3) else 4
    while (unaligned_bytes[off:].ctypes.data % 64) == 0:
      off += 4
    unaligned = np.ndarray(
        (32,), dtype=np.float32, buffer=unaligned_bytes, offset=off
    )
    unaligned[...] = np.linspace(-2.0, 2.0, 32, dtype=np.float32)

    f1 = jax.jit(lambda a: jnp.sin(a) + 1.0)
    _ = f1(unaligned)
    self.assertAllClose(f1(unaligned), np.sin(unaligned) + 1.0, atol=1e-5)

    # Positive stride and negative stride.
    pos_strided = base[:96:3]
    neg_strided = base[95::-3]
    self.assertFalse(pos_strided.flags.c_contiguous)
    self.assertFalse(neg_strided.flags.c_contiguous)
    f2 = jax.jit(lambda a, b: a * 2.0 - b)
    _ = f2(pos_strided, neg_strided)
    self.assertAllClose(
        f2(pos_strided, neg_strided), pos_strided * 2.0 - neg_strided
    )

    # 2D transpose, Fortran-contiguous, and 0-stride broadcast.
    mat = np.arange(24, dtype=np.float32).reshape(6, 4)
    mat_t = mat.T  # shape (4, 6), non-C-contiguous
    mat_f = np.asfortranarray(mat_t)
    bcast = np.broadcast_to(np.arange(6, dtype=np.float32), (4, 6))
    f2d = jax.jit(lambda a, b: a + b * 0.5)
    _ = f2d(mat_t, bcast)
    self.assertAllClose(f2d(mat_t, bcast), mat_t + bcast * 0.5)
    self.assertAllClose(f2d(mat_f, bcast), mat_f + bcast * 0.5)

    # Non-native endian array is rejected via cache-miss fallback.
    swapped = np.arange(16, dtype=">f4")
    with self.assertRaises(TypeError):
      f1(swapped)

  def test_zero_size_arrays_and_python_scalars(self):
    empty = np.zeros((0, 4), dtype=np.float32)
    f_empty = jax.jit(lambda x: x * 2.0 + 1.0)
    _ = f_empty(empty)
    out = f_empty(empty)
    self.assertEqual(out.shape, (0, 4))

    f_py = jax.jit(lambda a, b, c: jnp.where(a, b + c, b - c))
    _ = f_py(True, 3, 1.5)
    self.assertAllClose(f_py(True, 3, 1.5), 4.5)
    self.assertAllClose(f_py(False, 3, 1.5), 1.5)

    f_cplx = jax.jit(lambda z: z * z + (1.0 - 2.0j))
    _ = f_cplx(2.0 + 3.0j)
    self.assertAllClose(f_cplx(2.0 + 3.0j), (2.0 + 3.0j) ** 2 + (1.0 - 2.0j))

  def test_multi_kernel_scratch_layernorm_and_sigmoid(self):
    def layernorm_and_sigmoid(x, gamma, beta):
      mean = jnp.mean(x, axis=-1, keepdims=True)
      var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
      norm = (x - mean) / jnp.sqrt(var + 1e-5) * gamma + beta
      return jax.nn.sigmoid(norm)

    jfn = jax.jit(layernorm_and_sigmoid)
    x = _aligned_array((8, 64), dtype=np.float32, seed=10)
    gamma = _aligned_array((1, 64), dtype=np.float32, seed=11)
    beta = _aligned_array((1, 64), dtype=np.float32, seed=12)

    expected = layernorm_and_sigmoid(x, gamma, beta)
    _ = jfn(x, gamma, beta)
    self.assertAllClose(jfn(x, gamma, beta), expected, atol=1e-5, rtol=1e-5)

    # Tree reductions (multi-workgroup <= 64) and >256 KiB input fallback.
    def bce_loss(p, y):
      pc = jnp.clip(p, 1e-6, 1.0 - 1e-6)
      return -jnp.mean(y * jnp.log(pc) + (1.0 - y) * jnp.log(1.0 - pc))

    j_bce = jax.jit(bce_loss)
    p_small = np.linspace(0.05, 0.95, 1024, dtype=np.float32)
    y_small = (np.arange(1024) % 2).astype(np.float32)
    _ = j_bce(p_small, y_small)
    self.assertAllClose(
        j_bce(p_small, y_small), bce_loss(p_small, y_small), atol=1e-5
    )

    p_large = np.linspace(0.05, 0.95, 131072, dtype=np.float32)
    y_large = (np.arange(131072) % 2).astype(np.float32)
    _ = j_bce(p_large, y_large)
    self.assertAllClose(
        j_bce(p_large, y_large), bce_loss(p_large, y_large), atol=1e-5
    )

  def test_fallbacks_large_buffers_dot_sort_control_flow_and_donation(self):
    # > 256 KiB output buffer (131072 * 4B = 512 KiB).
    big = np.linspace(-1.0, 1.0, 131072, dtype=np.float32)
    f_big = jax.jit(lambda x: x * 2.0 + 1.0)
    _ = f_big(big)
    self.assertAllClose(f_big(big), big * 2.0 + 1.0)

    # DotThunk, SortThunk, WhileThunk, ConditionalThunk.
    a = _aligned_array((16, 16), dtype=np.float32, seed=20)
    b = _aligned_array((16, 16), dtype=np.float32, seed=21)
    f_dot = jax.jit(jnp.dot)
    _ = f_dot(a, b)
    self.assertAllClose(f_dot(a, b), np.dot(a, b), atol=1e-4, rtol=1e-4)

    v = np.array([3.0, 1.0, 4.0, 1.5, 2.0], dtype=np.float32)
    f_sort = jax.jit(jnp.sort)
    _ = f_sort(v)
    self.assertAllClose(f_sort(v), np.sort(v))

    f_while = jax.jit(
        lambda x: lax.while_loop(
            lambda s: jnp.sum(s) < 10.0, lambda s: s + 1.0, x
        )
    )
    _ = f_while(np.ones(4, dtype=np.float32))
    self.assertAllClose(
        f_while(np.ones(4, dtype=np.float32)),
        np.full(4, 3.0, dtype=np.float32),
    )

    f_cond = jax.jit(
        lambda p, x: lax.cond(p, lambda u: u + 1.0, lambda u: u - 1.0, x)
    )
    _ = f_cond(True, v)
    self.assertAllClose(f_cond(False, v), v - 1.0)

    # Buffer donation.
    f_donate = jax.jit(lambda x: x + 1.0, donate_argnums=(0,))
    d_in = jax.device_put(np.arange(8, dtype=np.float32))
    _ = f_donate(d_in)
    self.assertTrue(d_in.is_deleted())
    d_in2 = jax.device_put(np.arange(8, dtype=np.float32))
    d_out2 = f_donate(d_in2)
    self.assertTrue(d_in2.is_deleted())
    self.assertAllClose(d_out2, np.arange(8, dtype=np.float32) + 1.0)

  def test_guards_debug_nans_disable_jit_profiler_and_counters(self):
    f = jax.jit(lambda x: x + 1.0)
    arr = np.arange(8, dtype=np.float32)
    ja = jax.device_put(arr)
    _ = f(arr)
    _ = f(ja)

    # Internal device_put counter parity.
    with jtu.count_internal_device_puts() as counts:
      out = f(arr)
    self.assertEqual(counts(), {"device_put_with_device": 1})
    self.assertAllClose(out, arr + 1.0)
    self.assertIsNotNone(out.traceback)

    with jtu.count_internal_device_puts() as counts_ja:
      _ = f(ja)
    self.assertEqual(counts_ja(), {})

    # Transfer guard disallow must block host ndarray but allow jax.Array.
    with jax.transfer_guard("disallow"):
      self.assertAllClose(f(ja), arr + 1.0)
      with self.assertRaises(Exception):
        f(arr)

    # disable_jit context.
    with jax.disable_jit():
      self.assertAllClose(f(arr), arr + 1.0)

    # debug_nans context must catch NaNs even after warming normal cache entry.
    f_div = jax.jit(jnp.divide)
    z = np.zeros(4, dtype=np.float32)
    _ = f_div(np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32))
    with jax.debug_nans(True):
      with self.assertRaises(FloatingPointError):
        f_div(z, z)

    # Active profiler trace falls back cleanly to standard XLA execution.
    with tempfile.TemporaryDirectory() as tmpdir:
      with jax.profiler.trace(tmpdir):
        self.assertAllClose(f(arr), arr + 1.0)

  def test_aot_compiled_and_multithreaded_concurrency(self):
    f = jax.jit(lambda x, y: jax.nn.sigmoid(x * y + 0.25))
    x0 = _aligned_array((64,), dtype=np.float32, seed=30)
    y0 = _aligned_array((64,), dtype=np.float32, seed=31)

    compiled = f.lower(x0, y0).compile()
    expected0 = 1.0 / (1.0 + np.exp(-(x0 * y0 + 0.25)))
    self.assertAllClose(compiled(x0, y0), expected0, atol=1e-5)
    self.assertAllClose(compiled(x0, y0), expected0, atol=1e-5)

    # Warm JIT cache before spawning 8 concurrent worker threads.
    _ = f(x0, y0)

    def worker(tid):
      xa = _aligned_array((64,), dtype=np.float32, seed=100 + tid)
      ya = _aligned_array((64,), dtype=np.float32, seed=200 + tid)
      exp = 1.0 / (1.0 + np.exp(-(xa * ya + 0.25)))
      for _ in range(25):
        got = np.asarray(f(xa, ya))
        np.testing.assert_allclose(got, exp, atol=1e-5, rtol=1e-5)
        got_aot = np.asarray(compiled(xa, ya))
        np.testing.assert_allclose(got_aot, exp, atol=1e-5, rtol=1e-5)

    with ThreadPoolExecutor(max_workers=8) as pool:
      futures = [pool.submit(worker, i) for i in range(8)]
      for fut in futures:
        fut.result()

  def test_multi_kernel_reductions_with_thread_local_allocations(self):
    @jax.jit
    def standardize_and_loss(x, y):
      m = jnp.mean(x)
      s = jnp.sqrt(jnp.mean((x - m) ** 2) + 1e-6)
      z = (x - m) / s
      p = jax.nn.sigmoid(z)
      eps = 1e-6
      p = jnp.clip(p, eps, 1.0 - eps)
      loss = -jnp.mean(y * jnp.log(p) + (1.0 - y) * jnp.log(1.0 - p))
      return z, loss

    x = _aligned_array((1024,), dtype=np.float32, seed=41)
    y = (x > 0).astype(np.float32)
    # Warm compilation and run steady-state inline execution.
    z0, loss0 = standardize_and_loss(x, y)
    z1, loss1 = standardize_and_loss(x, y)

    m_ref = np.mean(x)
    s_ref = np.sqrt(np.mean((x - m_ref) ** 2) + 1e-6)
    z_ref = (x - m_ref) / s_ref
    p_ref = np.clip(1.0 / (1.0 + np.exp(-z_ref)), 1e-6, 1.0 - 1e-6)
    loss_ref = -np.mean(y * np.log(p_ref) + (1.0 - y) * np.log(1.0 - p_ref))
    self.assertAllClose(z0, z_ref, atol=1e-5, rtol=1e-5)
    self.assertAllClose(z1, z_ref, atol=1e-5, rtol=1e-5)
    self.assertAllClose(loss0, loss_ref, atol=1e-5, rtol=1e-5)
    self.assertAllClose(loss1, loss_ref, atol=1e-5, rtol=1e-5)

  def test_async_upstream_donation_overflow_and_pinned_host(self):
    # 1. Unready async jax.Array piped directly into a warmed inline jit, and
    #    donating an inline jit output into donate_argnums=(0,).
    inline_scale = jax.jit(lambda v: v * 2.0 + 1.0)
    donated_inc = jax.jit(lambda v: v + 3.0, donate_argnums=(0,))
    warm = np.ones((32,), dtype=np.float32)
    _ = inline_scale(warm)
    _ = donated_inc(jax.device_put(warm))

    big_a = jax.device_put(_aligned_array((512, 512), dtype=np.float32, seed=5))
    big_b = jax.device_put(_aligned_array((512, 512), dtype=np.float32, seed=6))
    big_dot = jax.jit(lambda a, b: jnp.dot(a, b)[0, :32])
    async_vec = big_dot(big_a, big_b)  # intentionally not blocked yet
    inline_out = inline_scale(async_vec)
    ref_vec = (np.asarray(big_a) @ np.asarray(big_b))[0, :32]
    self.assertAllClose(inline_out, ref_vec * 2.0 + 1.0, atol=1e-3, rtol=1e-3)

    donated_out = donated_inc(inline_out)
    self.assertAllClose(donated_out, ref_vec * 2.0 + 4.0, atol=1e-3, rtol=1e-3)

    # 2. PyLong overflow after cache warmup & strided float64 squashing.
    f_int = jax.jit(lambda x: x + 1)
    self.assertEqual(int(f_int(5)), 6)
    if not jax.config.jax_enable_x64:
      with self.assertRaises(OverflowError):
        f_int(2**40)
    with self.assertRaises(OverflowError):
      f_int(2**80)

    strided_f64 = np.arange(32, dtype=np.float64)[::2]
    f_sq = jax.jit(lambda x: x * 1.5)
    _ = f_sq(np.arange(16, dtype=np.float64))
    out_sq = f_sq(strided_f64)
    expected_dtype = (
        np.float64 if jax.config.jax_enable_x64 else np.float32
    )
    self.assertEqual(out_sq.dtype, expected_dtype)
    self.assertAllClose(out_sq, (strided_f64 * 1.5).astype(expected_dtype))

    # 3. Non-default output memory_kind ("pinned_host") preserved cleanly.
    cpu0 = jax.devices("cpu")[0]
    pinned = jax.sharding.make_single_device_sharding(
        cpu0, memory_kind="pinned_host"
    )
    f_pinned = jax.jit(lambda x: x + 2.0, out_shardings=pinned)
    inp = np.arange(16, dtype=np.float32)
    out_p0 = f_pinned(inp)
    out_p1 = f_pinned(inp)
    self.assertEqual(out_p0.sharding.memory_kind, "pinned_host")
    self.assertEqual(out_p1.sharding.memory_kind, "pinned_host")
    self.assertAllClose(out_p1, inp + 2.0)

  def test_call_numpy_single_leaf_pytrees_kwargs_and_flags(self):
    f = jax.jit(lambda x, scale=2.0: x * scale + 1.0)
    x_al = _aligned_array((64,), dtype=np.float32, seed=50)
    x_un = _aligned_array((65,), dtype=np.float32, seed=51)[1:]
    x_st = np.arange(128, dtype=np.float32)[::-2]
    x_ja = jax.device_put(x_al)

    # Call 1 (cache miss) and Call 2 (inline direct-NumPy steady state).
    out0 = f.call_numpy(x_al)
    out1 = f.call_numpy(x_al)
    out_kw = f.call_numpy(x_al, scale=3.5)
    for out, ref in (
        (out0, x_al * 2.0 + 1.0),
        (out1, x_al * 2.0 + 1.0),
        (out_kw, x_al * 3.5 + 1.0),
    ):
      self.assertIs(type(out), np.ndarray)
      self.assertTrue(out.flags.c_contiguous)
      self.assertTrue(out.flags.aligned)
      self.assertFalse(out.flags.writeable)
      self.assertAllClose(out, ref)
    self.assertEqual(out1.ctypes.data % 64, 0)

    # Unaligned, negative-strided, jax.Array, scalar, and bf16 inputs.
    self.assertAllClose(f.call_numpy(x_un), x_un * 2.0 + 1.0)
    self.assertAllClose(f.call_numpy(x_st), x_st * 2.0 + 1.0)
    self.assertAllClose(f.call_numpy(x_ja), x_al * 2.0 + 1.0)

    s0 = f.call_numpy(4.0)
    s1 = f.call_numpy(4.0)
    self.assertIs(type(s0), np.ndarray)
    self.assertIs(type(s1), np.ndarray)
    self.assertEqual(s1.shape, ())
    self.assertFalse(s1.flags.writeable)
    self.assertAllClose(s1, np.array(9.0, dtype=s1.dtype))

    bf_x = _aligned_array((16,), dtype=np.float32, seed=52).astype(
        ml_dtypes.bfloat16
    )
    f_bf = jax.jit(lambda a, b: a + b)
    _ = f_bf.call_numpy(bf_x, ml_dtypes.bfloat16(1.5))
    out_bf = f_bf.call_numpy(bf_x, ml_dtypes.bfloat16(1.5))
    self.assertIs(type(out_bf), np.ndarray)
    self.assertEqual(out_bf.dtype, ml_dtypes.bfloat16)
    self.assertAllClose(
        out_bf.astype(np.float32),
        (bf_x + ml_dtypes.bfloat16(1.5)).astype(np.float32),
    )

    # Passthrough identity must copy into a fresh read-only buffer.
    f_id = jax.jit(lambda v: v)
    _ = f_id.call_numpy(x_al)
    id_out = f_id.call_numpy(x_al)
    self.assertIs(type(id_out), np.ndarray)
    self.assertFalse(id_out.flags.writeable)
    x_mut = x_al.copy()
    id_mut = f_id.call_numpy(x_mut)
    x_mut[0] = -999.0
    self.assertNotEqual(float(id_mut[0]), -999.0)

    # Multi-output PyTree, 0-size array, None output, and static_argnames.
    @jax.jit
    def tree_fn(v):
      return {"sum": jnp.sum(v), "pair": (v + 1.0, v * 2.0)}

    _ = tree_fn.call_numpy(x_al)
    tree_out = tree_fn.call_numpy(x_al)
    self.assertIs(type(tree_out["sum"]), np.ndarray)
    self.assertEqual(tree_out["sum"].shape, ())
    self.assertIs(type(tree_out["pair"][0]), np.ndarray)
    self.assertIs(type(tree_out["pair"][1]), np.ndarray)
    self.assertAllClose(tree_out["sum"], np.sum(x_al), atol=1e-4, rtol=1e-4)
    self.assertAllClose(tree_out["pair"][0], x_al + 1.0)
    self.assertAllClose(tree_out["pair"][1], x_al * 2.0)

    empty = np.zeros((0, 4), dtype=np.float32)
    f_empty = jax.jit(lambda v: v + 1.0)
    _ = f_empty.call_numpy(empty)
    out_empty = f_empty.call_numpy(empty)
    self.assertIs(type(out_empty), np.ndarray)
    self.assertEqual(out_empty.shape, (0, 4))
    self.assertFalse(out_empty.flags.writeable)

    f_none = jax.jit(lambda v: None)
    self.assertIsNone(f_none.call_numpy(x_al))
    self.assertIsNone(f_none.call_numpy(x_al))

    f_static = jax.jit(
        lambda v, *, op: v + 1.0 if op == "add" else v * 3.0,
        static_argnames=("op",),
    )
    _ = f_static.call_numpy(x_al, op="add")
    _ = f_static.call_numpy(x_al, op="mul")
    self.assertAllClose(f_static.call_numpy(x_al, op="add"), x_al + 1.0)
    self.assertAllClose(f_static.call_numpy(x_al, op="mul"), x_al * 3.0)

  def test_call_numpy_fallbacks_guards_transforms_and_debug_nans(self):
    # > 256 KiB working set and YNN dot fusion fall back cleanly to device_get.
    big = _aligned_array((100_000,), dtype=np.float32, seed=60)
    f_big = jax.jit(lambda v: v * 2.0 + 0.5)
    _ = f_big.call_numpy(big)
    out_big = f_big.call_numpy(big)
    self.assertIs(type(out_big), np.ndarray)
    self.assertFalse(out_big.flags.writeable)
    self.assertAllClose(out_big, big * 2.0 + 0.5)

    m_a = _aligned_array((32, 32), dtype=np.float32, seed=61)
    m_b = _aligned_array((32, 32), dtype=np.float32, seed=62)
    f_dot = jax.jit(jnp.dot)
    _ = f_dot.call_numpy(m_a, m_b)
    out_dot = f_dot.call_numpy(m_a, m_b)
    self.assertIs(type(out_dot), np.ndarray)
    self.assertAllClose(out_dot, m_a @ m_b, atol=1e-4, rtol=1e-4)

    # Internal device_put counter, transfer guards, disable_jit, debug_nans.
    f = jax.jit(lambda x: jnp.sin(x) + 1.0)
    arr = np.linspace(0.1, 1.0, 16, dtype=np.float32)
    ja = jax.device_put(arr)
    _ = f.call_numpy(arr)
    _ = f.call_numpy(ja)

    with jtu.count_internal_device_puts() as counts:
      got = f.call_numpy(arr)
    self.assertEqual(counts(), {"device_put_with_device": 1})
    self.assertAllClose(got, np.sin(arr) + 1.0, atol=1e-5)

    with jtu.count_internal_device_puts() as counts_ja:
      _ = f.call_numpy(ja)
    self.assertEqual(counts_ja(), {})

    # On CPU, outputs reside in zero-copyable host memory (no D2H transfer even
    # under "disallow_explicit"), while host-to-device ndarray inputs are still
    # guarded on both unwarmed Call 1 and warmed Call 2.
    with jax.transfer_guard("disallow"):
      self.assertAllClose(f.call_numpy(ja), np.sin(arr) + 1.0, atol=1e-5)
      with self.assertRaises(Exception):
        f.call_numpy(arr)

    f_fresh = jax.jit(lambda x: jnp.cos(x) + 2.0)
    with jax.transfer_guard("disallow_explicit"):
      self.assertAllClose(
          f_fresh.call_numpy(ja), np.cos(arr) + 2.0, atol=1e-5
      )  # unwarmed Call 1
      self.assertAllClose(
          f_fresh.call_numpy(ja), np.cos(arr) + 2.0, atol=1e-5
      )  # warmed Call 2
      with self.assertRaises(Exception):
        f_fresh.call_numpy(arr)
      with self.assertRaises(Exception):
        f.call_numpy(arr)

    with jax.disable_jit():
      out_eager = f.call_numpy(arr)
      self.assertIs(type(out_eager), np.ndarray)
      self.assertAllClose(out_eager, np.sin(arr) + 1.0, atol=1e-5)

    f_div = jax.jit(jnp.divide)
    ones = np.ones(4, dtype=np.float32)
    zeros = np.zeros(4, dtype=np.float32)
    _ = f_div.call_numpy(ones, ones)
    with jax.debug_nans(True):
      with self.assertRaises(FloatingPointError):
        f_div.call_numpy(zeros, zeros)

    with tempfile.TemporaryDirectory() as tmpdir:
      with jax.profiler.trace(tmpdir):
        out_prof = f.call_numpy(arr)
        self.assertIs(type(out_prof), np.ndarray)
        self.assertAllClose(out_prof, np.sin(arr) + 1.0, atol=1e-5)

    # Composition with JAX transformations (vmap & grad).
    batch = _aligned_array((4, 16), dtype=np.float32, seed=63)
    vmapped = jax.vmap(f.call_numpy)(batch)
    self.assertAllClose(vmapped, np.sin(batch) + 1.0, atol=1e-5)
    f_scalar = jax.jit(lambda z: jnp.sum(z * z))
    grad_val = jax.grad(f_scalar.call_numpy)(arr)
    self.assertAllClose(grad_val, 2.0 * arr, atol=1e-5)

  def test_compiled_call_numpy_older_jaxlib_fallback_and_concurrency(self):
    bias = _aligned_array((64,), dtype=np.float32, seed=70)
    f = jax.jit(lambda x, y: jax.nn.sigmoid(x * y + bias))
    x0 = _aligned_array((64,), dtype=np.float32, seed=71)
    y0 = _aligned_array((64,), dtype=np.float32, seed=72)
    expected0 = 1.0 / (1.0 + np.exp(-(x0 * y0 + bias)))

    # Calling compiled.call_numpy directly on a fresh Compiled object.
    compiled = f.lower(x0, y0).compile()
    c_out0 = compiled.call_numpy(x0, y0)
    c_out1 = compiled.call_numpy(x0, y0)
    self.assertIs(type(c_out0), np.ndarray)
    self.assertIs(type(c_out1), np.ndarray)
    self.assertFalse(c_out1.flags.writeable)
    self.assertEqual(c_out1.ctypes.data % 64, 0)
    self.assertAllClose(c_out0, expected0, atol=1e-5)
    self.assertAllClose(c_out1, expected0, atol=1e-5)

    # Simulated older jaxlib (< 543) fallbacks on Compiled and pjit.
    compiled_compat = f.lower(x0, y0).compile()
    with mock.patch.object(stages._lib, "jaxlib_extension_version", 542):
      compat_out = compiled_compat.call_numpy(x0, y0)
    self.assertIs(type(compat_out), np.ndarray)
    self.assertAllClose(compat_out, expected0, atol=1e-5)

    pjit_fallback_out = pjit.jit_call_numpy(f, x0, y0)
    self.assertIs(type(pjit_fallback_out), np.ndarray)
    self.assertAllClose(pjit_fallback_out, expected0, atol=1e-5)

    # Warm JIT cache and test 8-thread concurrent call_numpy execution.
    _ = f.call_numpy(x0, y0)
    cnp_bound = f.call_numpy

    def worker(tid):
      xa = _aligned_array((64,), dtype=np.float32, seed=300 + tid)
      ya = _aligned_array((64,), dtype=np.float32, seed=400 + tid)
      exp = 1.0 / (1.0 + np.exp(-(xa * ya + bias)))
      for _ in range(25):
        got = cnp_bound(xa, ya)
        assert type(got) is np.ndarray
        np.testing.assert_allclose(got, exp, atol=1e-5, rtol=1e-5)
        got_aot = compiled.call_numpy(xa, ya)
        assert type(got_aot) is np.ndarray
        np.testing.assert_allclose(got_aot, exp, atol=1e-5, rtol=1e-5)

    with ThreadPoolExecutor(max_workers=8) as pool:
      futures = [pool.submit(worker, i) for i in range(8)]
      for fut in futures:
        fut.result()


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
