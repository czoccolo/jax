# Copyright 2024 The JAX Authors.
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

import threading

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax._src import config
from jax._src import test_util as jtu
from jax._src.cloud_tpu_init import cloud_tpu_init

jax.config.parse_flags_with_absl()


jax_test_bool_config = config.bool_state(
    name='jax_test_bool_config',
    default=True,
    help='Configuration only used for tests.',
)

jax_test_optional_bool_config = config.optional_bool_state(
    name='jax_test_optional_bool_config',
    default=None,
    help='Configuration only used for tests.',
)

jax_test_int_config = config.int_state(
    name='jax_test_int_config',
    default=1,
    help='Configuration only used for tests.',
)

jax_test_float_config = config.float_state(
    name='jax_test_float_config',
    default=1.0,
    help='Configuration only used for tests.',
)

jax_test_enum_config = config.enum_state(
    name='jax_test_enum_config',
    enum_values=['default', 'xxx', 'yyy'],
    default='default',
    help='Configuration only used for tests.',
)

jax_test_jit_key_config = config.bool_state(
    name='jax_test_jit_key_config',
    default=False,
    help='Test config for JitConfigsSnapshot invalidation.',
    include_in_jit_key=True,
    include_in_trace_context=True,
)


class InvalidBool:
  def __bool__(self):
    raise ValueError("invalid bool")


@jtu.thread_unsafe_test_class()
class ConfigTest(jtu.JaxTestCase):
  @parameterized.named_parameters(
      {"testcase_name": "_enum", "config_name": "jax_test_enum_config",
       "config_obj": jax_test_enum_config, "default": "default", "val1": "xxx",
       "val2": "yyy"},
      {"testcase_name": "_bool", "config_name": "jax_test_bool_config",
       "config_obj": jax_test_bool_config, "default": True, "val1": False,
       "val2": True},
  )
  def test_config_setting_via_update(self, config_name, config_obj, default, val1, val2):
    self.assertEqual(config_obj.value, default)

    jax.config.update(config_name, val1)
    self.assertEqual(config_obj.value, val1)

    jax.config.update(config_name, val2)
    self.assertEqual(config_obj.value, val2)

    jax.config.update(config_name, default)
    self.assertEqual(config_obj.value, default)

  @parameterized.named_parameters(
      {"testcase_name": "_enum", "config_obj": jax_test_enum_config,
       "default": "default", "val1": "xxx", "val2": "yyy"},
      {"testcase_name": "_bool", "config_obj": jax_test_bool_config,
       "default": True, "val1": False, "val2": True},
  )
  def test_config_setting_via_context(self, config_obj, default, val1, val2):
    self.assertEqual(config_obj.value, default)

    with config_obj(val1):
      self.assertEqual(config_obj.value, val1)

      with config_obj(val2):
        self.assertEqual(config_obj.value, val2)

      self.assertEqual(config_obj.value, val1)

    self.assertEqual(config_obj.value, default)

  def test_config_update_validation(self):
    self.assertEqual(jax_test_enum_config.value, 'default')
    with self.assertRaisesRegex(ValueError, 'new enum value must be in.*'):
      jax.config.update('jax_test_enum_config', 'invalid')
    # Error should raise before changing the value
    self.assertEqual(jax_test_enum_config.value, 'default')

  def test_config_context_validation(self):
    self.assertEqual(jax_test_enum_config.value, 'default')
    with self.assertRaisesRegex(ValueError, 'new enum value must be in.*'):
      with jax_test_enum_config('invalid'):
        pass
    self.assertEqual(jax_test_enum_config.value, 'default')

  @parameterized.parameters(
      (jax_test_bool_config, InvalidBool(), TypeError),
      (jax_test_bool_config, 0, TypeError),
      (jax_test_bool_config, None, TypeError),
      (jax_test_bool_config, 'maybe', ValueError),
      (jax_test_optional_bool_config, InvalidBool(), TypeError),
      (jax_test_optional_bool_config, 0, TypeError),
      (jax_test_optional_bool_config, 'maybe', ValueError),
  )
  def test_bool_config_validation(self, cfg, bad_val, expected_exc):
    default = cfg.value
    with self.assertRaises(expected_exc):
      jax.config.update(cfg.name, bad_val)
    with self.assertRaises(expected_exc), cfg(bad_val):
      pass
    self.assertEqual(cfg.value, default)

  @parameterized.parameters(
      (jax_test_bool_config, 'false', False),
      (jax_test_bool_config, '0', False),
      (jax_test_bool_config, 'TRUE', True),
      (jax_test_optional_bool_config, 'no', False),
      (jax_test_optional_bool_config, 'true', True),
      (jax_test_optional_bool_config, None, None),
  )
  def test_bool_config_parsing(self, cfg, val, expected):
    with jtu.global_config_context(**{cfg.name: val}):
      self.assertIs(cfg.value, expected)
    with cfg(val):
      self.assertIs(cfg.value, expected)

  @parameterized.parameters(
      jax_test_int_config,
      jax_test_float_config,
  )
  def test_numeric_config_rejects_bool(self, cfg):
    # bool is a subclass of int, but True/False are not valid int/float
    # config values and must not be silently accepted as 1/0.
    default = cfg.value
    for bad_val in (True, False):
      with self.assertRaisesRegex(ValueError, 'must be None or of type'):
        jax.config.update(cfg.name, bad_val)
      with self.assertRaisesRegex(ValueError, 'must be None or of type'):
        with cfg(bad_val):
          pass
    self.assertEqual(cfg.value, default)

  def test_cloud_tpu_init(self):
    if not jtu.is_cloud_tpu():
      self.skipTest('Not running on a Cloud TPU VM.')

    # Context manager resets the jax_platforms config to its original value.
    with jtu.global_config_context(jax_platforms=None):
      cloud_tpu_init()
      self.assertEqual(config.jax_platforms.value, 'tpu,cpu')

    with jtu.global_config_context(jax_platforms='platform_A'):
      cloud_tpu_init()
      self.assertEqual(config.jax_platforms.value, 'platform_A')

  def test_trace_context_names(self):
    self.assertLen(config.trace_context_names(), len(config.trace_context()))

  def test_jaxpr_eqn_ctx_names(self):
    self.assertLen(config.jaxpr_eqn_ctx_names(), len(config.jaxpr_eqn_ctx_vals()))

  def test_config_decorator_reentrancy(self):
    cfg = jax_test_bool_config
    self.assertTrue(cfg.value)

    @cfg(False)
    def decorated_func(recurse):
      if recurse:
        decorated_func(False)

    # Call it with recursion
    decorated_func(True)

    # Outside, it should be restored to True
    self.assertTrue(cfg.value)

  def test_jit_config_snapshot_invalidation(self):
    # Verify that mutating an include_in_jit_key config globally or via a
    # thread-local context manager invalidates the cached JitConfigsSnapshot
    # and triggers a jit cache miss rather than a stale hit.
    cfg = jax_test_jit_key_config
    traces = []

    @jax.jit
    def f(x):
      traces.append(cfg.value)
      return x + (1 if cfg.value else 0)

    x = jax.numpy.int32(0)
    self.assertEqual(int(f(x)), 0)
    self.assertEqual(int(f(x)), 0)  # cache hit
    self.assertEqual(traces, [False])

    # Thread-local toggle must miss and retrace, then restore to cache hit.
    with cfg(True):
      self.assertEqual(int(f(x)), 1)
      self.assertEqual(int(f(x)), 1)
    self.assertEqual(traces, [False, True])
    self.assertEqual(int(f(x)), 0)
    self.assertEqual(traces, [False, True])

    # Global toggle must invalidate cached snapshots on this thread too.
    orig = cfg.value
    try:
      config.config.update('jax_test_jit_key_config', True)
      self.assertEqual(int(f(x)), 1)
      self.assertEqual(traces, [False, True])  # hits previously traced True
      config.config.update('jax_test_jit_key_config', False)
      self.assertEqual(int(f(x)), 0)
    finally:
      config.config.update('jax_test_jit_key_config', orig)

    # Multi-threaded isolation: thread-local override in worker thread must not
    # affect the main thread's cached snapshot.
    worker_results = []
    barrier = threading.Barrier(2)

    def worker():
      with cfg(True):
        barrier.wait()
        worker_results.append(int(f(x)))
        barrier.wait()

    t = threading.Thread(target=worker)
    t.start()
    barrier.wait()
    main_val = int(f(x))
    barrier.wait()
    t.join()
    self.assertEqual(main_val, 0)
    self.assertEqual(worker_results, [1])


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
