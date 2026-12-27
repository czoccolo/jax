/* Copyright 2026 The JAX Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef JAXLIB_CPU_INLINE_EXECUTOR_H_
#define JAXLIB_CPU_INLINE_EXECUTOR_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "nanobind/nanobind.h"
#include "jaxlib/py_executable.h"
#include "jaxlib/pytree.h"
#include "xla/backends/cpu/runtime/kernel_c_api.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/nb_numpy.h"
#include "xla/python/pjrt_ifrt/pjrt_client.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace jax {

// Pre-validated synchronous single-threaded inline execution plan for small,
// single-device XLA:CPU executables (<= 256 KiB total working set) composed
// exclusively of bounded-workgroup (<= 64 workgroups) KernelThunk and
// non-transposing CopyThunk steps.
//
// Thread-safe after construction: holds no mutable per-call state and no Python
// object references.
class CpuInlinePlan {
 public:
  static constexpr size_t kMaxInlineScratchAndOutputBytes = 256 * 1024;
  static constexpr uint64_t kMaxInlineWorkGroups = 64;

  ~CpuInlinePlan() = default;

  CpuInlinePlan(const CpuInlinePlan&) = delete;
  CpuInlinePlan& operator=(const CpuInlinePlan&) = delete;

  // Inspects `executable` and returns a plan if all compile-time eligibility
  // invariants hold, or nullptr if execution must use the standard IFRT path.
  static std::unique_ptr<CpuInlinePlan> TryBuild(
      const PyLoadedExecutable& executable,
      xla::ifrt::Device* single_data_device,
      absl::Span<const nanobind::object> in_shardings,
      absl::Span<const nanobind::object> out_avals,
      absl::Span<const xla::nb_dtype> out_dtypes,
      absl::Span<const std::vector<int64_t>> out_shapes,
      absl::Span<const nanobind::object> out_shardings);

  // Attempts synchronous inline execution on the calling thread.
  // Returns:
  // - `std::nullopt` if a runtime check declines inline execution (caller must
  //   fall back cleanly to the standard IFRT / cache-miss path).
  // - A non-OK `absl::Status` if an execution or device-buffer error occurred.
  // - The wrapped output `PyArray` or unflattened output PyTree on success.
  absl::StatusOr<std::optional<nanobind::object>> TryExecute(
      const PyLoadedExecutable& executable,
      const std::optional<xla::ifrt::DeviceListRef>& executable_devices,
      absl::Span<const nanobind::object> const_args,
      absl::Span<const nanobind::object> flat_dynamic_args,
      const std::vector<bool>& kept_var_bitvec, bool all_args_kept,
      bool enable_x64, absl::Span<const nanobind::object> out_avals,
      const std::vector<bool>& out_weak_types,
      absl::Span<const xla::nb_dtype> out_dtypes,
      absl::Span<const std::vector<int64_t>> out_shapes,
      absl::Span<const nanobind::object> out_shardings,
      const std::vector<bool>& out_committed, const PyTreeDef& out_pytree_def,
      bool single_leaf_output) const;

  // Attempts synchronous inline execution directly into 64B-aligned host NumPy
  // array(s), bypassing PjRtBuffer / ifrt::Array / PyArray allocation.
  absl::StatusOr<std::optional<nanobind::object>> TryExecuteNumpy(
      const std::optional<xla::ifrt::DeviceListRef>& executable_devices,
      absl::Span<const nanobind::object> const_args,
      absl::Span<const nanobind::object> flat_dynamic_args,
      const std::vector<bool>& kept_var_bitvec, bool all_args_kept,
      bool enable_x64, absl::Span<const xla::nb_dtype> out_dtypes,
      absl::Span<const std::vector<int64_t>> out_shapes,
      const PyTreeDef& out_pytree_def, bool single_leaf_output) const;

 private:
  CpuInlinePlan() = default;

  struct ParamSpec {
    xla::PrimitiveType element_type;
    size_t elem_bytes;
    size_t byte_size;
    absl::InlinedVector<int64_t, 4> dims;
  };

  struct OutputSpec {
    size_t byte_size = 0;
    std::shared_ptr<const xla::Shape> on_device_shape;
    std::shared_ptr<const xla::PjRtLayout> pjrt_layout;
    xla::ifrt::DType ifrt_dtype{xla::ifrt::DType::kInvalid};
    xla::ifrt::Shape ifrt_shape{{}};
    xla::ifrt::ShardingRef ifrt_sharding;
  };

  enum class AllocKind : uint8_t {
    kParameter,
    kPassthroughOutput,
    kConstant,
    kThreadLocal,
    kOutput,
    kScratch,
  };

  struct AllocSpec {
    AllocKind kind;
    int32_t param_index = -1;
    int32_t output_index = -1;
    size_t size = 0;
    size_t scratch_offset = 0;
    void* constant_ptr = nullptr;
    size_t constant_size = 0;
  };

  struct SliceSpec {
    int32_t alloc_index;
    size_t offset;
    size_t size;
  };

  enum class StepKind : uint8_t {
    kKernel,
    kCopy,
  };

  struct ThunkStep {
    StepKind kind;
    XLA_CPU_Kernel* kernel_fn = nullptr;
    XLA_CPU_NumWorkGroups num_workgroups = {1, 1, 1};
    uint32_t slices_begin = 0;
    uint32_t num_slices = 0;
    SliceSpec copy_src = {0, 0, 0};
    SliceSpec copy_dst = {0, 0, 0};
  };

  class AlignedArena;

  absl::StatusOr<bool> PrepareInputs(
      absl::Span<const nanobind::object> const_args,
      absl::Span<const nanobind::object> flat_dynamic_args,
      const std::vector<bool>& kept_var_bitvec, bool all_args_kept,
      bool enable_x64, AlignedArena& arena,
      absl::InlinedVector<const void*, 8>& param_ptrs,
      absl::InlinedVector<xla::CommonPjRtBuffer::ScopedHold, 4>& input_holds,
      int& out_host_device_puts) const;

  absl::Status ExecuteIntoRawBuffers(
      absl::Span<const void* const> param_ptrs,
      absl::Span<void* const> output_ptrs, void* scratch_base) const;

  std::shared_ptr<xla::PjRtLoadedExecutable> pjrt_loaded_exec_;
  xla::CommonPjRtLoadedExecutable* common_loaded_exec_ = nullptr;
  std::shared_ptr<xla::cpu::CpuExecutable> cpu_executable_;
  xla::ifrt::PjRtCompatibleClient* ifrt_pjrt_client_ = nullptr;
  xla::CommonPjRtClient* common_client_ = nullptr;
  xla::PjRtDevice* pjrt_device_ = nullptr;
  xla::PjRtMemorySpace* default_memory_space_ = nullptr;
  xla::ifrt::Device* ifrt_device_ = nullptr;

  std::vector<ParamSpec> params_;
  std::vector<OutputSpec> outputs_;
  std::vector<AllocSpec> allocs_;
  std::vector<std::unique_ptr<void, void (*)(void*)>> owned_aligned_constants_;
  std::vector<SliceSpec> kernel_slices_;
  std::vector<ThunkStep> steps_;
  size_t total_scratch_bytes_ = 0;
  size_t max_kernel_arity_ = 0;
  bool ftz_ = false;
};

}  // namespace jax

#endif  // JAXLIB_CPU_INLINE_EXECUTOR_H_
