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

#include "jaxlib/cpu_inline_executor.h"

#include <Python.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/config.h"  // IWYU pragma: keep
#include "absl/base/optimization.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "nanobind/nanobind.h"
#include "jaxlib/guard_lib.h"
#include "jaxlib/py_array.h"
#include "jaxlib/py_values.h"
#include "jaxlib/sharding.h"
#include "jaxlib/to_ifrt_sharding.h"
#include "xla/backends/cpu/constant_allocation.h"
#include "xla/backends/cpu/runtime/copy_thunk.h"
#include "xla/backends/cpu/runtime/function_library.h"
#include "xla/backends/cpu/runtime/kernel_c_api.h"
#include "xla/backends/cpu/runtime/kernel_thunk.h"
#include "xla/backends/cpu/runtime/thunk.h"
#include "xla/backends/cpu/runtime/thunk_executor.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/pjrt/abstract_tracked_device_buffer.h"
#include "xla/pjrt/c/pjrt_c_api_device_event.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/cpu/cpu_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/primitive_util.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/nb_numpy.h"
#include "xla/python/pjrt_ifrt/pjrt_array.h"
#include "xla/python/pjrt_ifrt/pjrt_client.h"
#include "xla/python/pjrt_ifrt/pjrt_device.h"
#include "xla/python/pjrt_ifrt/pjrt_dtype.h"
#include "xla/python/pjrt_ifrt/pjrt_executable.h"
#include "xla/python/types.h"
#include "xla/runtime/work_group.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/hlo_value.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/tsl/concurrency/async_value.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/python/lib/core/numpy.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/denormal.h"
#include "tsl/platform/setround.h"

namespace jax {

namespace {

namespace nb = nanobind;
namespace ifrt = xla::ifrt;

constexpr size_t kCpuAlign = 64;
constexpr int kMaxInlineStridedRank = 8;

alignas(kCpuAlign) constexpr uint8_t kZeroAlignedDummy[kCpuAlign] = {};

size_t RoundUp64(size_t n) {
  return (n + (kCpuAlign - 1)) & ~(kCpuAlign - 1);
}

void FreeAligned64(void* ptr) noexcept {
  ::operator delete(ptr, std::align_val_t{kCpuAlign});
}

xla::PrimitiveType Squash64BitType(xla::PrimitiveType type) {
  switch (type) {
    case xla::S64:
      return xla::S32;
    case xla::U64:
      return xla::U32;
    case xla::F64:
      return xla::F32;
    case xla::C128:
      return xla::C64;
    default:
      return type;
  }
}

bool IsSupportedDenseCContiguousShape(const xla::Shape& shape) {
  if (!shape.IsArray() || !shape.is_static()) {
    return false;
  }
  const xla::PrimitiveType elem_type = shape.element_type();
  if (!xla::primitive_util::IsArrayType(elem_type) ||
      xla::primitive_util::IsSubByteNonPredType(elem_type)) {
    return false;
  }
  if (!shape.has_layout()) {
    return false;
  }
  const xla::Layout& layout = shape.layout();
  if (!layout.tiles().empty() || layout.element_size_in_bits() != 0 ||
      layout.memory_space() != xla::Layout::kDefaultMemorySpace ||
      layout.tail_padding_alignment_in_elements() > 1) {
    return false;
  }
  return xla::LayoutUtil::IsMonotonicWithDim0Major(layout);
}

bool IsDefaultMemoryKindForSharding(nb::handle sharding,
                                    std::string_view default_kind) {
  ifrt::MemoryKind mk = GetMemoryKind(sharding);
  return mk.is_default() || mk.value() == default_kind;
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI
ABSL_ATTRIBUTE_ALWAYS_INLINE XLA_CPU_KernelError* InvokeCpuKernel(
    XLA_CPU_Kernel* kernel, const XLA_CPU_KernelCallFrame* frame) {
  return (*kernel)(frame);
}

}  // namespace

class CpuInlinePlan::AlignedArena {
 public:
  AlignedArena() = default;
  ~AlignedArena() {
    for (void* block : heap_blocks_) {
      FreeAligned64(block);
    }
  }

  AlignedArena(const AlignedArena&) = delete;
  AlignedArena& operator=(const AlignedArena&) = delete;

  void* Allocate(size_t bytes, size_t max_budget) {
    if (bytes > max_budget) {
      return nullptr;
    }
    const size_t padded = std::max<size_t>(kCpuAlign, RoundUp64(bytes));
    if (padded > max_budget || total_allocated_ > max_budget - padded) {
      return nullptr;
    }
    if (inline_offset_ + padded <= sizeof(inline_buf_)) {
      void* ptr = inline_buf_ + inline_offset_;
      inline_offset_ += padded;
      total_allocated_ += padded;
      return ptr;
    }
    void* block =
        ::operator new(padded, std::align_val_t{kCpuAlign}, std::nothrow);
    if (block == nullptr) {
      return nullptr;
    }
    heap_blocks_.push_back(block);
    total_allocated_ += padded;
    return block;
  }

 private:
  alignas(kCpuAlign) std::byte inline_buf_[4096];
  size_t inline_offset_ = 0;
  size_t total_allocated_ = 0;
  absl::InlinedVector<void*, 4> heap_blocks_;
};

/*static*/ std::unique_ptr<CpuInlinePlan> CpuInlinePlan::TryBuild(
    const PyLoadedExecutable& executable,
    xla::ifrt::Device* single_data_device,
    absl::Span<const nb::object> in_shardings,
    absl::Span<const nb::object> out_avals,
    absl::Span<const xla::nb_dtype> out_dtypes,
    absl::Span<const std::vector<int64_t>> out_shapes,
    absl::Span<const nb::object> out_shardings) {
#if defined(ABSL_HAVE_MEMORY_SANITIZER)
  return nullptr;
#endif
  if (single_data_device == nullptr) {
    return nullptr;
  }

  ifrt::LoadedExecutable* ifrt_exec = executable.ifrt_loaded_executable();
  auto* ifrt_pjrt_exec =
      ifrt::dyn_cast<ifrt::PjRtCompatibleLoadedExecutable>(ifrt_exec);
  if (ifrt_pjrt_exec == nullptr) {
    return nullptr;
  }
  auto* ifrt_pjrt_client =
      ifrt::dyn_cast<ifrt::PjRtCompatibleClient>(ifrt_exec->client());
  if (ifrt_pjrt_client == nullptr) {
    return nullptr;
  }
  auto* common_client =
      dynamic_cast<xla::CommonPjRtClient*>(ifrt_pjrt_client->pjrt_client());
  if (common_client == nullptr) {
    return nullptr;
  }

  std::shared_ptr<xla::PjRtLoadedExecutable> pjrt_loaded_shared =
      ifrt_pjrt_exec->shared_ptr_pjrt_loaded_executable();
  auto* common_loaded =
      dynamic_cast<xla::CommonPjRtLoadedExecutable*>(pjrt_loaded_shared.get());
  if (common_loaded == nullptr || common_loaded->IsDeleted() ||
      common_loaded->client() != common_client) {
    return nullptr;
  }
  if (common_loaded->addressable_devices().size() != 1) {
    return nullptr;
  }
  xla::PjRtDevice* pjrt_device = common_loaded->addressable_devices()[0];
  auto ifrt_dev_or = ifrt_pjrt_client->LookupPjRtDevice(pjrt_device);
  if (!ifrt_dev_or.ok() || *ifrt_dev_or != single_data_device) {
    return nullptr;
  }
  auto default_mem_or = pjrt_device->default_memory_space();
  if (!default_mem_or.ok() || *default_mem_or == nullptr ||
      !common_client->IsOnCpu(*default_mem_or)) {
    return nullptr;
  }
  xla::PjRtMemorySpace* default_mem = *default_mem_or;
  const int default_mem_kind_id = default_mem->kind_id();
  const std::string_view default_mem_kind = default_mem->kind();

  for (const nb::object& s : in_shardings) {
    if (!IsDefaultMemoryKindForSharding(s, default_mem_kind)) {
      return nullptr;
    }
  }
  for (const nb::object& s : out_shardings) {
    if (!IsDefaultMemoryKindForSharding(s, default_mem_kind)) {
      return nullptr;
    }
  }

  xla::CommonPjRtLoadedExecutable::DispatchInfo dispatch_info =
      common_loaded->GetDispatchInfo();
  if (!dispatch_info.parameters_that_may_be_donated.empty()) {
    return nullptr;
  }
  for (int kind_id : dispatch_info.parameter_memory_space_kind_ids) {
    if (kind_id != default_mem_kind_id) {
      return nullptr;
    }
  }
  for (int kind_id : dispatch_info.output_memory_space_kind_ids) {
    if (kind_id != default_mem_kind_id) {
      return nullptr;
    }
  }

  const auto& async_exec = common_loaded->executable();
  if (!async_exec.IsConcrete()) {
    return nullptr;
  }
  auto* pjrt_cpu_exec =
      dynamic_cast<xla::PjRtCpuExecutable*>(&async_exec.get());
  if (pjrt_cpu_exec == nullptr || pjrt_cpu_exec->num_replicas() != 1 ||
      pjrt_cpu_exec->num_partitions() != 1 ||
      pjrt_cpu_exec->compile_options().parameter_is_tupled_arguments) {
    return nullptr;
  }

  auto cpu_exec = std::dynamic_pointer_cast<xla::cpu::CpuExecutable>(
      pjrt_cpu_exec->cpu_executable());
  if (cpu_exec == nullptr || !cpu_exec->has_thunks() ||
      cpu_exec->has_ynn_fusions() || !cpu_exec->has_module()) {
    return nullptr;
  }
  xla::cpu::FunctionLibrary* fn_lib = cpu_exec->function_library();
  if (fn_lib == nullptr || fn_lib->is_msan_instrumented()) {
    return nullptr;
  }
  const xla::HloModule& module = cpu_exec->module();
  if (module.input_output_alias_config().OutputHasAnyAlias()) {
    return nullptr;
  }

  // Validate parameters.
  const auto& comp_layout = module.entry_computation_layout();
  const int num_params = comp_layout.parameter_count();
  if (num_params != static_cast<int>(in_shardings.size()) ||
      num_params !=
          static_cast<int>(dispatch_info.parameter_device_shapes.size()) ||
      num_params !=
          static_cast<int>(dispatch_info.input_buffer_sizes_in_bytes.size())) {
    return nullptr;
  }

  auto plan = std::unique_ptr<CpuInlinePlan>(new CpuInlinePlan());
  plan->pjrt_loaded_exec_ = std::move(pjrt_loaded_shared);
  plan->common_loaded_exec_ = common_loaded;
  plan->cpu_executable_ = cpu_exec;
  plan->ifrt_pjrt_client_ = ifrt_pjrt_client;
  plan->common_client_ = common_client;
  plan->pjrt_device_ = pjrt_device;
  plan->default_memory_space_ = default_mem;
  plan->ifrt_device_ = single_data_device;
  plan->ftz_ = module.config().debug_options().xla_cpu_ftz();

  plan->params_.reserve(num_params);
  size_t total_param_bytes = 0;
  for (int p = 0; p < num_params; ++p) {
    const xla::Shape& pshape = dispatch_info.parameter_device_shapes[p];
    if (!IsSupportedDenseCContiguousShape(pshape)) {
      return nullptr;
    }
    const int64_t byte_size_i64 = xla::ShapeUtil::ByteSizeOf(pshape);
    if (byte_size_i64 < 0 ||
        byte_size_i64 != dispatch_info.input_buffer_sizes_in_bytes[p]) {
      return nullptr;
    }
    const int64_t elem_bytes_i64 =
        xla::ShapeUtil::ByteSizeOfPrimitiveType(pshape.element_type());
    if (elem_bytes_i64 <= 0) {
      return nullptr;
    }
    const size_t param_bytes = static_cast<size_t>(byte_size_i64);
    if (param_bytes > kMaxInlineScratchAndOutputBytes ||
        total_param_bytes > kMaxInlineScratchAndOutputBytes - param_bytes) {
      return nullptr;
    }
    total_param_bytes += param_bytes;

    ParamSpec spec;
    spec.element_type = pshape.element_type();
    spec.elem_bytes = static_cast<size_t>(elem_bytes_i64);
    spec.byte_size = param_bytes;
    spec.dims.assign(pshape.dimensions().begin(), pshape.dimensions().end());
    plan->params_.push_back(std::move(spec));
  }

  // Validate outputs and resolve output BufferAllocation indices.
  const xla::Shape& result_shape = module.result_shape();
  absl::Span<const xla::Shape> flat_out_shapes =
      result_shape.IsTuple()
          ? absl::Span<const xla::Shape>(result_shape.tuple_shapes())
          : absl::Span<const xla::Shape>(&result_shape, 1);
  const size_t num_outputs = flat_out_shapes.size();
  if (num_outputs != out_avals.size() || num_outputs != out_dtypes.size() ||
      num_outputs != out_shapes.size() || num_outputs != out_shardings.size()) {
    return nullptr;
  }

  const xla::BufferAssignment& assignment = cpu_exec->buffer_assignment();
  const int num_allocs = static_cast<int>(assignment.Allocations().size());
  if (module.entry_computation() == nullptr ||
      module.entry_computation()->root_instruction() == nullptr) {
    return nullptr;
  }
  const xla::InstructionValueSet& root_value_set =
      assignment.dataflow_analysis().GetInstructionValueSet(
          module.entry_computation()->root_instruction());

  std::vector<std::shared_ptr<const xla::PjRtLayout>> ifrt_out_layouts;
  auto maybe_out_layouts = ifrt_exec->GetOutputLayouts();
  if (maybe_out_layouts.ok()) {
    if (maybe_out_layouts->size() != num_outputs) {
      return nullptr;
    }
    ifrt_out_layouts = *std::move(maybe_out_layouts);
  } else if (absl::IsUnimplemented(maybe_out_layouts.status())) {
    ifrt_out_layouts.resize(num_outputs, nullptr);
  } else {
    return nullptr;
  }

  std::vector<int32_t> output_index_for_alloc(num_allocs, -1);
  plan->outputs_.reserve(num_outputs);
  ifrt::ShardingRef single_ifrt_sharding = ifrt::SingleDeviceSharding::Create(
      single_data_device, ifrt::MemoryKind(default_mem_kind));

  for (size_t i = 0; i < num_outputs; ++i) {
    const xla::Shape& oshape = flat_out_shapes[i];
    if (!IsSupportedDenseCContiguousShape(oshape)) {
      return nullptr;
    }
    if (oshape.dimensions() != absl::MakeConstSpan(out_shapes[i])) {
      return nullptr;
    }
    auto py_prim_or = xla::DtypeToPrimitiveType(out_dtypes[i]);
    if (!py_prim_or.ok() || *py_prim_or != oshape.element_type()) {
      return nullptr;
    }
    auto ifrt_dtype_or = ifrt::ToDType(oshape.element_type());
    if (!ifrt_dtype_or.ok()) {
      return nullptr;
    }
    const int64_t out_bytes_i64 = xla::ShapeUtil::ByteSizeOf(oshape);
    const int64_t elem_bytes_i64 =
        xla::ShapeUtil::ByteSizeOfPrimitiveType(oshape.element_type());
    if (out_bytes_i64 < 0 || elem_bytes_i64 <= 0) {
      return nullptr;
    }

    xla::ShapeIndex shape_idx =
        result_shape.IsTuple()
            ? xla::ShapeIndex({static_cast<int64_t>(i)})
            : xla::ShapeIndex({});
    const xla::HloValueSet& sources = root_value_set.element(shape_idx);
    if (sources.values().size() != 1) {
      return nullptr;
    }
    const xla::HloValue* value_source = sources.values()[0];
    auto slice_or = assignment.GetUniqueSlice(value_source->instruction(),
                                              value_source->index());
    if (!slice_or.ok() || slice_or->offset() != 0 ||
        slice_or->size() != out_bytes_i64) {
      return nullptr;
    }
    const xla::BufferAllocation::Index alloc_idx = slice_or->index();
    if (alloc_idx < 0 || alloc_idx >= num_allocs) {
      return nullptr;
    }
    const xla::BufferAllocation& alloc = assignment.GetAllocation(alloc_idx);
    if (alloc.size() != out_bytes_i64 || alloc.is_constant() ||
        alloc.is_thread_local() || output_index_for_alloc[alloc_idx] != -1) {
      return nullptr;
    }
    output_index_for_alloc[alloc_idx] = static_cast<int32_t>(i);

    OutputSpec out_spec;
    out_spec.byte_size = static_cast<size_t>(out_bytes_i64);
    out_spec.on_device_shape = std::make_shared<const xla::Shape>(oshape);
    out_spec.pjrt_layout = std::move(ifrt_out_layouts[i]);
    out_spec.ifrt_dtype = *ifrt_dtype_or;
    out_spec.ifrt_shape = ifrt::Shape(out_shapes[i]);
    out_spec.ifrt_sharding = single_ifrt_sharding;
    plan->outputs_.push_back(std::move(out_spec));
  }

  // Classify all BufferAllocations and enforce the 256 KiB total working-set
  // cap (inputs + scratch + outputs) so large reductions still parallelize.
  plan->allocs_.resize(num_allocs);
  size_t total_output_and_temp_bytes = 0;
  size_t total_scratch_bytes = 0;
  const absl::Span<const xla::cpu::ConstantAllocation> constants =
      cpu_exec->constants();

  for (int a = 0; a < num_allocs; ++a) {
    const xla::BufferAllocation& alloc = assignment.GetAllocation(a);
    if (alloc.size() < 0) {
      return nullptr;
    }
    const size_t alloc_bytes = static_cast<size_t>(alloc.size());
    const int32_t out_idx = output_index_for_alloc[a];
    AllocSpec& spec = plan->allocs_[a];
    spec.size = alloc_bytes;

    if (alloc.is_entry_computation_parameter()) {
      if (alloc.is_thread_local() || !alloc.param_shape_index().empty()) {
        return nullptr;
      }
      const int64_t param_idx = alloc.parameter_number();
      if (param_idx < 0 || param_idx >= num_params ||
          alloc_bytes != plan->params_[param_idx].byte_size) {
        return nullptr;
      }
      spec.param_index = static_cast<int32_t>(param_idx);
      if (out_idx != -1) {
        spec.kind = AllocKind::kPassthroughOutput;
        spec.output_index = out_idx;
        total_output_and_temp_bytes += alloc_bytes;
      } else {
        spec.kind = AllocKind::kParameter;
      }
    } else if (alloc.is_constant()) {
      if (out_idx != -1) {
        return nullptr;
      }
      spec.kind = AllocKind::kConstant;
      if (static_cast<size_t>(a) < constants.size()) {
        xla::se::DeviceAddressBase addr = constants[a].AsDeviceAddress();
        spec.constant_ptr = addr.opaque();
        spec.constant_size = addr.size();
      } else {
        // Constants inlined directly into LLVM IR have no runtime entry in
        // `constants` and are never referenced by any thunk slice.
        spec.constant_ptr = nullptr;
        spec.constant_size = 0;
      }
      if (spec.constant_ptr == nullptr && alloc_bytes == 0) {
        spec.constant_ptr = const_cast<uint8_t*>(kZeroAlignedDummy);
      }
    } else if (alloc.is_thread_local()) {
      if (out_idx != -1) {
        return nullptr;
      }
      // XLA BufferAssignment creates `is_thread_local()` entries for fused
      // subcomputation intermediates (e.g. reduction accumulators) lowered
      // directly inside LLVM IR; PjRtCpuClient maps them to `(nullptr, 0)` and
      // no runtime thunk slice may reference them.
      spec.kind = AllocKind::kThreadLocal;
    } else if (out_idx != -1) {
      spec.kind = AllocKind::kOutput;
      spec.output_index = out_idx;
      total_output_and_temp_bytes += alloc_bytes;
    } else {
      spec.kind = AllocKind::kScratch;
      spec.scratch_offset = total_scratch_bytes;
      total_scratch_bytes +=
          RoundUp64(std::max<size_t>(alloc_bytes, size_t{1}));
      total_output_and_temp_bytes += alloc_bytes;
    }

    if (total_output_and_temp_bytes > kMaxInlineScratchAndOutputBytes ||
        total_param_bytes + total_output_and_temp_bytes >
            kMaxInlineScratchAndOutputBytes ||
        total_scratch_bytes > kMaxInlineScratchAndOutputBytes) {
      return nullptr;
    }
  }
  plan->total_scratch_bytes_ = total_scratch_bytes;

  // Validate ThunkExecutor sequence and pre-resolve kernel pointers.
  xla::cpu::ThunkExecutor& thunk_exec = cpu_exec->thunks();
  if (!thunk_exec.resource_uses().empty()) {
    return nullptr;
  }
  const xla::cpu::ThunkSequence& seq = thunk_exec.thunk_sequence();
  plan->steps_.reserve(seq.size());

  auto validate_slice = [&](const xla::BufferAllocation::Slice& slice,
                            uint64_t min_align, bool is_write,
                            SliceSpec& out_slice) -> bool {
    if (slice.allocation() == nullptr) {
      return false;
    }
    const xla::BufferAllocation::Index idx = slice.index();
    if (idx < 0 || idx >= num_allocs || slice.offset() < 0 ||
        slice.size() < 0) {
      return false;
    }
    AllocSpec& alloc_spec = plan->allocs_[idx];
    if (alloc_spec.kind == AllocKind::kThreadLocal) {
      return false;
    }
    const size_t offset = static_cast<size_t>(slice.offset());
    const size_t size = static_cast<size_t>(slice.size());
    if (offset > alloc_spec.size || size > alloc_spec.size - offset) {
      return false;
    }
    if (is_write && (alloc_spec.kind == AllocKind::kParameter ||
                     alloc_spec.kind == AllocKind::kConstant)) {
      return false;
    }
    if (alloc_spec.kind == AllocKind::kConstant) {
      if (size > 0) {
        if (alloc_spec.constant_ptr == nullptr ||
            offset > alloc_spec.constant_size ||
            size > alloc_spec.constant_size - offset) {
          return false;
        }
      } else if (alloc_spec.constant_ptr == nullptr) {
        alloc_spec.constant_ptr = const_cast<uint8_t*>(kZeroAlignedDummy);
      }
    }
    if (min_align > 1) {
      if ((min_align & (min_align - 1)) != 0 || min_align > kCpuAlign) {
        return false;
      }
      if ((offset & (min_align - 1)) != 0) {
        return false;
      }
      if (alloc_spec.kind == AllocKind::kConstant && size > 0) {
        const uintptr_t base_addr =
            reinterpret_cast<uintptr_t>(alloc_spec.constant_ptr);
        if ((base_addr & (kCpuAlign - 1)) != 0) {
          if (alloc_spec.constant_size > kMaxInlineScratchAndOutputBytes) {
            return false;
          }
          const size_t padded =
              std::max<size_t>(kCpuAlign, RoundUp64(alloc_spec.constant_size));
          void* aligned_copy = ::operator new(
              padded, std::align_val_t{kCpuAlign}, std::nothrow);
          if (aligned_copy == nullptr) {
            return false;
          }
          std::memcpy(aligned_copy, alloc_spec.constant_ptr,
                      alloc_spec.constant_size);
          plan->owned_aligned_constants_.emplace_back(aligned_copy,
                                                      &FreeAligned64);
          alloc_spec.constant_ptr = aligned_copy;
        }
      }
    }
    out_slice = SliceSpec{static_cast<int32_t>(idx), offset, size};
    return true;
  };

  for (const std::unique_ptr<xla::cpu::Thunk>& thunk : seq) {
    if (thunk == nullptr || !thunk->resource_uses().empty() ||
        !thunk->nested_thunks().empty()) {
      return nullptr;
    }
    if (thunk->kind() == xla::cpu::Thunk::Kind::kKernel) {
      const auto* kt =
          dynamic_cast<const xla::cpu::KernelThunkBase*>(thunk.get());
      if (kt == nullptr) {
        return nullptr;
      }
      const xla::NumWorkGroups& nw = kt->num_workgroups();
      if (nw.x == 0 || nw.y == 0 || nw.z == 0 ||
          nw.x > kMaxInlineWorkGroups || nw.y > kMaxInlineWorkGroups ||
          nw.z > kMaxInlineWorkGroups ||
          nw.x * nw.y * nw.z > kMaxInlineWorkGroups) {
        return nullptr;
      }
      const uint64_t min_align = kt->min_alignment().value_or(0);
      if (min_align > kCpuAlign ||
          (min_align > 1 && (min_align & (min_align - 1)) != 0)) {
        return nullptr;
      }
      auto kernel_or =
          fn_lib->ResolveFunction<xla::cpu::FunctionLibrary::Kernel>(
              kt->kernel_name());
      if (!kernel_or.ok() || *kernel_or == nullptr) {
        return nullptr;
      }

      const uint32_t begin =
          static_cast<uint32_t>(plan->kernel_slices_.size());
      for (const xla::ShapedSlice& arg_buf : kt->arguments_buffers()) {
        SliceSpec s;
        if (!validate_slice(arg_buf.slice, min_align, /*is_write=*/false, s)) {
          return nullptr;
        }
        plan->kernel_slices_.push_back(s);
      }
      for (const xla::ShapedSlice& res_buf : kt->results_buffers()) {
        SliceSpec s;
        if (!validate_slice(res_buf.slice, min_align, /*is_write=*/true, s)) {
          return nullptr;
        }
        plan->kernel_slices_.push_back(s);
      }
      const uint32_t arity =
          static_cast<uint32_t>(plan->kernel_slices_.size()) - begin;
      plan->max_kernel_arity_ =
          std::max<size_t>(plan->max_kernel_arity_, arity);

      ThunkStep step;
      step.kind = StepKind::kKernel;
      step.kernel_fn = *kernel_or;
      step.num_workgroups = XLA_CPU_NumWorkGroups{nw.x, nw.y, nw.z};
      step.slices_begin = begin;
      step.num_slices = arity;
      plan->steps_.push_back(step);
    } else if (thunk->kind() == xla::cpu::Thunk::Kind::kCopy) {
      const auto* ct = dynamic_cast<const xla::cpu::CopyThunk*>(thunk.get());
      if (ct == nullptr || ct->is_parallel() ||
          ct->src_shape() != ct->dst_shape() ||
          !IsSupportedDenseCContiguousShape(ct->src_shape())) {
        return nullptr;
      }
      const int64_t copy_bytes_i64 =
          xla::ShapeUtil::ByteSizeOf(ct->src_shape());
      if (copy_bytes_i64 < 0 || ct->src_buffer().size() != copy_bytes_i64 ||
          ct->dst_buffer().size() != copy_bytes_i64) {
        return nullptr;
      }
      SliceSpec src_s;
      SliceSpec dst_s;
      if (!validate_slice(ct->src_buffer(), /*min_align=*/0, /*is_write=*/false,
                          src_s) ||
          !validate_slice(ct->dst_buffer(), /*min_align=*/0, /*is_write=*/true,
                          dst_s)) {
        return nullptr;
      }
      ThunkStep step;
      step.kind = StepKind::kCopy;
      step.copy_src = src_s;
      step.copy_dst = dst_s;
      plan->steps_.push_back(step);
    } else {
      return nullptr;
    }
  }

  return plan;
}

namespace {

template <typename SrcT, typename DstT>
void SquashContiguousBuffer(const void* src, void* dst, size_t count) {
  const SrcT* s = static_cast<const SrcT*>(src);
  DstT* d = static_cast<DstT*>(dst);
  for (size_t i = 0; i < count; ++i) {
    d[i] = static_cast<DstT>(s[i]);
  }
}

void CopyStridedIntoContiguous(
    const char* src_base, absl::Span<const int64_t> dims,
    absl::Span<const ptrdiff_t> strides, size_t block_bytes, char* dst) {
  const int outer_ndim = static_cast<int>(dims.size());
  std::array<int64_t, kMaxInlineStridedRank> idx = {};
  ptrdiff_t src_offset = 0;
  size_t dst_offset = 0;

  while (true) {
    const char* s = src_base + src_offset;
    char* d = dst + dst_offset;
    switch (block_bytes) {
      case 1:
        *d = *s;
        break;
      case 2:
        std::memcpy(d, s, 2);
        break;
      case 4:
        std::memcpy(d, s, 4);
        break;
      case 8:
        std::memcpy(d, s, 8);
        break;
      case 16:
        std::memcpy(d, s, 16);
        break;
      default:
        std::memcpy(d, s, block_bytes);
        break;
    }
    dst_offset += block_bytes;

    int axis = outer_ndim - 1;
    for (; axis >= 0; --axis) {
      ++idx[axis];
      src_offset += strides[axis];
      if (idx[axis] < dims[axis]) {
        break;
      }
      src_offset -= strides[axis] * static_cast<ptrdiff_t>(dims[axis]);
      idx[axis] = 0;
    }
    if (axis < 0) {
      break;
    }
  }
}

}  // namespace

absl::StatusOr<bool> CpuInlinePlan::PrepareInputs(
    absl::Span<const nb::object> const_args,
    absl::Span<const nb::object> flat_dynamic_args,
    const std::vector<bool>& kept_var_bitvec, bool all_args_kept,
    bool enable_x64, AlignedArena& arena,
    absl::InlinedVector<const void*, 8>& param_ptrs,
    absl::InlinedVector<xla::CommonPjRtBuffer::ScopedHold, 4>& input_holds,
    int& out_host_device_puts) const {
  const int num_const_args = static_cast<int>(const_args.size());
  const int num_args =
      num_const_args + static_cast<int>(flat_dynamic_args.size());
  const int num_kept_args = static_cast<int>(params_.size());

  param_ptrs.resize(num_kept_args, nullptr);
  out_host_device_puts = 0;
  int host_device_puts = 0;
  bool transfer_guard_checked = false;

  PyObject* const py_array_type = PyArray::type().ptr();
  PyObject* const typed_int_type = GetTypedIntType();
  PyObject* const typed_float_type = GetTypedFloatType();
  PyObject* const typed_complex_type = GetTypedComplexType();
  PyObject* const typed_ndarray_type = GetTypedNdArrayType();

  auto check_host_transfer_guard = [&]() -> bool {
    if (transfer_guard_checked) {
      return true;
    }
    absl::Status s =
        ApplyTransferGuardToHostToDevice([] { return std::string(""); });
    if (!s.ok()) {
      return false;
    }
    transfer_guard_checked = true;
    return true;
  };

  auto extract_numpy_ndarray = [&](PyArrayObject* py_arr,
                                   const ParamSpec& param,
                                   bool squash_64bit) -> const void* {
    PyArray_Descr* descr = PyArray_DESCR(py_arr);
    if (descr == nullptr || !PyDataType_ISNOTSWAPPED(descr) ||
        PyDataType_HASFIELDS(descr) ||
        PyDataType_FLAGCHK(descr, NPY_ITEM_HASOBJECT)) {
      return nullptr;
    }
    if (PyArray_NDIM(py_arr) != static_cast<int>(param.dims.size())) {
      return nullptr;
    }
    for (size_t d = 0; d < param.dims.size(); ++d) {
      if (static_cast<int64_t>(PyArray_DIM(py_arr, static_cast<int>(d))) !=
          param.dims[d]) {
        return nullptr;
      }
    }
    auto prim_or = xla::DtypeToPrimitiveType(
        nb::borrow<xla::nb_dtype>(reinterpret_cast<PyObject*>(descr)));
    if (!prim_or.ok()) {
      return nullptr;
    }
    const xla::PrimitiveType raw_type = *prim_or;
    const xla::PrimitiveType eff_type =
        squash_64bit ? Squash64BitType(raw_type) : raw_type;
    if (eff_type != param.element_type) {
      return nullptr;
    }
    if (param.byte_size == 0) {
      return kZeroAlignedDummy;
    }

    const void* data = PyArray_DATA(py_arr);
    if (data == nullptr) {
      return nullptr;
    }

    if (raw_type != eff_type) {
      if (!PyArray_IS_C_CONTIGUOUS(py_arr)) {
        return nullptr;
      }
      void* staged =
          arena.Allocate(param.byte_size, kMaxInlineScratchAndOutputBytes);
      if (staged == nullptr) {
        return nullptr;
      }
      const size_t elem_count = param.byte_size / param.elem_bytes;
      switch (raw_type) {
        case xla::F64:
          SquashContiguousBuffer<double, float>(data, staged, elem_count);
          return staged;
        case xla::S64:
          SquashContiguousBuffer<int64_t, int32_t>(data, staged, elem_count);
          return staged;
        case xla::U64:
          SquashContiguousBuffer<uint64_t, uint32_t>(data, staged, elem_count);
          return staged;
        case xla::C128:
          SquashContiguousBuffer<double, float>(data, staged, elem_count * 2);
          return staged;
        default:
          return nullptr;
      }
    }

    if (PyArray_IS_C_CONTIGUOUS(py_arr)) {
      if ((reinterpret_cast<uintptr_t>(data) & (kCpuAlign - 1)) == 0) {
        return data;
      }
      void* staged =
          arena.Allocate(param.byte_size, kMaxInlineScratchAndOutputBytes);
      if (staged == nullptr) {
        return nullptr;
      }
      std::memcpy(staged, data, param.byte_size);
      return staged;
    }

    // Strided host array: coalesce contiguous inner axes and gather.
    const int ndim = PyArray_NDIM(py_arr);
    if (ndim > kMaxInlineStridedRank) {
      return nullptr;
    }
    size_t block_bytes = param.elem_bytes;
    int outer_ndim = ndim;
    while (outer_ndim > 0) {
      const int axis = outer_ndim - 1;
      const int64_t dim = param.dims[axis];
      const npy_intp stride = PyArray_STRIDE(py_arr, axis);
      if (dim == 1 || stride == static_cast<npy_intp>(block_bytes)) {
        block_bytes *= static_cast<size_t>(dim);
        --outer_ndim;
      } else {
        break;
      }
    }
    if (outer_ndim == 0) {
      if ((reinterpret_cast<uintptr_t>(data) & (kCpuAlign - 1)) == 0) {
        return data;
      }
      void* staged =
          arena.Allocate(param.byte_size, kMaxInlineScratchAndOutputBytes);
      if (staged == nullptr) {
        return nullptr;
      }
      std::memcpy(staged, data, param.byte_size);
      return staged;
    }

    std::array<int64_t, kMaxInlineStridedRank> outer_dims;
    std::array<ptrdiff_t, kMaxInlineStridedRank> outer_strides;
    for (int d = 0; d < outer_ndim; ++d) {
      outer_dims[d] = param.dims[d];
      outer_strides[d] = static_cast<ptrdiff_t>(PyArray_STRIDE(py_arr, d));
    }
    void* staged =
        arena.Allocate(param.byte_size, kMaxInlineScratchAndOutputBytes);
    if (staged == nullptr) {
      return nullptr;
    }
    CopyStridedIntoContiguous(
        static_cast<const char*>(data),
        absl::MakeConstSpan(outer_dims.data(), outer_ndim),
        absl::MakeConstSpan(outer_strides.data(), outer_ndim), block_bytes,
        static_cast<char*>(staged));
    return staged;
  };

  auto extract_numpy_scalar = [&](PyObject* obj, const ParamSpec& param,
                                  bool squash_64bit) -> const void* {
    if (!param.dims.empty()) {
      return nullptr;
    }
    PyArray_Descr* descr = PyArray_DescrFromScalar(obj);
    if (descr == nullptr) {
      PyErr_Clear();
      return nullptr;
    }
    xla::nb_dtype dtype =
        nb::steal<xla::nb_dtype>(reinterpret_cast<PyObject*>(descr));
    if (!PyDataType_ISNOTSWAPPED(descr) || PyDataType_HASFIELDS(descr) ||
        PyDataType_FLAGCHK(descr, NPY_ITEM_HASOBJECT)) {
      return nullptr;
    }
    auto prim_or = xla::DtypeToPrimitiveType(dtype);
    if (!prim_or.ok()) {
      return nullptr;
    }
    const xla::PrimitiveType raw_type = *prim_or;
    const xla::PrimitiveType eff_type =
        squash_64bit ? Squash64BitType(raw_type) : raw_type;
    if (eff_type != param.element_type) {
      return nullptr;
    }
    void* slot =
        arena.Allocate(param.byte_size, kMaxInlineScratchAndOutputBytes);
    if (slot == nullptr) {
      return nullptr;
    }
    if (PyTypeNum_ISUSERDEF(descr->type_num)) {
      if (raw_type != eff_type ||
          static_cast<size_t>(PyDataType_ELSIZE(descr)) != param.byte_size) {
        return nullptr;
      }
      void* ext_ptr = nullptr;
      PyArray_ScalarAsCtype(obj, &ext_ptr);
      if (ext_ptr == nullptr) {
        return nullptr;
      }
      std::memcpy(slot, ext_ptr, param.byte_size);
      return slot;
    }
    if (raw_type == eff_type) {
      PyArray_ScalarAsCtype(obj, slot);
      return slot;
    }
    switch (raw_type) {
      case xla::F64: {
        double v = 0.0;
        PyArray_ScalarAsCtype(obj, &v);
        float f = static_cast<float>(v);
        std::memcpy(slot, &f, sizeof(float));
        return slot;
      }
      case xla::S64: {
        int64_t v = 0;
        PyArray_ScalarAsCtype(obj, &v);
        int32_t s = static_cast<int32_t>(v);
        std::memcpy(slot, &s, sizeof(int32_t));
        return slot;
      }
      case xla::U64: {
        uint64_t v = 0;
        PyArray_ScalarAsCtype(obj, &v);
        uint32_t u = static_cast<uint32_t>(v);
        std::memcpy(slot, &u, sizeof(uint32_t));
        return slot;
      }
      case xla::C128: {
        double v[2] = {0.0, 0.0};
        PyArray_ScalarAsCtype(obj, v);
        float f[2] = {static_cast<float>(v[0]), static_cast<float>(v[1])};
        std::memcpy(slot, f, sizeof(f));
        return slot;
      }
      default:
        return nullptr;
    }
  };

  int dce_i = 0;
  for (int i = 0; i < num_args && dce_i < num_kept_args; ++i) {
    if (!all_args_kept &&
        (static_cast<size_t>(i) >= kept_var_bitvec.size() ||
         !kept_var_bitvec[i])) {
      continue;
    }
    const int param_idx = dce_i++;
    const ParamSpec& param = params_[param_idx];
    const nb::object& arg =
        i < num_const_args ? const_args[i]
                           : flat_dynamic_args[i - num_const_args];
    PyObject* const raw_obj = arg.ptr();
    PyObject* const type_ptr = reinterpret_cast<PyObject*>(Py_TYPE(raw_obj));

    if (type_ptr == py_array_type) {
      PyArray py_array = nb::borrow<PyArray>(arg);
      if (nb::cast<const Sharding*>(py_array.sharding())->num_devices() != 1) {
        return false;
      }
      ifrt::ArrayRef ifrt_array_ref = py_array.ifrt_array_ref();
      if (ifrt_array_ref == nullptr) {
        return false;
      }
      const ifrt::Sharding& ifrt_sharding = ifrt_array_ref->sharding();
      if (ifrt_sharding.devices()->empty() ||
          ifrt_sharding.devices()->devices().front() != ifrt_device_) {
        return false;
      }
      const ifrt::MemoryKind& mk = ifrt_sharding.memory_kind();
      if (!mk.is_default() && mk.value() != default_memory_space_->kind()) {
        return false;
      }
      auto* pjrt_arr =
          ifrt::dyn_cast<ifrt::PjRtCompatibleArray>(ifrt_array_ref.get());
      if (pjrt_arr == nullptr) {
        return false;
      }
      absl::Span<const std::shared_ptr<xla::PjRtBuffer>> pjrt_bufs =
          pjrt_arr->pjrt_buffers();
      if (pjrt_bufs.size() != 1 || pjrt_bufs[0] == nullptr) {
        return false;
      }
      auto* common_buf =
          dynamic_cast<xla::CommonPjRtBuffer*>(pjrt_bufs[0].get());
      if (common_buf == nullptr ||
          common_buf->memory_space() != default_memory_space_) {
        return false;
      }
      const xla::Shape& buf_shape = common_buf->on_device_shape();
      if (buf_shape.element_type() != param.element_type ||
          buf_shape.dimensions() != absl::MakeConstSpan(param.dims) ||
          !IsSupportedDenseCContiguousShape(buf_shape)) {
        return false;
      }

      xla::CommonPjRtBuffer::ScopedHold hold = common_buf->GetBufferWithHold(
          xla::CommonPjRtBuffer::ScopedHold::kUsage);
      if (!hold.ok()) {
        return hold.status();
      }
      for (const xla::PjRtDeviceEventRef& ev :
           hold.buffer()->definition_events()) {
        if (!ev) {
          continue;
        }
        if (ABSL_PREDICT_FALSE(ev.state() ==
                               PJRT_DeviceEvent_State_Unavailable)) {
          xla::PjRtDeviceEventRef ev_copy = ev;
          if (tsl::AsyncValue* av = ev_copy.async_value()) {
            nb::gil_scoped_release release;
            tsl::BlockUntilReady(av);
          } else {
            absl::Notification done;
            ev_copy.AndThen([&done]() { done.Notify(); });
            nb::gil_scoped_release release;
            done.WaitForNotification();
          }
        }
        if (std::optional<absl::Status> err = ev.GetErrorIfPresent()) {
          return *std::move(err);
        }
      }

      const xla::PjRtRawBufferRef& raw_buf = hold.buffer()->raw_buffer();
      if (!raw_buf || raw_buf->GetOnDeviceSizeInBytes() < param.byte_size) {
        return false;
      }
      if (xla::PjRtDeviceEventPtr raw_ev = raw_buf->GetRawBufferAsyncValue();
          raw_ev && raw_ev.state() == PJRT_DeviceEvent_State_Unavailable) {
        xla::PjRtDeviceEventRef ev_copy = raw_ev.CopyRef();
        if (tsl::AsyncValue* av = ev_copy.async_value()) {
          nb::gil_scoped_release release;
          tsl::BlockUntilReady(av);
        } else {
          absl::Notification done;
          ev_copy.AndThen([&done]() { done.Notify(); });
          nb::gil_scoped_release release;
          done.WaitForNotification();
        }
        if (std::optional<absl::Status> err = ev_copy.GetErrorIfPresent()) {
          return *std::move(err);
        }
      }
      const void* ptr = raw_buf->OpaqueDeviceMemoryDataPointer();
      if (param.byte_size == 0) {
        param_ptrs[param_idx] = kZeroAlignedDummy;
      } else if (ptr != nullptr &&
                 (reinterpret_cast<uintptr_t>(ptr) & (kCpuAlign - 1)) == 0) {
        param_ptrs[param_idx] = ptr;
      } else if (ptr != nullptr) {
        void* staged =
            arena.Allocate(param.byte_size, kMaxInlineScratchAndOutputBytes);
        if (staged == nullptr) {
          return false;
        }
        std::memcpy(staged, ptr, param.byte_size);
        param_ptrs[param_idx] = staged;
      } else {
        return false;
      }
      input_holds.push_back(std::move(hold));
      continue;
    }

    // Host value: enforce transfer_guard before extracting host bytes.
    if (!check_host_transfer_guard()) {
      return false;
    }
    ++host_device_puts;

    if (type_ptr == reinterpret_cast<PyObject*>(&PyArray_Type)) {
      const void* ptr = extract_numpy_ndarray(
          reinterpret_cast<PyArrayObject*>(raw_obj), param, !enable_x64);
      if (ptr == nullptr) {
        return false;
      }
      param_ptrs[param_idx] = ptr;
      continue;
    }

    if (type_ptr == typed_ndarray_type) {
      const void* ptr = nullptr;
      if (PyArray_Check(raw_obj)) {
        ptr = extract_numpy_ndarray(reinterpret_cast<PyArrayObject*>(raw_obj),
                                    param, /*squash_64bit=*/false);
      } else {
        nb::object inner = arg.attr("val");
        if (PyArray_Check(inner.ptr())) {
          ptr = extract_numpy_ndarray(
              reinterpret_cast<PyArrayObject*>(inner.ptr()), param,
              /*squash_64bit=*/false);
        } else if (PyArray_CheckScalar(inner.ptr())) {
          ptr =
              extract_numpy_scalar(inner.ptr(), param, /*squash_64bit=*/false);
        }
      }
      if (ptr == nullptr) {
        return false;
      }
      param_ptrs[param_idx] = ptr;
      continue;
    }

    if (type_ptr == reinterpret_cast<PyObject*>(&PyFloat_Type) ||
        type_ptr == typed_float_type) {
      if (!param.dims.empty()) {
        return false;
      }
      const double val = PyFloat_AS_DOUBLE(raw_obj);
      void* slot =
          arena.Allocate(param.byte_size, kMaxInlineScratchAndOutputBytes);
      if (slot == nullptr) {
        return false;
      }
      if (param.element_type == xla::F64 && param.byte_size == sizeof(double)) {
        std::memcpy(slot, &val, sizeof(double));
      } else if (param.element_type == xla::F32 &&
                 param.byte_size == sizeof(float)) {
        const float f = static_cast<float>(val);
        std::memcpy(slot, &f, sizeof(float));
      } else {
        return false;
      }
      param_ptrs[param_idx] = slot;
      continue;
    }

    if (type_ptr == reinterpret_cast<PyObject*>(&PyLong_Type) ||
        type_ptr == typed_int_type) {
      if (!param.dims.empty()) {
        return false;
      }
      int overflow = 0;
      const long long v = PyLong_AsLongLongAndOverflow(raw_obj, &overflow);
      if (overflow != 0 || PyErr_Occurred()) {
        PyErr_Clear();
        return false;
      }
      void* slot =
          arena.Allocate(param.byte_size, kMaxInlineScratchAndOutputBytes);
      if (slot == nullptr) {
        return false;
      }
      if (param.element_type == xla::S64 &&
          param.byte_size == sizeof(int64_t)) {
        const int64_t s = static_cast<int64_t>(v);
        std::memcpy(slot, &s, sizeof(int64_t));
      } else if (param.element_type == xla::S32 &&
                 param.byte_size == sizeof(int32_t)) {
        if (v < INT32_MIN || v > INT32_MAX) {
          return false;
        }
        const int32_t s = static_cast<int32_t>(v);
        std::memcpy(slot, &s, sizeof(int32_t));
      } else {
        return false;
      }
      param_ptrs[param_idx] = slot;
      continue;
    }

    if (type_ptr == reinterpret_cast<PyObject*>(&PyBool_Type)) {
      if (!param.dims.empty() || param.element_type != xla::PRED ||
          param.byte_size != 1) {
        return false;
      }
      void* slot = arena.Allocate(1, kMaxInlineScratchAndOutputBytes);
      if (slot == nullptr) {
        return false;
      }
      const uint8_t b = (raw_obj == Py_True) ? 1 : 0;
      std::memcpy(slot, &b, 1);
      param_ptrs[param_idx] = slot;
      continue;
    }

    if (type_ptr == reinterpret_cast<PyObject*>(&PyComplex_Type) ||
        type_ptr == typed_complex_type) {
      if (!param.dims.empty()) {
        return false;
      }
      const Py_complex c = PyComplex_AsCComplex(raw_obj);
      if (PyErr_Occurred()) {
        PyErr_Clear();
        return false;
      }
      void* slot =
          arena.Allocate(param.byte_size, kMaxInlineScratchAndOutputBytes);
      if (slot == nullptr) {
        return false;
      }
      if (param.element_type == xla::C128 &&
          param.byte_size == 2 * sizeof(double)) {
        const double re_im[2] = {c.real, c.imag};
        std::memcpy(slot, re_im, sizeof(re_im));
      } else if (param.element_type == xla::C64 &&
                 param.byte_size == 2 * sizeof(float)) {
        const float re_im[2] = {static_cast<float>(c.real),
                                static_cast<float>(c.imag)};
        std::memcpy(slot, re_im, sizeof(re_im));
      } else {
        return false;
      }
      param_ptrs[param_idx] = slot;
      continue;
    }

    if (PyArray_CheckScalar(raw_obj)) {
      const void* ptr = extract_numpy_scalar(raw_obj, param, !enable_x64);
      if (ptr == nullptr) {
        return false;
      }
      param_ptrs[param_idx] = ptr;
      continue;
    }

    return false;
  }

  if (dce_i != num_kept_args) {
    return false;
  }
  out_host_device_puts = host_device_puts;
  return true;
}

absl::Status CpuInlinePlan::ExecuteIntoRawBuffers(
    absl::Span<const void* const> param_ptrs,
    absl::Span<void* const> output_ptrs, void* scratch_base) const {
  absl::InlinedVector<void*, 16> alloc_ptrs(allocs_.size(), nullptr);
  char* scratch_bytes = static_cast<char*>(scratch_base);

  for (size_t a = 0; a < allocs_.size(); ++a) {
    const AllocSpec& spec = allocs_[a];
    switch (spec.kind) {
      case AllocKind::kParameter:
        alloc_ptrs[a] = const_cast<void*>(param_ptrs[spec.param_index]);
        break;
      case AllocKind::kPassthroughOutput: {
        void* dst = output_ptrs[spec.output_index];
        const void* src = param_ptrs[spec.param_index];
        if (spec.size > 0 && dst != src) {
          std::memcpy(dst, src, spec.size);
        }
        alloc_ptrs[a] =
            spec.size == 0 ? const_cast<uint8_t*>(kZeroAlignedDummy) : dst;
        break;
      }
      case AllocKind::kConstant:
        alloc_ptrs[a] = spec.constant_ptr;
        break;
      case AllocKind::kThreadLocal:
        alloc_ptrs[a] = nullptr;
        break;
      case AllocKind::kOutput: {
        void* dst = output_ptrs[spec.output_index];
        alloc_ptrs[a] =
            spec.size == 0 ? const_cast<uint8_t*>(kZeroAlignedDummy) : dst;
        break;
      }
      case AllocKind::kScratch:
        alloc_ptrs[a] = scratch_bytes + spec.scratch_offset;
        break;
    }
  }

  std::optional<tsl::port::ScopedFlushDenormal> flush;
  std::optional<tsl::port::ScopedDontFlushDenormal> dont_flush;
  if (ftz_) {
    flush.emplace();
  } else {
    dont_flush.emplace();
  }
  tsl::port::ScopedSetRound round(FE_TONEAREST);

  constexpr XLA_CPU_NumWorkGroups kOneWorkGroup = {1, 1, 1};
  constexpr XLA_CPU_WorkGroupId kZeroWorkGroupId = {0, 0, 0};
  absl::InlinedVector<XLA_CPU_KernelArg, 8> kernel_args(max_kernel_arity_);

  for (const ThunkStep& step : steps_) {
    if (step.kind == StepKind::kKernel) {
      const SliceSpec* slices = &kernel_slices_[step.slices_begin];
      for (uint32_t j = 0; j < step.num_slices; ++j) {
        const SliceSpec& s = slices[j];
        kernel_args[j].data =
            static_cast<char*>(alloc_ptrs[s.alloc_index]) + s.offset;
        kernel_args[j].size = s.size;
      }
      if (step.num_workgroups.x == 1 && step.num_workgroups.y == 1 &&
          step.num_workgroups.z == 1) {
        const XLA_CPU_KernelCallFrame frame = {
            &kOneWorkGroup, &kZeroWorkGroupId, step.num_slices,
            kernel_args.data()};
        XLA_CPU_KernelError* err = InvokeCpuKernel(step.kernel_fn, &frame);
        if (ABSL_PREDICT_FALSE(err != nullptr)) {
          return absl::InternalError(
              "XLA:CPU host kernel returned an error during inline execution.");
        }
      } else {
        XLA_CPU_WorkGroupId wg_id = {0, 0, 0};
        const XLA_CPU_KernelCallFrame frame = {
            &step.num_workgroups, &wg_id, step.num_slices, kernel_args.data()};
        for (uint64_t z = 0; z < step.num_workgroups.z; ++z) {
          wg_id.z = z;
          for (uint64_t y = 0; y < step.num_workgroups.y; ++y) {
            wg_id.y = y;
            for (uint64_t x = 0; x < step.num_workgroups.x; ++x) {
              wg_id.x = x;
              XLA_CPU_KernelError* err =
                  InvokeCpuKernel(step.kernel_fn, &frame);
              if (ABSL_PREDICT_FALSE(err != nullptr)) {
                return absl::InternalError(
                    "XLA:CPU host kernel returned an error during inline "
                    "execution.");
              }
            }
          }
        }
      }
    } else {
      if (step.copy_src.size > 0) {
        const char* src =
            static_cast<const char*>(alloc_ptrs[step.copy_src.alloc_index]) +
            step.copy_src.offset;
        char* dst = static_cast<char*>(alloc_ptrs[step.copy_dst.alloc_index]) +
                    step.copy_dst.offset;
        if (dst != src) {
          std::memmove(dst, src, step.copy_src.size);
        }
      }
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<std::optional<nb::object>> CpuInlinePlan::TryExecute(
    const PyLoadedExecutable& executable,
    const std::optional<xla::ifrt::DeviceListRef>& executable_devices,
    absl::Span<const nb::object> const_args,
    absl::Span<const nb::object> flat_dynamic_args,
    const std::vector<bool>& kept_var_bitvec, bool all_args_kept,
    bool enable_x64, absl::Span<const nb::object> out_avals,
    const std::vector<bool>& out_weak_types,
    absl::Span<const xla::nb_dtype> out_dtypes,
    absl::Span<const std::vector<int64_t>> out_shapes,
    absl::Span<const nb::object> out_shardings,
    const std::vector<bool>& out_committed, const PyTreeDef& out_pytree_def,
    bool single_leaf_output) const {
  if (ABSL_PREDICT_FALSE(common_loaded_exec_->IsDeleted())) {
    return std::nullopt;
  }

  AlignedArena arena;
  absl::InlinedVector<const void*, 8> param_ptrs;
  absl::InlinedVector<xla::CommonPjRtBuffer::ScopedHold, 4> input_holds;
  int host_device_puts = 0;
  ABSL_ASSIGN_OR_RETURN(
      bool inputs_ok,
      PrepareInputs(const_args, flat_dynamic_args, kept_var_bitvec,
                    all_args_kept, enable_x64, arena, param_ptrs, input_holds,
                    host_device_puts));
  if (!inputs_ok) {
    return std::nullopt;
  }

  if (executable_devices.has_value()) {
    ABSL_RETURN_IF_ERROR(CheckThreadGuard(*executable_devices));
  }

  void* scratch_base = nullptr;
  if (total_scratch_bytes_ > 0) {
    scratch_base = arena.Allocate(total_scratch_bytes_,
                                  2 * kMaxInlineScratchAndOutputBytes);
    if (scratch_base == nullptr) {
      return absl::ResourceExhaustedError(
          "Failed to allocate scratch memory for inline CPU execution.");
    }
  }

  const size_t num_outputs = outputs_.size();
  absl::InlinedVector<xla::PjRtRawBufferRef, 4> raw_outputs;
  absl::InlinedVector<void*, 4> output_ptrs;
  raw_outputs.reserve(num_outputs);
  output_ptrs.reserve(num_outputs);

  for (size_t i = 0; i < num_outputs; ++i) {
    ABSL_ASSIGN_OR_RETURN(
        xla::PjRtRawBufferRef raw_buf,
        common_client_->AllocateRawBuffer(
            default_memory_space_, outputs_[i].byte_size,
            /*retry_on_oom=*/true, /*allocate_after=*/{}));
    void* out_ptr = raw_buf->OpaqueDeviceMemoryDataPointer();
    if (outputs_[i].byte_size > 0 &&
        (out_ptr == nullptr ||
         (reinterpret_cast<uintptr_t>(out_ptr) & (kCpuAlign - 1)) != 0)) {
      return std::nullopt;
    }
    output_ptrs.push_back(out_ptr);
    raw_outputs.push_back(std::move(raw_buf));
  }

  if (host_device_puts > 0) {
    IncrementDevicePutWithDeviceCount(host_device_puts);
  }

  ABSL_RETURN_IF_ERROR(
      ExecuteIntoRawBuffers(param_ptrs, output_ptrs, scratch_base));

  // Release input usage holds immediately now that synchronous kernels are
  // complete.
  input_holds.clear();

  auto make_ifrt_array =
      [&](size_t i) -> absl::StatusOr<xla::ifrt::ArrayRef> {
    const OutputSpec& spec = outputs_[i];
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtBuffer> pjrt_buf,
        common_client_->DefineBuffer(
            spec.on_device_shape, default_memory_space_,
            std::move(raw_outputs[i]),
            absl::InlinedVector<xla::PjRtDeviceEventRef, 2>{}));
    ifrt::PjRtArray::PjRtBuffers bufs;
    bufs.push_back(std::shared_ptr<xla::PjRtBuffer>(std::move(pjrt_buf)));
    return ifrt::PjRtArray::Create(
        ifrt_pjrt_client_, spec.ifrt_dtype, spec.ifrt_shape, spec.ifrt_sharding,
        std::move(bufs), spec.pjrt_layout);
  };

  if (single_leaf_output && num_outputs == 1) {
    ABSL_ASSIGN_OR_RETURN(ifrt::ArrayRef arr, make_ifrt_array(0));
    return nb::object(PyArray(out_avals[0], out_weak_types[0], out_dtypes[0],
                              out_shapes[0], out_shardings[0],
                              executable.client(), std::move(arr),
                              /*committed=*/out_committed.at(0)));
  }

  absl::InlinedVector<nb::object, 4> py_outputs;
  py_outputs.reserve(num_outputs);
  for (size_t i = 0; i < num_outputs; ++i) {
    ABSL_ASSIGN_OR_RETURN(ifrt::ArrayRef arr, make_ifrt_array(i));
    py_outputs.push_back(PyArray(out_avals[i], out_weak_types[i], out_dtypes[i],
                                 out_shapes[i], out_shardings[i],
                                 executable.client(), std::move(arr),
                                 /*committed=*/out_committed.at(i)));
  }
  return nb::steal<nb::object>(
      out_pytree_def.Unflatten(py_outputs).release().ptr());
}

namespace {

void FreeAligned64Capsule(PyObject* cap) noexcept {
#if PY_VERSION_HEX >= 0x030C0000
  PyObject* exc = PyErr_GetRaisedException();
  void* ptr = PyCapsule_GetPointer(cap, nullptr);
  if (ptr != nullptr) {
    FreeAligned64(ptr);
  }
  PyErr_SetRaisedException(exc);
#else
  PyObject *err_type = nullptr, *err_value = nullptr, *err_tb = nullptr;
  PyErr_Fetch(&err_type, &err_value, &err_tb);
  void* ptr = PyCapsule_GetPointer(cap, nullptr);
  if (ptr != nullptr) {
    FreeAligned64(ptr);
  }
  PyErr_Restore(err_type, err_value, err_tb);
#endif
}

}  // namespace

absl::StatusOr<std::optional<nb::object>> CpuInlinePlan::TryExecuteNumpy(
    const std::optional<xla::ifrt::DeviceListRef>& executable_devices,
    absl::Span<const nb::object> const_args,
    absl::Span<const nb::object> flat_dynamic_args,
    const std::vector<bool>& kept_var_bitvec, bool all_args_kept,
    bool enable_x64, absl::Span<const xla::nb_dtype> out_dtypes,
    absl::Span<const std::vector<int64_t>> out_shapes,
    const PyTreeDef& out_pytree_def, bool single_leaf_output) const {
  if (ABSL_PREDICT_FALSE(common_loaded_exec_->IsDeleted())) {
    return std::nullopt;
  }

  AlignedArena arena;
  absl::InlinedVector<const void*, 8> param_ptrs;
  absl::InlinedVector<xla::CommonPjRtBuffer::ScopedHold, 4> input_holds;
  int host_device_puts = 0;
  ABSL_ASSIGN_OR_RETURN(
      bool inputs_ok,
      PrepareInputs(const_args, flat_dynamic_args, kept_var_bitvec,
                    all_args_kept, enable_x64, arena, param_ptrs, input_holds,
                    host_device_puts));
  if (!inputs_ok) {
    return std::nullopt;
  }

  if (executable_devices.has_value()) {
    ABSL_RETURN_IF_ERROR(CheckThreadGuard(*executable_devices));
  }

  void* scratch_base = nullptr;
  if (total_scratch_bytes_ > 0) {
    scratch_base = arena.Allocate(total_scratch_bytes_,
                                  2 * kMaxInlineScratchAndOutputBytes);
    if (scratch_base == nullptr) {
      return absl::ResourceExhaustedError(
          "Failed to allocate scratch memory for inline CPU execution.");
    }
  }

  const size_t num_outputs = outputs_.size();
  using AlignedOwner = std::unique_ptr<void, void (*)(void*)>;
  absl::InlinedVector<AlignedOwner, 4> owned_outputs;
  absl::InlinedVector<void*, 4> output_ptrs;
  owned_outputs.reserve(num_outputs);
  output_ptrs.reserve(num_outputs);

  for (size_t i = 0; i < num_outputs; ++i) {
    const size_t alloc_bytes =
        std::max<size_t>(kCpuAlign, RoundUp64(outputs_[i].byte_size));
    void* buf =
        ::operator new(alloc_bytes, std::align_val_t{kCpuAlign}, std::nothrow);
    if (buf == nullptr) {
      return absl::ResourceExhaustedError(
          "Failed to allocate aligned NumPy output buffer.");
    }
    owned_outputs.emplace_back(buf, &FreeAligned64);
    output_ptrs.push_back(buf);
  }

  if (host_device_puts > 0) {
    IncrementDevicePutWithDeviceCount(host_device_puts);
  }

  ABSL_RETURN_IF_ERROR(
      ExecuteIntoRawBuffers(param_ptrs, output_ptrs, scratch_base));

  input_holds.clear();

  // Note: XLA:CPU buffers live in host memory (matching PyArray's zero-copy
  // host buffer path in py_array.cc), so materializing a CPU result as an
  // np.ndarray incurs no device-to-host transfer under transfer_guard.
  auto make_numpy_array = [&](size_t i) -> nb::object {
    void* raw_ptr = owned_outputs[i].get();
    PyObject* cap = PyCapsule_New(raw_ptr, nullptr, &FreeAligned64Capsule);
    if (cap == nullptr) {
      throw nb::python_error();
    }
    owned_outputs[i].release();
    nb::object cap_obj = nb::steal<nb::object>(cap);
    const int64_t dummy_dim = 0;
    absl::Span<const int64_t> shape_span =
        out_shapes[i].empty() ? absl::Span<const int64_t>(&dummy_dim, 0)
                              : absl::MakeConstSpan(out_shapes[i]);
    xla::nb_numpy_ndarray arr(out_dtypes[i], shape_span, std::nullopt, raw_ptr,
                              cap_obj);
    PyArray_CLEARFLAGS(reinterpret_cast<PyArrayObject*>(arr.ptr()),
                       NPY_ARRAY_WRITEABLE);
    return std::move(arr);
  };

  if (single_leaf_output && num_outputs == 1) {
    return make_numpy_array(0);
  }

  absl::InlinedVector<nb::object, 4> py_outputs;
  py_outputs.reserve(num_outputs);
  for (size_t i = 0; i < num_outputs; ++i) {
    py_outputs.push_back(make_numpy_array(i));
  }
  return nb::steal<nb::object>(
      out_pytree_def.Unflatten(py_outputs).release().ptr());
}

}  // namespace jax
