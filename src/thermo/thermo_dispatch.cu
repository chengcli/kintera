// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <c10/cuda/CUDAGuard.h>

// kintera
#include <kintera/utils/user_funcs.hpp>
#include <kintera/loops.cuh>
#include "equilibrate_tp.h"
#include "equilibrate_uv.h"
#include "saturation_delta.h"
#include "thermo_dispatch.hpp"

namespace kintera {

void call_equilibrate_tp_cuda(at::TensorIterator &iter, int ngas,
                              at::Tensor const& stoich,
                              ThermoTables const& t,
                              double logsvp_eps, int max_iter) {
  at::cuda::CUDAGuard device_guard(iter.device());

  // device function pointers resolved when the table was built
  auto logsvp_ptrs = static_cast<user_func1*>(t.logsvp.data_ptr());

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "call_equilibrate_tp_cuda", [&] {
    int nspecies = at::native::ensure_nonempty_size(stoich, 0);
    int nreaction = at::native::ensure_nonempty_size(stoich, 1);

    auto stoich_ptr = stoich.data_ptr<scalar_t>();
    auto svp_kind_ptr = t.svp_kind.data_ptr<int>();
    auto svp_params_ptr = t.svp_params.data_ptr<double>();

    size_t mem_size =
        pool_workspace_bytes(equilibrate_tp_space<scalar_t>(nspecies, nreaction));
    native::gpu_mem_kernel<32, 7>(
        iter, mem_size,
        [=] GPU_LAMBDA(char* const data[7], unsigned int strides[7],
                       char* work) {
        auto gain = reinterpret_cast<scalar_t *>(data[0] + strides[0]);
        auto diag = reinterpret_cast<scalar_t *>(data[1] + strides[1]);
        auto xfrac = reinterpret_cast<scalar_t *>(data[2] + strides[2]);
        auto temp = reinterpret_cast<scalar_t *>(data[3] + strides[3]);
        auto pres = reinterpret_cast<scalar_t *>(data[4] + strides[4]);
        auto reaction_set = reinterpret_cast<int*>(data[5] + strides[5]);
        auto nactive = reinterpret_cast<int*>(data[6] + strides[6]);
        int max_iter_i = max_iter;
        equilibrate_tp(gain, diag, xfrac, *temp, *pres,
                       stoich_ptr, nspecies,
                       nreaction, ngas, logsvp_ptrs,
                       svp_kind_ptr, svp_params_ptr,
                       logsvp_eps, &max_iter_i, reaction_set,
                       nactive, work);
      });
  });
}

namespace {

// The sample only chooses the execution strategy. A dense batch still
// checks every cell in the ordinary solver. A sparse batch screens every
// cell, including the sample, with exactly the same activity criterion.
template <typename Predicate>
__global__ void init_uv_queue(int* queue, int64_t n, Predicate needs_solve) {
  int lane = threadIdx.x;
  // Vary the sample position within each stratum to avoid always testing
  // the same level in a tensor of repeated atmospheric columns.
  int offset = (lane * 73 + 31) % 128;
  int idx = ((128 * lane + offset) * n) / (128 * 128);
  int active = __syncthreads_count(n >= 4096 && needs_solve(idx));
  if (lane == 0) {
    queue[0] = 0;               // number of packed indices
    queue[1] = active >= 116;   // bypass packing at about 90% activity
  }
}

struct UvIndex {
  const int* queue;
  __device__ int operator()(int idx) const {
    if (!queue || queue[1]) return idx;
    return idx < queue[0] ? queue[idx + 2] : -1;
  }
};

}  // namespace

void call_equilibrate_uv_cuda(at::TensorIterator &iter, int ngas,
                             at::Tensor const& stoich,
                             at::Tensor const& intEng_offset,
                             at::Tensor const& cv_const,
                             ThermoTables const& t,
                             double logsvp_eps, int max_iter, int uv_solver) {
  at::cuda::CUDAGuard device_guard(iter.device());

  /////  (1) svp and intEng_extra functions, resolved when the table was built
  auto logsvp_ptrs = static_cast<user_func1*>(t.logsvp.data_ptr());
  auto logsvp_ddT_ptrs = static_cast<user_func1*>(t.logsvp_ddT.data_ptr());
  auto intEng_extra_ptrs = static_cast<user_func2*>(t.intEng_extra.data_ptr());
  auto intEng_extra_ddT_ptrs =
      static_cast<user_func2*>(t.intEng_extra_ddT.data_ptr());

  /////  (2) Launch kernel calculation    /////

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "call_equilibrate_uv_cuda", [&] {
    int nspecies = at::native::ensure_nonempty_size(stoich, 0);
    int nreaction = at::native::ensure_nonempty_size(stoich, 1);

    auto stoich_ptr = stoich.data_ptr<scalar_t>();
    auto intEng_offset_ptr = intEng_offset.data_ptr<scalar_t>();
    auto cv_const_ptr = cv_const.data_ptr<scalar_t>();
    auto svp_kind_ptr = t.svp_kind.data_ptr<int>();
    auto svp_params_ptr = t.svp_params.data_ptr<double>();

    size_t mem_size = pool_workspace_bytes(
        uv_solver == 2
            ? equilibrate_uv_partition_space<scalar_t>(nspecies, nreaction)
            : equilibrate_uv_space<scalar_t>(nspecies, nreaction));
    // Never bypass a partition solve or the normal input checks for an
    // invalid state. Keep the work list on the current stream, including
    // its length: no host readback or dynamic-shape allocation at replay.
    at::Tensor queue;
    int* selected = nullptr;
    if (uv_solver == 0 && max_iter > 0 && nreaction > 0 && nspecies > 0 &&
        iter.numel() >= 256 && iter.can_use_32bit_indexing()) {
      queue = at::empty({iter.numel() + 2}, stoich.options().dtype(at::kInt));
      selected = queue.data_ptr<int>();
      std::array<char*, 7> data;
      for (int i = 0; i < 7; ++i)
        data[i] = reinterpret_cast<char*>(iter.data_ptr(i));
      auto offsets = ::make_offset_calculator<7>(iter);
      auto needs_solve = [=] __device__(int idx) {
        auto off = offsets.get(idx);
        auto conc = reinterpret_cast<scalar_t*>(data[2] + off[2]);
        auto temp = *reinterpret_cast<scalar_t*>(data[3] + off[3]);
        bool check = temp > 0. && isfinite(temp);
        for (int i = 0; i < nspecies; ++i)
          check &= conc[i] >= 0. && isfinite(conc[i]) &&
                   cv_const_ptr[i] >= 0. && isfinite(cv_const_ptr[i]);

        for (int j = 0; check && j < nreaction; ++j) {
          scalar_t stoich_sum = 0.;
          for (int i = 0; i < ngas; ++i)
            stoich_sum -= stoich_ptr[i * nreaction + j];
          scalar_t logsvp =
              eval_logsvp(svp_kind_ptr[j], svp_params_ptr + j * KSVP_NPARAM,
                          logsvp_ptrs[j], temp) -
              stoich_sum * log(constants::Rgas * temp);
          scalar_t sum, log_r;
          check = isfinite(logsvp) &&
                  !uv_row_active(conc, stoich_ptr, nspecies, nreaction, ngas,
                                 j, logsvp, logsvp_eps, sum, log_r) &&
                  isfinite(sum);
        }
        return !check;
      };
      init_uv_queue<<<1, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
          selected, iter.numel(), needs_solve);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      at::native::launch_legacy_kernel<128, 1>(
          iter.numel(), [=] __device__(int idx) {
        if (selected[1]) return;
        if (needs_solve(idx)) {
          int slot = atomicAdd(selected, 1);
          selected[2 + slot] = idx;
          return;
        }

        // Every inactive row swaps with the last remaining one in KKT.
        // The net result is a single left rotation, even on a warm start.
        auto off = offsets.get(idx);
        auto order = reinterpret_cast<int*>(data[5] + off[5]);
        int first = order[0];
        for (int j = 1; j < nreaction; ++j) order[j-1] = order[j];
        order[nreaction-1] = first;
        *reinterpret_cast<int*>(data[6] + off[6]) = 0;
        *reinterpret_cast<scalar_t*>(data[1] + off[1]) = 1.;
        memset(data[0] + off[0], 0, nreaction * nreaction * sizeof(scalar_t));
      });
    }
    native::gpu_mem_kernel<32, 7>(
        iter, mem_size,
        [=] GPU_LAMBDA(char* const data[7], unsigned int strides[7],
                       char* work) {
        auto gain = reinterpret_cast<scalar_t *>(data[0] + strides[0]);
        auto diag = reinterpret_cast<scalar_t *>(data[1] + strides[1]);
        auto conc = reinterpret_cast<scalar_t *>(data[2] + strides[2]);
        auto temp = reinterpret_cast<scalar_t *>(data[3] + strides[3]);
        auto intEng = reinterpret_cast<scalar_t *>(data[4] + strides[4]);
        auto reaction_set = reinterpret_cast<int*>(data[5] + strides[5]);
        auto nactive = reinterpret_cast<int*>(data[6] + strides[6]);
        int max_iter_i = max_iter;
        equilibrate_uv(gain, diag, temp, conc, *intEng,
                       stoich_ptr, nspecies, nreaction, ngas,
                       intEng_offset_ptr, cv_const_ptr,
                       logsvp_ptrs, logsvp_ddT_ptrs,
                       svp_kind_ptr, svp_params_ptr,
                       intEng_extra_ptrs, intEng_extra_ddT_ptrs,
                       logsvp_eps, &max_iter_i, reaction_set,
                       nactive, uv_solver, work);
      }, UvIndex{selected});
  });
}

void call_logsvp_inline_cuda(at::TensorIterator &iter,
                             at::Tensor const& svp_kind,
                             at::Tensor const& svp_params, bool deriv) {
  at::cuda::CUDAGuard device_guard(iter.device());

  auto svp_kind_ptr = svp_kind.data_ptr<int>();
  auto svp_params_ptr = svp_params.data_ptr<double>();

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "call_logsvp_inline_cuda", [&] {
    int nout = at::native::ensure_nonempty_size(iter.output(), -1);

    native::gpu_kernel<2>(
        iter, [=] GPU_LAMBDA (char* const data[2], unsigned int strides[2]) {
          auto out = reinterpret_cast<scalar_t*>(data[0] + strides[0]);
          // temp
          auto arg1 = reinterpret_cast<scalar_t*>(data[1] + strides[1]);

          for (int j = 0; j < nout; ++j) {
            if (svp_kind_ptr[j] == 0) continue;
            double const* p = svp_params_ptr + j * KSVP_NPARAM;
            out[j] = deriv ? eval_logsvp_ddT(svp_kind_ptr[j], p, nullptr, *arg1)
                           : eval_logsvp(svp_kind_ptr[j], p, nullptr, *arg1);
          }
        });
  });
}

void call_saturation_delta_cuda(at::TensorIterator &iter,
                                std::array<int64_t, 3> strides,
                                at::Tensor const& cv,
                                SaturationLaw const& law, double floor) {
  at::cuda::CUDAGuard device_guard(iter.device());

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "call_saturation_delta_cuda", [&] {
    auto cv_ptr = cv.data_ptr<scalar_t>();
    int nspecies = cv.numel();
    int64_t so = strides[0], sd = strides[1], sr = strides[2];
    SaturationLaw pair = law;
    scalar_t bound = floor;

    native::gpu_kernel<5>(
        iter, [=] GPU_LAMBDA (char* const data[5], unsigned int off[5]) {
          auto out = reinterpret_cast<scalar_t*>(data[0] + off[0]);
          auto status = reinterpret_cast<scalar_t*>(data[1] + off[1]);
          auto drho = reinterpret_cast<scalar_t*>(data[2] + off[2]);
          auto de = reinterpret_cast<scalar_t*>(data[3] + off[3]);
          auto ref = reinterpret_cast<scalar_t*>(data[4] + off[4]);
          *status = saturation_delta<scalar_t>(out, so, drho, sd, *de, ref, sr,
                                               cv_ptr, nspecies, pair, bound);
        });
  });
}

}  // namespace kintera

namespace at::native {

REGISTER_CUDA_DISPATCH(call_equilibrate_tp,
                       &kintera::call_equilibrate_tp_cuda);

REGISTER_CUDA_DISPATCH(call_equilibrate_uv,
                       &kintera::call_equilibrate_uv_cuda);

REGISTER_CUDA_DISPATCH(call_logsvp_inline,
                       &kintera::call_logsvp_inline_cuda);

REGISTER_CUDA_DISPATCH(call_saturation_delta,
                       &kintera::call_saturation_delta_cuda);

}  // namespace at::native
