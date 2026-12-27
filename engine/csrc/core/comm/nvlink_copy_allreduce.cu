// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L1 host-mapped PCIe AllReduce on the copy engines (SM70).
#include "comm/nvlink_comm_common.cuh"
#include "comm/host_sum.hpp"
#include "comm/host_sum_timing.hpp"
#include "comm/rs_ag_order.cuh"

namespace onecat::comm {

namespace {

// Smallest all-reduce the copy path takes. Measured with bench_copy_allreduce (A B B A) on two
// host-mapped PCIe pairs, 2 x Tesla V100 and 2 x Quadro RTX 8000: from 1 MiB on the copy path was
// faster than the kernels on both pairs in FP16 and FP32; below it the V100 pair was even or
// slower, the RTX pair already faster from 512 KiB. One limit for every card, so that no size gets
// slower on either pair. Other links (other PCIe widths, other cards) are unmeasured; groups with
// peer access or NVLink never take the copy path.
constexpr size_t kCopyPathMinBytes = 1u << 20;
// Every call the copy path takes is one that the RS+AG kernels serve, whose summation order it
// follows (rs_ag_order.cuh).
static_assert(rs_ag_serves(kCopyPathMinBytes / sizeof(float)),
              "the copy path takes only calls in the RS+AG range");
// A chunk is ceil16(ceil(total / kChunks)) bytes, at most total / kChunks + 16, so the last chunk
// starts below `total` once total / kChunks > 16 * (kChunks - 1): no chunk is empty.
static_assert(kCopyPathMinBytes / CopyPath::kChunks > 16u * (CopyPath::kChunks - 1u),
              "every chunk of a call the copy path takes is non-empty");

// Sums the stacked copies in rank order in FP32 and rounds once, in the order of the RS+AG kernels
// (rs_ag_order.cuh): the first `rank0_seeded` elements start from rank 0's value, the others from
// +0.0f.
__global__ void copy_path_reduce_fp16_kernel(const __half* __restrict__ stacked,
                                             __half* __restrict__ dst, size_t count,
                                             size_t rank0_seeded, int world_size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < count; i += stride) {
    float acc = 0.0f;
    int r = 0;
    if (i < rank0_seeded) {
      acc = __half2float(stacked[i]);
      r = 1;
    }
    for (; r < world_size; ++r) acc += __half2float(stacked[static_cast<size_t>(r) * count + i]);
    dst[i] = __float2half_rn(acc);
  }
}

__global__ void copy_path_reduce_fp32_kernel(const float* __restrict__ stacked,
                                             float* __restrict__ dst, size_t count,
                                             size_t rank0_seeded, int world_size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < count; i += stride) {
    float acc = 0.0f;
    int r = 0;
    if (i < rank0_seeded) {
      acc = stacked[i];
      r = 1;
    }
    for (; r < world_size; ++r) acc += stacked[static_cast<size_t>(r) * count + i];
    dst[i] = acc;
  }
}

// Sums one slice in rank order in FP32 from rank 0's value on and rounds once, as the vectorised
// RS+AG kernel does. The rank's own part is read where it lies; `stage` holds the peers' parts,
// that of rank (self + s) % W at slice s - 1.
__global__ void copy_scatter_sum_fp16_kernel(const uint4* __restrict__ own,
                                             const uint4* __restrict__ stage,
                                             uint4* dst, size_t vecs, size_t stride_vecs,
                                             int self, int world_size) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < vecs;
       i += stride) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int p = 0; p < world_size; ++p) {
      const int s = p >= self ? p - self : p - self + world_size;
      const uint4 v = s == 0 ? own[i] : stage[static_cast<size_t>(s - 1) * stride_vecs + i];
      if (p == 0) {
        unpack_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
      } else {
        add_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
      }
    }
    dst[i] = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
  }
}

// First failure of one rank's call. The copy path goes on to the next rendezvous after a failure
// instead of returning at once, so the status is carried rather than returned.
struct CallStatus {
  OnecatStatus st = ONECAT_OK;

  bool ok() const { return st == ONECAT_OK; }

  bool cuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    (void)cudaGetLastError();
    st = err == cudaErrorMemoryAllocation ? ONECAT_ERR_OOM : ONECAT_ERR_CUDA;
    detail::set_last_error("p2p_all_reduce copy path: %s: %s", what, cudaGetErrorString(err));
    return false;
  }
};

// The slot of `issuing` for rank `self`: the one it owns, else the first free one, else null.
CopyPath::Slot* find_slot(CopyPath& cp, int32_t self, cudaStream_t issuing) {
  for (int32_t st = 0; st < CopyPath::kMaxStreams; ++st) {
    CopyPath::Slot& s = cp.slot[st][self];
    if (s.issuing == issuing || s.issuing == nullptr) {
      s.issuing = issuing;
      return &s;
    }
  }
  return nullptr;
}

// Creates the streams and events of `me` at its first call, all or none: after a failure the slot
// has none, so its next call creates them again. Runs before the first rendezvous, so the peers,
// which read these events only behind it, never see them half made.
bool create_handles(CopyPath::Slot& me, CallStatus& status) {
  if (me.handles.d2h != nullptr) return true;
  CopyPath::Handles made;
  bool ok =
      status.cuda(cudaStreamCreateWithFlags(&made.d2h, cudaStreamNonBlocking), "stream") &&
      status.cuda(cudaStreamCreateWithFlags(&made.h2d, cudaStreamNonBlocking), "stream") &&
      status.cuda(cudaEventCreateWithFlags(&made.in_ev, cudaEventDisableTiming), "event") &&
      status.cuda(cudaEventCreateWithFlags(&made.done_ev, cudaEventDisableTiming), "event");
  for (int32_t c = 0; ok && c < CopyPath::kChunks; ++c) {
    ok = status.cuda(cudaEventCreateWithFlags(&made.chunk_ev[c], cudaEventDisableTiming), "event");
  }
  if (!ok) {
    made.destroy();
    return false;
  }
  me.handles = made;
  return true;
}

// Grows the staging buffers of `me`. Runs behind the first rendezvous: `cudaFree` and
// `cudaFreeHost` wait for the rank's card and hold a driver lock meanwhile that a peer's stream
// wait for an event of this card takes; there every peer has issued all such waits of earlier
// calls (the fourth rendezvous), so the card drains without waiting for any host thread.
bool grow_buffers(CopyPath& cp, CopyPath::Slot& me, int32_t world_size, size_t stage_bytes,
                  size_t host_bytes, CallStatus& status) {
  if (me.stage_bytes < stage_bytes) {
    if (me.stage != nullptr && !status.cuda(cudaFree(me.stage), "cudaFree(stage)")) return false;
    me.stage = nullptr;
    me.stage_bytes = 0;
    if (!status.cuda(cudaMalloc(&me.stage, stage_bytes), "cudaMalloc(stage)")) return false;
    me.stage_bytes = stage_bytes;
  }
  if (me.host_bytes < host_bytes) {
    // Peers read the old buffer through the copies of earlier calls; each of those copies sits in
    // front of a done event, so waiting for the last recorded done event of every slot of every
    // rank orders the free behind them (an event never recorded completes at once).
    // A rank without a buffer has nothing a peer could read, and looks at no peer's slot.
    for (int32_t st = 0; me.host != nullptr && st < CopyPath::kMaxStreams; ++st) {
      for (int32_t p = 0; p < world_size; ++p) {
        const cudaEvent_t ev = cp.slot[st][p].handles.done_ev;
        if (ev != nullptr && !status.cuda(cudaEventSynchronize(ev), "cudaEventSynchronize")) {
          return false;
        }
      }
    }
    if (me.host != nullptr && !status.cuda(cudaFreeHost(me.host), "cudaFreeHost")) return false;
    me.host = nullptr;
    me.host_bytes = 0;
    if (!status.cuda(cudaHostAlloc(&me.host, host_bytes, cudaHostAllocPortable),
                     "cudaHostAlloc")) {
      return false;
    }
    me.host_bytes = host_bytes;
  }
  return true;
}

size_t chunk_bytes_of(size_t total_bytes) {
  return ((total_bytes + CopyPath::kChunks - 1) / CopyPath::kChunks + 15) / 16 * 16;
}

// Sums the stacked copies of `me` into `recv_buf` on `stream`, behind its waits for the peers.
void launch_sum(const CopyPath::Slot& me, const void* send_buf, void* recv_buf, size_t count,
                OnecatDtype dtype, int32_t world_size, cudaStream_t stream, CallStatus& status) {
  const int32_t blocks = choose_ar_blocks(count, 4);
  const size_t seeded = rs_ag_rank0_seeded(dtype, count, rs_ag_vectorised(send_buf, recv_buf));
  if (dtype == ONECAT_DTYPE_FP16) {
    copy_path_reduce_fp16_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        static_cast<const __half*>(me.stage), static_cast<__half*>(recv_buf), count, seeded,
        world_size);
  } else {
    copy_path_reduce_fp32_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        static_cast<const float*>(me.stage), static_cast<float*>(recv_buf), count, seeded,
        world_size);
  }
  (void)status.cuda(cudaGetLastError(), "summing kernel");
}

}  // namespace

// Pipeline full rows through the already reserved pinned slots. Each of the
// four rank threads adds a disjoint quarter of each stripe into rank zero's
// input. While the CPU adds stripe i, the engines can send i+1 and return i-1.
// No callbacks (CUDA may serialize those), extra streams or device buffers.
template <bool Timed>
OnecatStatus run_bulk(OnecatComm comm, const void* send, void* recv, size_t count,
                      OnecatStream stream, host_sum::timing::BulkLog<cudaEvent_t>* log) {
  using host_sum::timing::now;
  static_assert(CopyPath::kChunks == host_sum::kStripes);
  constexpr int W = 4;
  auto& cp = comm->p2p_group->copy_path;
  const int self = comm->rank;
  const auto cu = detail::unwrap_stream(stream);
  CallStatus status;
  CopyPath::Slot* me = cu ? find_slot(cp, self, cu) : nullptr;
  const size_t bytes = count * sizeof(uint16_t);
  if (cp.failed[self]) {
    detail::set_last_error("host sum: a previous copy on this group failed");
    status.st = ONECAT_ERR_COMM;
  } else if (!rs_ag_vectorised(send, recv)) {
    detail::set_last_error("host sum: expected aligned FP16 rows");
    status.st = ONECAT_ERR_INVALID_ARG;
  } else if (!me || !me->host || me->host_bytes < bytes || !me->handles.d2h) {
    detail::set_last_error("host sum: %zu bytes exceed this stream's pinned reservation", bytes);
    status.st = ONECAT_ERR_INVALID_ARG;
  }
  const auto agree = [&] { return cp.barrier.arrive_and_agree(W, self, status.ok()); };
  int failed = agree();
  if constexpr (Timed) log->accepted = now();
  // All calls use whole 2048-word rows, so every stripe contains complete cache lines.
  const size_t stripe = bytes / host_sum::kStripes;
  if (failed < 0) {
    cp.published[self] = me;
    const auto& h = me->handles;
    bool ok = status.cuda(cudaEventRecord(h.in_ev, cu), "host sum input") &&
              status.cuda(cudaStreamWaitEvent(h.d2h, h.in_ev, 0), "host sum producer");
    for (unsigned i = 0; ok && i < host_sum::kStripes; ++i) {
      if constexpr (Timed)
        if (!status.cuda(cudaEventRecord(log->out[i].start, h.d2h), "upload begin")) break;
      ok = status.cuda(cudaMemcpyAsync(static_cast<uint8_t*>(me->host) + i * stripe,
                                        static_cast<const uint8_t*>(send) + i * stripe,
                                        stripe, cudaMemcpyDeviceToHost, h.d2h), "host sum upload");
      if constexpr (Timed)
        if (ok) ok = status.cuda(cudaEventRecord(log->out[i].stop, h.d2h), "upload end");
      if (ok) ok = status.cuda(cudaEventRecord(h.chunk_ev[i], h.d2h), "host sum stripe");
    }
    if constexpr (Timed) log->issued = now();
    failed = agree();
  }
  if (failed < 0) {
    const auto& h = me->handles;
    for (unsigned i = 0; i < host_sum::kStripes; ++i) {
      if constexpr (Timed) log->stripe[i].wait = now();
      if (status.ok()) {
        (void)status.cuda(cudaEventSynchronize(h.chunk_ev[i]), "host sum stripe ready");
      }
      if constexpr (Timed) log->stripe[i].own = now();
      failed = agree();  // all four inputs are visible to the CPU
      if constexpr (Timed) log->stripe[i].add = now();
      if (failed >= 0) break;
      const auto span = host_sum::part(count, i, self);
      const auto in = [&](int r) {
        return static_cast<uint16_t*>(cp.published[r]->host) + span.start;
      };
      host_sum::sum_ordered(in(0), in(1), in(2), in(3), span.words);
      if constexpr (Timed) log->stripe[i].added = now();
      failed = agree();  // every part of rank zero's stripe is now the result
      if constexpr (Timed) log->stripe[i].joined = now();
      if (failed >= 0) break;
      if constexpr (Timed)
        (void)status.cuda(cudaEventRecord(log->back[i].start, h.h2d), "return begin");
      if (status.ok()) (void)status.cuda(cudaMemcpyAsync(static_cast<uint8_t*>(recv) + i * stripe,
                                         static_cast<const uint8_t*>(cp.published[0]->host) +
                                             i * stripe,
                                         stripe, cudaMemcpyHostToDevice, h.h2d), "host sum return");
      if constexpr (Timed) {
        if (status.ok()) (void)status.cuda(cudaEventRecord(log->back[i].stop, h.h2d), "return end");
        log->stripe[i].queued = now();
      }
    }
    if (failed < 0) {
      if (status.ok()) (void)status.cuda(cudaEventRecord(h.done_ev, h.h2d), "host sum done");
      failed = agree();
    }
  }
  if (failed < 0) {
    // The next use (including a scatter) may overwrite rank zero's buffer.
    if constexpr (Timed) log->readers = now();
    // Every wait must be issued before any peer can record done_ev again.
    for (int r = 0; r < W && status.ok(); ++r) {
      (void)status.cuda(cudaStreamWaitEvent(cu, cp.published[r]->handles.done_ev, 0),
                        "host sum readers");
    }
    failed = agree();
  }
  if (failed < 0) {
    if constexpr (Timed) log->leave = now();
    ++cp.bulk_completions[self];
    return ONECAT_OK;
  }
  cp.failed[self] = true;
  if (!status.ok()) return status.st;
  detail::set_last_error("host sum: rank %d failed", failed);
  return ONECAT_ERR_COMM;
}

OnecatStatus host_sum_bulk(OnecatComm comm, const void* send, void* recv, size_t count,
                           OnecatStream stream) {
  return run_bulk<false>(comm, send, recv, count, stream, nullptr);
}

OnecatStatus host_sum_bulk_timed(OnecatComm comm, const void* send, void* recv, size_t count,
                                 OnecatStream stream, host_sum::timing::BulkLog<cudaEvent_t>& log) {
  return run_bulk<true>(comm, send, recv, count, stream, &log);
}

OnecatStatus p2p_copy_path_route(OnecatComm comm, size_t bytes, OnecatStream stream, bool* take) {
  *take = false;
  const auto& g = *comm->p2p_group;
  if (!g.copy_path.enabled[comm->rank] || bytes < kCopyPathMinBytes) return ONECAT_OK;
  // A capture keeps the kernels: the copy path allocates and meets the peers on the host.
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  ONECAT_CUDA_CHECK(cudaStreamIsCapturing(detail::unwrap_stream(stream), &capture));
  *take = capture == cudaStreamCaptureStatusNone;
  return ONECAT_OK;
}

// The input goes device -> pinned host in chunks on the slot's d2h stream; the h2d stream copies
// each chunk of every peer to the device as soon as that peer recorded it, so both directions of
// the link run at once and the SMs stay free. Four rendezvous per call; every rank arrives at each
// of them even after a failure of its own, so all ranks return an error together:
//   1. every rank has its slot with streams and events and has issued all waits of its previous
//      call: buffers may grow;
//   2. every rank's chunks are queued and its slot is published;
//   3. every rank has queued the copies of the peers' chunks and recorded its done event;
//   4. every rank has issued its stream waits for the peers' done events and its summing kernel
//      behind them. No rank leaves before that, so no stream wait for an event of a peer's card
//      can meet a peer that went on into a call that holds its card's driver lock while waiting
//      for that card.
OnecatStatus p2p_all_reduce_host_copy(OnecatComm comm, const void* send_buf, void* recv_buf,
                                      size_t count, OnecatDtype dtype, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  CopyPath& cp = g.copy_path;
  const int32_t self = comm->rank;
  const int32_t W = g.world_size;
  const size_t total_bytes = count * dtype_element_bytes(dtype);
  const size_t chunk_bytes = chunk_bytes_of(total_bytes);
  const cudaStream_t cu_stream = detail::unwrap_stream(stream);

  CallStatus status;
  CopyPath::Slot* me = nullptr;
  if (cu_stream == nullptr) {
    // Slots are keyed by their issuing stream, and the default stream's handle marks a free slot.
    // Refused here, before the first rendezvous, so the peers learn of it there.
    status.st = ONECAT_ERR_UNSUPPORTED;
    detail::set_last_error(
        "p2p_all_reduce copy path: needs an explicit stream, not the default stream");
  } else if (cp.failed[self]) {
    status.st = ONECAT_ERR_COMM;
    detail::set_last_error(
        "p2p_all_reduce copy path: an earlier copy-path all-reduce of this group failed; switch "
        "the copy path off to use the kernels");
  } else {
    me = find_slot(cp, self, cu_stream);
    if (me == nullptr) {
      status.st = ONECAT_ERR_UNSUPPORTED;
      detail::set_last_error("p2p_all_reduce copy path: more than %d issuing streams on rank %d",
                             static_cast<int>(CopyPath::kMaxStreams), static_cast<int>(self));
    } else {
      (void)create_handles(*me, status);
    }
  }
  int32_t failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  // Set once peers may have queued copies that read this rank's host buffer. A failure agreed
  // before that leaves only copies on this rank's own streams, which later calls on the same
  // streams follow, so the group stays usable.
  bool peers_may_read = false;

  if (failed_rank < 0) {
    const CopyPath::Handles& own = me->handles;
    bool ok = grow_buffers(cp, *me, W, total_bytes * static_cast<size_t>(W), total_bytes, status) &&
              status.cuda(cudaEventRecord(own.in_ev, cu_stream), "cudaEventRecord(in)") &&
              status.cuda(cudaStreamWaitEvent(own.d2h, own.in_ev, 0), "wait(in)") &&
              status.cuda(cudaStreamWaitEvent(own.h2d, own.in_ev, 0), "wait(in)");
    for (int32_t c = 0; ok && c < CopyPath::kChunks; ++c) {
      const size_t off = static_cast<size_t>(c) * chunk_bytes;
      const size_t len = std::min(chunk_bytes, total_bytes - off);
      ok = status.cuda(cudaMemcpyAsync(static_cast<uint8_t*>(me->host) + off,
                                       static_cast<const uint8_t*>(send_buf) + off, len,
                                       cudaMemcpyDeviceToHost, own.d2h),
                       "cudaMemcpyAsync(d2h)") &&
           status.cuda(cudaEventRecord(own.chunk_ev[c], own.d2h), "cudaEventRecord(chunk)");
    }
    cp.published[self] = me;
    failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  }
  if (failed_rank < 0) {
    peers_may_read = true;
    const CopyPath::Handles& own = me->handles;
    uint8_t* stage = static_cast<uint8_t*>(me->stage);
    bool ok = status.cuda(cudaMemcpyAsync(stage + static_cast<size_t>(self) * total_bytes,
                                          send_buf, total_bytes, cudaMemcpyDeviceToDevice,
                                          own.h2d),
                          "cudaMemcpyAsync(own)");
    for (int32_t c = 0; ok && c < CopyPath::kChunks; ++c) {
      const size_t off = static_cast<size_t>(c) * chunk_bytes;
      const size_t len = std::min(chunk_bytes, total_bytes - off);
      for (int32_t p = 0; ok && p < W; ++p) {
        if (p == self) continue;
        const CopyPath::Slot& peer = *cp.published[p];
        ok = status.cuda(cudaStreamWaitEvent(own.h2d, peer.handles.chunk_ev[c], 0),
                         "wait(chunk)") &&
             status.cuda(cudaMemcpyAsync(stage + static_cast<size_t>(p) * total_bytes + off,
                                         static_cast<const uint8_t*>(peer.host) + off, len,
                                         cudaMemcpyHostToDevice, own.h2d),
                         "cudaMemcpyAsync(h2d)");
      }
    }
    if (ok) (void)status.cuda(cudaEventRecord(own.done_ev, own.h2d), "cudaEventRecord(done)");
    failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  }
  if (failed_rank < 0) {
    // The issuing stream continues once every rank has copied what it needs, so the host buffers
    // of this call are free again for the next call on this slot.
    bool ok = true;
    for (int32_t p = 0; ok && p < W; ++p) {
      ok = status.cuda(cudaStreamWaitEvent(cu_stream, cp.published[p]->handles.done_ev, 0),
                       "wait(done)");
    }
    if (ok) launch_sum(*me, send_buf, recv_buf, count, dtype, W, cu_stream, status);
    failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  }
  if (failed_rank >= 0) {
    // Peers' copies of this call may still read the host buffer that the next call would write.
    if (peers_may_read) cp.failed[self] = true;
    if (status.ok()) {
      detail::set_last_error("p2p_all_reduce copy path: rank %d of the group failed",
                             static_cast<int>(failed_rank));
      return ONECAT_ERR_COMM;
    }
    return status.st;
  }
  return ONECAT_OK;
}

namespace {

// One scatter-mode exchange as the plan sees it: the bytes this rank fetches from each peer and
// where they go. `slice` is the stride of the ranks' parts, `len(r)` how much of it rank r owns.
struct ScatterCall {
  const uint8_t* send;    // reduce-scatter: all parts; all-gather: this rank's part
  uint8_t* dst;           // reduce-scatter: the stage; all-gather: the whole output
  size_t slice;
  size_t count;           // bytes of all parts together, at most W * slice
  bool gather;

  size_t len(int32_t r) const {
    const size_t at = static_cast<size_t>(r) * slice;
    return at >= count ? 0 : std::min(slice, count - at);
  }
};

// Moves the parts of `call` between the ranks on the copy engines and leaves `stream` waiting for
// them. The rendezvous are those of p2p_all_reduce_host_copy, for the same reasons.
//
// Host-mapped group: a rank writes what its peers need into its pinned buffer, piece by piece, and
// fetches a peer's piece as soon as that peer recorded it. With peer access it reads the peers'
// inputs where they lie. In step s every rank fetches from rank (self + s) % W, so each card feeds
// one other at a time.
//
// `last` runs behind the waits, inside the fourth rendezvous.
template <typename Last>
OnecatStatus scatter_exchange(OnecatComm comm, const ScatterCall& call, size_t stage_bytes,
                              cudaStream_t cu_stream, uint8_t** out_stage, Last&& last) {
  auto& g = *comm->p2p_group;
  CopyPath& cp = g.copy_path;
  const int32_t self = comm->rank;
  const int32_t W = g.world_size;
  const bool through_host = g.host_mapped;

  CallStatus status;
  CopyPath::Slot* me = nullptr;
  if (cu_stream == nullptr || cp.failed[self]) {
    status.st = cu_stream == nullptr ? ONECAT_ERR_UNSUPPORTED : ONECAT_ERR_COMM;
    detail::set_last_error(cu_stream == nullptr
                               ? "copy scatter: needs an explicit stream, not the default stream"
                               : "copy scatter: an earlier copy-engine call of this group failed");
  } else if ((me = find_slot(cp, self, cu_stream)) == nullptr) {
    status.st = ONECAT_ERR_UNSUPPORTED;
    detail::set_last_error("copy scatter: more than %d issuing streams on rank %d",
                           static_cast<int>(CopyPath::kMaxStreams), static_cast<int>(self));
  } else {
    (void)create_handles(*me, status);
  }
  int32_t failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  bool peers_may_read = false;

  // Pieces a peer's part is cut into, so that both directions of the link overlap.
  const int32_t pieces = call.gather ? CopyPath::kChunks : CopyPath::kChunks / (W - 1);
  const auto piece = [&](size_t len, int32_t c, size_t* off) {
    const size_t step = (len / static_cast<size_t>(pieces) + 15) / 16 * 16;
    *off = std::min(len, step * static_cast<size_t>(c));
    return c + 1 == pieces ? len - *off : std::min(step, len - *off);
  };
  // The event of piece `c` that goes from a rank to the one `s` steps behind it.
  const auto event_of = [&](int32_t c, int32_t s) { return call.gather ? c : c * (W - 1) + s - 1; };

  if (failed_rank < 0) {
    const CopyPath::Handles& own = me->handles;
    const size_t host_bytes =
        !through_host ? 0 : (call.gather ? call.len(self) : static_cast<size_t>(W) * call.slice);
    bool ok = grow_buffers(cp, *me, W, stage_bytes, host_bytes, status) &&
              status.cuda(cudaEventRecord(own.in_ev, cu_stream), "cudaEventRecord(in)") &&
              status.cuda(cudaStreamWaitEvent(own.d2h, own.in_ev, 0), "wait(in)") &&
              status.cuda(cudaStreamWaitEvent(own.h2d, own.in_ev, 0), "wait(in)");
    for (int32_t c = 0; ok && through_host && c < pieces; ++c) {
      for (int32_t s = 1; ok && s < (call.gather ? 2 : W); ++s) {
        // The rank that fetches from this one in step s is the one s behind.
        const int32_t to = call.gather ? self : (self - s + W) % W;
        const size_t base = call.gather ? 0 : static_cast<size_t>(to) * call.slice;
        size_t off = 0;
        const size_t len = piece(call.len(to), c, &off);
        if (len > 0) {
          ok = status.cuda(cudaMemcpyAsync(static_cast<uint8_t*>(me->host) + base + off,
                                           call.send + base + off, len, cudaMemcpyDeviceToHost,
                                           own.d2h),
                           "cudaMemcpyAsync(d2h)");
        }
        ok = ok && status.cuda(cudaEventRecord(own.chunk_ev[event_of(c, s)], own.d2h),
                               "cudaEventRecord(chunk)");
      }
    }
    me->send = call.send;
    cp.published[self] = me;
    failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  }
  if (failed_rank < 0) {
    peers_may_read = true;
    const CopyPath::Handles& own = me->handles;
    uint8_t* const dst = call.gather ? call.dst : static_cast<uint8_t*>(me->stage);
    bool ok = true;
    const int32_t rounds = through_host ? pieces : 1;
    for (int32_t c = 0; ok && c < rounds; ++c) {
      for (int32_t s = 1; ok && s < W; ++s) {
        const int32_t p = (self + s) % W;
        const CopyPath::Slot& peer = *cp.published[p];
        const size_t whole = call.len(call.gather ? p : self);
        size_t off = 0;
        const size_t len = through_host ? piece(whole, c, &off) : whole;
        const size_t src_base = call.gather ? 0 : static_cast<size_t>(self) * call.slice;
        uint8_t* to = dst + static_cast<size_t>(call.gather ? p : s - 1) * call.slice + off;
        ok = status.cuda(cudaStreamWaitEvent(own.h2d,
                                             through_host ? peer.handles.chunk_ev[event_of(c, s)]
                                                          : peer.handles.in_ev,
                                             0),
                         "wait(peer)");
        if (!ok || len == 0) continue;
        ok = through_host
                 ? status.cuda(cudaMemcpyAsync(to,
                                               static_cast<const uint8_t*>(peer.host) + src_base +
                                                   off,
                                               len, cudaMemcpyHostToDevice, own.h2d),
                               "cudaMemcpyAsync(h2d)")
                 : status.cuda(cudaMemcpyPeerAsync(to, comm->device_id,
                                                   static_cast<const uint8_t*>(peer.send) +
                                                       src_base,
                                                   g.device_ids[p], len, own.h2d),
                               "cudaMemcpyPeerAsync");
      }
    }
    if (ok) (void)status.cuda(cudaEventRecord(own.done_ev, own.h2d), "cudaEventRecord(done)");
    failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  }
  if (failed_rank < 0) {
    // Behind these waits every peer has what it needs of this rank's input and host buffer.
    bool ok = true;
    for (int32_t p = 0; ok && p < W; ++p) {
      ok = status.cuda(cudaStreamWaitEvent(cu_stream, cp.published[p]->handles.done_ev, 0),
                       "wait(done)");
    }
    if (out_stage != nullptr) *out_stage = static_cast<uint8_t*>(me->stage);
    if (ok) (void)status.cuda(last(), "last step");
    failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  }
  if (failed_rank < 0) return ONECAT_OK;
  if (peers_may_read) cp.failed[self] = true;
  if (!status.ok()) return status.st;
  detail::set_last_error("copy scatter: rank %d of the group failed",
                         static_cast<int>(failed_rank));
  return ONECAT_ERR_COMM;
}

bool aligned16(const void* a, const void* b) {
  return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15u) == 0u;
}

}  // namespace

bool p2p_copy_scatter_takes_reduce(OnecatComm comm, const void* send, const void* recv,
                                   size_t slice_elems, size_t count, OnecatDtype dtype) {
  const auto& g = *comm->p2p_group;
  const size_t bytes = count * sizeof(__half);
  // With peer access the all-reduces up to kLlArMaxPayloadU4 have a kernel of their own.
  const size_t floor = g.host_mapped ? kCopyPathMinBytes : kLlArMaxPayloadU4 * 16u + 16u;
  return g.copy_path.scatter[comm->rank] && dtype == ONECAT_DTYPE_FP16 && bytes >= floor &&
         aligned16(send, recv) && slice_elems % 8u == 0u && count % 8u == 0u &&
         slice_elems * static_cast<size_t>(g.world_size) >= count;
}

bool p2p_copy_scatter_takes_gather(OnecatComm comm, size_t slice_bytes) {
  const auto& g = *comm->p2p_group;
  const size_t floor = g.host_mapped ? kCopyPathMinBytes / static_cast<size_t>(g.world_size)
                                     : kLlArMaxPayloadU4 * 16u;
  return g.copy_path.scatter[comm->rank] && slice_bytes > floor;
}

OnecatStatus p2p_copy_reduce_scatter(OnecatComm comm, const void* send, void* recv,
                                     size_t slice_elems, size_t count, OnecatStream stream) {
  const int32_t W = comm->p2p_group->world_size;
  const int32_t self = comm->rank;
  const cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const ScatterCall call{static_cast<const uint8_t*>(send), nullptr, slice_elems * 2u, count * 2u,
                         false};
  uint8_t* stage = nullptr;
  return scatter_exchange(
      comm, call, static_cast<size_t>(W - 1) * call.slice, cu_stream, &stage, [&]() -> cudaError_t {
        const size_t vecs = call.len(self) / 16u;
        if (vecs == 0) return cudaSuccess;
        const size_t at = static_cast<size_t>(self) * call.slice;
        copy_scatter_sum_fp16_kernel<<<choose_ar_blocks(vecs * 8u, 8), kThreadsPerBlock, 0,
                                       cu_stream>>>(
            reinterpret_cast<const uint4*>(call.send + at), reinterpret_cast<const uint4*>(stage),
            reinterpret_cast<uint4*>(static_cast<uint8_t*>(recv) + at), vecs, call.slice / 16u,
            self, W);
        return cudaGetLastError();
      });
}

OnecatStatus p2p_copy_all_gather(OnecatComm comm, const void* send, void* recv,
                                 size_t slice_bytes, size_t count_bytes, OnecatStream stream) {
  const cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const ScatterCall call{static_cast<const uint8_t*>(send), static_cast<uint8_t*>(recv),
                         slice_bytes, count_bytes, true};
  return scatter_exchange(comm, call, 0, cu_stream, nullptr, [&]() -> cudaError_t {
    uint8_t* own = call.dst + static_cast<size_t>(comm->rank) * slice_bytes;
    const size_t len = call.len(comm->rank);
    if (own == send || len == 0) return cudaSuccess;
    return cudaMemcpyAsync(own, send, len, cudaMemcpyDeviceToDevice, cu_stream);
  });
}

OnecatStatus announce_route(const P2PGroup& group, bool native_atomic_mesh, bool peer_only) {
  if (peer_only && !group.all_p2p) {
    detail::set_last_error(
        "onecat_comm_create_local_p2p: ONECAT_Q4_PEER_ONLY needs %d cards that reach each other "
        "directly, and ONECAT_DISABLE_NVLINK unset",
        static_cast<int>(group.world_size));
    return ONECAT_ERR_UNSUPPORTED;
  }
  const bool nvlink = (group.all_p2p && native_atomic_mesh) || group.dual_island_p2p;
  std::fprintf(stderr, "[1cat-comm] TP=%d route: %s\n", static_cast<int>(group.world_size),
               nvlink              ? "nvlink"
               : group.all_p2p     ? "peer (no NVLink fast paths)"
               : group.host_mapped ? "host RAM"
                                   : "host-driven copies");
  return ONECAT_OK;
}

OnecatStatus p2p_copy_scatter_route(OnecatComm comm, OnecatStream stream, bool wanted,
                                    bool* take) {
  *take = false;
  if (!wanted) return ONECAT_OK;
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  ONECAT_CUDA_CHECK(cudaStreamIsCapturing(detail::unwrap_stream(stream), &capture));
  *take = capture == cudaStreamCaptureStatusNone;
  return ONECAT_OK;
}

}  // namespace onecat::comm

namespace {

OnecatStatus require_host_mapped(OnecatComm comm, const char* what) {
  if (!comm) {
    onecat::detail::set_last_error("%s: comm is NULL", what);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P || !comm->p2p_group->host_mapped) {
    onecat::detail::set_last_error(
        "%s: rank %d is not in a host-mapped local group (peer access, "
        "NVLink, NCCL or one GPU), so it has no copy path",
        what, static_cast<int>(comm->rank));
    return ONECAT_ERR_UNSUPPORTED;
  }
  return ONECAT_OK;
}

}  // namespace

extern "C" {

int32_t onecat_comm_route(OnecatComm comm) {
  if (!comm || comm->backend != onecat::comm::CommBackend::LOCAL_P2P || !comm->p2p_group ||
      comm->world_size <= 1) {
    return ONECAT_COMM_ROUTE_NONE;
  }
  if (comm->has_nvlink_p2p) return ONECAT_COMM_ROUTE_NVLINK;
  if (comm->p2p_group->all_p2p) return ONECAT_COMM_ROUTE_PEER;
  return comm->p2p_group->host_mapped ? ONECAT_COMM_ROUTE_HOST : ONECAT_COMM_ROUTE_NONE;
}

OnecatStatus onecat_comm_reserve_copy_path(OnecatComm comm, size_t bytes, OnecatStream stream) {
  using onecat::comm::CopyPath;
  constexpr const char* kName = "onecat_comm_reserve_copy_path";
  const bool scatter = comm != nullptr && comm->p2p_group && comm->rank >= 0 &&
                       comm->p2p_group->copy_path.scatter[comm->rank];
  if (!scatter) {
    if (const OnecatStatus st = require_host_mapped(comm, kName); st != ONECAT_OK) return st;
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (cu_stream == nullptr || bytes == 0) {
    onecat::detail::set_last_error(
        "onecat_comm_reserve_copy_path: needs a size and an explicit stream");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  auto& g = *comm->p2p_group;
  CopyPath::Slot* me = onecat::comm::find_slot(g.copy_path, comm->rank, cu_stream);
  if (me == nullptr) {
    onecat::detail::set_last_error("onecat_comm_reserve_copy_path: more than %d issuing streams",
                                   static_cast<int>(CopyPath::kMaxStreams));
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t W = static_cast<size_t>(g.world_size);
  const size_t slice = (bytes + 16 * W - 1) / (16 * W) * 16;  // whole 16-byte vectors
  const bool only_host = g.copy_path.host_sum_long[comm->rank] && !g.copy_path.enabled[comm->rank];
  const size_t stage_bytes = scatter ? slice * (W - 1) : only_host ? 0 : bytes * W;
  const size_t host_bytes = !g.host_mapped ? 0 : scatter ? slice * W : bytes;
  if (me->host_bytes >= host_bytes && me->stage_bytes >= stage_bytes) return ONECAT_OK;
  if (me->host != nullptr || me->stage != nullptr) {
    onecat::detail::set_last_error(
        "onecat_comm_reserve_copy_path: the stream already has smaller buffers, which peers may read");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::comm::CallStatus status;
  if (onecat::comm::create_handles(*me, status)) {
    (void)onecat::comm::grow_buffers(g.copy_path, *me, g.world_size, stage_bytes, host_bytes,
                                       status);
  }
  return status.st;
}

OnecatStatus onecat_comm_set_copy_path(OnecatComm comm, bool enabled) {
  if (const OnecatStatus st = require_host_mapped(comm, "onecat_comm_set_copy_path");
      st != ONECAT_OK) {
    return st;
  }
  comm->p2p_group->copy_path.enabled[comm->rank] = enabled;
  return ONECAT_OK;
}

OnecatStatus onecat_comm_set_copy_scatter(OnecatComm comm, bool enabled) {
  const int32_t route = onecat_comm_route(comm);
  if (route != ONECAT_COMM_ROUTE_HOST && route != ONECAT_COMM_ROUTE_PEER) {
    onecat::detail::set_last_error(
        "onecat_comm_set_copy_scatter: only for cards without NVLink that share one process");
    return ONECAT_ERR_UNSUPPORTED;
  }
  comm->p2p_group->copy_path.scatter[comm->rank] = enabled;
  return ONECAT_OK;
}

OnecatStatus onecat_comm_reduce_scatter_fp16(OnecatComm comm, const void* send_buf, void* recv_buf,
                                             size_t slice_count, size_t count,
                                             OnecatStream stream) {
  if (comm != nullptr && comm->backend == onecat::comm::CommBackend::LOCAL_P2P &&
      comm->p2p_group && comm->world_size > 1 && count > 0) {
    bool take = false;
    const OnecatStatus st = onecat::comm::p2p_copy_scatter_route(
        comm, stream,
        onecat::comm::p2p_copy_scatter_takes_reduce(comm, send_buf, recv_buf, slice_count, count,
                                                    ONECAT_DTYPE_FP16),
        &take);
    if (st != ONECAT_OK) return st;
    if (take) {
      onecat::detail::ScopedDevice sd(comm->device_id);
      ONECAT_CUDA_CHECK(sd.err);
      return onecat::comm::p2p_copy_reduce_scatter(comm, send_buf, recv_buf, slice_count, count,
                                                   stream);
    }
  }
  return onecat_comm_all_reduce(comm, send_buf, recv_buf, count, ONECAT_DTYPE_FP16, stream);
}

}  // extern "C"
