// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// See sim_host_sum_split.sh. These are checks on clocks and data, not a GPU timing.
#include "q4_split_report.hpp"
#include "q4_test_util.hpp"
#include <barrier>
#include <fstream>
#include "streams.inc"

using namespace onecat::comm;
using namespace host_sum::timing;
using namespace q4test;

namespace {
constexpr int H = 2048, pool = 256 * H, words = 4096 * H;
using Words = std::vector<uint16_t>;
Words data[4];
uint16_t want(int i, bool pairs) {
  auto v = [i](int r) { return static_cast<float>(half_to_double(data[r][i % pool])); };
  return double_to_half(pairs ? (v(0) + v(2)) + (v(1) + v(3)) : ((v(0) + v(1)) + v(2)) + v(3));
}

void relay() {
  WorkerLog log{};
  ShortRun trial[4]{};
  auto pages = std::make_unique<host_sum::Pages>();
  {
    host_sum::Service service(*pages, &log);
    std::array<std::thread, 4> ranks;
    for (int r = 0; r < 4; ++r) {
      ranks[r] = std::thread([&, r] {
        auto& run = trial[r];
        const auto first = now();
        run.clock.first = {first, first, first};
        run.wall.start = now();
        for (int j = 0; j < kReplays; ++j) {
          for (unsigned t = 0; t < host_sum::kSlots; ++t) {
            auto& m = run.device.row[j][t];
            m.start = now();
            auto& p = pages->slots[t];
            const int at = ((j * 8 + t) * H) % pool;
            std::memcpy(p.input[r], &data[r][at], H * 2);
            m.stored = now();
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            m.sent = now();
            const unsigned next = __atomic_load_n(&p.reply.word, __ATOMIC_ACQUIRE) ^ 1u;
            m.previous = now();
            __atomic_store_n(&p.ready[r].word, next, __ATOMIC_RELEASE);
            m.ready = now();
          }
          for (unsigned t = 0; t < host_sum::kSlots; ++t) {
            auto& p = pages->slots[t];
            while (__atomic_load_n(&p.reply.word, __ATOMIC_ACQUIRE) != (j + 1u) % 2)
              std::this_thread::yield();
            auto& m = run.device.row[j][t];
            m.answer = now();
            for (int i = 0; i < H; ++i)
              require(p.output[i] == want((j * 8 + t) * H + i, true), "relay word mismatch");
            m.end = now();
            ++run.device.calls[t];
          }
        }
        run.wall.end = now();
        const auto last = now();
        run.clock.last = {last, last, last};
      });
    }
    for (auto& rank : ranks) rank.join();
  }
  for (unsigned n : log.calls) require(n == kReplays, "missing worker iteration");
  for (const auto& call : log.row)
    for (const auto& w : call) require(valid(w), "worker marks");
  require(report_short(trial, log), "stand-in short clock");
}

void bulk() {
  P2PGroup group;
  LongRun trial[4]{};
  group.world_size = 4;
  group.host_mapped = true;
  std::array<std::thread, 4> ranks;
  std::barrier drain(4);
  for (int r = 0; r < 4; ++r) {
    ranks[r] = std::thread([&, r] {
      Stream compute(300 + r);
      OnecatStreamImpl stream{&compute};
      OnecatCommStub comm{&group, r, r};
      auto& cp = group.copy_path;
      auto* slot = find_slot(cp, r, &compute);
      CallStatus status;
      require(create_handles(*slot, status) && grow_buffers(cp, *slot, 4, 0, words * 2, status),
              "reserve stream buffers");
      Words x(words), y(words, 0x7fff);
      for (int j = 0; j < words; ++j) x[j] = data[r][j % pool];
      BulkLog<cudaEvent_t> log{};
      for (auto dir : {log.out, log.back})
        for (unsigned i = 0; i < host_sum::kStripes; ++i) dir[i] = {new Event, new Event};
      auto& run = trial[r];
      const auto first = now();
      run.clock.first = {first, first, first};
      run.wall.start = now();
      require(run_bulk<true>(&comm, x.data(), y.data(), words, &stream, &log) == ONECAT_OK,
              "bulk status");
      Event done;
      cudaEventRecord(&done, &compute);
      cudaEventSynchronize(&done);
      // Consumer milestones in this processor test are the stream drain,
      // a rank barrier, and the independent check of all returned words.
      run.hc = now();
      drain.arrive_and_wait();
      run.combined = now();
      require(cp.bulk_completions[r] == 1, "missing bulk completion");
      require(ordered({log.accepted, log.issued, log.readers, log.leave}), "rank marks");
      run.log.accepted = log.accepted;
      run.log.issued = log.issued;
      run.log.readers = log.readers;
      run.log.leave = log.leave;
      for (unsigned i = 0; i < host_sum::kStripes; ++i) {
        const auto& s = log.stripe[i];
        auto stamp = [](Event* e) {
          auto f = last_record(e);
          require(f && f->stamp, "missing copy stamp");
          return f->stamp;
        };
        require(valid(s) && stamp(log.out[i].stop) <= s.own && s.joined <= stamp(log.back[i].start),
                "copy and add order");
        run.log.stripe[i] = s;
        run.log.out[i] = {stamp(log.out[i].start), stamp(log.out[i].stop)};
        run.log.back[i] = {stamp(log.back[i].start), stamp(log.back[i].stop)};
        for (auto dir : {log.out, log.back}) {
          delete dir[i].start;
          delete dir[i].stop;
        }
      }
      for (int i = 0; i < words; ++i)
        require(y[i] == want(i, false), "bulk word mismatch");
      run.projected = now();
      run.wall.end = now();
      const auto last = now();
      run.clock.last = {last, last, last};
    });
  }
  for (auto& rank : ranks) rank.join();
  for (int r = 0; r < 4; ++r) group.copy_path.release_rank(r);
  require(report_long(trial), "stand-in event clock");
}
}  // namespace

int main(int argc, char** argv) {
  std::puts("STAND-IN STREAMS ONLY. CPU validation occupies the HC fields. No card times.");
  require(argc == 2 && host_sum::available(), "embedding directory and AVX/F16C required");
  for (int r = 0; r < 4; ++r) {
    std::ifstream f(std::string(argv[1]) + "/words" + std::to_string(r) + ".fp16", std::ios::binary);
    data[r].resize(pool);
    require(bool(f.read(reinterpret_cast<char*>(data[r].data()), pool * 2)), "missing input");
  }
  relay();
  bulk();
  std::printf("PASS %d relay words and %d bulk words, four ranks, both directions\n",
              4 * kReplays * 8 * H, 4 * words);
}
