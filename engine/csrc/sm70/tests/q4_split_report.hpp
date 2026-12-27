// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "q4_times.hpp"

namespace onecat::comm::host_sum::timing {

struct Window {
  Ns start, end;
  Ns duration() const {
    require(start > 0 && end > start, "empty wall window");
    return end - start;
  }
};

struct ShortRun {
  ClockMap clock;
  Window wall;
  Ns plain[2], mixer_only;
  DeviceLog device;
};
struct LongRun {
  ClockMap clock;
  Window wall;
  Ns plain[2];
  BulkLog<Ns> log;
  Ns hc, combined, projected;  // same raw event clock as the copies
};

inline double us(Ns ns) { return ns / 1000.0; }
inline double rate(Ns ns, int ranks) {
  require(ns > 0, "zero transfer time");
  return ranks * (4096.0 * 2048 * 2) / ns;  // bytes/ns = decimal GB/s
}

inline void clocks(const ClockMap& m, int rank, const char* kind) {
  require(m.valid(), "clock offset or rate disagreement");
  std::printf("MEASURED %s rank=%d before/after device_ns=%lld/%lld CPU_ns=%lld/%lld "
              "bracket_us=%.3f/%.3f offset_us=%.3f/%.3f radius_us=%.3f\n",
              kind, rank, (long long)m.first.tick, (long long)m.last.tick,
              (long long)m.first.middle(), (long long)m.last.middle(),
              us(m.first.width()), us(m.last.width()),
              us(m.first.middle() - m.first.tick), us(m.last.middle() - m.last.tick), us(m.radius()));
}

// Entry of the first block to start on a card. The next entry includes the
// mixer and the gap to the next graph, without inserting another kernel.
inline Ns entry(const ShortRun& run, int j) {
  Ns t = run.device.row[j][0].start;
  for (const auto& m : run.device.row[j]) t = std::min(t, m.start);
  return run.clock.host(t);
}

inline bool report_short(const ShortRun (&runs)[4], const WorkerLog& cpu) {
  constexpr int middle = kReplays / 2, warm = 8;
  Ns origin = runs[0].wall.start;
  Ns finish = 0, plain[2]{}, hc = 0, observed = 0;
  for (const auto& run : runs) {
    origin = std::min(origin, run.wall.start);
    finish = std::max(finish, run.wall.end);
    for (int i = 0; i < 2; ++i) plain[i] = std::max(plain[i], run.plain[i]);
    hc = std::max(hc, run.mixer_only);
    observed = std::max(observed, run.wall.duration());
  }
  std::printf("MEASURED short n=%d slowest rank us/mix plain_before=%.3f traced=%.3f "
              "plain_after=%.3f mixer_only=%.3f CPU_window_ns=%lld..%lld\n", kReplays,
              us(plain[0])/kReplays, us(observed)/kReplays, us(plain[1])/kReplays,
              us(hc)/kReplays, (long long)origin, (long long)finish);
  for (unsigned n : cpu.calls) require(n == kReplays, "worker count");
  for (const auto& step : cpu.row) for (const auto& w : step)
    require(valid(w), "worker saw a reversed or missing flag");

  Ns zero = entry(runs[0], middle);
  for (const auto& run : runs) zero = std::min(zero, entry(run, middle));
  auto at = [zero](Ns t) { return us(t - zero); };
  std::printf("MEASURED short replay=%d of %d us relative to first block CPU_ns=%lld\n",
              middle + 1, kReplays, (long long)zero);
  std::puts("CPU row first_seen_r0 r1 r2 r3 add_begin add_end published");
  Ns add_time = 0, last_sent = 0, last_answer = 0;
  for (unsigned t = 0; t < kSlots; ++t) {
    const auto& w = cpu.row[middle][t];
    add_time += w.added - w.add;
    std::printf("CPU %u %.3f %.3f %.3f %.3f %.3f %.3f %.3f\n", t,
                at(w.seen[0]), at(w.seen[1]), at(w.seen[2]), at(w.seen[3]),
                at(w.add), at(w.added), at(w.published));
  }
  std::puts("GPU rank row start store_issued fence_done old_reply ready_posted "
            "answer_seen fetched_end missed_polls");
  bool precise = true;
  for (int r = 0; r < 4; ++r) {
    const auto& run = runs[r];
    const auto& clock = run.clock;
    clocks(clock, r, "SM");
    precise &= clock.radius() <= 5000;
    for (unsigned n : run.device.calls) require(n == kReplays, "GPU replay count");
    auto h = [&](Ns t) { return clock.host(t); };
    const Ns first = entry(run, 0);
    Ns totals[10]{};
    Ns all_steps = 0, last = 0;
    for (int j = 0; j < kReplays; ++j) {
      const auto& rows = run.device.row[j];
      const Ns start = entry(run, j);
      unsigned slow = 0;
      for (unsigned t = 0; t < kSlots; ++t) {
        const Row& m = rows[t];
        const auto& w = cpu.row[j][t];
        require(valid(m), "missing or reversed row stamp");
        require(h(m.previous) <= w.seen[r] + clock.radius() &&
                w.added <= h(m.answer) + clock.radius(), "row causality exceeds clock error");
        if (m.end > rows[slow].end) slow = t;
        if (j == middle) {
          last_sent = std::max(last_sent, h(m.sent));
          last_answer = std::max(last_answer, h(m.answer));
          std::printf("GPU %d %u %.3f %.3f %.3f %.3f %.3f %.3f %.3f %u\n", r, t,
                      at(h(m.start)), at(h(m.stored)), at(h(m.sent)), at(h(m.previous)),
                      at(h(m.ready)), at(h(m.answer)), at(h(m.end)), m.misses);
        }
      }
      const auto& m = rows[slow];
      const auto& w = cpu.row[j][slow];
      last = h(m.end);
      if (j == kReplays - 1) break;
      const Ns next = entry(run, j + 1);
      require(last <= next, "overlapping graph launches on one stream");
      // Signed residuals at clock crossings are deliberately retained.
      // The last-finishing row is the one on this rank's critical path.
      const Ns cuts[] = {start, h(m.start), h(m.sent), h(m.previous), h(m.ready),
                         w.seen[r], w.add, w.published, h(m.answer), last, next};
      Ns sum = 0;
      for (int k = 0; k < 10; ++k) {
        const Ns delta = cuts[k+1] - cuts[k];
        sum += delta;
        if (j >= warm) totals[k] += delta;
      }
      require(sum == next - start, "short mix does not add up");
      all_steps += sum;
      if (j == middle) {
        std::printf("MEASURED short rank=%d last_row=%u kernel_us=%.3f..%.3f "
                    "next_us=%.3f total_us=%.3f\n", r, slow, at(start), at(last), at(next), us(sum));
        std::printf("  parts_us entry_skew upload_fence old_reply post observe wait_for_all "
                    "add_publish answer_poll fetch HC_and_gap =");
        for (int k = 0; k < 10; ++k) std::printf(" %.3f", us(cuts[k+1] - cuts[k]));
        std::printf(" = %.3f\n", us(sum));
      }
    }
    const Ns tail = run.wall.end - last;
    const Ns head = first - run.wall.start;
    const Ns final_kernel = last - entry(run, kReplays - 1);
    require(head >= -clock.radius() && tail >= -clock.radius() &&
            head + all_steps + final_kernel + tail == run.wall.duration(), "short wall closure");
    constexpr int n = kReplays - 1 - warm;
    std::printf("  steady mean n=%d same parts_us =", n);
    for (Ns dt : totals) std::printf(" %.3f", us(dt) / n);
    std::printf(" = %.3f\n", us(std::accumulate(totals, totals + 10, Ns{})) / n);
    std::printf("  wall_us submit %.3f + %d mixes %.3f + final kernel %.3f + HC/drain %.3f "
                "= %.3f\n", us(head), kReplays - 1, us(all_steps), us(final_kernel),
                us(tail), us(run.wall.duration()));
  }
  std::printf("MEASURED middle replay all eight rows CPU_add_us=%.3f "
              "last_fence_us=%.3f last_answer_us=%.3f difference_us=%.3f\n",
              us(add_time), at(last_sent), at(last_answer), us(last_answer - last_sent));
  std::puts("Signed cross-clock terms include clock error. Do not order terms closer than it.");
  return precise;
}

// In the bulk path the CPU issues all uploads first. Each rank waits
// for its chunk event, the last input, and the last add in that order.
// H2D enqueues can finish long before the copy engines drain.
inline bool report_long(const LongRun (&runs)[4]) {
  Ns origin = runs[0].wall.start, plain[2]{}, observed = 0;
  int final = 0;
  for (int r = 0; r < 4; ++r) {
    const auto& a = runs[r];
    origin = std::min(origin, a.wall.start);
    if (a.wall.end > runs[final].wall.end) final = r;
    for (int p = 0; p < 2; ++p) plain[p] = std::max(plain[p], a.plain[p]);
    observed = std::max(observed, a.wall.duration());
  }
  const Ns finish = runs[final].wall.end;
  std::printf("MEASURED long rows=4096 one mix slowest rank us plain_before=%.3f "
              "traced=%.3f plain_after=%.3f CPU_window_ns=%lld..%lld\n",
              us(plain[0]), us(observed), us(plain[1]), (long long)origin, (long long)finish);
  std::puts("STRIPE rank stripe start_out end_out start_wait own_ready add_begin add_end "
            "all_added queued_back start_back end_back (us from first submission)");
  Coverage all;
  Ns earliest[2]{finish, finish}, latest[2]{};
  Ns max_radius = 0;
  for (int r = 0; r < 4; ++r) {
    const auto& a = runs[r];
    const auto& l = a.log;
    const auto& c = a.clock;
    clocks(c, r, "events");
    max_radius = std::max(max_radius, c.radius());
    auto h = [&](Ns x) { return c.host(x); };
    auto t = [origin](Ns x) { return us(x - origin); };
    require(ordered({a.wall.start, l.accepted, l.issued, l.stripe[0].wait}) &&
            ordered({l.stripe[kStripes-1].queued, l.readers, l.leave, a.wall.end}) &&
            ordered({a.hc, a.combined, a.projected}), "bulk submission or HC marks");
    Ns own = 0, peers = 0, add = 0, joins = 0, queue = 0, between = 0;
    Ns busy[2]{}, begin[2]{}, end[2]{};
    for (unsigned i = 0; i < kStripes; ++i) {
      const Stripe& s = l.stripe[i];
      require(valid(s) && (!i || s.wait >= l.stripe[i-1].queued), "disordered stripe");
      Ns left[2]{h(l.out[i].start), h(l.back[i].start)};
      Ns right[2]{h(l.out[i].stop), h(l.back[i].stop)};
      for (int dir = 0; dir < 2; ++dir) {
        require(left[dir] >= end[dir], "one stream overlaps itself");
        if (!i) begin[dir] = left[dir];
        end[dir] = right[dir];
        busy[dir] += right[dir] - left[dir];
        earliest[dir] = std::min(earliest[dir], left[dir]);
        latest[dir] = std::max(latest[dir], right[dir]);
        all.add(left[dir], right[dir], dir ? Return : Upload);
      }
      require(right[0] <= s.own + c.radius() && s.joined <= left[1] + c.radius(),
              "copy causality exceeds clock error");
      all.add(s.add, s.added, CpuAdd);
      for (const auto& peer : runs) {
        const auto& other = peer.log.stripe[i];
        require(other.own <= s.add && other.added <= s.joined, "stripe agreement broken");
      }
      if (i) between += s.wait - l.stripe[i-1].queued;
      own += s.own - s.wait;
      peers += s.add - s.own;
      add += s.added - s.add;
      joins += s.joined - s.added;
      queue += s.queued - s.joined;
      std::printf("STRIPE %d %u %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f\n",
                  r, i, t(left[0]), t(right[0]), t(s.wait), t(s.own), t(s.add), t(s.added),
                  t(s.joined), t(s.queued), t(left[1]), t(right[1]));
    }
    for (int dir = 0; dir < 2; ++dir) {
      const Ns span = end[dir] - begin[dir];
      std::printf("MEASURED rank=%d %s bytes=16777216 active_us=%.3f gaps_us=%.3f "
                  "active_GB_s=%.3f span_GB_s=%.3f\n", r, dir ? "H2D" : "D2H",
                  us(busy[dir]), us(span - busy[dir]), rate(busy[dir], 1), rate(span, 1));
    }
    const Ns accept = l.accepted - a.wall.start, issue = l.issued - l.accepted;
    const Ns sync = l.stripe[0].wait - l.issued;
    const Ns done = l.readers - l.stripe[kStripes-1].queued;
    const Ns readers = l.leave - l.readers, rest = a.wall.end - l.leave;
    const Ns sum = accept + issue + sync + between + own + peers + add + joins + queue +
                   done + readers + rest;
    require(sum == a.wall.duration(), "bulk CPU timeline does not close");
    std::printf("MEASURED rank=%d CPU_us accept=%.3f issue_out=%.3f joined_out=%.3f "
                "between=%.3f own_wait=%.3f peer_wait=%.3f add=%.3f sum_join=%.3f "
                "issue_back=%.3f done_join=%.3f readers=%.3f after_call=%.3f total=%.3f\n",
                r, us(accept), us(issue), us(sync), us(between), us(own), us(peers),
                us(add), us(joins), us(queue), us(done), us(readers), us(rest), us(sum));
    require(end[1] <= h(a.hc) && h(a.projected) <= a.wall.end + c.radius(),
            "mixer ran before its own return or after drain");
    std::printf("MEASURED rank=%d us last_return=%.3f HC_start=%.3f combine_done=%.3f "
                "projection_done=%.3f host_end=%.3f\n", r, t(end[1]), t(h(a.hc)),
                t(h(a.combined)), t(h(a.projected)), t(a.wall.end));
  }
  const auto bins = all.split(earliest[0], latest[1]);
  for (int dir = 0; dir < 2; ++dir) {
    const Ns active = occupied(bins, dir ? Return : Upload);
    const Ns window = latest[dir] - earliest[dir];
    std::printf("MEASURED board %s bytes=67108864 active_us=%.3f gaps_us=%.3f "
                "active_GB_s=%.3f span_GB_s=%.3f\n", dir ? "H2D" : "D2H",
                us(active), us(window - active), rate(active, 4), rate(window, 4));
  }
  const Ns overlap = occupied(bins, Upload | Return);
  std::printf("MEASURED board simultaneous_D2H_H2D_us=%.3f fraction_shorter=%.4f\n",
              us(overlap), static_cast<double>(overlap) /
              std::min(occupied(bins, Upload), occupied(bins, Return)));
  const auto& a = runs[final];
  const Ns hc = a.clock.host(a.hc), combined = a.clock.host(a.combined);
  const Ns projected = a.clock.host(a.projected);
  const Ns pre = earliest[0] - origin;
  const Ns wait = hc - latest[1];
  require(pre >= -max_radius && wait >= -2 * max_radius, "copy window outside dependency chain");
  const Ns sum = pre + occupied(bins, 0) + wait + (combined - hc) + (projected - combined) +
                 (finish - projected);
  require(sum == finish - origin, "bulk wall timeline does not close");
  std::printf("MEASURED board wall_us final_rank=%d submit=%.3f [gap out back both add "
              "out+add back+add both+add] =", final, us(pre));
  for (Ns b : bins) std::printf(" %.3f", us(b));
  std::printf(" wait_HC=%.3f combine=%.3f project=%.3f drain=%.3f total=%.3f\n",
              us(wait), us(combined - hc), us(projected - combined), us(finish - projected), us(sum));
  return max_radius <= 25000;
}
}  // namespace onecat::comm::host_sum::timing
