// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// This test runs only by explicit request. All four streams must participate.
// W2 publishes the sum to the real LL rings. No stand-ins in either graph.
#pragma once

namespace round_replay {
constexpr int kWarm = 5, kSamples = 101, kLaps = 5;
using Snapshot = std::vector<std::vector<uint8_t>>;
using onecat::sm70::hc_detail::HcxTp4LlBufs;

struct Rank {
  int id;
  OnecatSession sess;
  OnecatStream stream;
  cudaStream_t cs;
  void* ll = nullptr;
  Trial trial;
  int size() const { return layer_count(trial); }
  int kernels(int arm) const {
    if (trial == Trial::Join) return arm ? 46 : 50;
    return trial == Trial::Tiles ? 27 : 21;
  }
  std::vector<std::unique_ptr<Layer>> layers;
  std::vector<std::unique_ptr<DevBuf>> norms;
  cudaGraphExec_t graphs[2][2]{};  // [compare intermediate bytes][overlap]
  cudaEvent_t begin[kSamples], end[kSamples];
  std::vector<Watched> watched;
  std::vector<std::unique_ptr<DevBuf>> copies;
  uint32_t* seq;
  uint32_t initial;
  std::unique_ptr<DevBuf> history;
  std::unique_ptr<Step> step;
  std::unique_ptr<Attention> attn[kMaxLayers];
  std::unique_ptr<onecat::detail::TimedGraph> marks[2];
  Context context{0};
  size_t plan_start[kMaxLayers]{};

  void setup(int r, OnecatSession session, OnecatComm comm, Reader& in) {
    id = r;
    sess = session;
    stream = onecat_session_compute_stream(sess);
    cs = onecat::detail::unwrap_stream(stream);
    HcxTp4LlBufs bufs{};
    CHECK_OK(onecat_p2p_ll_get_bufs(ll, &bufs));
    if (bufs.rank != r || bufs.device_id != r) fail("unexpected LL rank");
    seq = bufs.seq;
    const int32_t sides[] = {0, 1, 5};
    history = std::make_unique<DevBuf>(sess, sizeof(sides));
    CHECK_CU(cudaMemcpyAsync(history->ptr, sides, sizeof(sides), cudaMemcpyHostToDevice, cs));
    load(r, comm, in);
    for (int j = 0; j < kSamples; ++j) {
      CHECK_CU(cudaEventCreate(&begin[j]));
      CHECK_CU(cudaEventCreate(&end[j]));
    }
    for (int arm = 0; arm < 2; ++arm) {
      capture(arm, false);
      capture(arm, true);
    }
    layers[0]->sync();
  }

  void load(int r, OnecatComm comm, Reader& in) {
    trial = in.trial;
    layers.resize(size());
    norms.resize(size());
    if (trial != Trial::Hc) {
      step = std::make_unique<Step>(r, sess, stream);
      step->watch(watched);
    }
    for (int i = 0; i < size(); ++i) {
      layers[i] = std::make_unique<Layer>(sess, stream, true);
      norms[i] = std::make_unique<DevBuf>(sess, kHyper * 2);
      Layer& l = *layers[i];
      Weights weights(in, r, in.first + i);
      weights.install(r, l, *norms[i]);
      if (!weights.qsa[0].empty()) {
        attn[i] = std::make_unique<Attention>(r, comm, l, weights, sess);
        attn[i]->watch(watched, l);
      } else {
        const auto state = l.gdn_watched();
        watched.insert(watched.end(), state.begin(), state.end());
      }
      watched.push_back({"expert slots", l.slots.ptr, l.slots.bytes});
      watched.push_back({"router weights", l.weights.ptr, l.weights.bytes});
      plan_start[i] = watched.size();
      watched.push_back({"expert IDs", l.gids.ptr, l.gids.bytes});
      watched.push_back({"expert offsets", l.goff.ptr, l.goff.bytes});
      watched.push_back({"expert by original slot", l.perm.ptr, l.perm.bytes});
      watched.push_back({"expert sum", l.moe_out.ptr, l.moe_out.bytes});
      watched.push_back({"next block", l.blk.ptr, l.blk.bytes});
      for (int w = 0; w < 2; ++w) {
        for (DevBuf* d : {&l.res_out, &l.inj_out, &l.blk})
          copies.push_back(std::make_unique<DevBuf>(sess, d->bytes));
      }
    }
    Layer& entry = *layers[0];
    watched.push_back({"final residual", entry.res_out.ptr, entry.res_out.bytes});
    watched.push_back({"final injection", entry.inj_out.ptr, entry.inj_out.bytes});
  }

  void close() {
    for (auto& pair : graphs)
      for (auto g : pair) CHECK_CU(cudaGraphExecDestroy(g));
    for (int j = 0; j < kSamples; ++j) {
      CHECK_CU(cudaEventDestroy(begin[j]));
      CHECK_CU(cudaEventDestroy(end[j]));
    }
    for (auto& m : marks) m.reset();
    step.reset();
    for (auto& a : attn) a.reset();
    history.reset();
    copies.clear();
    for (auto& n : norms) n.reset();
    for (auto& l : layers) l.reset();
    onecat_p2p_ll_release(ll);
  }

  void copy(DevBuf& to, const DevBuf& from) {
    if (to.bytes != from.bytes) fail("copy size");
    CHECK_CU(cudaMemcpyAsync(to.ptr, from.ptr, to.bytes,
                             cudaMemcpyDeviceToDevice, cs));
  }

  void mix(int i, int w, int arm, bool observe) {
    Layer& l = *layers[i];
    Layer& entry = *layers[0];
    OnecatHc1HopDesc d{};
    d.p2p_ll_handle = ll;
    d.partial = w ? l.moe_out.ptr : l.gdn_out.ptr;
    d.oproj_codes = w ? nullptr : l.ocodes.ptr;
    d.oproj_scales = w ? nullptr : l.oscales.ptr;
    d.qpn8_mode = w ? 3 : 1;
    d.res_in = d.res_out = entry.res_out.ptr;
    d.inj_in = d.inj_out = entry.inj_out.ptr;
    d.norm_w = w ? norms[i]->ptr : l.nw.ptr;
    d.wd_fp16 = l.wd[w].ptr;
    d.inj_w = l.wi[w].ptr;
    d.wu_fp16 = l.wu[w].ptr;
    d.blk_out = l.blk.ptr;
    d.num_tokens = kRows;
    d.hidden_size = kH;
    d.lora_dim = 256;
    d.hc_count = 4;
    d.per_branch_norm = true;
    d.eps = kEps;
    d.small_program = step ? 1 : arm + 1;
    CHECK_OK(!sess ? check::hc(&d) : onecat_hc_1hop_ex(&d, stream));
    if (observe) {
      int slot = (2 * i + w) * 3;
      for (DevBuf* src : {&entry.res_out, &entry.inj_out, &l.blk})
        copy(*copies[slot++], *src);
    }
  }

  // Inspect the actual graph. A wrong flag that selected the control twice
  // must fail even if all the bytes match.
  void check_graph(cudaGraph_t graph, int arm, bool observe) {
    size_t n = 0;
    CHECK_CU(cudaGraphGetNodes(graph, nullptr, &n));
    const bool tiles = trial == Trial::Tiles && arm;
    const bool joined = trial == Trial::Join && arm;
    const int calls = trial == Trial::Join ? 2 : static_cast<int>(trial == Trial::Tiles);
    if (n != kernels(arm) + (observe ? copies.size() : 0))
      fail("graph size " + std::to_string(n));
    std::vector<cudaGraphNode_t> nodes(n);
    CHECK_CU(cudaGraphGetNodes(graph, nodes.data(), &n));
    onecat::detail::GraphNames names;
    int hcs = 0, w2 = 0, moves = 0;
    const char* other[] = {"int8_qpn8_tile16_k2048_m8_fast2_kernel",
                           "gdn_verify_fused_3in1_1wave_kernel",
                           "skinny_moe_router_80cta_m8_kernel",
                           "skinny_moe_nvfp4_w13_vec4_kernel"};
    int counts[4] = {};
    const char* dense[] = {"int8_qpn8_tile16_k2048_m8_kernel", "dcp_map_slots_kernel",
        "qsa_qk_norm_rope_kv_write_and_pre_index_d256_r64_kernel",
        tiles ? "dcp_query_tiles_kernel" : "dcp_hmma_d256_kernel",
        "dcp_splitk_reduce_kernel", "dcp_lse_combine2_vec8_kernel", "p2p_pair_exchange_kernel"};
    int seen[7] = {}, fills = 0, joints = 0;
    for (auto node : nodes) {
      std::string name;
      CHECK_OK(names.name(node, name));
      fills += name.find("rope_fill_step_rows_kernel") != std::string::npos;
      if (name.find("rope_fill_step_dcp_kernel") != std::string::npos) {
        ++joints;
        cudaKernelNodeParams p{};
        CHECK_CU(cudaGraphKernelNodeGetParams(node, &p));
        if (p.gridDim.x != 4 || p.gridDim.y != 1 || p.gridDim.z != 1 ||
            p.blockDim.x != 256 || p.blockDim.y != 1 || p.blockDim.z != 1)
          fail("joined step grid");
      }
      if (name.find("hcx_h2048_m8_1hop_slim_kernel") != std::string::npos) {
        if (name.find(!step && arm ? "kernelILb1E" : "kernelILb0E") == std::string::npos)
          fail("wrong HC schedule " + name);
        ++hcs;
      }
      w2 += name.find("skinny_moe_nvfp4_w2_fused_m8_kernelILb1ELb1E") != std::string::npos;
      moves += name == "memcpy";
      for (int i = 0; i < 7; ++i) {
        if (name.find(dense[i]) == std::string::npos) continue;
        ++seen[i];
        if (i == 3) {
          cudaKernelNodeParams p{};
          CHECK_CU(cudaGraphKernelNodeGetParams(node, &p));
          if (p.blockDim.x != 256 || p.gridDim.x != (tiles ? 8 : 1) ||
              p.gridDim.y != (tiles ? 16 : 1) || p.gridDim.z != (tiles ? 1 : 16))
            fail("wrong DCP grid");
        }
      }
      for (int i = 0; i < 4; ++i)
        counts[i] += name.find(other[i]) != std::string::npos;
    }
    for (int i = 0; i < 4; ++i)
      if (counts[i] != size() - (i < 2 ? calls : 0))
        fail(std::string("wrong count of ") + other[i]);
    for (int i = 0; i < 7; ++i) {
      const int expected = i == 1 && joined ? 0 : calls * (i == 6 ? 2 : 1);
      if (seen[i] != expected) fail(std::string("wrong count of ") + dense[i]);
    }
    if (fills != (trial == Trial::Join && !joined ? 3 : 0) || joints != int(joined))
      fail("wrong rotary or joined setup count");
    if (hcs != 2 * size() || w2 != size() || moves != (observe ? 6 * size() : 0))
      fail("missing HC, direct W2 push or observation");
  }

  void issue(int arm, bool observe) {
    const bool joined = trial == Trial::Join && arm;
    if (trial == Trial::Join) step->fill_rows(joined);
    const void* x = layers[0]->partial.ptr;
    for (int i = 0; i < size(); ++i) {
      Layer& l = *layers[i];
      if (attn[i]) {
        attn[i]->forward(l, x, *step, trial == Trial::Tiles && arm, joined);
      } else {
        l.in_proj(kRows, x);
        l.verify(kRows, true, 0, false);
      }
      mix(i, 0, arm, observe);
      l.router(kRows, l.blk.ptr);
      l.gate_up(kRows, l.blk.ptr, 1);
      l.down(kRows, l.blk.ptr, ll);
      mix(i, 1, arm, observe);
      x = l.blk.ptr;
    }
  }

  void capture(int arm, bool observe) {
    CHECK_CU(cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed));
    issue(arm, observe);
    cudaGraph_t graph;
    CHECK_CU(cudaStreamEndCapture(cs, &graph));
    check_graph(graph, arm, observe);
    auto& exec = graphs[observe][arm];
    if (trial == Trial::Tiles && observe) {
      // Only the observed arm has marks. Transfer ownership of its
      // executable to graphs[][] with the other three executables.
      auto& m = marks[arm];
      m = std::make_unique<onecat::detail::TimedGraph>();
      CHECK_OK(m->build(graph, id));
      exec = m->exec;
      m->exec = nullptr;
    } else {
      CHECK_CU(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    }
    CHECK_CU(cudaGraphDestroy(graph));
    CHECK_CU(cudaGraphUpload(exec, cs));
    CHECK_CU(cudaStreamSynchronize(cs));
  }

  uint32_t epoch() const {
    uint32_t v;
    CHECK_CU(cudaMemcpy(&v, seq, sizeof(v), cudaMemcpyDeviceToHost));
    return v;
  }

  void reset(int lap, int arm) {
    // Repeat the same entry tensors for the pair. All ranks need the same
    // residuals. These are seeded inputs, not hidden states from a chat.
    auto& l = *layers[0];
    g_seed = 1001 + 3 * lap;
    for (DevBuf* d : {&l.res, &l.inj, &l.partial})
      fill_uniform<half>(d->ptr, d->bytes / 2, -1.f, 1.f);
    CHECK_CU(cudaDeviceSynchronize());
    for (auto& layer : layers) {
      layer->gdn_reset();
      layer->gdn_round(0, kRows, 0);
    }
    if (step) step->reset(context, arm, trial == Trial::Join);
    for (int i = 0; i < size(); ++i)
      if (attn[i]) attn[i]->reset(lap + (trial == Trial::Join ? i : 0));
    initial = epoch();
  }

  void enqueue(int arm, bool observe, int sample) {
    Layer& entry = *layers[0];
    // First graph fills side zero. Each later one commits five rows
    // from its predecessor and writes the other side (gdn_verify.cu).
    const int round = sample + kWarm;
    const auto* words = static_cast<const int32_t*>(history->ptr);
    for (auto& l : layers) {
      CHECK_CU(cudaMemcpyAsync(l->rmap.ptr, words + (round & 1), sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, cs));
      if (round == 1) {
        CHECK_CU(cudaMemcpyAsync(l->replay.ptr, words + 2, sizeof(int32_t),
                                 cudaMemcpyDeviceToDevice, cs));
      }
    }
    copy(entry.res_out, entry.res);
    copy(entry.inj_out, entry.inj);
    if (sample >= 0) CHECK_CU(cudaEventRecord(begin[sample], cs));
    CHECK_CU(cudaGraphLaunch(graphs[observe][arm], cs));
    if (sample >= 0) CHECK_CU(cudaEventRecord(end[sample], cs));
    if (observe && marks[arm]) marks[arm]->pending = true;
  }

  void read_marks(int arm) {
    auto& m = *marks[arm];
    std::vector<float> us(m.names.size());
    size_t n = 0;
    CHECK_OK(m.read(us.data(), nullptr, us.size(), &n));
    for (size_t i = 0; i < n; ++i) {
      if (m.names[i].find("dcp_splitk_reduce_kernel") == std::string::npos) continue;
      if (!i || !(us[i-1] > 0) || !(us[i] > 0)) fail("bad DCP timing");
      std::printf("marked rank=%d arm=%d kv=%d pages=%s raw_body_us=%.3f raw_reduce_us=%.3f\n",
                  id, arm, context.length, context.name(), us[i-1], us[i]);
      return;
    }
    fail("no marked reduction");
  }

  // Only the work-list order within a group may change. Keep that raw
  // permutation separately. Check and compare all 64 ownership words.
  using Orders = std::array<round_route::Slots, kMaxLayers>;
  Orders resolve(Snapshot& bytes) const {
    Orders raw{};
    for (int i = 0; i < size(); ++i) {
      round_route::Plan plan;
      const size_t k = plan_start[i];
      auto copy_words = [&](size_t at, auto& to) {
        if (bytes.at(at).size() != sizeof(to)) fail("router field size");
        std::memcpy(to.data(), bytes[at].data(), sizeof(to));
      };
      copy_words(k, plan.ids);
      copy_words(k+1, plan.offsets);
      copy_words(k+2, plan.order);
      raw[i] = plan.order;
      round_route::Slots expert;
      if (!round_route::by_slot(plan, expert))
        fail("invalid routing plan, rank " + std::to_string(id) + " layer offset " + std::to_string(i));
      std::memcpy(bytes[k+2].data(), expert.data(), sizeof(expert));
    }
    return raw;
  }

  std::vector<Watched> outputs(bool observe) {
    auto fields = watched;
    if (observe) {
      const char* names[] = {"mix residual", "mix injection", "mix output"};
      for (size_t j = 0; j < copies.size(); ++j) {
        fields.push_back({names[j % 3], copies[j]->ptr, copies[j]->bytes});
      }
    }
    return fields;
  }
};

int inspect(const char* dir, const char* index, Trial trial) {
  Reader in(dir, index, trial);
  for (int r = 0; r < kRanks; ++r) {
    Rank layout{};
    layout.id = r;
    layout.ll = &layout;  // Non-null only. Preflight stops before LL handle lookup.
    layout.load(r, nullptr, in);
    if (trial == Trial::Tiles) layout.step->fill_rows(false);
    for (int arm : {0, 1}) layout.issue(arm, false);
  }
  in.finish();
  std::puts("PREFLIGHT PASS all ranks, packs, layers and arms");
  return 0;
}

struct Board {
  Rank ranks[kRanks];
  OnecatSession sessions[kRanks]{};
  OnecatComm comms[kRanks]{};

  void setup(Reader& in) {
    int count;
    CHECK_CU(cudaGetDeviceCount(&count));
    if (count != kRanks) fail("need four visible V100s");
    for (int r = 0; r < kRanks; ++r) {
      CHECK_CU(cudaSetDevice(r));
      OnecatDeviceInfo info{};
      CHECK_OK(onecat_device_query(r, &info));
      if (info.sm_major != 7 || info.sm_minor != 0) fail("requires SM70");
      CHECK_OK(onecat_session_create(r, &sessions[r]));
    }
    CHECK_OK(onecat_comm_create_local_p2p(sessions, kRanks, comms));
    std::thread init[kRanks];
    for (int r = 0; r < kRanks; ++r) {
      if (!onecat_comm_has_nvlink_p2p(comms[r])) fail("no four-way NVLink");
      init[r] = std::thread([&, r] {
        CHECK_CU(cudaSetDevice(r));
        CHECK_OK(onecat_p2p_ll_init(comms[r], &ranks[r].ll));
      });
    }
    for (auto& worker : init) worker.join();
    for (int r = 0; r < kRanks; ++r) {
      CHECK_CU(cudaSetDevice(r));
      ranks[r].setup(r, sessions[r], comms[r], in);
      std::printf("rank %d ready, control=%d candidate=%d kernels, %d HC, %d W2 pushes\n",
                  r, ranks[r].kernels(0), ranks[r].kernels(1),
                  2 * ranks[r].size(), ranks[r].size());
    }
    in.finish();
  }

  ~Board() {
    for (int r = 0; r < kRanks; ++r) {
      CHECK_CU(cudaSetDevice(r));
      ranks[r].close();
      onecat_comm_destroy(comms[r]);
      onecat_session_destroy(sessions[r]);
    }
  }

  double run(int arm, int lap, bool observe) {
    for (auto& rank : ranks) {
      CHECK_CU(cudaSetDevice(rank.id));
      rank.reset(lap, arm);
    }
    // Queue all ranks before waiting on any one of them. Each stream
    // advances its own GDN state, but begins each graph with the same
    // entry tensor as its peer in the other arm.
    const int count = observe ? 3 : kWarm + kSamples;
    for (int j = 0; j < count; ++j) {
      for (auto& rank : ranks) {
        CHECK_CU(cudaSetDevice(rank.id));
        rank.enqueue(arm, observe, j - kWarm);
      }
    }
    std::vector<double> us(kSamples, 0.);
    for (auto& rank : ranks) {
      CHECK_CU(cudaSetDevice(rank.id));
      CHECK_CU(cudaStreamSynchronize(rank.cs));
      if (rank.epoch() - rank.initial != static_cast<uint32_t>(count * 2 * rank.size()))
        fail("stale HC ring");
      if (observe) {
        if (rank.marks[arm]) rank.read_marks(arm);
        continue;
      }
      for (int j = 0; j < kSamples; ++j) {
        float ms;
        CHECK_CU(cudaEventElapsedTime(&ms, rank.begin[j], rank.end[j]));
        if (!std::isfinite(ms) || ms <= 0) fail("bad device time");
        us[j] = std::max(us[j], 1000. * ms / (rank.step ? 1 : rank.size()));
      }
    }
    if (observe) return 0;
    std::sort(us.begin(), us.end());
    return us[kSamples / 2];
  }

  void pair(int lap, bool observe, double (&times)[2], bool self = false) {
    Rank::Orders order[kRanks];
    int moved = 0;
    Snapshot saved[kRanks];
    size_t compared = 0;
    for (int pass = 0; pass < 2; ++pass) {
      const int arm = self ? 0 : pass ^ (lap & 1);
      times[arm] = run(arm, lap, observe);
      for (auto& rank : ranks) {
        CHECK_CU(cudaSetDevice(rank.id));
        const auto fields = rank.outputs(observe);
        auto bytes = read_all(fields);
        for (size_t k = 0; k < fields.size(); ++k) {
          if (!std::strcmp(fields[k].name, "expert offsets") && !pass && rank.id == 0) {
            int32_t offsets[kRows * kTopK + 1];
            std::memcpy(offsets, bytes[k].data(), sizeof(offsets));
            int groups = 0;
            for (int j = 0; j < kRows * kTopK; ++j) groups += offsets[j] < kRows * kTopK;
            std::printf("lap=%d observed=%d rank=0 distinct_experts=%d\n", lap, observe, groups);
          }
          if (!std::strcmp(fields[k].name, "replay inputs")) {
            const auto& h = bytes[k];
            const auto middle = h.begin() + h.size() / 2;
            const auto nonzero = [](uint8_t x) { return x != 0; };
            if (std::none_of(h.begin(), middle, nonzero) ||
                std::none_of(middle, h.end(), nonzero))
              fail("missing GDN history");
          }
          if (!std::strcmp(fields[k].name, "combined") ||
              !std::strcmp(fields[k].name, "next block") ||
              !std::strcmp(fields[k].name, "mix output")) {
            require_comparable(bytes[k], fields[k].name);
          }
        }
        const auto raw = rank.resolve(bytes);
        auto& other = saved[rank.id];
        if (!pass) {
          order[rank.id] = raw;
          other = std::move(bytes);
        } else {
          for (int i = 0; i < rank.size(); ++i) {
            int changed = 0;
            for (int j = 0; j < 64; ++j) changed += raw[i][j] != order[rank.id][i][j];
            if (self) std::printf("AA rank=%d layer_offset=%d raw_order_changes=%d\n", rank.id, i, changed);
            moved += changed;
          }
          const std::string tag = "rank " + std::to_string(rank.id);
          if (count_differences(fields, other, bytes, tag)) fail("unequal layer bytes");
          for (const auto& f : fields) compared += f.bytes;
          if (observe && rank.id == 0) {
            // Damage one captured intermediate in device memory. This uses
            // the same copy and byte comparison as the unspoiled pair.
            void* probe = rank.copies[2]->ptr;
            if (rank.trial == Trial::Tiles) probe = rank.attn[2]->local.ptr;
            if (rank.trial == Trial::Join) probe = rank.step->starts.ptr;
            flip_bit(probe, 1001);
            auto damaged = read_all(fields);
            if (rank.resolve(damaged) != raw) fail("assignment changed without replay");
            if (count_differences(fields, other, damaged, "intentional spoil") != 1)
              fail("missed a changed bit");
            std::puts("caught one deliberately changed bit");
          }
        }
      }
    }
    if (ranks[0].step) {
      const auto& ctx = ranks[0].context;
      std::printf("kv=%d pages=%s ", ctx.length, ctx.name());
    }
    std::printf("lap=%d %s compared_bytes=%zu order=%s", lap,
                observe ? "observed" : "timed", compared,
                self ? "AA" : lap % 2 ? "BA" : "AB");
    std::printf(" raw_order_changes=%d slot_experts_equal=%d", moved, 64 * kRanks * ranks[0].size());
    if (!observe) std::printf(ranks[0].trial == Trial::Join ?
                              " control_us=%.4f joined_us=%.4f gain_us=%.4f" :
                              ranks[0].trial == Trial::Tiles ?
                              " control_us=%.4f tiles_us=%.4f gain_us=%.4f" :
                              " slim_us=%.4f overlap_us=%.4f gain_us=%.4f",
                              times[0], times[1], times[0] - times[1]);
    std::puts("");
  }
};

int run_four(const char* dir, const char* index) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  Reader in(dir, index);
  double times[kLaps][2]{};
  {
    Board board;
    board.setup(in);
    double check[2]{};
    board.pair(0, true, check, true);
    board.pair(0, true, check);
    std::printf("us per layer, max of four ranks, median of %d three-layer graphs after %d warm\n",
                kSamples, kWarm);
    for (int lap = 0; lap < kLaps; ++lap)
      board.pair(lap, false, times[lap]);
  }
  double lo = times[0][0], hi = lo, least = lo - times[0][1], most = least;
  for (auto& lap : times) {
    lo = std::min(lo, lap[0]);
    hi = std::max(hi, lap[0]);
    least = std::min(least, lap[0] - lap[1]);
    most = std::max(most, lap[0] - lap[1]);
  }
  const double spread = hi - lo;
  const char* verdict = least > spread ? "FASTER" :
                        most < -spread ? "SLOWER" : "INCONCLUSIVE";
  std::printf("BYTES PASS spread_us=%.4f least_gain_us=%.4f most_gain_us=%.4f %s\n",
              spread, least, most, verdict);
  return 0;
}
int run_attention(const char* dir, const char* index, Trial trial) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  Reader in(dir, index, trial);
  const bool join = trial == Trial::Join;
  Board board;
  board.setup(in);
  double ignored[2]{};
  auto set = [&](Context ctx) {
    for (auto& r : board.ranks) r.context = ctx;
  };
  set({8});
  board.pair(0, true, ignored, true);
  for (Context ctx : {Context{8}, Context{255}, Context{256}, Context{257},
                      Context{2048}, Context{2048, Pages::Uneven}, Context{1024, Pages::Dummy}}) {
    set(ctx);
    board.pair(0, true, ignored);
  }

  // Probe serial depth with the same four splits, grid and table length.
  // Raw marked durations include event edges. They do not choose the winner.
  const Context depths[] = {{1024, Pages::OneTile}, {1024, Pages::TwoTiles}, {1024}};
  if (!join) for (int lap = 0; lap < kLaps; ++lap) {
    for (int j = 0; j < 3; ++j) {
      set(depths[(lap + j) % 3]);
      board.pair(lap, true, ignored);
    }
  }

  const char* range = join ? "7-11" : "5,6,7";
  std::printf("us per whole graph of layers %s. Max of four ranks, median of %d after %d warm\n",
              range, kSamples, kWarm);
  bool all_faster = true, any_slower = false;
  for (int kv : {500, 1000, 1500}) {
    set({kv});
    board.pair(0, true, ignored);
    double times[kLaps][2]{};
    for (int lap = 0; lap < kLaps; ++lap) {
      board.pair(lap, false, times[lap]);
    }
    double lo = times[0][0], hi = lo, least = lo - times[0][1], most = least;
    for (auto& lap : times) {
      lo = std::min(lo, lap[0]);
      hi = std::max(hi, lap[0]);
      least = std::min(least, lap[0] - lap[1]);
      most = std::max(most, lap[0] - lap[1]);
    }
    const double spread = hi - lo;
    all_faster &= least > spread;
    any_slower |= most < -spread;
    std::printf("kv=%d spread_us=%.4f least_gain_us=%.4f most_gain_us=%.4f %s\n",
                kv, spread, least, most,
                least > spread ? "FASTER" : most < -spread ? "SLOWER" : "INCONCLUSIVE");
  }
  std::printf("BYTES PASS layers=%s lengths=500,1000,1500 %s\n", range,
              all_faster ? "FASTER" : any_slower ? "SLOWER" : "INCONCLUSIVE");
  return 0;
}
}  // namespace round_replay
