// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
// Identical GDN and expert descriptors for TP1 and TP4. The surrounding
// layer supplies the per-rank dimensions and its HC implementation.
// A buffer whose bytes the comparison covers.
struct Watched {
  const char* name;
  const void* ptr;
  size_t bytes;
};

std::vector<std::vector<uint8_t>> read_all(const std::vector<Watched>& w) {
  std::vector<std::vector<uint8_t>> out;
  for (const Watched& b : w) {
    out.emplace_back(b.bytes);
    CHECK_CU(cudaMemcpy(out.back().data(), b.ptr, b.bytes,
                        cudaMemcpyDeviceToHost));
  }
  return out;
}

// Bytes that differ, over all buffers; prints the first buffer that does.
size_t count_differences(const std::vector<Watched>& w,
                         const std::vector<std::vector<uint8_t>>& a,
                         const std::vector<std::vector<uint8_t>>& b,
                         const std::string& what) {
  size_t total = 0;
  for (size_t i = 0; i < w.size(); ++i) {
    size_t n = 0, first = 0;
    for (size_t k = 0; k < w[i].bytes; ++k) {
      if (a[i][k] != b[i][k] && n++ == 0) first = k;
    }
    if (n != 0) {
      std::printf("  DIFFERENT %s: %s, %zu of %zu bytes, first at %zu\n",
                  what.c_str(), w[i].name, n, w[i].bytes, first);
    }
    total += n;
  }
  return total;
}

void require_comparable(const std::vector<uint8_t>& bytes, const char* what) {
  if (!output_is_comparable(reinterpret_cast<const uint16_t*>(bytes.data()),
                            bytes.size() / 2)) {
    std::fprintf(stderr,
                 "%s: too few finite non-zero values to compare\n", what);
    std::exit(1);
  }
}

void flip_bit(void* p, size_t offset) {
  uint8_t b = 0;
  CHECK_CU(cudaMemcpy(&b, static_cast<uint8_t*>(p) + offset, 1,
                      cudaMemcpyDeviceToHost));
  b ^= 0x10;
  CHECK_CU(cudaMemcpy(static_cast<uint8_t*>(p) + offset, &b, 1,
                      cudaMemcpyHostToDevice));
}


struct LayerCore {
  OnecatSession sess;
  OnecatStream stream;
  cudaStream_t cs;
  // experts
  DevBuf rw, sw, router_scratch, shared_act, down_w, gate_w, weights, perm,
      gids, goff, slots, moe_out, ws, counters;
  DevBuf w13, s13, g13, w2, s2, g2;
  // GDN
  DevBuf in_codes, in_scales, ba_w, qkv, z, b, a, cw, cb, alog, dtb, norm;
  DevBuf cstate, sstate, rbuf, chist, o_f32, gdn_out;
  DevBuf state_slot, q_start, replay, rmap;

  static constexpr size_t kW13 = size_t{kExperts} * 2 * kInter * kH / 2;
  static constexpr int kSlots = 3;
  static constexpr size_t kRbufFloats =
      2u * 8 * (kKHeads * 128 + kZ + kVHeads * 2);
  static constexpr size_t kChistHalves = 2u * 8 * kQkv;

  // `panels`: eight-row panels of one recurrent verify (two for a long copy).
  LayerCore(OnecatSession s, OnecatStream st, size_t panels = 1)
      : sess(s), stream(st), cs(onecat::detail::unwrap_stream(st)),
        rw(s, size_t{kH} * kExperts * 2),
        sw(s, 2u * kInter * kH * 2),
        router_scratch(s, std::max<size_t>(16, onecat_moe_router_scratch_bytes(
                                                   kExperts, kH, kInter, kTopK))),
        shared_act(s, kRows * kInter * 2), down_w(s, size_t{kH} * kInter * 2),
        gate_w(s, kH * 2), weights(s, kRows * kTopK * 4),
        perm(s, kRows * kTopK * 4), gids(s, kRows * kTopK * 4),
        goff(s, (kRows * kTopK + 1) * 4), slots(s, kRows * kTopK * kInter * 2),
        moe_out(s, kRows * kH * 2), ws(s, 64u << 20),
        counters(s, std::max<size_t>(16, onecat_moe_skinny_w2_counter_bytes(
                                             kH, kInter, kTopK))),
        w13(s, kW13), s13(s, kW13 / 8), g13(s, kExperts * 4), w2(s, kW13 / 2),
        s2(s, kW13 / 16), g2(s, kExperts * 4),
        in_codes(s, size_t{kQkv + kZ} * kH),
        in_scales(s, size_t{kQkv + kZ} * (kH / 128) * 2),
        ba_w(s, size_t{2 * kVHeads} * kH * 2), qkv(s, panels * kRows * kQkv * 2),
        z(s, panels * kRows * kZ * 2), b(s, panels * kRows * kVHeads * 2),
        a(s, panels * kRows * kVHeads * 2), cw(s, kQkv * 4 * 2), cb(s, kQkv * 2),
        alog(s, kVHeads * 4), dtb(s, kVHeads * 4), norm(s, 128 * 2),
        cstate(s, size_t{kSlots} * kQkv * 3 * 2),
        sstate(s, size_t{kSlots} * kVHeads * 128 * 128 * 4),
        rbuf(s, panels * kRbufFloats * 4), chist(s, panels * kChistHalves * 2),
        o_f32(s, panels * kRows * kZ * 4), gdn_out(s, panels * kRows * kZ * 2),
        state_slot(s, 4), q_start(s, 8), replay(s, 4), rmap(s, 4) {}
  void sync() { if (sess) CHECK_CU(cudaStreamSynchronize(cs)); }

  // ---- experts --------------------------------------------------------------
  void router(int rows, const void* x) {
    OnecatMoeRouterPlanDesc d{};
    d.x = x;
    d.rw_packed = rw.ptr;
    d.sw_packed = sw.ptr;
    d.shared_out = shared_act.ptr;
    d.weights = static_cast<float*>(weights.ptr);
    d.perm = static_cast<int32_t*>(perm.ptr);
    d.gids = static_cast<int32_t*>(gids.ptr);
    d.goff = static_cast<int32_t*>(goff.ptr);
    d.num_tokens = rows;
    d.num_experts = kExperts;
    d.hidden_size = kH;
    d.shared_inter = kInter;
    d.top_k = kTopK;
    d.scratch = router_scratch.ptr;
    d.scratch_bytes = router_scratch.bytes;
    CHECK_OK(!sess ? check::router(&d) : onecat_moe_router_plan_shared_up(&d, stream));
  }
  void gate_up(int rows, const void* x, int small) {
    OnecatMoeSkinnyNvfp4W13Desc d{};
    d.x = x;
    d.w13_qcodes = w13.ptr;
    d.w13_qscales = s13.ptr;
    d.w13_gscales = static_cast<const float*>(g13.ptr);
    d.w13_global_scale_host = 1.0f;
    d.perm = static_cast<const int32_t*>(perm.ptr);
    d.gids = static_cast<const int32_t*>(gids.ptr);
    d.goff = static_cast<const int32_t*>(goff.ptr);
    d.inter_slots = slots.ptr;
    d.num_tokens = rows;
    d.num_experts = kExperts;
    d.hidden_size = kH;
    d.inter_size = kInter;
    d.top_k = kTopK;
    d.vec4_interleaved = true;
    d.small_program = small;
    CHECK_OK(!sess ? check::w13(&d) : onecat_moe_skinny_nvfp4_w13_swiglu(&d, stream));
  }
  void down(int rows, const void* x, void* ll = nullptr, bool solo = false) {
    OnecatMoeSkinnyNvfp4W2Desc d{};
    d.p2p_ll_handle = ll;
    d.inter_slots = slots.ptr;
    d.w2_qcodes = w2.ptr;
    d.w2_qscales = s2.ptr;
    d.w2_gscales = static_cast<const float*>(g2.ptr);
    d.w2_global_scale_host = 1.0f;
    d.topk_weights = static_cast<const float*>(weights.ptr);
    d.perm = static_cast<const int32_t*>(perm.ptr);
    d.gids = static_cast<const int32_t*>(gids.ptr);
    d.goff = static_cast<const int32_t*>(goff.ptr);
    d.hidden_x = x;
    d.shared_act = shared_act.ptr;
    d.shared_down_w = down_w.ptr;
    d.shared_gate_w = gate_w.ptr;
    d.output = moe_out.ptr;
    d.workspace = ws.ptr;
    d.workspace_bytes = ws.bytes;
    d.num_tokens = rows;
    d.hidden_size = kH;
    d.inter_size = kInter;
    d.top_k = kTopK;
    d.num_experts = kExperts;
    d.vec4_packed = true;
    d.tile_counters = counters.ptr;
    d.tile_counter_bytes = counters.bytes;
    if (solo) {
      CHECK_OK(!sess ? check::w2_solo(&d) : onecat_moe_skinny_nvfp4_w2_solo(&d, stream));
    } else {
      CHECK_OK(!sess ? check::w2(&d) : onecat_moe_skinny_nvfp4_w2(&d, stream));
    }
  }

  // ---- GDN ------------------------------------------------------------------
  std::vector<Watched> gdn_watched() {
    return {{"output", gdn_out.ptr, gdn_out.bytes},
            {"convolution state", cstate.ptr, cstate.bytes},
            {"recurrent state", sstate.ptr, sstate.bytes},
            {"replay values", rbuf.ptr, rbuf.bytes},
            {"replay inputs", chist.ptr, chist.bytes},
            {"output before its norm", o_f32.ptr, o_f32.bytes}};
  }
  void gdn_reset() {
    g_seed = 7001;
    fill_uniform<__half>(cstate.ptr, cstate.bytes / 2, -.15f, .15f);
    fill_uniform<float>(sstate.ptr, sstate.bytes / 4, -.02f, .02f);
    CHECK_CU(cudaDeviceSynchronize());
    for (DevBuf* d : {&rbuf, &chist, &o_f32, &gdn_out})
      fill_device(d->ptr, 0, d->bytes);
  }
  // One round: `accepted` rows of the last one are made final, `rows` new ones.
  void gdn_round(int accepted, int rows, int side) {
    const int32_t qs[2] = {0, rows}, rl = accepted, rm = side;
    CHECK_CU(cudaMemcpy(q_start.ptr, qs, 8, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(replay.ptr, &rl, 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(rmap.ptr, &rm, 4, cudaMemcpyHostToDevice));
  }
  void in_proj(int rows, const void* x) {
    void* outs[2] = {qkv.ptr, z.ptr};
    const int32_t ns[2] = {kQkv, kZ};
    OnecatGemmInt8Qpn8Desc d{};
    d.a = x;
    d.codes = in_codes.ptr;
    d.scales_f16 = in_scales.ptr;
    d.outputs = outs;
    d.n_list = ns;
    d.num_outs = 2;
    d.ba_weight = ba_w.ptr;
    d.b_out = b.ptr;
    d.a_out = a.ptr;
    d.ba_n = 2 * kVHeads;
    d.m = rows;
    d.k = kH;
    d.alpha = 1.0f;
    CHECK_OK(!sess ? check::int8(&d) : onecat_gemm_int8_qpn8_sm70(&d, stream));
  }
  void verify(int rows, bool sigmoid_gate, int small, bool bias = true, int start = 0) {
    OnecatGdnVerify3In1Desc d{};
    d.qkv_ptr = static_cast<__half*>(qkv.ptr) + start * kQkv;
    d.z_ptr = static_cast<__half*>(z.ptr) + start * kZ;
    d.b_ptr = static_cast<__half*>(b.ptr) + start * kVHeads;
    d.a_ptr = static_cast<__half*>(a.ptr) + start * kVHeads;
    d.conv_weight = cw.ptr;
    d.conv_bias = bias ? cb.ptr : nullptr;
    d.a_log = alog.ptr;
    d.dt_bias = dtb.ptr;
    d.norm_weight = norm.ptr;
    d.conv_state = cstate.ptr;
    d.ssm_state = sstate.ptr;
    d.rbuf = rbuf.ptr;
    d.conv_hist = chist.ptr;
    d.state_slots = static_cast<const int32_t*>(state_slot.ptr);
    d.query_start_loc = static_cast<const int32_t*>(q_start.ptr);
    d.replay_lens = static_cast<const int32_t*>(replay.ptr);
    d.rmap = static_cast<const int32_t*>(rmap.ptr);
    d.output = static_cast<__half*>(gdn_out.ptr) + start * kZ;
    d.o_f32_scratch = static_cast<float*>(o_f32.ptr) + start * kZ;
    d.num_seqs = 1;
    d.num_tokens = rows;
    d.num_k_heads = kKHeads;
    d.num_v_heads = kVHeads;
    d.num_slots = kSlots;
    d.rbuf_nmax = 1;
    d.qkv_row_stride = kQkv;
    d.z_row_stride = kZ;
    d.ba_row_stride = kVHeads;
    d.rms_eps = sigmoid_gate ? -kEps : kEps;
    d.dt_bias_fp32 = true;
    d.small_program = small;
    CHECK_OK(!sess ? check::verify(&d) : onecat_gdn_verify_fused_3in1(sess, &d, stream));
  }
};
