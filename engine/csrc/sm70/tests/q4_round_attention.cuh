// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// The last of layers 5, 6, 7. Match qwen4_moe/{pack,qsa,tiered_kv}.rs
// and blocks/dcp.rs, including the two different pair exchanges.
#pragma once

namespace round_replay {
enum class Pages { Full, OneTile, TwoTiles, Uneven, Dummy };
struct Context {
  int length;
  Pages pages = Pages::Full;
  const char* name() const {
    switch (pages) {
      case Pages::Full: return "full";
      case Pages::OneTile: return "one";
      case Pages::TwoTiles: return "two";
      case Pages::Uneven: return "uneven";
      case Pages::Dummy: return "dummy";
    }
    fail("unknown page case");
  }
};

// One set of inputs and scratch across the complete layer range. The
// control recomputes mapped before each KV write, as in tiered_kv.rs.
struct Step {
  static constexpr size_t table_bytes = 8 * 64 * 4;
  int rank;
  OnecatStream stream;
  DevBuf pos, places, slots, mapped, blocks, length, rope, starts, qk;
  Step(int r, OnecatSession s, OnecatStream st)
      : rank(r), stream(st), pos(s, 32), places(s, 32), slots(s, 32), mapped(s, 32),
        blocks(s, 128 * 4), length(s, 4), rope(s, table_bytes),
        starts(s, table_bytes), qk(s, table_bytes) {}

  OnecatDcpSlotMapDesc map() const {
    return {static_cast<int*>(slots.ptr), static_cast<int*>(mapped.ptr),
            8, 16, 2, rank % 2, 128, 64};
  }

  void fill_rows(bool joined) {
    const int* p = static_cast<int*>(pos.ptr);
    const OnecatRopeStepRowsDesc rows[3] = {
        {rope.ptr, p, 8, 0, 262144, 64, 1.e7, 1., 1048576},
        {starts.ptr, p, 8, -3, 262144, 64, 1.e7, 1., 1048576},
        {qk.ptr, static_cast<int*>(places.ptr), 8, 0, 262144, 64, 1.e7, 1., 1048576}};
    if (joined) {
      const auto d = map();
      CHECK_OK(!stream ? check::joined(rows, &d) : onecat_rope_fill_step_dcp(rows, &d, stream));
    } else {
      for (const auto& r : rows)
        CHECK_OK(!stream ? check::rope(&r) : onecat_rope_fill_step_rows(&r, stream));
    }
  }

  void reset(Context ctx, int arm, bool join_test) {
    int table[128], positions[8], qk_positions[8], virt[8];
    for (int i = 0; i < 128; ++i) {
      table[i] = i;
      // Depth probes retain the last four/eight pages of each full split.
      // The final token and every live write always have a valid address.
      if ((ctx.pages == Pages::OneTile && i % 16 < 12) ||
          (ctx.pages == Pages::TwoTiles && i % 16 < 8)) table[i] = -1;
      // Even IDs first, odd second. Entirely remote splits and two
      // batches of eight owned pages both occur in a single graph.
      if (ctx.pages == Pages::Uneven) table[i] = 2 * (i % 64) + i / 64;
      if (ctx.pages == Pages::Dummy && i < 60 && i % 5 == 1) table[i] = 128;
    }
    for (int i = 0; i < 8; ++i) {
      const int p = ctx.length - 8 + i;
      if (p < 0 || p >= 2048 || table[p / 16] < 0 || table[p / 16] >= 128)
        fail("invalid write position");
      positions[i] = p;
      // Different RoPE positions exercise the third, independent input.
      qk_positions[i] = p + (ctx.length == 257 ? 13 : 0);
      virt[i] = table[p / 16] * 16 + p % 16;
    }
    const auto cs = onecat::detail::unwrap_stream(stream);
    auto upload = [&](DevBuf& d, const void* p) {
      CHECK_CU(cudaMemcpyAsync(d.ptr, p, d.bytes, cudaMemcpyHostToDevice, cs));
    };
    upload(length, &ctx.length);
    upload(pos, positions);
    upload(places, qk_positions);
    upload(slots, virt);
    upload(blocks, table);
    // Opposite poisons catch stale tables even on successive identical inputs.
    for (auto* d : {&rope, &starts, &qk, &mapped})
      CHECK_CU(cudaMemsetAsync(d->ptr, arm ? 0xa5 : 0x5a, d->bytes, cs));
    if (!join_test) fill_rows(false);
    CHECK_CU(cudaStreamSynchronize(cs));
  }

  void watch(std::vector<Watched>& fields) const {
    fields.push_back({"physical slots", mapped.ptr, mapped.bytes});
    fields.push_back({"index query rows", rope.ptr, rope.bytes});
    fields.push_back({"group start rows", starts.ptr, starts.bytes});
    fields.push_back({"QK rows", qk.ptr, qk.bytes});
  }
};

// 128 virtual pages plus one dummy, 64 physical plus one dummy per card.
struct Attention {
  static constexpr int slice = 8 * 4 * 256 * 2, slot = slice + 8 * 4 * 4;
  static constexpr int dims[] = {1024, 256, 256, 1024, 640};
  static constexpr int cache_rows = 65 * 16;
  static constexpr auto codec = ONECAT_KV_INT8_PER_TOKEN_HEAD;
  const int rank;
  OnecatComm comm;
  DevBuf out_slots, row_numbers;
  DevBuf codes, scales, q, k, v, gate, raw, norms[4], ring, index, keys, values, ks, vs, queries, local, peer, splits;

  Attention(int r, OnecatComm c, Layer& l, const Weights& w, OnecatSession s)
      : rank(r), comm(c), out_slots(s, 32), row_numbers(s, 32),
        codes(s, 3200 * kH), scales(s, 3200 * 16 * 2),
        q(s, slice), k(s, slice / 4), v(s, slice / 4), gate(s, slice), raw(s, 8 * 640 * 2),
        norms{{s, 512}, {s, 512}, {s, 256}, {s, 256}},
        ring(s, 10 * 4 * 128 * 2), index(s, 129 * 4 * 128 * 2),
        keys(s, cache_rows * 256), values(s, cache_rows * 256),
        ks(s, cache_rows * 4), vs(s, cache_rows * 4),
        queries(s, 2 * slice), local(s, 2 * slot), peer(s, slot),
        splits(s, 64 * 16 * 257 * 4) {
    DevBuf source(s, 3200 * kH * 2);
    const void* parts[5];
    size_t offset = 0;
    for (int i = 0; i < 5; ++i) {
      auto* dst = static_cast<uint8_t*>(source.ptr) + offset;
      parts[i] = dst;
      if (w.qsa[i].size() != size_t(dims[i]) * kH * 2) fail("QSA weight shape");
      if (s) CHECK_CU(cudaMemcpyAsync(dst, w.qsa[i].data(), w.qsa[i].size(), cudaMemcpyHostToDevice, l.cs));
      offset += w.qsa[i].size();
    }
    for (int i = 0; i < 4; ++i) {
      if (norms[i].bytes != w.norms[i].size()) fail("QSA norm shape");
      if (s) CHECK_CU(cudaMemcpyAsync(norms[i].ptr, w.norms[i].data(), norms[i].bytes, cudaMemcpyHostToDevice, l.cs));
    }
    if (!s) {
      CHECK_OK(check::pack_int8(parts, dims, 5, codes.ptr, scales.ptr, kH));
      return;
    }
    CHECK_OK(onecat_int8_qpn8_quant_pack_fp16(
        parts, dims, 5, codes.ptr, scales.ptr, kH, l.stream));
    const int rows[] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int destinations[] = {2, 3, 4, 5, 6, 7, 8, 9};
    CHECK_CU(cudaMemcpyAsync(out_slots.ptr, destinations, 32, cudaMemcpyHostToDevice, l.cs));
    CHECK_CU(cudaMemcpyAsync(row_numbers.ptr, rows, 32, cudaMemcpyHostToDevice, l.cs));
    l.sync();
  }

  void reset(int lap) {
    g_seed = 8101 + 13 * lap + rank * 101;
    fill_bytes(keys.ptr, keys.bytes);
    fill_bytes(values.ptr, values.bytes);
    for (DevBuf* d : {&ks, &vs}) fill_uniform<float>(d->ptr, cache_rows, .004f, .02f);
    for (DevBuf* d : {&splits, &index, &ring, &local, &peer, &queries})
      fill_device(d->ptr, 0, d->bytes);
    CHECK_CU(cudaDeviceSynchronize());
  }

  void watch(std::vector<Watched>& fields, Layer& l) const {
    fields.push_back({"query pair", queries.ptr, queries.bytes});
    fields.push_back({"split FP32 and LSE", splits.ptr, splits.bytes});
    fields.push_back({"local FP16 and LSE", local.ptr, local.bytes});
    fields.push_back({"remote FP16 and LSE", peer.ptr, peer.bytes});
    fields.push_back({"combined", l.gdn_out.ptr, l.gdn_out.bytes});
    for (auto* d : {&keys, &values, &ks, &vs, &index, &ring})
      fields.push_back({"KV and index", d->ptr, d->bytes});
  }

  void forward(Layer& l, const void* x, Step& step, bool tiles, bool joined) {
    const int sub = rank % 2;
    const auto ints = [](DevBuf& b) { return static_cast<int*>(b.ptr); };
    const auto floats = [](DevBuf& b) { return static_cast<float*>(b.ptr); };
    const auto ptr = [](DevBuf& b, int offset) { return static_cast<uint8_t*>(b.ptr) + offset; };
    void* outputs[] = {q.ptr, k.ptr, v.ptr, gate.ptr, raw.ptr};
    OnecatGemmInt8Qpn8Desc proj{};
    proj.a = x;
    proj.codes = codes.ptr;
    proj.scales_f16 = scales.ptr;
    proj.outputs = outputs;
    proj.n_list = dims;
    proj.num_outs = 5;
    proj.m = 8;
    proj.k = kH;
    proj.alpha = 1.f;
    CHECK_OK(!l.sess ? check::int8(&proj) : onecat_gemm_int8_qpn8_sm70(&proj, l.stream));
    if (!joined) {
      const auto map = step.map();
      CHECK_OK(!l.sess ? check::slots(&map) : onecat_attn_dcp_map_slots(&map, l.stream));
    }
    OnecatQsaFusedPrepDesc prep{};
    prep.q = q.ptr;
    prep.k = k.ptr;
    prep.v = v.ptr;
    prep.q_norm_w = norms[0].ptr;
    prep.k_norm_w = norms[1].ptr;
    prep.cos_sin_cache = step.qk.ptr;
    prep.positions = ints(step.pos);
    prep.slot_mapping = ints(step.mapped);
    prep.k_cache = keys.ptr;
    prep.v_cache = values.ptr;
    prep.qk_raw = raw.ptr;
    prep.idx_q_norm_w = norms[2].ptr;
    prep.idx_k_norm_w = norms[3].ptr;
    prep.query_start_loc = ints(l.q_start);
    prep.block_table = ints(step.blocks);
    prep.state_slots = ints(l.state_slot);
    prep.out_state_slots = ints(out_slots);
    prep.rope_positions = ints(row_numbers);
    prep.idx_q_rope = step.rope.ptr;
    prep.idx_k_rope = step.starts.ptr;
    prep.raw_k_ring = ring.ptr;
    prep.k_idx_cache = index.ptr;
    prep.num_seqs = prep.num_kv_heads = prep.idx_shard_count = 1;
    prep.num_tokens = 8;
    prep.num_q_heads = prep.idx_heads = prep.page_size_idx = 4;
    prep.max_pages = 128;
    prep.rms_eps = kEps;
    prep.gemma_norm = true;
    CHECK_OK(!l.sess ? check::prep(&prep, codec, floats(ks), floats(vs)) :
        onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant(
        &prep, codec, floats(ks), floats(vs), l.stream));
    if (l.sess) CHECK_OK(onecat_comm_pair_exchange(comm, q.ptr, ptr(queries, (1 - sub) * slice),
        ptr(queries, sub * slice), slice, rank ^ 1, l.stream));

    OnecatDcpPagedLseDesc d{};
    d.q = queries.ptr;
    d.k_cache = keys.ptr;
    d.v_cache = values.ptr;
    d.k_scales = floats(ks);
    d.v_scales = floats(vs);
    d.block_table = ints(step.blocks);
    d.seq_lens = ints(step.length);
    d.query_start_loc = ints(l.q_start);
    d.query_positions = ints(step.pos);
    d.out_local = local.ptr;
    d.lse_local = reinterpret_cast<float*>(ptr(local, slice));
    d.workspace = splits.ptr;
    d.workspace_bytes = splits.bytes;
    d.peer_stride_bytes = slot;
    d.num_seqs = d.num_kv_heads = 1;
    d.num_tokens = d.max_q_len = 8;
    d.max_kv_len = 2048;
    d.max_blocks_per_seq = 128;
    d.dcp_size = 2;
    d.dcp_rank = sub;
    d.virtual_dummy_block = 128;
    d.phys_dummy_block = 64;
    d.local_q_heads = 4;
    d.head_dim = 256;
    d.block_size = 16;
    d.softmax_scale = 1.f / 16;
    d.kv_codec = codec;
    d.is_causal = true;
    if (!l.sess) {
      CHECK_OK(tiles ? check::tiles(&d) : check::dense(&d));
    } else if (tiles) {
      CHECK_OK(onecat_attn_dcp_paged_lse_tiles(l.sess, &d, l.stream));
    } else {
      CHECK_OK(onecat_attn_dcp_paged_lse(l.sess, &d, l.stream));
    }
    if (l.sess) CHECK_OK(onecat_comm_pair_exchange(comm, ptr(local, (1 - sub) * slot),
        peer.ptr, nullptr, slot, rank ^ 1, l.stream));
    OnecatDcpLseCombineDesc combine{
        ptr(local, sub * slot), reinterpret_cast<float*>(ptr(local, sub * slot + slice)),
        peer.ptr, reinterpret_cast<float*>(ptr(peer, slice)), gate.ptr, l.gdn_out.ptr,
        0, 8, 4, 256, 2};
    CHECK_OK(!l.sess ? check::combine(&combine) : onecat_attn_dcp_lse_combine(&combine, l.stream));
  }
};
}  // namespace round_replay
