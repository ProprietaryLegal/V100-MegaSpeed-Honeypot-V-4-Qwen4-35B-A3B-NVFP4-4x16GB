// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Input of test_q4_layer_programs --four. The CPU-only --inspect mode
// consumes exactly the same slices of the four real rank files.
#pragma once

namespace round_replay {

constexpr int kMaxLayers = 5, kRanks = 512 / kInter;
enum class Trial { Hc, Tiles, Join };
constexpr int first_layer(Trial t) { return t == Trial::Join ? 7 : (t == Trial::Tiles ? 5 : 4); }
constexpr int layer_count(Trial t) { return kRanks == 1 ? 1 : (t == Trial::Join ? 5 : 3); }

[[noreturn]] void fail(const std::string& why) {
  std::fprintf(stderr, "FAILED: %s\n", why.c_str());
  std::exit(1);
}

struct Reader {
  std::ifstream files[kRanks], index;
  size_t total = 0;
  const Trial trial;
  const int first;
  Reader(const std::string& dir, const char* path, Trial t = Trial::Hc)
      : index(path), trial(t), first(first_layer(t)) {
    for (int r = 0; r < kRanks; ++r) {
      files[r].open(dir + "/rank" + std::to_string(r) + ".1cw", std::ios::binary);
      if (!files[r]) fail("cannot read rank " + std::to_string(r));
    }
    if (!index) fail("cannot read the weight index");
  }

  using Bytes = std::vector<uint8_t>;
  Bytes read(int rank, const std::string& expected, size_t size, bool shared) {
    int r, src;
    size_t start, bytes;
    std::string name;
    if (!(index >> r >> name >> src >> start >> bytes) || r != rank ||
        src != (shared ? 0 : rank) || name != expected || size != bytes ||
        start < (1u << 20) || start % 256 != 0) {
      fail("bad slice " + expected);
    }
    Bytes out(bytes);
    if (!files[src].seekg(start).read(reinterpret_cast<char*>(out.data()), bytes)) {
      fail("short read of " + expected);
    }
    total += bytes;
    return out;
  }
  void finish() {
    std::string extra;
    if (index >> extra || !index.eof()) fail("trailing or unreadable weight index");
    std::printf("rank files: %zu bytes, layers %d through %d, ranks=%d\n",
                total, first, first + layer_count(trial) - 1, kRanks);
  }
};

// Verify in file order, one layer on one rank in RAM at a time.
struct Weights {
  using Bytes = Reader::Bytes;
  Bytes qkv, z, b, a, conv, alog, dtb, norm, out, router, up, down, gate;
  Bytes qsa[5], norms[4];
  Bytes codes[2], scales[2], global[2], hn[2], wd[2], wi[2], wu[2];

  Weights(Reader& in, int rank, int layer) {
    const auto prefix = [](int n) { return "layers." + std::to_string(n) + "."; };
    const std::string g = prefix(layer) + "linear_attn.";
    const std::string m = prefix(layer) + "mlp.";
    const auto get = [&](const std::string& name, size_t bytes, bool shared = false) {
      return in.read(rank, name, bytes, shared);
    };
    if (layer == 7 || layer == 11) {
      const auto q = prefix(layer) + "self_attn.";
      qsa[0] = get(q + "q_proj.weight", 1024 * kH * 2);
      qsa[1] = get(q + "k_proj.weight", 256 * kH * 2);
      qsa[2] = get(q + "v_proj.weight", 256 * kH * 2);
      qsa[3] = get(q + "q_gate_proj.weight", 1024 * kH * 2);
      qsa[4] = get(q + "indexer.index_qk_proj.weight", 640 * kH * 2, true);
      norms[0] = get(q + "q_norm.weight", 512, true);
      norms[1] = get(q + "k_norm.weight", 512, true);
      norms[2] = get(q + "indexer.q_layernorm.weight", 256, true);
      norms[3] = get(q + "indexer.k_layernorm.weight", 256, true);
      out = get(q + "o_proj.weight", kH * kZ * 2);
    } else {
      qkv = get(g + "in_proj_qkv.weight", kQkv * kH * 2);
      z = get(g + "in_proj_z.weight", kZ * kH * 2);
      b = get(g + "in_proj_b.weight", kVHeads * kH * 2);
      a = get(g + "in_proj_a.weight", b.size());
      conv = get(g + "conv1d.weight", kQkv * 4 * 2);
      alog = get(g + "A_log", kVHeads * 4);
      dtb = get(g + "dt_bias", kVHeads * 4);
      norm = get(g + "norm.weight", 128 * 2, true);
      out = get(g + "out_proj.weight", kH * kZ * 2);
    }
    router = get(m + "gate.weight", kExperts * kH * 2, true);
    up = get(m + "shared_expert.gate_up_proj.weight", 2 * kInter * kH * 2);
    down = get(m + "shared_expert.down_proj.weight", kH * kInter * 2);
    gate = get(m + "shared_expert_gate.weight", kH * 2, true);
    for (int w = 0; w < 2; ++w) {
      const std::string e = m + (w ? "experts.w2." : "experts.w13.");
      const size_t n = w ? Layer::kW13 / 2 : Layer::kW13;
      codes[w] = get(e + "weight_packed", n);
      scales[w] = get(e + "weight_scale", n / 8);
      global[w] = get(e + "weight_scale_2", kExperts * 4);
    }
    for (int w = 0; w < 2; ++w) {
      const std::string h = prefix(layer + w) +
          (w ? "attn_hyper_connection." : "mlp_hyper_connection.");
      hn[w] = get(h + "hc_norm.weight", kHyper * 2, true);
      wd[w] = get(h + "input_mix_weight_down.weight", 256 * kHyper * 2, true);
      wi[w] = get(h + "block_inject_weight.weight", 4 * kHyper * 2, true);
      wu[w] = get(h + "input_mix_weight_up.weight", kHyper * 256 * 2, true);
    }
  }

  // Same pack functions, orientation and order as qwen4_moe/pack.rs.
  void install(int rank, Layer& l, DevBuf& next_norm) const {
    const auto put = [&](DevBuf& dst, const Bytes& src, size_t off = 0) {
      if (off + src.size() > dst.bytes) fail("short device weight buffer");
      if (!l.sess) return;
      CHECK_CU(cudaMemcpyAsync(static_cast<uint8_t*>(dst.ptr) + off, src.data(),
                               src.size(), cudaMemcpyHostToDevice, l.cs));
    };
    if (!qkv.empty()) {
      put(l.cw, conv);
      put(l.alog, alog);
      put(l.dtb, dtb);
      put(l.norm, norm);
      put(l.ba_w, b);
      put(l.ba_w, a, b.size());
    }
    put(l.down_w, down);
    put(l.gate_w, gate);
    // Temporary raw buffers are never part of a graph. Do not overwrite
    // them on the default stream until the preceding pack has finished.
    DevBuf x(l.sess, codes[0].size()), y(l.sess, scales[0].size());
    DevBuf inj(l.sess, wi[0].size());
    const void* src[] = {x.ptr, y.ptr};
    if (!qkv.empty()) {
      put(x, qkv);
      put(y, z);
      const int dims[] = {kQkv, kZ};
      CHECK_OK(!l.sess ? check::pack_int8(src, dims, 2, l.in_codes.ptr, l.in_scales.ptr, kH) :
        onecat_int8_qpn8_quant_pack_fp16(src, dims, 2, l.in_codes.ptr, l.in_scales.ptr, kH, l.stream));
      l.sync();
    }
    put(x, out);
    const int h = kH;
    CHECK_OK(!l.sess ? check::pack_int8(src, &h, 1, l.ocodes.ptr, l.oscales.ptr, kZ) :
        onecat_int8_qpn8_quant_pack_fp16(src, &h, 1, l.ocodes.ptr, l.oscales.ptr, kZ, l.stream));
    l.sync();
    put(x, router);
    put(y, up);
    // Each router call packs exactly 256 shared rows, as in pack.rs.
    for (size_t off = 0; off < up.size(); off += 256 * kH * 2) {
      auto* sw = static_cast<uint8_t*>(y.ptr) + off;
      auto* dst = static_cast<uint8_t*>(l.sw.ptr) + off;
      CHECK_OK(!l.sess ? check::pack_router(x.ptr, l.rw.ptr, sw, dst) :
          onecat_router_pack_fp16_weights(x.ptr, l.rw.ptr, sw, dst, l.stream));
    }
    l.sync();
    for (int w = 0; w < 2; ++w) {
      put(x, codes[w]);
      put(y, scales[w]);
      put(w ? l.g2 : l.g13, global[w]);
      OnecatMoeNvfp4PrepackDesc moe{x.ptr, y.ptr, w ? l.w2.ptr : l.w13.ptr,
          w ? l.s2.ptr : l.s13.ptr, kExperts, w ? kH : 2 * kInter,
          w ? kInter : kH, true, w == 0};
      CHECK_OK(!l.sess ? check::pack_moe(&moe) : onecat_moe_nvfp4_qpn_prepack(&moe, l.stream));
      l.sync();
      put(w ? next_norm : l.nw, hn[w]);
      put(x, wd[w]);
      put(y, wu[w]);
      put(inj, wi[w]);
      if constexpr (kRanks == 1) {
        CHECK_OK(!l.sess ?
            check::hc_pack_m8_weights(x.ptr, inj.ptr, l.wd[w].ptr, y.ptr, l.wu[w].ptr) :
            onecat_hc_pack_m8_weights(x.ptr, inj.ptr, l.wd[w].ptr, y.ptr, l.wu[w].ptr, l.stream));
      } else {
        OnecatHcPack1HopDesc mix{x.ptr, inj.ptr, y.ptr,
            l.wd[w].ptr, l.wi[w].ptr, l.wu[w].ptr, rank, kRanks, kH, 256, 4};
        CHECK_OK(!l.sess ? check::pack_hc(&mix) : onecat_hc_pack_1hop_fp16_weights(&mix, l.stream));
      }
      l.sync();
    }
  }
};

}  // namespace round_replay
