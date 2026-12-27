// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once

#ifdef __CUDACC__
#define ONECAT_DCP_HD __host__ __device__
#else
#define ONECAT_DCP_HD
#endif

namespace onecat::dcp_tiles {
// Keep the original split boundaries. Even with arbitrary block IDs each
// short split contains at most sixteen pages, including holes and dummy pages.
struct Span { int groups, first, end; };
ONECAT_DCP_HD constexpr Span split(int kv, int id) {
  const int pages = (kv + 15) / 16;
  const int groups = pages > 0 ? (pages + 15) / 16 : 1;
  const int width = (pages + groups - 1) / groups;
  return {groups, id * width, (id + 1) * width < pages ? (id + 1) * width : pages};
}

ONECAT_DCP_HD inline int compact_index(unsigned mask, int lane) {
  const unsigned before = mask & ((1u << lane) - 1u);
#ifdef __CUDA_ARCH__
  return __popc(before);
#else
  return __builtin_popcount(before);
#endif
}

ONECAT_DCP_HD constexpr int value_word(int row, int c) {
  return c ^ ((row & 3) << 3);
}
static_assert(split(1500, 5).first == 80 && split(1500, 5).end == 94);
static_assert(split(257, 0).end == 9 && split(256, 0).groups == 1);
}  // namespace onecat::dcp_tiles

#undef ONECAT_DCP_HD
