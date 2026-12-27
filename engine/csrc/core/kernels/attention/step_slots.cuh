// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include "runtime/launch_checks.hpp"
#include <cstdint>

namespace onecat {
// DCP2, 16-token pages. Both peers map the dummy, neither maps padding.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int32_t step_slot(int32_t slot, int32_t rank, int32_t dummy, int32_t local_dummy) {
  if (slot < 0) return -1;
  const int page = slot >> 4;
  const int offset = slot & 15;
  if (page == dummy) return local_dummy * 16 + offset;
  return (page & 1) == rank ? (page >> 1) * 16 + offset : -1;
}
// A single set of frequency parameters is safe only if all descriptors
// agree. The second table always follows the first table's positions.
inline bool valid_step_tables(const OnecatRopeStepRowsDesc rows[3],
                              const OnecatDcpSlotMapDesc* map) {
  if (!rows || !map || preflight::slots(map) != ONECAT_OK || map->num_tokens != 8 ||
      map->block_size != 16 || map->dcp_size != 2 ||
      map->virtual_slots == map->phys_slots ||
      map->phys_dummy_block < 0 || map->phys_dummy_block > INT32_MAX / 16)
    return false;
  for (int i = 0; i < 3; ++i) {
    const auto& r = rows[i];
    if (preflight::rope(&r) != ONECAT_OK || r.num_rows != 8 || r.rotary_dim != 64 ||
        r.position_offset != (i == 1 ? -3 : 0) ||
        r.rows == rows[(i + 1) % 3].rows || (i == 1 && r.positions != rows[0].positions) ||
        r.max_position != rows[0].max_position || r.rope_theta != rows[0].rope_theta ||
        r.yarn_factor != rows[0].yarn_factor ||
        r.yarn_original_max_position != rows[0].yarn_original_max_position)
      return false;
  }
  return true;
}
}  // namespace onecat
