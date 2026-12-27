// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
// In --inspect construct the same objects with independent, correctly
// sized host address ranges. No copies, device allocation or launches.
// Card runs check device addresses using the public entries.
struct DevBuf {
  std::unique_ptr<moe_fixture::DevBuf> device;
  std::unique_ptr<uint8_t[]> host;
  void* ptr;
  size_t bytes;
  DevBuf(OnecatSession s, size_t n)
      : device(s ? std::make_unique<moe_fixture::DevBuf>(s, n) : nullptr),
        host(s ? nullptr : new uint8_t[n]),
        ptr(s ? device->ptr : host.get()), bytes(n) {}
};
