#pragma once

#include "product/media_acquire/acquire.h"

#include <string>
#include <vector>

namespace ninfer::product::media_acquire {

std::vector<std::uint8_t> fetch_url_winhttp(std::string url, const Policy& policy);

} // namespace ninfer::product::media_acquire
