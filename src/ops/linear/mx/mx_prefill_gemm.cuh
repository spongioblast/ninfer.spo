#pragma once

#include "ops/linear/mx/mx_internal.h"

namespace ninfer::ops::mx {

// M >= 32 and K a multiple of 128. Smaller K stays on the legacy tile.
bool mx_prefill_covers(const LinearSpec& spec);

void launch_mx_prefill(const LinearSpec& spec);

} // namespace ninfer::ops::mx
