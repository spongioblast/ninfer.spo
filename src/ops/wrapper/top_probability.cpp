// ninfer::ops - top_probability wrapper: public contract validation and launcher dispatch.
#include "ninfer/ops/top_probability.h"

#include "ops/launcher/top_probability.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require_rank_two(const Tensor& tensor, const char* label) {
    if (tensor.ne[0] <= 0 || tensor.ne[1] <= 0 || tensor.ne[2] != 1 || tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string("top_probability: ") + label +
                                    " must be rank-2 with positive dimensions");
    }
}

void require_vector(const Tensor& tensor, std::int32_t columns, const char* label) {
    if (tensor.ne[0] != columns || tensor.ne[1] != 1 || tensor.ne[2] != 1 || tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string("top_probability: ") + label +
                                    " must have shape [columns]");
    }
}

void require_accessible(const Tensor& tensor, std::size_t alignment, const char* label) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string("top_probability: ") + label +
                                    " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string("top_probability: ") + label +
                                    " data must be non-null");
    }
    if ((reinterpret_cast<std::uintptr_t>(tensor.data) & (alignment - 1)) != 0) {
        throw std::invalid_argument(std::string("top_probability: ") + label +
                                    " data is not naturally aligned");
    }
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.data);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.data);
    if (lhs_begin <= rhs_begin) { return rhs_begin - lhs_begin < lhs.bytes(); }
    return lhs_begin - rhs_begin < rhs.bytes();
}

} // namespace

void top_probability(const Tensor& logits, const Tensor& ids, std::int32_t valid_rows,
                     Tensor& output, cudaStream_t stream) {
    if (logits.dtype != DType::BF16) {
        throw std::invalid_argument("top_probability: logits must be BF16");
    }
    if (ids.dtype != DType::I32) {
        throw std::invalid_argument("top_probability: ids must be I32");
    }
    if (output.dtype != DType::FP32) {
        throw std::invalid_argument("top_probability: output must be FP32");
    }

    require_rank_two(logits, "logits");
    const std::int32_t columns = logits.ne[1];
    require_vector(ids, columns, "ids");
    require_vector(output, columns, "output");
    if (valid_rows <= 0 || valid_rows > logits.ne[0]) {
        throw std::invalid_argument("top_probability: valid_rows must be in [1, physical_rows]");
    }

    (void)logits.bytes();
    (void)ids.bytes();
    (void)output.bytes();
    require_accessible(logits, alignof(std::uint16_t), "logits");
    require_accessible(ids, alignof(std::int32_t), "ids");
    require_accessible(output, alignof(float), "output");
    if (overlaps(output, logits) || overlaps(output, ids)) {
        throw std::invalid_argument("top_probability: output must not overlap either input");
    }

    detail::top_probability_launch(logits, ids, valid_rows, output, stream);
}

} // namespace ninfer::ops
