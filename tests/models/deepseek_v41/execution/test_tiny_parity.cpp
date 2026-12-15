#include "models/deepseek_v41/execution/forward.h"
#include "models/deepseek_v41/load/load.h"
#include "npy.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using ninfer::models::deepseek_v41::ChunkRequest;
using ninfer::models::deepseek_v41::DraftRequest;
using ninfer::models::deepseek_v41::LoadedModel;
using ninfer::models::deepseek_v41::SequenceState;
using ninfer::models::deepseek_v41::draft;
using ninfer::models::deepseek_v41::forward_chunk;
using ninfer::models::deepseek_v41::load_model;

struct Score {
    float max_abs = 0.f;
    double cosine = 0;
    bool top1     = false;
};

int argmax_of(const float* row, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (row[i] > row[best]) { best = i; }
    }
    return best;
}

Score compare_row(const float* got, const float* ref, int n) {
    Score score;
    double dot = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        if (d > score.max_abs) { score.max_abs = d; }
        dot += static_cast<double>(got[i]) * ref[i];
        aa += static_cast<double>(got[i]) * got[i];
        bb += static_cast<double>(ref[i]) * ref[i];
    }
    score.cosine = dot / std::sqrt(aa * bb + 1e-30);
    score.top1   = argmax_of(got, n) == argmax_of(ref, n);
    return score;
}

void report(const char* name, int step, const Score& score) {
    std::cout << name << " " << step << "  max|" << score.max_abs << "|  cos " << score.cosine
              << "  top1 " << (score.top1 ? "ok" : "DIFF") << "\n";
}

bool close_enough(const Score& score) { return score.top1 && score.cosine >= 0.9999; }

std::vector<float> run_prefill(LoadedModel& model, SequenceState& state, const std::int32_t* ids, int n,
                               bool all, cudaStream_t stream) {
    ChunkRequest request;
    request.token_ids = ids;
    request.n         = n;
    request.start_pos = 0;
    request.all_logits = all;
    const int rows = all ? n : 1;
    std::vector<float> logits(static_cast<std::size_t>(rows) * model.config.vocab);
    forward_chunk(model, state, request, logits.data(), nullptr, stream);
    return logits;
}

} // namespace

int main() {
    const char* root = std::getenv("NINFER_DS41_TINY");
    if (root == nullptr || root[0] == '\0') {
        std::cout << "NINFER_DS41_TINY is unset\n";
        return 77;
    }
    const std::filesystem::path base(root);
    const auto artifact = base / "ninfer" / "deepseek_v41.ninfer";
    const auto golden = base / "golden";
    if (!std::filesystem::exists(artifact) || !std::filesystem::exists(golden / "prompt_ids.npy")) {
        std::cout << "tiny artifact or golden data is missing under " << base << "\n";
        return 77;
    }

    const auto prompt = ninfer::test::npy::load(golden / "prompt_ids.npy");
    const auto prefill_len_arr = ninfer::test::npy::load(golden / "prefill_len.npy");
    const auto prefill_gold = ninfer::test::npy::load(golden / "prefill_logits.npy");
    const auto decode_gold = ninfer::test::npy::load(golden / "decode_logits.npy");
    const auto draft_ids = ninfer::test::npy::load(golden / "draft_ids.npy");
    const auto draft_logits = ninfer::test::npy::load(golden / "draft_logits.npy");
    const auto draft_conf = ninfer::test::npy::load(golden / "draft_confidence.npy");
    const int prefill_n = prefill_len_arr.i32()[0];
    const int vocab = static_cast<int>(prefill_gold.shape.back());
    const int steps = static_cast<int>(decode_gold.shape[0]);
    const int block = static_cast<int>(draft_logits.shape[1]);
    const std::int32_t* ids = prompt.i32();

    ninfer::DeviceContext device(0);
    if (const char* dump = std::getenv("NINFER_DS41_DUMP")) {
        ninfer::models::deepseek_v41::set_activation_dump(dump);
    }
    LoadedModel model = load_model(artifact.string(), device);
    if (model.config.vocab != vocab) {
        std::cerr << "vocab " << model.config.vocab << " != golden " << vocab << "\n";
        return 1;
    }
    if (const char* dump = std::getenv("NINFER_DS41_DUMP")) {
        std::vector<float> row(static_cast<std::size_t>(model.config.hidden));
        std::vector<std::uint16_t> bits(row.size());
        cudaMemcpy(bits.data(), model.weights.embed, bits.size() * 2u, cudaMemcpyDeviceToHost);
        for (std::size_t i = 0; i < row.size(); ++i) {
            std::uint32_t u = static_cast<std::uint32_t>(bits[i]) << 16;
            std::memcpy(&row[i], &u, 4);
        }
        std::ofstream table(std::filesystem::path(dump) / "embed_row0.f32", std::ios::binary);
        table.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * 4u));
        std::cout << "prompt0 " << ids[0] << " embed0 " << row[0] << " " << row[1] << " " << row[2] << "\n";
    }
    SequenceState once(model, 128, device.stream);

    cudaEvent_t tic, toc;
    cudaEventCreate(&tic);
    cudaEventCreate(&toc);
    cudaEventRecord(tic, device.stream);
    std::vector<float> full = run_prefill(model, once, ids, prefill_n, true, device.stream);
    cudaEventRecord(toc, device.stream);
    cudaEventSynchronize(toc);
    float prefill_ms = 0.f;
    cudaEventElapsedTime(&prefill_ms, tic, toc);
    std::cout << "one-shot prefill " << prefill_n << " tokens: " << prefill_ms << " ms\n";

    Score prefill_score = compare_row(full.data() + static_cast<std::size_t>(prefill_n - 1) * vocab,
                                      prefill_gold.f32(), vocab);
    report("prefill", prefill_n - 1, prefill_score);
    bool ok = close_enough(prefill_score);

    DraftRequest seed;
    seed.start_pos = 0;
    seed.main_rows = prefill_n;
    draft(model, once, seed, device.stream);

    std::vector<float> decode_got(static_cast<std::size_t>(steps) * vocab);
    int draft_top1 = 0;
    int draft_positions = 0;
    float draft_logit_abs = 0.f;
    float conf_abs = 0.f;
    for (int step = 0; step < steps; ++step) {
        const int pos = prefill_n + step;
        ChunkRequest request;
        request.token_ids = ids + pos;
        request.n         = 1;
        request.start_pos = pos;
        float* row = decode_got.data() + static_cast<std::size_t>(step) * vocab;
        forward_chunk(model, once, request, row, nullptr, device.stream);
        Score score = compare_row(row, decode_gold.f32() + static_cast<std::size_t>(step) * vocab, vocab);
        report("decode", pos, score);
        ok = ok && close_enough(score);

        DraftRequest spec;
        spec.token     = argmax_of(row, vocab);
        spec.start_pos = pos;
        spec.want_logits = true;
        auto result = draft(model, once, spec, device.stream);
        const std::int32_t* want_ids = draft_ids.i32() + static_cast<std::size_t>(step) * (block + 1);
        const float* want_logits = draft_logits.f32() + static_cast<std::size_t>(step) * block * vocab;
        const float* want_conf = draft_conf.f32() + static_cast<std::size_t>(step) * block;
        if (static_cast<int>(result.ids.size()) != block + 1) { ok = false; }
        for (int i = 0; i < block; ++i) {
            ++draft_positions;
            const Score part = compare_row(result.logits.data() + static_cast<std::size_t>(i) * vocab,
                                           want_logits + static_cast<std::size_t>(i) * vocab, vocab);
            if (part.max_abs > draft_logit_abs) { draft_logit_abs = part.max_abs; }
            const int got = i + 1 < static_cast<int>(result.ids.size()) ? result.ids[static_cast<std::size_t>(i + 1)] : -1;
            if (got == want_ids[i + 1] && part.top1) { ++draft_top1; }
            else { ok = false; }
            conf_abs = std::max(conf_abs, std::fabs(result.confidence[static_cast<std::size_t>(i)] - want_conf[i]));
        }
        if (!result.ids.empty() && result.ids[0] != want_ids[0]) { ok = false; }
    }
    std::cout << "draft top1 " << draft_top1 << "/" << draft_positions << "  logit max|" << draft_logit_abs
              << "|  confidence max|" << conf_abs << "|\n";

    SequenceState chunked(model, 128, device.stream);
    std::vector<float> chunk_logits(full.size());
    for (int at = 0; at < prefill_n;) {
        const int n = std::min(7, prefill_n - at);
        ChunkRequest request;
        request.token_ids = ids + at;
        request.n         = n;
        request.start_pos = at;
        request.all_logits = true;
        forward_chunk(model, chunked, request, chunk_logits.data() + static_cast<std::size_t>(at) * vocab, nullptr,
                      device.stream);
        at += n;
    }
    int chunk_top1 = 0;
    float chunk_abs = 0.f;
    double chunk_cos = 1;
    for (int row = 0; row < prefill_n; ++row) {
        Score score = compare_row(chunk_logits.data() + static_cast<std::size_t>(row) * vocab,
                                  full.data() + static_cast<std::size_t>(row) * vocab, vocab);
        if (score.max_abs > chunk_abs) { chunk_abs = score.max_abs; }
        if (score.cosine < chunk_cos) { chunk_cos = score.cosine; }
        if (score.top1) { ++chunk_top1; }
        else { ok = false; }
    }
    Score chunk_last = compare_row(chunk_logits.data() + static_cast<std::size_t>(prefill_n - 1) * vocab,
                                   prefill_gold.f32(), vocab);
    ok = ok && close_enough(chunk_last) && chunk_cos >= 0.9999;
    std::cout << "chunk-7 vs one-shot  top1 " << chunk_top1 << "/" << prefill_n << "  max|" << chunk_abs
              << "|  cos " << chunk_cos << "\n";

    SequenceState batched(model, 128, device.stream);
    run_prefill(model, batched, ids, prefill_n, false, device.stream);
    int verify_top1 = 0;
    float verify_abs = 0.f;
    double verify_cos = 1;
    for (int at = 0; at < steps;) {
        const int n = std::min(3, steps - at);
        ChunkRequest request;
        request.token_ids = ids + prefill_n + at;
        request.n         = n;
        request.start_pos = prefill_n + at;
        request.all_logits = true;
        std::vector<float> rows(static_cast<std::size_t>(n) * vocab);
        forward_chunk(model, batched, request, rows.data(), nullptr, device.stream);
        for (int i = 0; i < n; ++i) {
            Score score = compare_row(rows.data() + static_cast<std::size_t>(i) * vocab,
                                      decode_gold.f32() + static_cast<std::size_t>(at + i) * vocab, vocab);
            if (score.max_abs > verify_abs) { verify_abs = score.max_abs; }
            if (score.cosine < verify_cos) { verify_cos = score.cosine; }
            if (score.top1 && close_enough(score)) { ++verify_top1; }
            else { ok = false; }
        }
        at += n;
    }
    std::cout << "verify n=3 vs golden  top1 " << verify_top1 << "/" << steps << "  max|" << verify_abs
              << "|  cos " << verify_cos << "\n";

    cudaEventDestroy(tic);
    cudaEventDestroy(toc);
    if (!ok) {
        std::cerr << "tiny parity failed\n";
        return 1;
    }
    std::cout << "tiny parity passed\n";
    return 0;
}
