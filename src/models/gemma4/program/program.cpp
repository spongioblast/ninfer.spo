#include "models/gemma4/program/program_internal.h"
namespace ninfer::models::gemma4 {

std::size_t Program::Impl::workspace_bytes(const LoadedText& loaded, std::uint32_t chunk) {
    const std::size_t layers = layer_bytes(loaded, chunk);
    const std::size_t logits = static_cast<std::size_t>(loaded.vocab) * kScoreTile * 2U +
                               gemma4_logits_workspace_bytes(loaded.output_head, kScoreTile);
    const std::size_t sampling = ops::sampling_workspace_capacity_bytes(loaded.vocab, 1, 1);
    std::size_t draft = 0;
    if (loaded.draft != nullptr) {
        const auto columns = static_cast<std::size_t>(kMinChunk);
        const std::size_t round_logits =
            static_cast<std::size_t>(loaded.vocab) * columns * 2U +
            gemma4_logits_workspace_bytes(loaded.output_head, static_cast<int>(columns)) +
            ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                loaded.vocab, 1, static_cast<std::int32_t>(kMaxDraftTokens), 1, 1);
        draft = std::max(gemma4_draft_workspace_bytes(*loaded.draft),
                         layer_bytes(loaded, kMinChunk) + round_logits);
    }
    std::size_t vision = 0;
    if (loaded.vision) {
        const int pooled  = loaded.vision->default_output_length;
        const int patches = pooled * loaded.vision->pooling_kernel_size *
                            loaded.vision->pooling_kernel_size;
        vision = gemma4_vision_workspace_bytes(*loaded.vision, patches, pooled);
    }
    return std::max({layers, logits + sampling, draft, vision}) + (64U << 20U);
}

Program::Impl::Impl(LoadedText& loaded, std::uint32_t token_capacity, std::uint32_t prefill_chunk,
     std::uint32_t drafts, cudaStream_t device_stream, const CacheBudget& budget)
    : model(&loaded), stream(device_stream), gemm(device_stream), vocab(loaded.vocab),
      hidden(loaded.hidden), capacity(token_capacity),
      chunk(std::clamp<std::uint32_t>(prefill_chunk, kMinChunk, kMaxChunk)),
      workspace(workspace_bytes(loaded, chunk)), draft_tokens(drafts) {
    if (vocab <= 0 || hidden <= 0 || loaded.layers.empty() || capacity == 0) {
        throw std::invalid_argument("gemma4 program: model is empty");
    }
    if (draft_tokens > kMaxDraftTokens || (draft_tokens > 0 && loaded.draft == nullptr)) {
        throw std::invalid_argument("gemma4 program: MTP needs the assistant and 1..15 drafts");
    }
    if (draft_tokens > 0) {
        carry_buf = DeviceBuffer(static_cast<std::size_t>(hidden) * 2);
        round_buf = DeviceBuffer(kRoundSlots * sizeof(std::int32_t));
    }
    pages      = static_cast<int>((capacity + 63U) / 64U);
    id_buf     = DeviceBuffer(static_cast<std::size_t>(chunk) * 4);
    pos_buf    = DeviceBuffer(static_cast<std::size_t>(chunk) * 4);
    hidden_buf = DeviceBuffer(static_cast<std::size_t>(hidden) * chunk * 2);
    config_buf = DeviceBuffer(sizeof(ops::SamplingConfig));
    counts_buf = DeviceBuffer(static_cast<std::size_t>(vocab) * 4);
    step_buf   = DeviceBuffer(3 * sizeof(std::int32_t));
    window     = sliding_window(loaded);
    ring_pages = window > 0 ? std::min(pages, sliding_ring_pages(chunk, window)) : pages;
    pool_pages = pages + static_cast<int>(budget.extra_tokens / 64U);
    table_buf  = DeviceBuffer(static_cast<std::size_t>(pages) * 4);
    table_buf.fill(0);
    block                                = Tensor(table_buf.p, DType::I32, {pages});
    const std::vector<std::int32_t> ring = ring_block_table(pages, ring_pages);
    ring_table_buf                       = DeviceBuffer(ring.size() * 4);
    ring_table_buf.copy_from_host(ring.data(), ring_table_buf.bytes);
    ring_block = Tensor(ring_table_buf.p, DType::I32, {pages});
    k_store.reserve(loaded.layers.size());
    v_store.reserve(loaded.layers.size());
    k_pages.reserve(loaded.layers.size());
    v_pages.reserve(loaded.layers.size());
    caches.reserve(loaded.layers.size());
    for (const Gemma4LayerWeights& layer : loaded.layers) {
        const int layer_pages   = layer.global_layer ? pool_pages : ring_pages;
        const std::size_t bytes = layer_kv_bytes(layer, layer_pages) / 2U;
        k_store.emplace_back(bytes);
        v_store.emplace_back(bytes);
        k_store.back().fill(0);
        v_store.back().fill(0);
        const std::initializer_list<std::int32_t> shape{layer.head_dim, kKvPageTokens,
                                                        layer.kv_heads, layer_pages};
        k_pages.emplace_back(k_store.back().p, DType::BF16, shape);
        v_pages.emplace_back(v_store.back().p, DType::BF16, shape);
    }
    PrefixCache::Config setup{.table_pages = pages,
                              .table       = static_cast<std::int32_t*>(table_buf.p),
                              .history     = budget.history};
    for (std::size_t index = 0; index < loaded.layers.size(); ++index) {
        const bool global      = loaded.layers[index].global_layer;
        const Tensor* table_of = global ? &block : &ring_block;
        caches.push_back({&k_pages[index], &v_pages[index], table_of});
        const std::size_t page_bytes = layer_kv_bytes(loaded.layers[index], 1) / 2U;
        for (const DeviceBuffer* store : {&k_store[index], &v_store[index]}) {
            (global ? setup.store.global : setup.store.ring)
                .push_back({static_cast<std::uint8_t*>(store->p), page_bytes});
        }
    }
    setup.store.pool_pages   = pool_pages;
    setup.store.ring_pages   = ring_pages;
    setup.store.window       = window;
    setup.store.device_slots = budget.history ? budget.device_slots : 0U;
    setup.store.host_bytes   = budget.history ? budget.host_bytes : 0U;
    setup.store.stream       = stream;
    cache                    = std::make_unique<PrefixCache>(std::move(setup));
    if (const std::string& path = runtime_switches().draft_trace; !path.empty()) {
        draft_trace = std::fopen(path.c_str(), "a");
        if (draft_trace != nullptr) {
            const std::size_t bytes = static_cast<std::size_t>(kMinChunk) * sizeof(float);
            round_prob_buf          = DeviceBuffer(bytes);
            round_prob_host         = std::make_unique<PinnedHostBuffer>(bytes);
        }
    }
}

Program::Impl::~Impl() {
    if (draft_trace != nullptr) { std::fclose(draft_trace); }
}

[[nodiscard]] bool Program::Impl::owns(SequenceHandle sequence) const {
    return program::HandleAccess::owner(sequence) == this && occupied &&
           program::HandleAccess::epoch(sequence) == epoch &&
           program::HandleAccess::lane(sequence).value == 0;
}

void Program::Impl::clear_lane() {
    occupied       = false;
    fed            = 0;
    has_next       = false;
    prefilled      = false;
    round_pending  = false;
    vision_ready   = false;
    vision_columns = 0;
    pending_tokens.clear();
}

void Program::Impl::encode_vision(const detail::RequestPlan& request) {
    vision_ready = true;
    if (request.images.empty()) { return; }
    if (!model->vision) {
        throw std::invalid_argument("gemma4 vision weights are missing");
    }
    const Gemma4VisionWeights& vision = *model->vision;
    int total = 0;
    for (const Gemma4PreparedImage& image : request.images) { total += image.valid; }
    if (static_cast<int>(request.image_scatter.size()) != total) {
        throw std::invalid_argument("gemma4 image scatter does not match the encoder output");
    }
    vision_embed   = DeviceBuffer(static_cast<std::size_t>(hidden) * total * 2);
    vision_columns = total;
    int written    = 0;
    for (const Gemma4PreparedImage& image : request.images) {
        const int pooled = image.tokens / (vision.pooling_kernel_size * vision.pooling_kernel_size);
        DeviceBuffer patch_buf(image.patches.size() * 2);
        DeviceBuffer pos_buf(image.positions.size() * 4);
        DeviceBuffer mask_buf(image.mask.size() * 4);
        DeviceBuffer encoded_buf(static_cast<std::size_t>(vision.text_hidden) * pooled * 2);
        patch_buf.copy_from_host(image.patches.data(), patch_buf.bytes);
        pos_buf.copy_from_host(image.positions.data(), pos_buf.bytes);
        mask_buf.copy_from_host(image.mask.data(), mask_buf.bytes);
        Tensor patches(patch_buf.p, DType::BF16, {vision.patch_pixels, image.tokens});
        Tensor positions(pos_buf.p, DType::I32, {image.tokens, 2});
        Tensor mask(mask_buf.p, DType::I32, {image.tokens});
        Tensor encoded(encoded_buf.p, DType::BF16, {vision.text_hidden, pooled});
        workspace.reset();
        gemma4_vision_encode(patches, positions, mask, encoded, vision, gemm, workspace, stream);
        check(cudaStreamSynchronize(stream), "vision sync");
        const std::vector<int> kept =
            gemma4_vision_kept_bins(image.positions.data(), image.tokens,
                                    vision.pooling_kernel_size, pooled);
        if (static_cast<int>(kept.size()) != image.valid) {
            throw std::invalid_argument("gemma4 vision packed fewer tokens than the prompt");
        }
        std::vector<std::uint16_t> host(
            static_cast<std::size_t>(vision.text_hidden) * pooled);
        encoded_buf.copy_to_host(host.data(), host.size() * 2);
        std::vector<std::uint16_t> packed(
            static_cast<std::size_t>(vision.text_hidden) * image.valid);
        for (int column = 0; column < image.valid; ++column) {
            const int src = kept[static_cast<std::size_t>(column)];
            std::memcpy(packed.data() + static_cast<std::size_t>(vision.text_hidden) * column,
                        host.data() + static_cast<std::size_t>(vision.text_hidden) * src,
                        static_cast<std::size_t>(vision.text_hidden) * 2);
        }
        vision_embed.copy_from_host(
            packed.data(), packed.size() * 2,
            static_cast<std::size_t>(written) * vision.text_hidden * 2);
        written += image.valid;
    }
}

// Layers only, reading id_buf, pos_buf and the caches. Captured for the bucket widths.
void Program::Impl::prefill_layers_body(std::int32_t width) {
    workspace.reset();
    Tensor id_tensor(id_buf.p, DType::I32, {width});
    Tensor position_tensor(pos_buf.p, DType::I32, {width});
    Tensor hidden_tensor(hidden_buf.p, DType::BF16, {hidden, width});
    gemma4_layers(id_tensor, hidden_tensor, model->token_embedding, model->layers, caches,
                  position_tensor, gemm, workspace, stream);
}

// Runs `count` tokens at positions [first, first + count) through every layer. The hidden
// states land in hidden_buf columns [0, count). Earlier positions must already be in the KV.
// `keys` identify the positions for reuse; null takes the token ids.
void Program::Impl::run_layers(const TokenId* ids, const PositionKey* keys, std::uint32_t first,
                std::uint32_t count) {
    if (count == 0 || count > chunk || first + count > capacity ||
        first > cache->resident().size()) {
        throw std::logic_error("gemma4 forward is outside the chunk or KV capacity");
    }
    cache->truncate(first);
    cache->prepare_write(first, count);
    std::vector<std::int32_t> positions(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        positions[index] = static_cast<std::int32_t>(first + index);
    }
    check(cudaStreamSynchronize(stream), "stream sync");
    id_buf.copy_from_host(ids, static_cast<std::size_t>(count) * 4);
    pos_buf.copy_from_host(positions.data(), static_cast<std::size_t>(count) * 4);
    const auto width = static_cast<std::int32_t>(count);
    Tensor id_tensor(id_buf.p, DType::I32, {width});
    Tensor position_tensor(pos_buf.p, DType::I32, {width});
    Tensor hidden_tensor(hidden_buf.p, DType::BF16, {hidden, width});
    workspace.reset();
    const Tensor* visual_embeddings = nullptr;
    const Tensor* visual_indices    = nullptr;
    Tensor visual_src;
    Tensor visual_idx;
    std::vector<std::int32_t> local_idx;
    if (plan && vision_ready && vision_columns > 0) {
        for (std::size_t i = 0; i < plan->image_scatter.size(); ++i) {
            const auto pos = static_cast<std::uint32_t>(plan->image_scatter[i]);
            if (pos >= first && pos < first + count) {
                local_idx.push_back(static_cast<std::int32_t>(pos - first));
            }
        }
        if (!local_idx.empty()) {
            visual_src = workspace.alloc(DType::BF16,
                                         {hidden, static_cast<std::int32_t>(local_idx.size())});
            visual_idx = workspace.alloc(DType::I32, {static_cast<std::int32_t>(local_idx.size())});
            std::size_t packed = 0;
            for (std::size_t i = 0; i < plan->image_scatter.size(); ++i) {
                const auto pos = static_cast<std::uint32_t>(plan->image_scatter[i]);
                if (pos < first || pos >= first + count) { continue; }
                check(cudaMemcpyAsync(
                          static_cast<std::uint8_t*>(visual_src.data) + packed * hidden * 2U,
                          static_cast<std::uint8_t*>(vision_embed.p) + i * hidden * 2U,
                          static_cast<std::size_t>(hidden) * 2U, cudaMemcpyDeviceToDevice, stream),
                      "visual column copy");
                ++packed;
            }
            check(cudaMemcpyAsync(visual_idx.data, local_idx.data(), local_idx.size() * 4,
                                  cudaMemcpyHostToDevice, stream),
                  "visual index upload");
            visual_embeddings = &visual_src;
            visual_indices    = &visual_idx;
        }
    }
    const bool graphed =
        visual_embeddings == nullptr &&
        prefill_graphs.run(count, stream, [this, width] { prefill_layers_body(width); });
    if (!graphed) {
        gemma4_layers(id_tensor, hidden_tensor, model->token_embedding, model->layers, caches,
                      position_tensor, gemm, workspace, stream, visual_embeddings,
                      visual_indices);
    }
    if (keys != nullptr) {
        cache->wrote(first, {keys, count});
    } else {
        cache->wrote_tokens(first, {ids, count});
    }
}

// Where the request resumes: at least the last prompt token is always recomputed, because
// its logits pick the first output token.
[[nodiscard]] PrefixCache::Source Program::Impl::source_for(const detail::RequestPlan& request) const {
    if (!request.allow_prefix_reuse || occupied || binding) { return {}; }
    return cache->best(request.keys);
}

[[nodiscard]] Tensor Program::Impl::hidden_columns(std::int32_t start, std::int32_t count) const {
    Tensor all(hidden_buf.p, DType::BF16, {hidden, static_cast<std::int32_t>(chunk)});
    return all.slice(1, start, count);
}

void Program::Impl::upload_sampling(const ResolvedSamplingParameters& sampling) {
    ops::SamplingConfig config;
    config.temperature       = sampling.temperature;
    config.top_k             = sampling.top_k;
    config.top_p             = sampling.top_p;
    config.min_p             = sampling.min_p;
    config.presence_penalty  = sampling.presence_penalty;
    config.frequency_penalty = sampling.frequency_penalty;
    config.seed              = sampling.seed;
    if (sampling.presence_penalty != 0.0F || sampling.frequency_penalty != 0.0F) {
        counts_buf.fill(0);
        config.token_counts = static_cast<std::int32_t*>(counts_buf.p);
    }
    config_buf.copy_from_host(&config, sizeof(config));
}

// Samples the next token from hidden column `column`, which predicts logical position
// `position`.
[[nodiscard]] TokenId Program::Impl::sample_column(std::int32_t column, std::uint32_t position,
                                    std::int32_t purpose) {
    workspace.reset();
    Tensor logits  = workspace.alloc(DType::BF16, {vocab, 1});
    Tensor out     = workspace.alloc(DType::I32, {1});
    Tensor logical = workspace.alloc(DType::I32, {1});
    gemma4_logits(hidden_columns(column, 1), logits, model->final_norm, model->output_head,
                  model->softcap, model->rms_eps, gemm, workspace, stream);
    const auto logical_position = static_cast<std::int32_t>(position);
    check(cudaMemcpyAsync(logical.data, &logical_position, 4, cudaMemcpyHostToDevice, stream),
          "position upload");
    ops::sample(logits, out, vocab, static_cast<const ops::SamplingConfig*>(config_buf.p),
                logical, purpose, workspace, stream);
    std::int32_t token = 0;
    check(cudaMemcpyAsync(&token, out.data, 4, cudaMemcpyDeviceToHost, stream), "token copy");
    check(cudaStreamSynchronize(stream), "sample sync");
    return token;
}

// Layers, logits and sampling for one token, reading only device buffers whose addresses
// stay fixed, so it can be captured once and replayed for every decode step.
void Program::Impl::decode_body() {
    workspace.reset();
    auto* step = static_cast<std::int32_t*>(step_buf.p);
    Tensor id_tensor(step, DType::I32, {1});
    Tensor position(step + 1, DType::I32, {1});
    Tensor logical(step + 2, DType::I32, {1});
    Tensor column(hidden_buf.p, DType::BF16, {hidden, 1});
    gemma4_layers(id_tensor, column, model->token_embedding, model->layers, caches, position,
                  gemm, workspace, stream);
    Tensor logits = workspace.alloc(DType::BF16, {vocab, 1});
    Tensor out    = workspace.alloc(DType::I32, {1});
    gemma4_logits(column, logits, model->final_norm, model->output_head, model->softcap,
                  model->rms_eps, gemm, workspace, stream);
    ops::sample(logits, out, vocab, static_cast<const ops::SamplingConfig*>(config_buf.p),
                logical, ops::kSamplePurposeDecode, workspace, stream);
    auto* host = static_cast<std::int32_t*>(step_host.data());
    check(cudaMemcpyAsync(host + 3, out.data, 4, cudaMemcpyDeviceToHost, stream), "token copy");
}

// Feeds `id` at position `fed` and returns the token sampled for position fed + 1.
[[nodiscard]] TokenId Program::Impl::decode_step(TokenId id) {
    if (fed >= capacity || fed > cache->resident().size()) {
        throw std::logic_error("gemma4 decode is outside the KV capacity");
    }
    cache->truncate(fed);
    cache->prepare_write(fed, 1);
    auto* host = static_cast<std::int32_t*>(step_host.data());
    host[0]    = id;
    host[1]    = static_cast<std::int32_t>(fed);
    host[2]    = static_cast<std::int32_t>(fed + 1);
    check(cudaMemcpyAsync(step_buf.p, host, step_buf.bytes, cudaMemcpyHostToDevice, stream),
          "decode step upload");
    if (!decode_graph.ready()) {
        decode_definition.capture(stream, [this] { decode_body(); });
        decode_graph.instantiate(decode_definition);
    }
    decode_graph.launch(stream);
    check(cudaStreamSynchronize(stream), "decode sync");
    cache->wrote_tokens(fed, {&id, 1});
    return host[3];
}

// Log-probabilities of targets[0..count) under hidden columns [start, start + count).
void Program::Impl::score_columns(std::int32_t start, std::int32_t count, const TokenId* targets,
                   std::vector<float>& out, TopTokenScores* top) {
    for (std::int32_t done = 0; done < count; done += kScoreTile) {
        const std::int32_t columns = std::min(kScoreTile, count - done);
        workspace.reset();
        Tensor logits     = workspace.alloc(DType::BF16, {vocab, columns});
        Tensor target_ids = workspace.alloc(DType::I32, {columns});
        Tensor logprobs   = workspace.alloc(DType::FP32, {columns});
        gemma4_logits(hidden_columns(start + done, columns), logits, model->final_norm,
                      model->output_head, model->softcap, model->rms_eps, gemm, workspace,
                      stream);
        check(cudaMemcpyAsync(target_ids.data, targets + done,
                              static_cast<std::size_t>(columns) * 4, cudaMemcpyHostToDevice,
                              stream),
              "target upload");
        ops::target_logprobs(logits, target_ids, vocab, logprobs, stream);
        const std::size_t at = out.size();
        out.resize(at + static_cast<std::size_t>(columns));
        check(cudaMemcpyAsync(out.data() + at, logprobs.data,
                              static_cast<std::size_t>(columns) * 4, cudaMemcpyDeviceToHost,
                              stream),
              "logprob copy");
        if (top != nullptr) {
            top_logits.resize(static_cast<std::size_t>(vocab) * columns);
            check(cudaMemcpyAsync(top_logits.data(), logits.data, top_logits.size() * 2,
                                  cudaMemcpyDeviceToHost, stream),
                  "top logits copy");
        }
        check(cudaStreamSynchronize(stream), "score sync");
        if (top != nullptr) { append_top_tokens(top_logits, vocab, columns, *top); }
    }
}

PendingBatch Program::Impl::stage(TokenId token, runtime::ExecutionTiming timing) {
    pending_token  = token;
    pending_tokens = {token};
    pending_timing = timing;
    ++transaction;
    return program::HandleAccess::make_pending(this, transaction,
                                               std::span<const SequenceHandle>(&handle, 1), 1,
                                               pending_tokens, {}, 1, timing);
}

Program::Program(LoadedText& model, std::uint32_t capacity, std::uint32_t prefill_chunk,
                 std::uint32_t draft_tokens, cudaStream_t stream, const CacheBudget& cache)
    : impl_(std::make_unique<Impl>(model, capacity, prefill_chunk, draft_tokens, stream, cache)) {}

Program::~Program() = default;

std::size_t Program::kv_bytes_per_token(const LoadedText& model) {
    std::size_t bytes = 0;
    for (const Gemma4LayerWeights& layer : model.layers) {
        if (layer.global_layer) {
            bytes += 2U * static_cast<std::size_t>(layer.head_dim) * layer.kv_heads * 2U;
        }
    }
    return bytes;
}

std::size_t Program::fixed_bytes(const LoadedText& model, std::uint32_t prefill_chunk,
                                 std::uint32_t device_slots) {
    const std::uint32_t chunk = std::clamp<std::uint32_t>(prefill_chunk, kMinChunk, kMaxChunk);
    const int window          = sliding_window(model);
    const int ring_pages      = sliding_ring_pages(chunk, window);
    std::size_t rings         = 0;
    std::vector<std::size_t> ring_page_bytes;
    for (const Gemma4LayerWeights& layer : model.layers) {
        if (!layer.global_layer) {
            rings += layer_kv_bytes(layer, ring_pages);
            ring_page_bytes.insert(ring_page_bytes.end(), 2, layer_kv_bytes(layer, 1) / 2U);
        }
    }
    rings += device_slots * PrefixStore::snapshot_bytes(ring_page_bytes, ring_pages, window);
    return Impl::workspace_bytes(model, chunk) + rings +
           static_cast<std::size_t>(model.hidden) * chunk * 2U +
           static_cast<std::size_t>(model.vocab) * 4U;
}

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt,
                                      const runtime::ResolvedExecutionOptions& options) {
    if (prompt.tokens().empty()) { throw std::invalid_argument("gemma4 prompt is empty"); }
    if (prompt.tokens().size() > impl_->capacity) {
        throw std::invalid_argument("gemma4 prompt does not fit the KV capacity");
    }
    auto plan                             = std::make_shared<detail::RequestPlan>();
    plan->tokens                          = prompt.tokens();
    plan->images                          = std::move(prompt.images_);
    plan->image_scatter                   = std::move(prompt.image_scatter_);
    plan->keys                            = prompt_keys(plan->tokens, plan->images, plan->image_scatter);
    for (const std::uint32_t frontier : prompt.cache_frontiers_) {
        if (frontier >= kMinCheckpointTokens) { plan->frontiers.push_back(frontier); }
    }
    plan->sampling                        = options.sampling;
    plan->allow_prefix_reuse              = options.allow_prefix_reuse;
    plan->summary.prompt_tokens           = static_cast<std::uint32_t>(plan->tokens.size());
    plan->summary.requested_output_tokens = options.requested_output_tokens;
    plan->summary.effective_output_tokens = options.requested_output_tokens;
    plan->summary.effective_limit_reason  = FinishReason::OutputLimit;
    const std::uint32_t room              = impl_->capacity - plan->summary.prompt_tokens + 1U;
    if (plan->summary.effective_output_tokens > room) {
        plan->summary.effective_output_tokens = room;
        plan->summary.effective_limit_reason  = FinishReason::ContextCapacity;
    }
    plan->summary.publish_continuation = false;
    return RequestBasePlan(std::move(plan));
}

std::vector<float> Program::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target,
                                         TopTokenScores* top) {
    if (impl_->occupied || impl_->binding) {
        throw std::logic_error("gemma4 causal scoring needs an idle program");
    }
    const auto& tokens      = prompt.tokens();
    const std::size_t count = tokens.size();
    if (count < 2 || count > impl_->capacity) {
        throw std::invalid_argument("causal score token count must be in [2,capacity]");
    }
    if (first_target == 0 || first_target >= count) {
        throw std::invalid_argument("causal score first_target is outside the token window");
    }
    const auto predictors = static_cast<std::uint32_t>(count - 1);
    std::vector<float> output;
    output.reserve(count - first_target);
    for (std::uint32_t cursor = 0; cursor < predictors;) {
        const std::uint32_t width = std::min(impl_->chunk, predictors - cursor);
        impl_->run_layers(tokens.data() + cursor, nullptr, cursor, width);
        const std::uint32_t first = std::max(cursor, first_target - 1U);
        if (first < cursor + width) {
            impl_->score_columns(static_cast<std::int32_t>(first - cursor),
                                 static_cast<std::int32_t>(cursor + width - first),
                                 tokens.data() + first + 1, output, top);
        }
        cursor += width;
    }
    if (output.size() != count - first_target) {
        throw std::logic_error("gemma4 causal score produced the wrong number of logprobs");
    }
    return output;
}

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    if (units.size() != 1 || !impl_->owns(units[0].sequence)) {
        throw std::logic_error("gemma4 reservation does not match the active sequence");
    }
    return {.reserved = true};
}

BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId lane,
                                          const SourceCandidate& source, ResumeState*,
                                          ExecutionUnitKind, std::uint32_t) {
    if (lane.value != 0 || impl_->binding || impl_->occupied) {
        return {.reserved = false, .source_valid = true, .capacity_possible = true};
    }
    PrefixCache::Source chosen = impl_->source_for(*base.impl_);
    if (source.reused_tokens == 0) { chosen = {}; }
    if (source.checkpoint || source.reused_tokens != chosen.reuse) {
        return {.reserved = false, .source_valid = false, .capacity_possible = true};
    }
    impl_->plan        = base.impl_;
    impl_->binding     = true;
    impl_->bind_source = chosen;
    impl_->begin       = {.prompt_tokens        = base.summary().prompt_tokens,
                          .reused_prompt_tokens = source.reused_tokens,
                          .prefix_reuse_path =
                        source.reused_tokens ? PrefixReusePath::Checkpoint : PrefixReusePath::Root};
    return {.reserved = true};
}

ContextProgress Program::poll_context(runtime::CancellationFlagView cancellation) {
    ContextProgress progress;
    progress.kind = ContextOperationKind::Bind;
    if (!impl_->binding) { return progress; }
    progress.advanced = true;
    progress.complete = true;
    if (cancellation.requested()) {
        impl_->binding = false;
        impl_->plan.reset();
        return progress;
    }
    impl_->cache->bind(impl_->bind_source, impl_->plan->keys);
    const ResolvedSamplingParameters& sampling = impl_->plan->sampling;
    impl_->upload_sampling(sampling);
    impl_->speculating    = impl_->draft_tokens > 0;
    impl_->sampled_rounds = sampling.temperature > 0.0F || sampling.presence_penalty != 0.0F ||
                            sampling.frequency_penalty != 0.0F;
    impl_->spec_stats  = {};
    if (impl_->speculating) {
        impl_->spec_stats.backend      = SpeculativeBackend::Mtp;
        impl_->spec_stats.enabled      = true;
        impl_->spec_stats.draft_window = impl_->draft_tokens;
        impl_->spec_stats.accepted_per_position.assign(impl_->draft_tokens, 0);
    }
    impl_->occupied      = true;
    impl_->fed           = impl_->bind_source.reuse;
    impl_->next_frontier = 0;
    impl_->has_next      = false;
    impl_->prefilled = false;
    impl_->pending_tokens.clear();
    impl_->handle =
        program::HandleAccess::make_sequence(impl_.get(), runtime::LaneId{0}, impl_->epoch);
    impl_->binding     = false;
    progress.published = true;
    progress.sequence  = impl_->handle;
    return progress;
}

bool Program::has_context_transaction() const noexcept { return impl_->binding; }

PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming*,
                                         runtime::TokenMaskProvider*) {
    if (!impl_->owns(sequence) || impl_->prefilled) {
        throw std::logic_error("gemma4 prefill sequence is not waiting");
    }
    const auto start   = std::chrono::steady_clock::now();
    const auto& plan   = *impl_->plan;
    const auto& tokens = plan.tokens;
    const auto total   = static_cast<std::uint32_t>(tokens.size());
    if (!impl_->vision_ready) {
        // Images wholly inside the reused prefix need no encoding.
        if (plan.image_scatter.empty() ||
            static_cast<std::uint32_t>(plan.image_scatter.back()) < impl_->fed) {
            impl_->vision_ready = true;
        } else {
            impl_->encode_vision(plan);
        }
    }
    // A chunk ends at the next checkpoint frontier, which is captured once the chunk is in.
    std::size_t& frontier = impl_->next_frontier;
    while (frontier < plan.frontiers.size() && plan.frontiers[frontier] <= impl_->fed) { ++frontier; }
    std::uint32_t width = std::min(impl_->chunk, total - impl_->fed);
    if (frontier < plan.frontiers.size()) {
        width = std::min(width, plan.frontiers[frontier] - impl_->fed);
    }
    impl_->run_layers(tokens.data() + impl_->fed, plan.keys.data() + impl_->fed, impl_->fed, width);
    impl_->fed += width;
    if (frontier < plan.frontiers.size() && plan.frontiers[frontier] == impl_->fed) {
        impl_->cache->capture(impl_->fed);
    }
    PrefillProgress progress;
    progress.summary                 = impl_->begin;
    progress.processed_prompt_tokens = width;
    if (impl_->fed < total) {
        check(cudaStreamSynchronize(impl_->stream), "prefill sync");
        progress.timing = timed(start);
        return progress;
    }
    const TokenId next = impl_->sample_column(static_cast<std::int32_t>(width) - 1, impl_->fed,
                                              ops::kSamplePurposePrefill);
    if (impl_->speculating) { impl_->carry_column(static_cast<std::int32_t>(width) - 1); }
    impl_->prefilled   = true;
    progress.complete  = true;
    progress.timing    = timed(start);
    progress.pending.emplace(impl_->stage(next, progress.timing));
    return progress;
}

ReplayProgress Program::advance_replay(SequenceHandle, runtime::ExecutionTiming*) {
    throw std::logic_error("gemma4 replay is not wired");
}

PendingBatch Program::decode(std::span<const SequenceHandle> sequences,
                             std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming*, runtime::TokenMaskProvider*) {
    if (sequences.size() != 1 || budgets.size() != 1 || !impl_->owns(sequences[0]) ||
        !impl_->has_next) {
        throw std::logic_error("gemma4 decode has no accepted token to feed");
    }
    if (impl_->fed >= impl_->capacity) {
        throw std::logic_error("gemma4 decode ran past the KV capacity");
    }
    const auto start = std::chrono::steady_clock::now();
    if (impl_->speculating) {
        return impl_->speculative_round(budgets[0].generated_tokens_remaining, start);
    }
    const TokenId next = impl_->decode_step(impl_->next_id);
    ++impl_->fed;
    impl_->has_next = false;
    return impl_->stage(next, timed(start));
}

runtime::ExecutionTiming
Program::append_forced_tokens(std::span<const SequenceHandle>, std::span<const TokenId>,
                              std::uint32_t, std::span<const std::optional<std::uint32_t>>,
                              runtime::ExecutionTiming*) {
    throw std::logic_error("gemma4 has no forced target-control tokens");
}

CommitResult Program::commit(PendingBatch&& pending,
                             std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation, runtime::ExecutionTiming*) {
    if (program::HandleAccess::owner(pending) != impl_.get() ||
        program::HandleAccess::transaction(pending) != impl_->transaction ||
        decisions.size() != 1) {
        throw std::logic_error("gemma4 commit does not match the pending batch");
    }
    const runtime::CommitDecision& decision = decisions[0];
    if (impl_->round_pending) {
        const bool dropped = decision.failed || decision.cancelled;
        impl_->commit_round(dropped ? 0U : decision.accepted_tokens, dropped || decision.terminal);
    } else if (!decision.failed && !decision.cancelled && decision.accepted_tokens == 1) {
        impl_->next_id  = impl_->pending_token;
        impl_->has_next = true;
    } else if (decision.accepted_tokens != 0) {
        throw std::logic_error("gemma4 commit accepted an unexpected token count");
    }
    impl_->pending_tokens.clear();
    program::HandleAccess::consume(pending);
    CommitResult result;
    result.row_count           = 1;
    result.timing              = impl_->pending_timing;
    const SpeculativeStats& stats             = impl_->spec_stats;
    result.rows[0].speculative_counters       = {stats.rounds, stats.drafted_tokens,
                                                 stats.accepted_tokens, stats.fallback_steps};
    if (decision.failed || decision.cancelled) { result.rows[0].speculative = stats; }
    result.rows[0].disposition = decision.failed ? runtime::CommitDisposition::FailedReleased
                                 : decision.cancelled
                                     ? runtime::CommitDisposition::CancelledReleased
                                 : decision.terminal ? runtime::CommitDisposition::Finishable
                                                     : runtime::CommitDisposition::Active;
    return result;
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept {
    if (program::HandleAccess::owner(pending) != impl_.get() ||
        program::HandleAccess::transaction(pending) != impl_->transaction) {
        return {};
    }
    if (impl_->round_pending) {
        impl_->round_pending = false;
        impl_->cache->truncate(impl_->fed);
    }
    impl_->pending_tokens.clear();
    program::HandleAccess::consume(pending);
    return {.status = runtime::ConsumeStatus::Consumed, .row_count = 1};
}

FinishResult Program::finish(SequenceHandle sequence) noexcept {
    if (!impl_->owns(sequence)) { return {}; }
    ++impl_->epoch;
    impl_->clear_lane();
    impl_->plan.reset();
    return {.status = runtime::ConsumeStatus::Consumed, .speculative = std::move(impl_->spec_stats)};
}

AbortResult Program::abort(SequenceHandle sequence) noexcept {
    if (!impl_->owns(sequence)) { return {}; }
    ++impl_->epoch;
    impl_->clear_lane();
    impl_->plan.reset();
    return {.status = runtime::ConsumeStatus::Consumed, .speculative = std::move(impl_->spec_stats)};
}

void Program::fail_all_cleanup() noexcept {
    impl_->cache->clear();
    impl_->binding = false;
    impl_->pending_tokens.clear();
    impl_->clear_lane();
    impl_->plan.reset();
}

PhysicalUsageSnapshot Program::physical_usage() const noexcept {
    PhysicalUsageSnapshot usage;
    usage.capacity.main_kv_pages = static_cast<std::uint32_t>(impl_->pages);
    return usage;
}

MemorySummary Program::memory_summary() const noexcept {
    MemorySummary summary;
    summary.max_context              = impl_->capacity;
    summary.kv_capacity              = impl_->capacity;
    summary.kv_cache                 = KvCacheStorage::BFloat16;
    summary.workspace.capacity_bytes = impl_->workspace.capacity();
    return summary;
}

void Program::reset_memory_peaks() noexcept { impl_->workspace.reset_peak(); }

} // namespace ninfer::models::gemma4
