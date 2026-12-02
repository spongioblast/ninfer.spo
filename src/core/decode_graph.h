#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <vector>

namespace ninfer {

// Captures one graph in segments joined by IF nodes. The body captures ordinary work on the
// stream; `begin_if(i)` closes the work captured so far and opens an IF node on handle i, whose
// value a kernel captured earlier sets with cudaGraphSetConditional; `end_if()` closes it. IF
// nodes follow each other at the top level and every handle resets to 0 at launch, so a skipped
// IF node skips the IF nodes after it whose handles are set only inside it.
class DecodeGraphChain {
public:
    [[nodiscard]] cudaGraphConditionalHandle condition(std::size_t index) const;
    void begin_if(std::size_t index);
    void end_if();

private:
    friend class DecodeGraphDefinition;
    DecodeGraphChain(cudaStream_t stream, cudaGraph_t top, std::size_t conditions);
    void open_segment();
    void close_segment();

    cudaStream_t stream_;
    cudaGraph_t top_;
    std::vector<cudaGraphConditionalHandle> conditions_;
    cudaGraphNode_t last_ = nullptr;
    bool in_if_           = false;
};

class DecodeGraphDefinition {
public:
    DecodeGraphDefinition() = default;
    ~DecodeGraphDefinition();

    DecodeGraphDefinition(const DecodeGraphDefinition&)            = delete;
    DecodeGraphDefinition& operator=(const DecodeGraphDefinition&) = delete;
    DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept;
    DecodeGraphDefinition& operator=(DecodeGraphDefinition&& other) noexcept;

    void capture(cudaStream_t stream, const std::function<void()>& body);
    // Like capture, with `conditions` IF handles the body can gate later work on.
    void compose(cudaStream_t stream, std::size_t conditions,
                 const std::function<void(DecodeGraphChain&)>& body);
    [[nodiscard]] bool ready() const noexcept;
    // The captured graph, for the prefill-graph audit comparison. Null before capture.
    [[nodiscard]] cudaGraph_t native_graph() const noexcept { return graph_; }
    void reset() noexcept;

private:
    friend class DecodeGraphExecutable;
    cudaGraph_t graph_ = nullptr;
};

class DecodeGraphExecutable {
public:
    DecodeGraphExecutable() = default;
    ~DecodeGraphExecutable();

    DecodeGraphExecutable(const DecodeGraphExecutable&)            = delete;
    DecodeGraphExecutable& operator=(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept;
    DecodeGraphExecutable& operator=(DecodeGraphExecutable&& other) noexcept;

    void instantiate(const DecodeGraphDefinition& definition);
    void update(const DecodeGraphDefinition& definition);
    void upload(cudaStream_t stream);
    void launch(cudaStream_t stream);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    cudaGraphExec_t exec_ = nullptr;
};

} // namespace ninfer
