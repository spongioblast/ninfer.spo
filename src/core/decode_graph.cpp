#include "core/decode_graph.h"

#include "core/device.h"
#include "core/nvtx.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

void log_cuda_error(const char* op, cudaError_t err) noexcept {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, cudaGetErrorName(err),
                     cudaGetErrorString(err));
    }
}

void destroy_graph_exec(cudaGraphExec_t& exec) noexcept {
    if (exec != nullptr) {
        log_cuda_error("cudaGraphExecDestroy", cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
}

void destroy_graph(cudaGraph_t& graph) noexcept {
    if (graph != nullptr) {
        log_cuda_error("cudaGraphDestroy", cudaGraphDestroy(graph));
        graph = nullptr;
    }
}

void discard_capture(cudaStream_t stream) noexcept {
    cudaGraph_t discard = nullptr;
    log_cuda_error("cudaStreamEndCapture(discard)", cudaStreamEndCapture(stream, &discard));
    destroy_graph(discard);
}

} // namespace

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(other.graph_) {
    other.graph_ = nullptr;
}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    graph_ = other.graph_;

    other.graph_ = nullptr;
    return *this;
}

void DecodeGraphDefinition::capture(cudaStream_t stream, const std::function<void()>& body) {
    nvtx::ScopedRange capture_range(nvtx::Name::CudaGraphCapture, nvtx::Category::Graph);
    reset();

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

    try {
        body();
    } catch (...) {
        discard_capture(stream);
        throw;
    }

    cudaGraph_t graph = nullptr;

    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) {
        destroy_graph(graph);
        CUDA_CHECK(err);
    }

    graph_ = graph;
}

DecodeGraphChain::DecodeGraphChain(cudaStream_t stream, cudaGraph_t top, std::size_t conditions)
    : stream_(stream), top_(top), conditions_(conditions) {
    for (cudaGraphConditionalHandle& handle : conditions_) {
        CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, top_, 0, cudaGraphCondAssignDefault));
    }
}

cudaGraphConditionalHandle DecodeGraphChain::condition(std::size_t index) const {
    if (index >= conditions_.size()) {
        throw std::out_of_range("CUDA Graph chain condition is out of range");
    }
    return conditions_[index];
}

void DecodeGraphChain::open_segment() {
    CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
}

void DecodeGraphChain::close_segment() {
    cudaGraph_t segment = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(stream_, &segment));
    std::size_t count = 0;
    cudaError_t err   = cudaGraphGetNodes(segment, nullptr, &count);
    if (err == cudaSuccess && count != 0) {
        cudaGraphNode_t node = nullptr;
        err = cudaGraphAddChildGraphNode(&node, top_, last_ != nullptr ? &last_ : nullptr,
                                         last_ != nullptr ? 1 : 0, segment);
        if (err == cudaSuccess) { last_ = node; }
    }
    destroy_graph(segment);
    CUDA_CHECK(err);
}

void DecodeGraphChain::begin_if(std::size_t index) {
    if (in_if_) { throw std::logic_error("CUDA Graph chain IF nodes cannot nest"); }
    const cudaGraphConditionalHandle handle = condition(index);
    close_segment();
    cudaGraphNodeParams params{};
    params.type                 = cudaGraphNodeTypeConditional;
    params.conditional.handle   = handle;
    params.conditional.type     = cudaGraphCondTypeIf;
    params.conditional.size     = 1;
    cudaGraphNode_t node        = nullptr;
    CUDA_CHECK(cudaGraphAddNode(&node, top_, last_ != nullptr ? &last_ : nullptr, nullptr,
                                last_ != nullptr ? 1 : 0, &params));
    last_  = node;
    in_if_ = true;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream_, params.conditional.phGraph_out[0], nullptr,
                                             nullptr, 0, cudaStreamCaptureModeThreadLocal));
}

void DecodeGraphChain::end_if() {
    if (!in_if_) { throw std::logic_error("CUDA Graph chain has no open IF node"); }
    // The body graph belongs to its node.
    cudaGraph_t body = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(stream_, &body));
    in_if_ = false;
    open_segment();
}

void DecodeGraphDefinition::compose(cudaStream_t stream, std::size_t conditions,
                                    const std::function<void(DecodeGraphChain&)>& body) {
    nvtx::ScopedRange capture_range(nvtx::Name::CudaGraphCapture, nvtx::Category::Graph);
    reset();

    cudaGraph_t top = nullptr;
    CUDA_CHECK(cudaGraphCreate(&top, 0));
    bool in_if = false;
    try {
        DecodeGraphChain chain(stream, top, conditions);
        chain.open_segment();
        try {
            body(chain);
            if (chain.in_if_) { throw std::logic_error("CUDA Graph chain left an IF node open"); }
            chain.close_segment();
        } catch (...) {
            in_if = chain.in_if_;
            throw;
        }
    } catch (...) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
            status != cudaStreamCaptureStatusNone) {
            if (in_if) {
                cudaGraph_t owned = nullptr;
                log_cuda_error("cudaStreamEndCapture(discard)", cudaStreamEndCapture(stream, &owned));
            } else {
                discard_capture(stream);
            }
        }
        destroy_graph(top);
        throw;
    }
    graph_ = top;
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept { destroy_graph(graph_); }

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(other.exec_) {
    other.exec_ = nullptr;
}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    exec_       = other.exec_;
    other.exec_ = nullptr;
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange instantiate_range(nvtx::Name::CudaGraphInstantiate, nvtx::Category::Graph);
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty CUDA Graph definition");
    }
    reset();

    cudaGraphExec_t exec  = nullptr;
    const cudaError_t err = cudaGraphInstantiate(&exec, definition.graph_, 0);
    if (err != cudaSuccess) {
        destroy_graph_exec(exec);
        CUDA_CHECK(err);
    }
    exec_ = exec;
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange update_range(nvtx::Name::CudaGraphUpdate, nvtx::Category::Graph);
    if (!ready() || !definition.ready()) {
        throw std::logic_error("CUDA Graph update requires a definition and executable");
    }

    cudaGraphExecUpdateResultInfo result{};
    const cudaError_t err = cudaGraphExecUpdate(exec_, definition.graph_, &result);
    if (err != cudaSuccess || result.result != cudaGraphExecUpdateSuccess) {
        // A rejected update leaves the executable as it was; callers may try another one.
        (void)cudaGetLastError();
        throw std::runtime_error(
            "CUDA Graph executable update failed: " + std::string(cudaGetErrorName(err)) +
            " (update result " + std::to_string(static_cast<int>(result.result)) + ")");
    }
}

void DecodeGraphExecutable::upload(cudaStream_t stream) {
    nvtx::ScopedRange upload_range(nvtx::Name::CudaGraphUpload, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot upload an empty CUDA Graph executable"); }
    CUDA_CHECK(cudaGraphUpload(exec_, stream));
}

void DecodeGraphExecutable::launch(cudaStream_t stream) {
    // This range executes for every replay; ranges in the captured body execute only at capture.
    nvtx::ScopedRange launch_range(nvtx::Name::CudaGraphLaunch, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot launch an empty CUDA Graph executable"); }
    CUDA_CHECK(cudaGraphLaunch(exec_, stream));
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept { destroy_graph_exec(exec_); }

} // namespace ninfer
