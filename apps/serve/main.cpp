#include "ninfer_spo/version.h"
#include "serve_main.h"

#include "core/console_output.h"
#include "core/precise_sleep.h"
#include "product/host_options.h"
#include "product/logging/logging.h"
#include "product/logging/startup_log.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

#include <spdlog/logger.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#endif

namespace {

std::atomic<ninfer::serve::HttpServer*> g_server{nullptr};

void handle_signal(int) {
    ninfer::serve::HttpServer* server = g_server.load();
    if (server != nullptr) { server->stop(); }
}

void handle_fatal_signal(int sig) {
    std::fprintf(stderr, "ninfer-spo: fatal signal %d\n", sig);
    std::fflush(stderr);
    std::_Exit(128 + sig);
}

#ifdef _WIN32
LONG WINAPI handle_unhandled_seh(EXCEPTION_POINTERS* ep) {
    const DWORD code = ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionCode : 0;
    void* addr = ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionAddress : nullptr;
    HMODULE mod = nullptr;
    char path[MAX_PATH] = "unknown";
    std::uintptr_t rva = 0;
    if (addr && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                   reinterpret_cast<LPCSTR>(addr), &mod)) {
        GetModuleFileNameA(mod, path, MAX_PATH);
        rva = reinterpret_cast<std::uintptr_t>(addr) - reinterpret_cast<std::uintptr_t>(mod);
    }
    std::fprintf(stderr, "ninfer-spo: UNHANDLED SEH code=0x%08lX addr=%p mod=%s+0x%llx\n",
                 static_cast<unsigned long>(code), addr, path, static_cast<unsigned long long>(rva));
    std::fflush(stderr);
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif

void handle_terminate() {
    std::fprintf(stderr, "ninfer-spo: std::terminate called");
    if (const std::exception_ptr current = std::current_exception()) {
        try {
            std::rethrow_exception(current);
        } catch (const std::exception& error) {
            std::fprintf(stderr, ": %s", error.what());
        } catch (...) {
            std::fprintf(stderr, ": unknown exception");
        }
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    std::abort();
}

} // namespace

int ninfer::serve::run_serve_main(int argc, char** argv) {
    ninfer::serve::ServeOptions options;
    try {
        options = ninfer::serve::parse_serve_options(argc, argv);
    } catch (const std::invalid_argument& exception) {
        std::cerr << argv[0] << ": " << exception.what() << '\n';
        std::cerr << ninfer::serve::serve_usage_text(argv[0]);
        return 1;
    } catch (const std::exception& exception) {
        std::cerr << argv[0] << ": " << exception.what() << '\n';
        return 1;
    }
    if (options.help_requested) {
        std::cout << ninfer::serve::serve_usage_text(argv[0]);
        return 0;
    }
    const ninfer::ConsoleOutputCodePage console_code_page;
    const ninfer::ProcessTimerResolution timer_resolution;
    std::set_terminate(handle_terminate);
    std::signal(SIGABRT, handle_fatal_signal);
    std::signal(SIGSEGV, handle_fatal_signal);
    std::signal(SIGILL, handle_fatal_signal);
#ifdef _WIN32
    SetUnhandledExceptionFilter(handle_unhandled_seh);
#endif
    ninfer::apply_runtime_switch_flags(options.runtime_switches);
    ninfer::product::apply_host_tuning(options.host_residency, options.device);
    ninfer::product::LoggingRuntime logging(
        {.logger_name  = "ninfer-spo",
         .level        = options.log_level,
         .presentation = ninfer::product::LogPresentation::Service});
    const std::shared_ptr<spdlog::logger> logger = logging.logger();
    logger->info("{}", ninfer::app::version_string());
    ninfer::product::StartupLogRenderer startup_log(logging);
    ninfer::serve::OperationalLog operational_log(logger);
    bool serving = false;

    try {
        ninfer::serve::HttpServer server(options, logger);
        if (!server.bind()) {
            operational_log.bind_failure(options.host, options.port);
            return 1;
        }

        ninfer::serve::GenerationService service(options, startup_log.observer());
        startup_log.engine_ready(service.load_summary());
        operational_log.engine_capacity(service);

        using Clock                            = std::chrono::steady_clock;
        const Clock::time_point warmup_started = Clock::now();
        operational_log.warmup_started();
        try {
            service.warmup();
        } catch (const std::exception& exception) {
            const double seconds =
                std::chrono::duration<double>(Clock::now() - warmup_started).count();
            operational_log.warmup_failure(seconds, exception.what());
            return 1;
        }
        operational_log.warmup_complete(
            std::chrono::duration<double>(Clock::now() - warmup_started).count());
        server.attach(service);

        g_server.store(&server);
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);
#ifdef _WIN32
        std::signal(SIGBREAK, handle_signal);
#endif

        serving = true;
        operational_log.server_ready(options.host, options.port, server.public_model_id(),
                                     !options.api_key.empty());

        const bool ok = server.listen();
        g_server.store(nullptr);
        if (!ok) {
            operational_log.listen_failure(options.host, options.port);
            return 1;
        }
        operational_log.server_stopped();
        return 0;
    } catch (const std::exception& exception) {
        g_server.store(nullptr);
        operational_log.server_failure(serving, exception.what());
        return 1;
    }
}
