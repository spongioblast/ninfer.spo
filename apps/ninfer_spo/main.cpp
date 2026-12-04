#include "cli/cli_main.h"
#include "ninfer_spo/version.h"
#include "perplexity/perplexity_main.h"
#include "serve/serve_main.h"

#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::string_view kOverview =
    "usage: ninfer-spo <command> [arguments]\n"
    "\n"
    "  run <artifact> [flags]         one request\n"
    "  serve <artifact> [flags]       HTTP server\n"
    "  perplexity <artifact> [flags]  causal perplexity\n"
    "\n"
    "When the first argument is not a command, it is the artifact path and\n"
    "the process runs one request, the same as ninfer-spo run.\n"
    "\n"
    "  --version, -V                  print the version and exit\n"
    "  --help, -h                     this overview\n"
    "  <command> --help               that command's flags\n";

int forward(int (*entry)(int, char**), std::string_view command, int argc, char** argv) {
    std::string program = std::string("ninfer-spo ") + std::string(command);
    std::vector<char*> forwarded;
    forwarded.reserve(static_cast<std::size_t>(argc));
    forwarded.push_back(program.data());
    for (int index = 2; index < argc; ++index) { forwarded.push_back(argv[index]); }
    return entry(static_cast<int>(forwarded.size()), forwarded.data());
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2) {
        const std::string_view argument(argv[1]);
        if (argument == "--version" || argument == "-V") {
            std::cout << ninfer::app::version_string() << '\n';
            return 0;
        }
        if (argument == "--help" || argument == "-h") {
            std::cout << kOverview;
            return 0;
        }
        if (argument == "serve") {
            return forward(ninfer::serve::run_serve_main, argument, argc, argv);
        }
        if (argument == "perplexity") {
            return forward(ninfer::perplexity::run_perplexity_main, argument, argc, argv);
        }
        if (argument == "run") { return forward(ninfer::cli::run_cli_main, argument, argc, argv); }
    }
    return ninfer::cli::run_cli_main(argc, argv);
}
