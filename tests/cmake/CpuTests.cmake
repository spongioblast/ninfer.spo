# Tests that pass without a CUDA device (checked with CUDA_VISIBLE_DEVICES=-1). CI has no GPU and
# runs only these: `cmake --build build --target ninfer_cpu_tests`, then `ctest -L cpu`.
# The CI runner also has no NVIDIA driver, where a test that touches CUDA aborts instead of
# skipping (ninfer_qwen3_5_frontend_test does), so such tests stay off this list.
# The oracle entries run Python against another test's executable and need jinja2 and jsonschema.
set(NINFER_CPU_TESTS
  ninfer_anthropic_schema_test
  ninfer_artifact_file_mapping_test
  ninfer_artifact_reader_test
  ninfer_bench_support_test
  ninfer_chat_templates_test
  ninfer_cli_options_test
  ninfer_console_output_test
  ninfer_context_cost_measure_test
  ninfer_context_cost_test
  ninfer_cuda_error_test
  ninfer_ds41_engram_hash_test
  ninfer_ds41_vision_preprocess_test
  ninfer_gdn_replay_records_test
  ninfer_gemma4_image_test
  ninfer_gemma4_tool_parser_test
  ninfer_gemma4_top_tokens_test
  ninfer_grammar_test
  ninfer_host_timing_test
  ninfer_http_error_handler_test
  ninfer_http_transport_test
  ninfer_jinja_test
  ninfer_json_schema_oracle_test
  ninfer_json_schema_test
  ninfer_kv_capacity_test
  ninfer_media_acquire_test
  ninfer_media_decode_test
  ninfer_metrics_test
  ninfer_mx_formats_test
  ninfer_mxfp4_cpu_test
  ninfer_openai_responses_store_test
  ninfer_openai_responses_test
  ninfer_openai_schema_test
  ninfer_perplexity_evaluation_test
  ninfer_precise_sleep_test
  ninfer_pretty_logging_test
  ninfer_prompt_input_test
  ninfer_public_api_test
  ninfer_qwen3_5_loading_test
  ninfer_qwen3_5_runtime_mechanisms_test
  ninfer_qwen3_5_state_image_layout_test
  ninfer_qwen3_5_tool_constraints_test
  ninfer_qwen3_5_tool_schema_oracle_test
  ninfer_qwen3_8_flash_next_ple_table_test
  ninfer_qwen3_8_flash_next_prefill_graph_test
  ninfer_qwen3_8_flash_next_rewrite_grouping_test
  ninfer_qwen3_8_flash_next_tool_call_stream_test
  ninfer_regex_choice_oracle_test
  ninfer_regex_choice_test
  ninfer_request_log_test
  ninfer_resource_manager_test
  ninfer_sampling_defaults_test
  ninfer_scheduler_test
  ninfer_serve_capability_warnings_test
  ninfer_serve_options_test
  ninfer_tensor_test
  ninfer_tool_call_parser_test
  ninfer_deepseek_v41_tokenizer_test
  ninfer_deepseek_v41_prompt_test
  ninfer_deepseek_v41_output_test
  ninfer_deepseek_v41_constraint_test
  ninfer_deepseek_v41_images_test
)

set_property(TEST ${NINFER_CPU_TESTS} APPEND PROPERTY LABELS cpu)

set(ninfer_cpu_test_targets)
foreach(test IN LISTS NINFER_CPU_TESTS)
  if(TARGET ${test})
    list(APPEND ninfer_cpu_test_targets ${test})
  endif()
endforeach()
add_custom_target(ninfer_cpu_tests DEPENDS ${ninfer_cpu_test_targets})
