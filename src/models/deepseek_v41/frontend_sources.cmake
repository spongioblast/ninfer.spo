target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/images.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt_request.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tokenizer.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_grammar.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_parser.cpp"
)

target_include_directories(ninfer_model_runtime PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/frontend/tokenizer.cpp"
  PROPERTIES COMPILE_DEFINITIONS UTF8PROC_STATIC)
