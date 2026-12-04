target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/visual_scatter.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/storage/kv_address_space.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/storage/kv_address_space_reclaim.cpp"
)
