target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/rmsnorm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/hc.cu"
  "${CMAKE_CURRENT_LIST_DIR}/router.cu"
  "${CMAKE_CURRENT_LIST_DIR}/head.cu"
  "${CMAKE_CURRENT_LIST_DIR}/engram.cu"
)
