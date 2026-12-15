target_sources(ninfer_model_runtime PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/rope.cu
    ${CMAKE_CURRENT_LIST_DIR}/window.cu
    ${CMAKE_CURRENT_LIST_DIR}/compressor.cu
    ${CMAKE_CURRENT_LIST_DIR}/indexer_score.cu
    ${CMAKE_CURRENT_LIST_DIR}/indexer_select.cu
    ${CMAKE_CURRENT_LIST_DIR}/sparse.cu
    ${CMAKE_CURRENT_LIST_DIR}/sparse_prefill.cu
    ${CMAKE_CURRENT_LIST_DIR}/dspark.cu)
