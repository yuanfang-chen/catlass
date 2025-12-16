function(determine_npu_model var arch)
    # Only continue if arch is a2 or a3
    if(NOT (${arch} STREQUAL "a2" OR ${arch} STREQUAL "a3"))
        message(STATUS "determine_npu_model: arch is '${arch}', not a2 or a3, skipping.")
        set(${var} "" PARENT_SCOPE)
        return()
    endif()

    # Use cached NPU_MODEL if defined and non-empty
    if(DEFINED NPU_MODEL AND NOT NPU_MODEL STREQUAL "")
        message(STATUS "NPU_MODEL is defined: ${NPU_MODEL}")
        set(${var} "${NPU_MODEL}" PARENT_SCOPE)
        return()
    endif()

    # check if npu-smi exists.
    execute_process(
        COMMAND which npu-smi
        RESULT_VARIABLE NPU_SMI_RESULT
        OUTPUT_QUIET
        ERROR_QUIET
    )
    # if not exists, hint user to check command, or pass NPU_MODEL manually.
    if(NOT NPU_SMI_RESULT EQUAL 0)
        message(FATAL_ERROR "Neither npu-smi command is available nor NPU_MODEL is defined.\nPlease check npu-smi command or set NPU_MODEL manually.")
    endif()

    # Execute npu-smi to determine board info
    execute_process(
        COMMAND npu-smi info -t board -i 0 -c 0
        RESULT_VARIABLE NPU_SMI_BOARD_RESULT
        OUTPUT_VARIABLE NPU_SMI_BOARD_OUTPUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(NOT NPU_SMI_BOARD_RESULT EQUAL 0)
        message(FATAL_ERROR "Failed to execute 'npu-smi info -t board -i 0 -c 0'")
        set(${var} "" PARENT_SCOPE)
        return()
    endif()

    # Extract Chip Name
    execute_process(
        COMMAND awk "/Chip Name/ {print \$NF}"
        INPUT_VARIABLE NPU_SMI_BOARD_OUTPUT
        OUTPUT_VARIABLE NPU_SMI_CHIP_NAME
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    # Extract NPU Name
    execute_process(
        COMMAND awk "/NPU Name/ {print \$NF}"
        INPUT_VARIABLE NPU_SMI_BOARD_OUTPUT
        OUTPUT_VARIABLE NPU_SMI_NPU_NAME
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )

    # Compose npu_model according to arch
    if(${arch} STREQUAL "a2")
        set(npu_model "Ascend${NPU_SMI_CHIP_NAME}")
    else()
        set(npu_model "${NPU_SMI_CHIP_NAME}_${NPU_SMI_NPU_NAME}")
    endif()

    set(${var} "${npu_model}" PARENT_SCOPE)
endfunction()