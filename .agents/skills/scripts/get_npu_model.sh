#!/bin/bash
NPU_MINIMAL_ID=$(npu-smi info -l | awk '/NPU ID/ {print $NF; exit}')
NPU_SMI_OUTPUT=$(npu-smi info -t board -i ${NPU_MINIMAL_ID} -c 0)
NPU_SMI_CHIP_NAME=$(echo "${NPU_SMI_OUTPUT}" | awk '/Chip Name/ {print $NF}')
if [ "${NPU_SMI_CHIP_NAME}" == "Ascend910" ]; then
    NPU_SMI_NPU_NAME=$(echo "${NPU_SMI_OUTPUT}" | awk '/NPU Name/ {print $NF}')
    NPU_MODEL="${NPU_SMI_CHIP_NAME}_${NPU_SMI_NPU_NAME}"
else
    NPU_MODEL="Ascend${NPU_SMI_CHIP_NAME}"
fi
echo "${NPU_MODEL}"