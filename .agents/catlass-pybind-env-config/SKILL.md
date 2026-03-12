---
name: catlass-operator-env-config
description: 环境配置。负责开发环境前置检查，catlass、torch_npu、CANN包合规安装，以及环境变量的配置与校验，保障算子开发环境正常可用。在搭建或排查 catlass 算子开发环境时使用。
---

# catlass 算子开发环境配置

## 环境前置检查

- 检查系统 Python 环境：若找不到 torch，使用系统 Python（`/usr/bin/python3`）
- 检查 CANN 包安装：执行 `source <CANN路径>/ascend-toolkit/set_env.sh`
- 验证环境变量配置：确保 CMake 能找到 Torch

## 环境准备步骤

1. 切换到系统 Python：`export PATH="/usr/bin:$PATH"`
2. 加载 CANN 环境：`source <CANN路径>/ascend-toolkit/set_env.sh`
3. 验证环境：执行构建前检查命令

## 常见问题

- CMake 找不到 Torch 导致构建失败 → 检查 PATH 与 Torch 安装路径
- CANN 环境未正确加载 → 确认 ascend-toolkit 路径并重新 source set_env.sh
