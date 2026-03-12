---
name: catlass-create-example
description: 创建一个开发示例
---

# 创建一个开发示例

## 工作流程

### 1. 确认新的example名称，创建文件结构

- 在`examples`中创建`999_$ARGUMENTS[0]`文件夹
- 在新建的文件夹中，创建`$ARGUMENTS[0].cpp`文件
- 在新建的文件夹中，创建`CMakeLists.txt`文件

### 2. 补充新增与存量文件中的基本代码框架

#### 2.1 新增文件

##### 2.1.1 `examples/999_$ARGUMENTS[0]/$ARGUMENTS[0].cpp`

参考`examples/00_basic_matmul/basic_matmul.cpp`，补充基本代码框架。

##### 2.1.2 `examples/999_$ARGUMENTS[0]/CMakeLists.txt`

参考`examples/00_basic_matmul/CMakeLists.txt`，将`$ARGUMENTS[0]`替换为`999_$ARGUMENTS[0]`。

#### 2.2 存量文件

##### 2.2.1 `examples/CMakeLists.txt`

在`foreach`循环中加入`999_$ARGUMENTS[0]`，如：

```diff
foreach(EXAMPLE
    # ...
+   $ARGUMENTS[0]
    # ...
)
```
