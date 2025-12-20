import ctypes
from typing import Union
import torch
import numpy as np
"""
类型预留
"""
SupportedTensor = Union[torch.Tensor, np.ndarray]
SupportedDataType = Union[torch.dtype, np.dtype]


class GM_ADDR(ctypes.c_void_p):
    pass

# 未实现
class EpilogueParams(ctypes.c_void_p):
    pass