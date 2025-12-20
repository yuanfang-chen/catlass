from catlass_cppgen.common.data_type import DataType
from catlass_cppgen.catlass.layout.layout import Layout
from typing import Optional
import ctypes

class OpTensor:
    """OpTensor类是op的输入输出tensor的抽象，用于表示op的输入输出tensor， 目前尚未使用
    
    参数:
    dtype: DataType, tensor的数据类型
    layout: Layout, tensor的布局
    data_ptr: Optional[ctypes.c_void_p], tensor的数据指针
    """
    def __init__(self, dtype: DataType, layout: Layout, data_ptr: Optional[ctypes.c_void_p] = None):
        self.dtype = dtype
        self.layout = layout

    @property
    def shape(self) -> tuple[int, ...]:
        return self.layout.shape

    @property
    def stride(self) -> tuple[int, ...]:
        return self.layout.stride

    @property
    def capacity(self) -> int:
        return self.layout.capacity