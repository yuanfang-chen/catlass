import re
from abc import abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar, Union

from catlass_cppgen.catlass.gemm_coord import GemmCoord, GemmShape
from catlass_cppgen.common.typing import GM_ADDR
from catlass_cppgen.common.data_type import DataType
from catlass_cppgen.common.utils import get_type_name

DispatchPolicy = TypeVar("DispatchPolicy")
BlockScheduler = TypeVar("BlockScheduler")


class KernelBase:
    """Kernel Base Class"""
    _INCLUDES: List[str] = [] # 头文件引入
    _PARAMS_DEVICE: List[Tuple[str, Type]] = [] # 核函数参数
    _KERNEL_NAME: str = "" # 核函数名
    _DISPATCH_POLICY: str = "" # dispatch policy模板
    _KERNEL_TEMPLATE: str = "" # 核函数模板
    _LAYOUT_TEMPLATE: str = "" # layout模板
    _ADDITIONAL_DEFINITIONS_TEMPLATE: str = "" # 额外定义模板
    _FEATURES: List[str] = [] # 核函数特性
    # 参数插入映射：在哪些参数名之后插入什么参数
    # 例如：{"layoutA": "strideA", "layoutB": "strideB"} 表示在 layoutA 后插入 strideA
    _PARAMS_INSERTIONS: Dict[str, str] = {} # 参数插入映射


    def __init__(self, *args, **kwargs):
        self.l1_tile_shape, self.l0_tile_shape = self.get_default_tile_shape()
        self.block_scheduler = None
        self.dispatch_policy = self.get_default_dispatch_policy_list()

    @abstractmethod
    def get_default_tile_shape(self) -> Tuple[GemmShape, GemmShape]:
        pass
    
    def get_default_dispatch_policy_list(self) -> List[DispatchPolicy]:
        """获取默认的 dispatch_policy 列表.
        
        子类可以重写此方法以定义自己的默认 dispatch_policy 列表。
        如果子类不重写，默认返回空列表。
        
        :return: 默认的 dispatch_policy 列表.
        :rtype: List[DispatchPolicy]
        """
        return []

    """op interface,尚未实现"""

    def get_workspace_size(self) -> int:
        return 0

    def need_workspace(self) -> bool:
        return False

    def get_core_num(sekf) -> int:
        return 0

    """flag interface"""

    def is_support(self, feature: str) -> bool:
        return feature in self._FEATURES

    def is_support_evg(self) -> bool:
        """inductor有实现,需要看如何重载进catlass_cppgen"""
        return self.is_support("evg")

    def is_support_hf32(self) -> bool:
        return self.is_support("hf32")


    """tune interface"""

    def set_l1_tile_shape(self, l1_tile_shape: GemmShape):
        """设置L1 Tile Shape.

        :param l1_tile_shape: L1 Tile Shape.
        :type l1_tile_shape: GemmShape
        """
        self.l1_tile_shape = l1_tile_shape

    def set_l0_tile_shape(self, l0_tile_shape: GemmShape):
        """设置L0 Tile Shape.

        :param l0_tile_shape: L0 Tile Shape.
        :type l0_tile_shape: GemmShape
        """
        self.l0_tile_shape = l0_tile_shape

    def set_dispatch_policy(self, dispatch_policy: Union[DispatchPolicy, List[DispatchPolicy]]):
        """设置Dispatch Policy.

        :param dispatch_policy: Dispatch Policy 或 Dispatch Policy 列表。如果传入单个 policy，会转换为包含该 policy 的列表。
        :type dispatch_policy: Union[DispatchPolicy, List[DispatchPolicy]]
        """
        if isinstance(dispatch_policy, list):
            self.dispatch_policy = dispatch_policy
        else:
            
            self.dispatch_policy = [dispatch_policy] if dispatch_policy is not None else []
    
    def get_dispatch_policy(self) -> List[DispatchPolicy]:
        """获取Dispatch Policy 列表.

        :return: Dispatch Policy 列表。默认情况下返回包含默认 policy 的列表。
        :rtype: List[DispatchPolicy]
        """
        return self.dispatch_policy

    def set_block_scheduler(self, block_scheduler: BlockScheduler):
        """设置Block Scheduler.

        :param block_scheduler: Block Scheduler.
        :type block_scheduler: BlockScheduler
        """
        self.block_scheduler = block_scheduler

    def tune(
        self,
        l1_tile_shape: Optional[GemmShape] = None,
        l0_tile_shape: Optional[GemmShape] = None,
        dispatch_policy: Optional[Union[DispatchPolicy, List[DispatchPolicy]]] = None,  # reserved
        block_scheduler: Optional[BlockScheduler] = None,  # reserved
    ):
        self.set_l1_tile_shape(l1_tile_shape or self.l1_tile_shape)
        self.set_l0_tile_shape(l0_tile_shape or self.l0_tile_shape)
        if dispatch_policy is not None:
            self.set_dispatch_policy(dispatch_policy)
        self.set_block_scheduler(block_scheduler or self.block_scheduler)

    """codegen interface"""
    @abstractmethod
    def get_render_params(self) -> Dict[str, Any]:
        pass

    def gen_includes(self) -> str:
        """生成头文件引入部分源码.

        :return: 头文件.
        :rtype: str
        """
        return "\n".join(
            ["#include <{}>".format(include) for include in self._INCLUDES]
        )

    def gen_kernel_name(self) -> str:
        """生成核函数名.

        :return: 渲染后的核函数名.
        :rtype: str
        """
        return self._KERNEL_NAME.format(**self.get_render_params())

    def gen_params_device(self, def_mode: bool = False) -> str:
        """生成核函数参数.

        :param def_mode: 是否为定义模式. 在定义模式下，会生成函数定义中的形式，如`int a, int b`.
        否则，生成函数调用中的形式，如`a, b`.
        :type def_mode: bool
        :return: 核函数参数.
        :rtype: str
        """
        if def_mode:
            return ", ".join(
                [
                    "{} {}".format(get_type_name(type_str), var_name)
                    for type_str, var_name in self._PARAMS_DEVICE
                ]
            )
        else:
            return ", ".join(
                ["{}".format(var_name) for _, var_name in self._PARAMS_DEVICE]
            )

    def gen_kernel_template(self) -> str:
        """生成核函数组装部分模板.
        比如，从`using Arch=ArchTag::AtlasA2`到`kernel(params);`之间的部分.

        :return: 渲染后的核函数模板.
        :rtype: str
        """
        render_params = self.get_render_params()
        for key, value in render_params.items():
            if hasattr(value, "value"):
                value = value.value
            render_params[key] = str(value)
        result = self._DISPATCH_POLICY.format(**render_params) + self._KERNEL_TEMPLATE.format(**render_params)
        return result

    def gen_layout_template(self) -> str:
        """生成 layout 相关信息代码.
        生成包含 M, K, N 定义和 layout tag 的代码块.
        
        :return: layout 相关代码.
        :rtype: str
        """
        render_params = self.get_render_params()
        for key, value in render_params.items():
            if hasattr(value, "value"):
                value = value.value
            render_params[key] = str(value)
        return self._LAYOUT_TEMPLATE.format(
            **render_params,
        )

    def gen_additional_definitions(self) -> str:
        """生成额外的变量定义代码.
        
        子类可以通过定义 _ADDITIONAL_DEFINITIONS_TEMPLATE 类变量来生成额外的变量定义
        （如 strideA, strideB, strideC 等），或者重写此方法。
        默认检查 _ADDITIONAL_DEFINITIONS_TEMPLATE，如果存在则使用模板渲染，否则返回空字符串。
        
        :return: 额外的定义代码.
        :rtype: str
        """
        if not self._ADDITIONAL_DEFINITIONS_TEMPLATE:
            return ""
        
        render_params = self.get_render_params()
        for key, value in render_params.items():
            if hasattr(value, "value"):
                value = value.value
            render_params[key] = str(value)
        return self._ADDITIONAL_DEFINITIONS_TEMPLATE.format(**render_params)

    def _insert_params_recursive(self, param: str, params_list: List[str]) -> None:
        """递归插入参数.
        
        如果 param 在 _PARAMS_INSERTIONS 中，插入对应的参数，并递归检查插入的参数。
        
        :param param: 当前参数名.
        :type param: str
        :param params_list: 参数列表（会被修改）.
        :type params_list: List[str]
        """
        if param in self._PARAMS_INSERTIONS:
            inserted_param = self._PARAMS_INSERTIONS[param]
            params_list.append(inserted_param)
            # 递归检查插入的参数是否也需要插入其他参数
            self._insert_params_recursive(inserted_param, params_list)

    def transform_params_for_construction(self, params_str: str) -> str:
        """转换参数列表用于构造 Params 对象.
        
        子类可以重写此方法来修改参数列表，例如在特定参数后插入额外的参数。
        支持链式插入：如果插入的参数本身也在 _PARAMS_INSERTIONS 中，会继续插入。
        例如：在 layoutA 后插入 strideA，在 strideA 后插入 strideB。
        
        :param params_str: 原始参数字符串，格式如 "param1, param2, param3".
        :type params_str: str
        :return: 转换后的参数字符串.
        :rtype: str
        """
        if not self._PARAMS_INSERTIONS:
            return params_str
        params_list = []
        for param in params_str.split(", "):
            params_list.append(param)
            self._insert_params_recursive(param, params_list)
        return ", ".join(params_list)

    def _gen_kernel_params_for_def(self) -> str:
        """生成函数定义时的参数列表，只包含 GM_ADDR 类型的参数和 M, N, K.
        
        :return: 函数定义参数列表.
        :rtype: str
        """
        # 只包含 GM_ADDR 类型的参数
        gm_addr_params = [
            (type_str, var_name) 
            for type_str, var_name in self._PARAMS_DEVICE 
            if type_str == GM_ADDR
        ]
        result = ", ".join(
            [
                "{} {}".format(get_type_name(type_str), var_name)
                for type_str, var_name in gm_addr_params
            ]
        )
        result += ", uint32_t M, uint32_t N, uint32_t K"
        return result

    def codegen(self) -> str:
        """使用`render_params`中的参数渲染代码.

        :param render_params: 模板中的替换占位符与对应的值.
        :type render_params: Dict[str, Any]
        :return: 渲染后的代码.
        :rtype: str
        """
        result = ""
        result += "{}\n".format(self.gen_includes())
        result += 'extern "C" __global__ __aicore__ void {}({}) {{\n'.format(
            self.gen_kernel_name(),
            self._gen_kernel_params_for_def(),
        )
        result += "{}".format(self.gen_kernel_template())
        result += "{}".format(self.gen_layout_template())
        result += "{}".format(self.gen_additional_definitions())
        
        result += "typename GemmKernel::Params params{{{}}};\n".format(self.transform_params_for_construction(self.gen_params_device()))
        result += "GemmKernel kernel;\n"
        result += "kernel(params);\n"
        result += "}"
        return result

    def compile(self) -> None:
        pass

    def run(self, **kwargs):
        pass
