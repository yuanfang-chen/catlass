from abc import abstractmethod

from typing import List
from catlass_cppgen.kernel.kernel_base import KernelBase


class OperationBase:
    @abstractmethod
    def get_kernels(self, *args, **kwargs) -> List[KernelBase]:
        pass

    def get_best_kernel(self) -> KernelBase:
        return self.get_kernels()[0]

    @abstractmethod
    def can_implement(self)->bool:
        pass
