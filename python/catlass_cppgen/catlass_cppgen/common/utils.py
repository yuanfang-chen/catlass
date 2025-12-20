from catlass_cppgen.common.data_type import DataType

def _get_cpp_value(value: any) -> str:
    """将 Python 值转换为 C++ 代码字符串."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _snake_to_camel(snake_str: str) -> str:
    """将蛇形命名转换为驼峰命名."""
    components = snake_str.split('_')
    return components[0] + ''.join(word.capitalize() for word in components[1:])


def _get_cpp_type(value: any) -> str:
    """根据 Python 值推断对应的 C++ 类型."""
    if isinstance(value, bool):
        return "bool"
    elif isinstance(value, int):
        return "uint32_t"
    else:
        return "auto"


def get_type_name(type_str) -> str:
    """获取类型的名称字符串.
    
    对于 DataType 枚举，返回其 value；对于其他类型，返回其 __name__.
    
    :param type_str: 类型对象，可以是 DataType 枚举或其他类型.
    :return: 类型的名称字符串.
    :rtype: str
    """
    if isinstance(type_str, DataType):
        return type_str.value
    else:
        return type_str.__name__