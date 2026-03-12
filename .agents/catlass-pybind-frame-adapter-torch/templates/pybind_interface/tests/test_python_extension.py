# 示例：在 tests/test_python_extension.py 中新增 matmul_add 单测
# matmul_add：result = mat1 @ mat2 + add，与 03_matmul_add 行为一致

def test_matmul_add_pybind(self):
    m, k, n = 256, 512, 1024
    a = torch.rand((m, k), device="npu").to(torch.float16)
    b = torch.rand((k, n), device="npu").to(torch.float16)
    add = torch.rand((m, n), device="npu").to(torch.float16)
    torch.npu.synchronize()
    result = torch_catlass.matmul_add(a, b, add, "float16")
    golden = torch.mm(a, b) + add
    torch.npu.synchronize()
    self.assertRtolEqual(result, golden)
