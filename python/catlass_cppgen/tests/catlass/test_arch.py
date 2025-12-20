import unittest
from catlass_cppgen.catlass.arch.arch import Arch


class TestArch(unittest.TestCase):
    def test_arch_atlas_a2(self):
        arch = Arch.AtlasA2
        self.assertEqual(arch.value, "Arch::AtlasA2")

    def test_arch_atlas_a3(self):
        arch = Arch.AtlasA3
        self.assertEqual(arch.value, "Arch::AtlasA3")

    def test_arch_enum_values(self):
        """测试所有 Arch 枚举值"""
        expected_values = {
            Arch.AtlasA2: "Arch::AtlasA2",
            Arch.AtlasA3: "Arch::AtlasA3",
        }
        for arch, expected_value in expected_values.items():
            self.assertEqual(arch.value, expected_value)


if __name__ == "__main__":
    unittest.main()

