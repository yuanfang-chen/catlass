import unittest
from catlass_cppgen.catlass.gemm.dispatch_policy import (
    MmadBase,
    MmadAtlasA2,
    MmadAtlasA2Async,
    MmadAtlasA2Pingpong,
    MmadAtlasA2PingpongSliceK,
    MmadAtlasA2PingPongWithPrologue,
    MmadAtlasA2Preload,
    MmadAtlasA2PreloadAsync,
    MmadAtlasA2PreloadAsyncWithCallback,
    GemmAtlasA2,
    GemvAtlasA2,
    MmadAtlasA2PingpongBias,
    MmadAtlasA2FullLoadA,
    MmadAtlasA2W8A16,
    MmadAtlasA2DynamicCommon,
    MmadAtlasA2Small,
    MmadPingpong,
    MmadPreloadAsyncWithCallback,
    MmadMultiBatch,
)
from catlass_cppgen.catlass.arch.arch import Arch


class TestMmadBase(unittest.TestCase):
    def test_mmad_base_creation(self):
        mmad = MmadBase(Arch.AtlasA2, False)
        self.assertEqual(mmad.arch_tag, Arch.AtlasA2)
        self.assertFalse(mmad.async_)

    def test_mmad_base_to_cpp(self):
        mmad = MmadBase(Arch.AtlasA2, False)
        cpp_str = mmad.to_cpp()
        self.assertIn("Gemm::MmadBase", cpp_str)
        self.assertIn("Arch::AtlasA2", cpp_str)

    def test_mmad_base_to_cpp_const_mode(self):
        mmad = MmadBase(Arch.AtlasA2, False)
        const_decls, template_str = mmad.to_cpp(const_mode=True)
        self.assertIsInstance(const_decls, list)
        self.assertIsInstance(template_str, str)
        self.assertIn("Gemm::MmadBase", template_str)


class TestMmadAtlasA2(unittest.TestCase):
    def test_mmad_atlas_a2_creation(self):
        mmad = MmadAtlasA2()
        self.assertEqual(mmad.arch_tag, Arch.AtlasA2)
        self.assertFalse(mmad.async_)

    def test_mmad_atlas_a2_to_cpp(self):
        mmad = MmadAtlasA2()
        cpp_str = mmad.to_cpp()
        self.assertIn("Gemm::MmadAtlasA2", cpp_str)


class TestMmadAtlasA2Async(unittest.TestCase):
    def test_mmad_atlas_a2_async_creation(self):
        mmad = MmadAtlasA2Async()
        self.assertEqual(mmad.arch_tag, Arch.AtlasA2)
        self.assertTrue(mmad.async_)

    def test_mmad_atlas_a2_async_to_cpp(self):
        mmad = MmadAtlasA2Async()
        cpp_str = mmad.to_cpp()
        self.assertIn("Gemm::MmadAtlasA2Async", cpp_str)


class TestMmadAtlasA2Pingpong(unittest.TestCase):
    def test_mmad_atlas_a2_pingpong_default(self):
        mmad = MmadAtlasA2Pingpong()
        self.assertEqual(mmad.stages, 2)
        self.assertFalse(mmad.enable_unit_flag)

    def test_mmad_atlas_a2_pingpong_with_flag(self):
        mmad = MmadAtlasA2Pingpong(enable_unit_flag=True)
        self.assertEqual(mmad.stages, 2)
        self.assertTrue(mmad.enable_unit_flag)

    def test_mmad_atlas_a2_pingpong_to_cpp(self):
        mmad = MmadAtlasA2Pingpong(enable_unit_flag=True)
        cpp_str = mmad.to_cpp()
        self.assertIn("Gemm::MmadAtlasA2Pingpong", cpp_str)
        self.assertIn("true", cpp_str)


class TestMmadAtlasA2PingpongSliceK(unittest.TestCase):
    def test_mmad_atlas_a2_pingpong_slice_k(self):
        mmad = MmadAtlasA2PingpongSliceK(enable_unit_flag=True)
        self.assertEqual(mmad.stages, 2)
        self.assertTrue(mmad.enable_unit_flag)


class TestMmadAtlasA2PingPongWithPrologue(unittest.TestCase):
    def test_mmad_atlas_a2_pingpong_with_prologue(self):
        mmad = MmadAtlasA2PingPongWithPrologue(enable_unit_flag=True)
        self.assertEqual(mmad.stages, 2)
        self.assertTrue(mmad.enable_unit_flag)


class TestMmadAtlasA2Preload(unittest.TestCase):
    def test_mmad_atlas_a2_preload_default(self):
        mmad = MmadAtlasA2Preload()
        self.assertEqual(mmad.stages, 2)
        self.assertFalse(mmad.enable_unit_flag)
        self.assertFalse(mmad.enable_shuffle_k)

    def test_mmad_atlas_a2_preload_with_flags(self):
        mmad = MmadAtlasA2Preload(enable_unit_flag=True, enable_shuffle_k=True)
        self.assertTrue(mmad.enable_unit_flag)
        self.assertTrue(mmad.enable_shuffle_k)


class TestMmadAtlasA2PreloadAsync(unittest.TestCase):
    def test_mmad_atlas_a2_preload_async(self):
        mmad = MmadAtlasA2PreloadAsync(
            preload_stages=3,
            l1_stages=2,
            l0a_stages=1,
            l0b_stages=1,
            l0c_stages=1,
            enable_unit_flag=True,
            enable_shuffle_k=True
        )
        self.assertEqual(mmad.preload_stages, 3)
        self.assertEqual(mmad.l1_stages, 2)
        self.assertEqual(mmad.l0a_stages, 1)
        self.assertEqual(mmad.l0b_stages, 1)
        self.assertEqual(mmad.l0c_stages, 1)
        self.assertTrue(mmad.enable_unit_flag)
        self.assertTrue(mmad.enable_shuffle_k)


class TestMmadAtlasA2PreloadAsyncWithCallback(unittest.TestCase):
    def test_mmad_atlas_a2_preload_async_with_callback(self):
        mmad = MmadAtlasA2PreloadAsyncWithCallback(
            preload_stages=3,
            l1_stages=2,
            l0a_stages=1,
            l0b_stages=1,
            l0c_stages=1,
            enable_unit_flag=True,
            enable_shuffle_k=True
        )
        self.assertEqual(mmad.preload_stages, 3)
        self.assertTrue(mmad.enable_unit_flag)


class TestGemmAtlasA2(unittest.TestCase):
    def test_gemm_atlas_a2(self):
        mmad = GemmAtlasA2(enable_unit_flag=True, enable_shuffle_k=True, enable_abba=True)
        self.assertEqual(mmad.stages, 2)
        self.assertTrue(mmad.enable_unit_flag)
        self.assertTrue(mmad.enable_shuffle_k)
        self.assertTrue(mmad.enable_abba)


class TestGemvAtlasA2(unittest.TestCase):
    def test_gemv_atlas_a2(self):
        mmad = GemvAtlasA2()
        self.assertEqual(mmad.stages, 2)


class TestMmadAtlasA2PingpongBias(unittest.TestCase):
    def test_mmad_atlas_a2_pingpong_bias(self):
        mmad = MmadAtlasA2PingpongBias(enable_unit_flag=True)
        self.assertEqual(mmad.stages, 2)
        self.assertTrue(mmad.enable_unit_flag)


class TestMmadAtlasA2FullLoadA(unittest.TestCase):
    def test_mmad_atlas_a2_full_load_a(self):
        mmad = MmadAtlasA2FullLoadA(enable_unit_flag=True)
        self.assertEqual(mmad.stages, 2)
        self.assertTrue(mmad.enable_unit_flag)


class TestMmadAtlasA2W8A16(unittest.TestCase):
    def test_mmad_atlas_a2_w8a16(self):
        mmad = MmadAtlasA2W8A16(enable_unit_flag=True, enable_shuffle_k=True)
        self.assertEqual(mmad.stages, 2)
        self.assertTrue(mmad.enable_unit_flag)
        self.assertTrue(mmad.enable_shuffle_k)


class TestMmadAtlasA2DynamicCommon(unittest.TestCase):
    def test_mmad_atlas_a2_dynamic_common(self):
        mmad = MmadAtlasA2DynamicCommon(enable_unit_flag=True, enable_shuffle_k=True)
        self.assertEqual(mmad.stages, 2)
        self.assertTrue(mmad.enable_unit_flag)
        self.assertTrue(mmad.enable_shuffle_k)


class TestMmadAtlasA2Small(unittest.TestCase):
    def test_mmad_atlas_a2_small(self):
        mmad = MmadAtlasA2Small(stages=4, enable_unit_flag=True, enable_shuffle_k=True)
        self.assertEqual(mmad.stages, 4)
        self.assertTrue(mmad.enable_unit_flag)
        self.assertTrue(mmad.enable_shuffle_k)


class TestMmadPingpong(unittest.TestCase):
    def test_mmad_pingpong(self):
        mmad = MmadPingpong(
            arch_tag=Arch.AtlasA2,
            enable_unit_flag=True,
            use_hf32_mode=True,
            l0c_stages=2,
            enable_l1_resident=True
        )
        self.assertEqual(mmad.arch_tag, Arch.AtlasA2)
        self.assertFalse(mmad.async_)
        self.assertEqual(mmad.stages, 2)
        self.assertTrue(mmad.enable_unit_flag)
        self.assertTrue(mmad.use_hf32_mode)
        self.assertEqual(mmad.l0c_stages, 2)
        self.assertTrue(mmad.enable_l1_resident)

    def test_mmad_pingpong_to_cpp(self):
        mmad = MmadPingpong(arch_tag=Arch.AtlasA2, enable_unit_flag=True)
        cpp_str = mmad.to_cpp()
        self.assertIn("Gemm::MmadPingpong", cpp_str)
        self.assertIn("Arch::AtlasA2", cpp_str)


class TestMmadPreloadAsyncWithCallback(unittest.TestCase):
    def test_mmad_preload_async_with_callback(self):
        mmad = MmadPreloadAsyncWithCallback(
            arch_tag=Arch.AtlasA2,
            preload_stages=3,
            l1_stages=2,
            l0a_stages=1,
            l0b_stages=1,
            l0c_stages=1,
            enable_unit_flag=True,
            enable_shuffle_k=True,
            use_hf32_mode=True
        )
        self.assertEqual(mmad.arch_tag, Arch.AtlasA2)
        self.assertTrue(mmad.async_)
        self.assertEqual(mmad.preload_stages, 3)
        self.assertTrue(mmad.use_hf32_mode)


class TestMmadMultiBatch(unittest.TestCase):
    def test_mmad_multi_batch(self):
        mmad = MmadMultiBatch(
            arch_tag=Arch.AtlasA2,
            use_hf32_mode=True,
            l0c_stages=3
        )
        self.assertEqual(mmad.arch_tag, Arch.AtlasA2)
        self.assertFalse(mmad.async_)
        self.assertEqual(mmad.stages, 2)
        self.assertTrue(mmad.use_hf32_mode)
        self.assertEqual(mmad.l0c_stages, 3)


if __name__ == "__main__":
    unittest.main()