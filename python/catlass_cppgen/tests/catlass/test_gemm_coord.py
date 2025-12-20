import unittest
from catlass_cppgen.catlass.gemm_coord import GemmShape, GemmCoord, Shape
import random


class TestGemmCoord(unittest.TestCase):
    def test_gemm_shape_str(self):
        m, n, k = [random.randint(0, 512)] * 3
        gemm_shape = GemmShape(m, n, k)
        # print(gemm_shape.__str__())
        self.assertEqual(str(gemm_shape), f"GemmShape<{m}, {n}, {k}>")

    def test_gemm_shape_tla(self):
        m, n, k = [random.randint(0, 512)] * 3
        gemm_shape = GemmShape(m, n, k)
        shape = gemm_shape.tla()
        self.assertIsInstance(shape, Shape)
        self.assertEqual(shape.m, m)
        self.assertEqual(shape.n, n)
        self.assertEqual(shape.k, k)

    def test_shape_str(self):
        m, n, k = [random.randint(0, 512)] * 3
        shape = Shape(m, n, k)
        expected = f"Shape<Int<{m}>, Int<{n}>, Int<{k}>>"
        self.assertEqual(str(shape), expected)

    def test_gemm_coord_creation(self):
        m, n, k = [random.randint(0, 512)] * 3
        coord = GemmCoord(m, n, k)
        self.assertEqual(coord.m, m)
        self.assertEqual(coord.n, n)
        self.assertEqual(coord.k, k)


if __name__ == "__main__":
    unittest.main()
