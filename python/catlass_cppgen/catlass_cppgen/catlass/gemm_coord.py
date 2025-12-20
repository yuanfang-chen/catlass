from dataclasses import dataclass


@dataclass
class Shape:
    m: int
    n: int
    k: int

    def __str__(self):
        return "Shape<Int<{m}>, Int<{n}>, Int<{k}>>".format(
            m=self.m, n=self.n, k=self.k
        )


@dataclass
class GemmShape:
    m: int
    n: int
    k: int

    def __str__(self):
        return "GemmShape<{m}, {n}, {k}>".format(m=self.m, n=self.n, k=self.k)

    def tla(self):
        return Shape(self.m, self.n, self.k)


@dataclass
class GemmCoord:
    m: int
    n: int
    k: int
