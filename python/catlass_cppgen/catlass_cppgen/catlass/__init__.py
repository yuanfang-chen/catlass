from catlass_cppgen.catlass.arch.arch import Arch
from catlass_cppgen.catlass.gemm_coord import GemmShape, GemmCoord, Shape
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