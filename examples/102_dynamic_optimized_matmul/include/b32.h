
bool SingleCoreSplitkMatmulB32Handler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint32_t m = params.m, n = params.n, k = params.k;
    bool exStrideLimitA = params.strideA >= 65536;
    bool exStrideLimitB = params.strideB >= 65536;

    // GetSingleCoreSplitkL1Tile()

    uint32_t mTileCnt = CeilDiv(m, m1);
    uint32_t nTileCnt = CeilDiv(n, n1);
    uint32_t kTileCnt = CeilDiv(k, k1);
    uint32_t blocks = mTileCnt * nTileCnt;
    uint32_t bPerBlocks = blocks / A2::CORE_NUM; // floor div

    if (bPerBlocks <= 3) {
        return false;
    }

    if (m <= 256 && k <= 256) {
        // SetTile(params, )
        params.paddingTagA = 0;
        params.paddingTagB = (exStrideLimitB && k > 128) ? 3 : 0;
        params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopOuter,
            params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
        return true;
    }
    if (n <= 256 && k <= 256) {
        // SetTile
        params.paddingTagA = (exStrideLimitA && k > 128) ? 3 : 0;
        params.paddingTagB = 0;
        params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopOuter,
            params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
        return true;
    }

    if (m <= n) {
        if (n == 61440) {
            return false;
        }
        if (n >= 30000 && k >= 30000) {
            params.paddingTagA = exStrideLimitA ? 3 : 0;
            params.paddingTagB = exStrideLimitB ? 3 : 0;
            // SetTile();
            params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopOuter,
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
            return true;
        }
    } else {
        if (m >= 30000 && k >= 30000) {
            params.paddingTagA = exStrideLimitA ? 3 : 0;
            params.paddingTagB = exStrideLimitB ? 3 : 0;
            // SetTile();
            params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopOuter,
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
            return true;
        }
    }

    return false;
}

bool ExMemLimitFallbackB32Handler(TilingParams &params, PlatformInfo &platformInfo)
{
    KernelSerial kernelSerial = params.tilingKey.GetKernelSerial();
    if (kernelSerial == KernelSerial::PaddingCommon) {
        if (
            (params.m <= n && params.strideA >= 65536)
            || (params.m > params.n && params.strideB >= 65536)
        ) {
            // GetSingleCoreTile
            // SetTile()
        } else {
            kernelSerial = KernelSerial::Common;
        }
    } else if (kernelSerial != KernelSerial::PaddingSingleCoreSplitkKLoopOuter)
        kernelSerial = KernelSerial::Common;
    }

    params.paddingTagA = 0;
    params.paddingTagB = 0;
    params.tilingKey.SetTilingKey(kernelSerial,
        params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
}