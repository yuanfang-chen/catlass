#!/bin/bash

M=512
N=512

for K in {129..192}
do
    ./output/bin/10000_fag_sdp_matmul $M $N $K 0
done