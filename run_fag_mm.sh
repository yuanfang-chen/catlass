#!/bin/bash

M=512
N=512

for K in {1..64}
do
    ./10000_fag_sdp_matmul $M $N $K 0
done