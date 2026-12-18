#!/bin/bash

# run pikmeans on graphene with a maximum displacement of 0.20 angstroms and 200 clusters
python ../../../src/pikmeans.py graphene_4x4x1.in \
    --dimension 2 \
    --active-axes xyz \
    --active-vec vx vy vz \
    --n-candidates 100000 \
    --n-clusters 200 \
    --max-displacement 0.20 \
    --output selected.extxyz \
    --workdir . \
    --keep-features \
    > selected.log 2>&1

# plot the analysis of the pikmeans run
python ../../../src/plot_pikmeans_analysis.py \
    --workdir .\
    --output analysis.png \
    > pikmeans_analysis.log 2>&1