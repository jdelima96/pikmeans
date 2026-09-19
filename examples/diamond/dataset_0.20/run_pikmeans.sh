python ../../../scripts/pikmeans.py diamond_3x3x3.in \
    --dimension 3 \
    --active-axes xyz \
    --active-vec vx vy vz \
    --n-candidates 100000 \
    --n-clusters 200 \
    --max-displacement 0.20 \
    --output selected.extxyz \
    --workdir . \
    --keep-features \
    > selected.log 2>&1
