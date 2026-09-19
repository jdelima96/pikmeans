python ../../../scripts/pikmeans.py graphene_4x4x1.in \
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
