# run pikmeans on diamond with a maximum displacement of 0.20 angstroms and 200 clusters
python ../../../src/pikmeans.py diamond_3x3x3.in \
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

# plot the analysis of the pikmeans run
python ../../../src/plot_pikmeans_analysis.py \
    --workdir .\
    --output analysis.png \
    > pikmeans_analysis.log 2>&1