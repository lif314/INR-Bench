#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# nerf_synthetic
# dataseq=('chair' 'drums' 'ficus' 'hotdog' 'lego' 'materials' 'mic' 'ship')

# nerf_llff_data
# dataseq=('fern' 'flower' 'fortress' 'horns' 'leaves' 'orchids' 'room' 'trex')

dataseq=('lego')

# 1.1M / 1.2M / 1.3M / 1.3M
pes=(None NeRF RFF FKAN)

activations=(
    # relu
    # prelu
    # scaled-sine
    # sine
    gaussian
    laplacian
    super-gaussian
    quadratic
    multi-quadratic
    expsin
    sinc
    realgabor
    sigmoid
    tanh
)

for dataname in "${dataseq[@]}"
do
    data_path=data/neural_radiance_field/nerf_synthetic/$dataname
    for nonlin in "${activations[@]}"
    do
        for pe in "${pes[@]}"
        do
            save_dir=logs/benchmark_mlp/vanilla_nerf/nerf_synthetic/$dataname/"PE_${pe}"
            python vanilla_nerf.py --arch mlp \
                --act $nonlin \
                --save_dir $save_dir \
                --data_path $data_path \
                --pe $pe
        done
    done
done