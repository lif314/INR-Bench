#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# nerf_synthetic
# dataseq=('chair' 'drums' 'ficus' 'hotdog' 'lego' 'materials' 'mic' 'ship')

# nerf_llff_data
# dataseq=('fern' 'flower' 'fortress' 'horns' 'leaves' 'orchids' 'room' 'trex')

dataseq=('lego')

pes=(None)

# MLP+None 16.8M

activations=(
    # relu
    # prelu
    # scaled-sine
    sine
    # dualrbf
    # gaussian
    # laplacian
    # super-gaussian
    # quadratic
    # multi-quadratic
    # expsin
    # sinc
    # realgabor
    # gabor
    # sigmoid
    # tanh
)

for dataname in "${dataseq[@]}"
do
    data_path=data/neural_radiance_filed/nerf_synthetic/$dataname
    for nonlin in "${activations[@]}"
    do
        for pe in "${pes[@]}"
        do
            save_dir=logs/benchmark_mlp/ngp_nerf/nerf_synthetic/$dataname
            python ngp_nerf.py --arch mlp \
                --act $nonlin \
                --save_dir $save_dir \
                --batch_size 8192 \
                --data_path $data_path \
                --eval_lpips
        done
    done
done