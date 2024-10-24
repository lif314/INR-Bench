#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# 0196
dataseq=(
    '0196'
)

# pes=(NeRF RFF None)
pes=(RFF)

# MLP+None 264K
# MLP+NeRF 275K
# MLP+RFF 395K 10, 256

activations=(
    relu
    prelu
    scaled-sine
    sine
    dualrbf
    gaussian
    laplacian
    super-gaussian
    quadratic
    multi-quadratic
    expsin
    sinc
    realgabor
    gabor
    sigmoid
    tanh
)

for dataname in "${dataseq[@]}"
do
    data_path=data/image_denoising/$dataname.png
    for nonlin in "${activations[@]}"
    do
        for pe in "${pes[@]}"
        do
            save_dir=logs/benchmark_mlp/image_denoising/$dataname/"PE_${pe}"
            python image_denoising.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --batch_size 16384 \
                --data_path $data_path \
                --save_vis
        done
    done
done