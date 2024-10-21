#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

dataseq=(
    # '0000'
    # '0052'
    # '0107'
    # '0123'
    # '0125'
    # '0175'
    # '0181'
    # '0264'
    # '0266'
    'img_377'
)

# pes=(NeRF RFF None)
pes=(RFF)

# MLP+None 263K
# MLP+NeRF 268K
# MLP+RFF  296K 10, 32
# MLP+RFF  296K 10, 64
# MLP+RFF  394K 10, 256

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
    data_path=data/ct_reconstruction/$dataname.png
    for nonlin in "${activations[@]}"
    do
        for pe in "${pes[@]}"
        do
            save_dir=logs/benchmark_mlp/ct_reconstruction/$dataname/"PE_${pe}"
            python ct_reconstruction.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --batch_size 1 \
                --data_path $data_path \
                --save_vis
        done
    done
done
