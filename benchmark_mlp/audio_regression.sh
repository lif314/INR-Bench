#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

dataseq=(
    'siren_bach'          # 7s
    # 'siren_counting'      # 7s
    # 'vctk_p335_023_mic1'  # 14s
    # 'gtzan_blues00000'    # 30s
)

# pes=(NeRF RFF None)
pes=(RFF)

# MLP+None 263K
# MLP+NeRF 270K
# MLP+RFF  280K 100, 32
# MLP+RFF  280K 1000, 32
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
    data_path=data/audio_regression/$dataname.wav
    for nonlin in "${activations[@]}"
    do
        for pe in "${pes[@]}"
        do
            save_dir=logs/benchmark_mlp/audio_regression/$dataname/"PE_${pe}"
            python audio_regression.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --batch_size 16384 \
                --data_path $data_path \
                --save_vis
        done
    done
done
