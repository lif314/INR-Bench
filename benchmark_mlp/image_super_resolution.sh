#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# dataseq=('00' '01' '02' '03' '04' '05' '06' '07' '08' '09')
dataseq=('00')

# pes=(NeRF RFF None)
pes=(RFF)

# MLP+None 264K
# MLP+NeRF 275K
# MLP+RFF  280K 10, 32
# MLP+RFF  395K 10, 256

activations=(
    # relu
    # prelu
    # scaled-sine
    # sine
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
    tanh
)

for dataname in "${dataseq[@]}"
do
    data_path=data/image_super_resolution/$dataname.png
    for nonlin in "${activations[@]}"
    do
        for pe in "${pes[@]}"
        do
            save_dir=logs/benchmark_mlp/image_super_resolution/$dataname/"PE_${pe}"
            python image_super_resolution.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --batch_size 8192 \
                --data_path $data_path \
                --save_vis
        done
    done
done