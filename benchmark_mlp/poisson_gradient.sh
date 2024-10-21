#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# dataseq=('01' '02' '03' '04' '05' '06' '07' '08' '09' '10' '11' '12')
dataseq=('01')

# pes=(None NeRF RFF)
pes=(RFF)

# MLP+None 264K
# MLP+NeRF 275K
# MLP+RFF  280K 10, 32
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
    data_path=data/possion_reconstruction/$dataname.png
    for nonlin in "${activations[@]}"
    do
        for pe in "${pes[@]}"
        do
            save_dir=logs/benchmark_mlp/possion_reconstruction/gradient/$dataname/"PE_${pe}"
            python poisson_gradient.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --batch_size 8192 \
                --data_path $data_path \
                --save_vis
        done
    done
done