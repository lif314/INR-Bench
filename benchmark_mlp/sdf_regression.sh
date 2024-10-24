#!/bin/bash
export CUDA_VISIBLE_DEVICES=1

# dataseq=('lucy' 'armadillo' 'statuette' 'dragon')
dataseq=('lucy')

# pes=(NeRF RFF None)
pes=(RFF)

# MLP+None 264K
# MLP+NeRF 275K
# MLP+RFF  394K   10, 256
# MLP+RFF  280K   10, 32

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
    data_path=data/sdf_regression/preprocessed/$dataname.npy
    for nonlin in "${activations[@]}"
    do
        for pe in "${pes[@]}"
        do
            save_dir=logs/benchmark_mlp/sdf_regression/$dataname/"PE_${pe}"
            python sdf_regression.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --data_path $data_path \
                --save_vis
        done
    done
done


