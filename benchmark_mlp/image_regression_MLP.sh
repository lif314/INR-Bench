#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# dataseq=('00' '01' '02' '03' '04' '05' '06' '07' '08' '09')
dataseq=('00')

# pes=(NeRF RFF None)
pes=(None NeRF RFF)

mlp_activations=(
    'scaled-sine'
    'relu'
    'sine'
    'sigmoid'
    'tanh'
    'selu'
    'gelu'
    'elu'
    'prelu'
    'silu'
    'softplus'
    'swish'
    'msoftplus'
    'sinc'
    'gaussian'
    'quadratic'
    'multi-quadratic'
    'laplacian'
    'super-gaussian'
    'expsin'
    'gabor-wavelet'
    'softexp'
    'blu'
    'aplu'
    'pelu'
    'rrelu'
    'hardtanh'
    'relu6'
    'hardsigmoid'
    'hardswish'
    'celu'
    'hardshrink'
    'leakyrelu'
    'logsigmoid'
    'softshrink'
    'softsign'
    'tanhshrink'
    'smoothedrelu'
)

for dataname in "${dataseq[@]}"
do
    data_path=data/image_regression/$dataname.jpg
    for nonlin in "${mlp_activations[@]}"
    do
        for pe in "${pes[@]}"
        do
            save_dir=logs/benchmark/image_regression_mlp/$dataname/$pe

            python image_regression.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --exp_name $nonlin \
                --batch_size 8192 \
                --data_path $data_path \
                --save_vis
        done
    done
done

