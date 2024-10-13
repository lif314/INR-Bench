#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

dataseq=('0090' '0196')

# pes=(NeRF RFF None)
pes=(None)

activations=(
    relu
)

# MLP
for dataname in "${dataseq[@]}"
do
    data_path=data/image_denoising/$dataname.png
    for nonlin in "${activations[@]}"
    do
        save_dir=logs/benchmark/image_denoising/$dataname
        for pe in "${pes[@]}"
        do
            python image_denoising.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --exp_name "${nonlin}_${pe}" \
                --batch_size 16384 \
                --data_path $data_path
        done
    done
done

# KAN
