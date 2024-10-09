#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

dataseq=('00' '01' '02' '03' '04' '05' '06' '07' '08' '09')

pes=(NeRF RFF None)

activations=(
    relu
)

for dataname in "${dataseq[@]}"
do
    data_path=data/image_regression/$dataname.jpg
    for nonlin in "${activations[@]}"
    do
        save_dir=logs/benchmark/image_regression/$dataname
        for pe in "${pes[@]}"
        do
            python image_regression.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --exp_name "${nonlin}_${pe}" \
                --batch_size 8192 \
                --data_path $data_path
        done
    done
done
