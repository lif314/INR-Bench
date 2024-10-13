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

pes=(None RFF NeRF)

activations=(
    sine
)

for dataname in "${dataseq[@]}"
do
    # data_path=data/ct_reconstruction/LIDC-IDRI-slices/LIDC-IDRI-0001/nodule-0/images/slice-0.png
    data_path=data/ct_reconstruction/img_377.png
    # data_path=data/ct_reconstruction/$dataname.tif
    for nonlin in "${activations[@]}"
    do
        save_dir=logs/benchmark/ct_reconstruction/$dataname
        for pe in "${pes[@]}"
        do
            python ct_reconstruction.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --exp_name "${nonlin}_${pe}" \
                --batch_size 1 \
                --data_path $data_path
        done
    done
done
