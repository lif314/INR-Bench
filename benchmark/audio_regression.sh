#!/bin/bash
export CUDA_VISIBLE_DEVICES=1

dataseq=(
    'siren_bach'          # 7s
    'siren_counting'      # 7s
    'vctk_p335_023_mic1'  # 14s
    'gtzan_blues00000'    # 30s
)

pes=(NeRF RFF None)

activations=(
    relu
)

for dataname in "${dataseq[@]}"
do
    data_path=data/audio_regression/$dataname.wav
    for nonlin in "${activations[@]}"
    do
        save_dir=logs/benchmark/audio_regression/$dataname
        for pe in "${pes[@]}"
        do
            python audio_regression.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --exp_name "${nonlin}_${pe}" \
                --batch_size 16384 \
                --data_path $data_path
        done
    done
done
