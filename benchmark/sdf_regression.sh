#!/bin/bash
export CUDA_VISIBLE_DEVICES=1

dataseq=('lucy' 'armadillo' 'statuette' 'dragon')
# dataseq=('dragon')


# pes=(NeRF RFF None)
pes=(None)

activations=(
    scaled-sine
)

for dataname in "${dataseq[@]}"
do
    data_path=data/sdf_regression/preprocessed/$dataname.npy
    for nonlin in "${activations[@]}"
    do
        save_dir=logs/benchmark/sdf_regression/$dataname
        for pe in "${pes[@]}"
        do
            python sdf_regression.py --arch mlp \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --exp_name "${nonlin}_${pe}" \
                --data_path $data_path
        done
    done
done

