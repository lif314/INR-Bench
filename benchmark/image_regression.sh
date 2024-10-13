#!/bin/bash
export CUDA_VISIBLE_DEVICES=1

# dataseq=('00' '01' '02' '03' '04' '05' '06' '07' '08' '09')
dataseq=('00')

# pes=(NeRF RFF None)
pes=(None)

activations=(
    relu
)

# for dataname in "${dataseq[@]}"
# do
#     data_path=data/image_regression/$dataname.jpg
#     for nonlin in "${activations[@]}"
#     do
#         save_dir=logs/benchmark/image_regression/$dataname
#         for pe in "${pes[@]}"
#         do
#             python image_regression.py --arch mlp \
#                 --act $nonlin \
#                 --pe $pe \
#                 --save_dir $save_dir \
#                 --exp_name "${nonlin}_${pe}" \
#                 --batch_size 8192 \
#                 --data_path $data_path
#         done
#     done
# done

basis_activations=(
    rbf
    fourier
    sine
)

for dataname in "${dataseq[@]}"
do
    data_path=data/image_regression/$dataname.jpg
    for nonlin in "${basis_activations[@]}"
    do
        save_dir=logs/benchmark/image_regression_test/$dataname
        for pe in "${pes[@]}"
        do
            python image_regression.py --arch kan \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --exp_name "${nonlin}_layer_norm_${pe}" \
                --batch_size 8192 \
                --data_path $data_path
                # --input_grid_size 1024 \
                
        done
    done
done
