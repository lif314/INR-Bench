#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# dataseq=('01' '02' '03' '04' '05' '06' '07' '08' '09' '10' '11' '12')
dataseq=('04')

# pes=(None NeRF RFF)
pes=(None)

activations=(
    sine
)

# for dataname in "${dataseq[@]}"
# do
#     data_path=data/possion_reconstruction/$dataname.png
#     for nonlin in "${activations[@]}"
#     do
#         save_dir=logs/benchmark/possion_reconstruction/gradient/$dataname
#         for pe in "${pes[@]}"
#         do
#             python poisson_gradient.py --arch mlp \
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
    sine
    fourier
)

for dataname in "${dataseq[@]}"
do
    data_path=data/possion_reconstruction/$dataname.png
    for nonlin in "${basis_activations[@]}"
    do
        save_dir=logs/benchmark/possion_reconstruction/gradient/$dataname
        for pe in "${pes[@]}"
        do
            python poisson_gradient.py --arch kan \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --exp_name "${nonlin}_${pe}" \
                --batch_size 8192 \
                # --input_grid_size 1024 \
                --data_path $data_path
        done
    done
done
