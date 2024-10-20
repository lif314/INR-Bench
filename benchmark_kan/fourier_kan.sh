#!/bin/bash
export CUDA_VISIBLE_DEVICES=1

# tasks=('sdf_regression' 'image_regression' 'ct_reconstruction')

tasks=('ct_reconstruction')

# SDF
# 266 K iou=0.978
# kan_hidden_layers=2
# kan_hidden_features=128
# input_grid_size=4
# hidden_grid_size=4
# output_grid_size=4

# 264 K iou=0.969
# kan_hidden_layers=4
# kan_hidden_features=128
# input_grid_size=2
# hidden_grid_size=2
# output_grid_size=2


# Image Regression
# 168K 33.20
# kan_hidden_layers=4
# kan_hidden_features=64
# input_grid_size=3
# hidden_grid_size=5
# output_grid_size=8

# 255K 24.00
# kan_hidden_layers=3
# kan_hidden_features=64
# input_grid_size=512
# hidden_grid_size=5
# output_grid_size=3

# 266K 36.00
# kan_hidden_layers=4
# kan_hidden_features=64
# input_grid_size=3
# hidden_grid_size=8
# output_grid_size=8

# 266K 36.70
# kan_hidden_layers=4
# kan_hidden_features=64
# input_grid_size=1
# hidden_grid_size=8
# output_grid_size=8

# 266K 
kan_hidden_layers=4
kan_hidden_features=64
input_grid_size=2
hidden_grid_size=8
output_grid_size=8

# 269K 19.70
# kan_hidden_layers=4
# kan_hidden_features=64
# input_grid_size=3
# hidden_grid_size=8
# output_grid_size=16

# pes=(NeRF RFF None)
pes=(None)

for task in "${tasks[@]}"
do
    save_dir=logs/benchmark_tasks/$task
    for pe in "${pes[@]}"
    do
        python $task.py --arch kan \
            --act fourier \
            --pe $pe \
            --save_dir $save_dir \
            --exp_name "fourier_${pe}" \
            --kan_hidden_layers $kan_hidden_layers \
            --kan_hidden_features $kan_hidden_features \
            --input_grid_size $input_grid_size \
            --hidden_grid_size $hidden_grid_size \
            --output_grid_size $output_grid_size
    done
done