#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

task='image_regression'

# 266K 35.70
kan_num_layers=6
kan_layer_width=64
input_grid_size=3
hidden_grid_size=8
output_grid_size=8

# pes=(None NeRF RFF)
pes=(None)

for pe in "${pes[@]}"
do
    save_dir=logs/benchmark_kan/$task/"PE_${pe}"
    python $task.py --arch kan \
        --act fourier \
        --pe $pe \
        --save_dir $save_dir \
        --kan_num_layers $kan_num_layers \
        --kan_layer_width $kan_layer_width \
        --input_grid_size $input_grid_size \
        --hidden_grid_size $hidden_grid_size \
        --output_grid_size $output_grid_size \
        --save_vis
done
