#!/bin/bash
export CUDA_VISIBLE_DEVICES=1

task='audio_regression'

# 254K 31.60
kan_num_layers=4
kan_layer_width=128
input_grid_size=512
hidden_grid_size=8
output_grid_size=4

# pes=(None NeRF RFF)
pes=(None)

for pe in "${pes[@]}"
do
    save_dir=logs/benchmark_kan/$task/"PE_${pe}"
    python $task.py --arch kan \
        --act rbf \
        --pe $pe \
        --save_dir $save_dir \
        --kan_num_layers $kan_num_layers \
        --kan_layer_width $kan_layer_width \
        --input_grid_size $input_grid_size \
        --hidden_grid_size $hidden_grid_size \
        --output_grid_size $output_grid_size \
        --save_vis
done