#!/bin/bash
export CUDA_VISIBLE_DEVICES=1

task='ct_reconstruction'

# 265K 
kan_num_layers=6
kan_layer_width=64
input_grid_size=4
hidden_grid_size=4
output_grid_size=4

# pes=(None NeRF RFF)
pes=(None)

for pe in "${pes[@]}"
do
    save_dir=logs/benchmark_kan/$task/"PE_${pe}"
    python $task.py --arch kan \
        --act  myGaussian \
        --pe $pe \
        --save_dir $save_dir \
        --kan_num_layers $kan_num_layers \
        --kan_layer_width $kan_layer_width \
        --input_grid_size $input_grid_size \
        --hidden_grid_size $hidden_grid_size \
        --output_grid_size $output_grid_size \
        --save_vis
done