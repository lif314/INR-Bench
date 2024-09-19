cd ..

export CUDA_VISIBLE_DEVICES=0

# 198K
# python train_occupancy.py --arch siren --exp_name siren

# 273 K
# python train_occupancy.py --arch relu --use_pe --exp_name pe_relu

# 264K
python train_occupancy.py --arch gaussian --exp_name gaussian --batch_size 8192

# 271K
# python train_occupancy.py --arch gabor --exp_name gabor

# 263K
# python train_occupancy.py --arch ff --exp_name ffn

# 269K
# python train_occupancy.py --arch bacon --exp_name bacon

# 175 K
python train_occupancy.py --arch kan --kan_basis fourier \
    --input_grid_size 7 \
    --hidden_grid_size 7 \
    --output_grid_size 7 \
    --batch_size 8192 \
    --exp_name fourier_777

# 150K
python train_occupancy.py --arch kan --kan_basis fourier \
    --input_grid_size 7 \
    --hidden_grid_size 3 \
    --output_grid_size 3 \
    --batch_size 8192 \
    --exp_name fourier_733

# 150K
python train_occupancy.py --arch kan --kan_basis fourier \
    --input_grid_size 3 \
    --hidden_grid_size 3 \
    --output_grid_size 7 \
    --batch_size 8192 \
    --exp_name fourier_337

python train_occupancy.py --arch kan --kan_basis fourier \
    --input_grid_size 1 \
    --hidden_grid_size 3 \
    --output_grid_size 5 \
    --batch_size 8192 \
    --exp_name fourier_135

# 76 K
python train_occupancy.py --arch kan --kan_basis fourier \
    --input_grid_size 5 \
    --hidden_grid_size 3 \
    --output_grid_size 1 \
    --batch_size 8192 \
    --exp_name fourier_531

# 126 K
# python train_occupancy.py --arch kan --kan_basis fourier \
#     --input_grid_size 7 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --batch_size 8192 \
#     --exp_name fourier_753


# 125 K
python train_occupancy.py --arch kan --kan_basis fourier \
    --input_grid_size 3 \
    --hidden_grid_size 5 \
    --output_grid_size 7 \
    --batch_size 8192 \
    --exp_name fourier_357


# 264K
python train_occupancy.py --arch relu --exp_name relu --batch_size 8192