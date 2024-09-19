cd ..

export CUDA_VISIBLE_DEVICES=0

# 264K
python train_ct_recon.py --arch siren --exp_name siren

# 273 K
python train_ct_recon.py --arch relu --use_pe --exp_name pe_relu

# 264K
python train_ct_recon.py --arch gaussian --exp_name gaussian

# 271K
python train_ct_recon.py --arch gabor --exp_name gabor

# 263K
python train_ct_recon.py --arch ff --exp_name ffn

# 269K
# python train_ct_recon.py --arch bacon --exp_name bacon # No eval


# # 168K
# python train_sr.py --arch kan --kan_basis fourier --exp_name fourier_358


# # 169K
# python train_sr.py --arch kan --kan_basis fourier \
#     --input_grid_size 16 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name fourier_16_53

# # 181K
# python train_sr.py --arch kan --kan_basis fourier \
#     --input_grid_size 64 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name fourier_64_53

# # 230K
# python train_sr.py --arch kan --kan_basis fourier \
#     --input_grid_size 256 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name fourier_256_53

