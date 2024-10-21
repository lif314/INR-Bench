import argparse
from xConfig.common import get_opts_common

# Image Super Resolution
def get_sr_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)

    # parser.set_defaults(input_grid_size=3)
    # parser.set_defaults(hidden_grid_size=5)
    # parser.set_defaults(output_grid_size=8)
    
    # Gaussian
    parser.set_defaults(gaussian_a=0.1)
    parser.set_defaults(gaussian_b=3.)
    parser.set_defaults(quadratic_a=1.)
    parser.set_defaults(gabor_a=1.)
    parser.set_defaults(gabor_b=1.)

    # RFF Encoding
    parser.set_defaults(ffn_scale=10)
    parser.set_defaults(mapping_input=32)
   
    parser.set_defaults(save_dir='logs/image_super_resolution')
    parser.add_argument('--eval_train_every_epoch', type=int, default=20, # 100
                        help='')
    parser.add_argument('--upscale_factor', type=int, default=4,
                        help='Upscale factor for super-resolution (e.g., 4x larger output)')
    parser.add_argument('--data_path', type=str, default='data/image_super_resolution/00.png',
                        help='path to the image to reconstruct')
   
    return parser.parse_args()