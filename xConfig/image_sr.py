import argparse
from xConfig.common import get_opts_common

# Image Super Resolution
def get_sr_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    parser.set_defaults(lr=1e-4)

    parser.set_defaults(input_grid_size=3)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=8)
    # siren
    parser.set_defaults(first_omega_0=30.)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)
   
    parser.set_defaults(check_val_every_n_epoch=100)
    parser.set_defaults(save_dir='logs/image_super_resolution')
    parser.add_argument('--eval_train_every_epoch', type=int, default=100, # 100
                        help='')
    parser.add_argument('--upscale_factor', type=int, default=4,
                        help='Upscale factor for super-resolution (e.g., 4x larger output)')
    parser.add_argument('--image_path', type=str, default='data/sr/0882.png',
                        help='path to the image to reconstruct')
   
    return parser.parse_args()