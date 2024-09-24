import argparse
from xOpt.common import get_opts_common


def get_denoising_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    parser.set_defaults(input_grid_size=3)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=16)
    
    # siren
    parser.set_defaults(first_omega_0=10.) # Change it from 5 to 20 according to the noise level; higher noise -> lower omega values)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)

    parser.set_defaults(img_wh=[510, 288]) # [2040, 1152] / 4, DIV2K Dataset
    parser.set_defaults(batch_size=8192*2)
    parser.set_defaults(save_dir='logs/image_denoising')
    parser.add_argument('--image_path', type=str, default='data/denoising/0055.png',
                        help='path to the image to reconstruct')
   
    return parser.parse_args()