import argparse
from xOpt.common import get_opts_common

def get_rgb_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    parser.set_defaults(input_grid_size=3)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=8)
    parser.set_defaults(img_wh=[512, 512])
    parser.set_defaults(save_dir='logs/image_regression')
    # siren
    parser.set_defaults(first_omega_0=30.)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)
   

    ###### Positional Encoding
    # FFN
    parser.add_argument('--ffn_scale', type=float, default=100.)
    parser.add_argument('--mapping_input', type=int, default=32)
    
    # NeRF
    parser.add_argument('--num_frequencies', type=int, default=4)
    # parser.add_argument('--disable_use_nyquist', action='store_false', help='')

    # SIREN
    parser.add_argument('--hidden_omega_0', type=float, default=30.,
                        help='omega in siren')

    parser.add_argument('--image_path', type=str, default='data/uv_reg/fox.jpg',
                        help='path to the image to reconstruct')
    
    return parser.parse_args()