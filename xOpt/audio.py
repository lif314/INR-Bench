import argparse
from xOpt.common import get_opts_common

def get_audio_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=1)
    parser.set_defaults(out_features=1)
    parser.set_defaults(first_omega_0=3000.)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)
    parser.set_defaults(input_grid_size=512)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=3)
    parser.set_defaults(save_dir='logs/audio_regression')

    # siren
    parser.set_defaults(first_omega_0=3000.)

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

    parser.add_argument('--wav_path', type=str, default='data/audio/gt_bach.wav',
                        help='path to the image to reconstruct')
   
    return parser.parse_args()