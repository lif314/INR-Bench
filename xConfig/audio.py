import argparse
from xConfig.common import get_opts_common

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

    parser.add_argument('--data_path', type=str, default='data/audio_regression/siren_bach.wav',
                        help='path to the image to reconstruct')
    parser.add_argument('--error_threld', type=float, default=0.5)
   
    return parser.parse_args()