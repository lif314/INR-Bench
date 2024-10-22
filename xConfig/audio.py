import argparse
from xConfig.common import get_opts_common

def get_audio_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=1)
    parser.set_defaults(out_features=1)
    parser.set_defaults(batch_size=16384)
    parser.set_defaults(lr=1e-4) # Why 4e-4 not work for sine?

    # parser.set_defaults(kan_hidden_layers=3)
    # parser.set_defaults(kan_hidden_features=64)
    # parser.set_defaults(input_grid_size=1024)
    # parser.set_defaults(hidden_grid_size=5)
    # parser.set_defaults(output_grid_size=3)
    parser.set_defaults(save_dir='logs/audio_regression')

    # Sine
    parser.set_defaults(sine_w0=3000.)
    parser.set_defaults(sine_w=30.)
    # gaussian
    parser.set_defaults(gaussian_a=0.1)
    parser.set_defaults(gaussian_b=1.)
    # quadratic
    parser.set_defaults(quadratic_a=16.)
    # Gabor
    parser.set_defaults(gabor_a=1.)
    parser.set_defaults(gabor_b=1.)

    # RFF encoding
    parser.set_defaults(ffn_scale=1000)
    parser.set_defaults(mapping_input=32)

    parser.add_argument('--data_path', type=str, default='data/audio_regression/siren_bach.wav',
                        help='path to the image to reconstruct')
    parser.add_argument('--error_threld', type=float, default=0.5)
   
    return parser.parse_args()