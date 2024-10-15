import argparse
from xConfig.common import get_opts_common

def get_inpainting_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    parser.set_defaults(input_grid_size=64)
    parser.set_defaults(hidden_grid_size=16)
    parser.set_defaults(output_grid_size=8)

    # siren
    parser.set_defaults(first_omega_0=30.)
    parser.set_defaults(omega_0=1.)
    parser.set_defaults(outermost_linear=True)
    # parser.set_defaults(hidden_layers=4)
    # parser.set_defaults(hidden_features=256)

    parser.set_defaults(img_wh=[582, 572])
    parser.set_defaults(num_epochs=2000)
    parser.add_argument('--sampling_ratio', type=float, default=0.2,
                        help='The percentage of pixels used for training')
    parser.set_defaults(save_dir='logs/image_inpainting')
    # celtic_spiral_knot
    parser.add_argument('--image_path', type=str, default='data/image_inpainting/01.jpg',
                        help='path to the image to inpaint')
   
    return parser.parse_args()