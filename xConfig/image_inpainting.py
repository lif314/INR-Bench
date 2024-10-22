import argparse
from xConfig.common import get_opts_common

def get_inpainting_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    # parser.set_defaults(input_grid_size=64)
    # parser.set_defaults(hidden_grid_size=16)
    # parser.set_defaults(output_grid_size=8)
    parser.set_defaults(batch_size=8192)

    # Gaussian
    parser.set_defaults(gaussian_a=0.1)
    parser.set_defaults(gaussian_b=3.)
    parser.set_defaults(quadratic_a=1.)
    parser.set_defaults(gabor_a=1.)
    parser.set_defaults(gabor_b=1.)

    # RFF encoding
    parser.set_defaults(ffn_scale=10)
    parser.set_defaults(mapping_input=32)

    parser.set_defaults(img_wh=[582, 572])
    parser.set_defaults(num_epochs=2000)
    parser.add_argument('--sampling_ratio', type=float, default=0.2,
                        help='The percentage of pixels used for training')
    parser.set_defaults(save_dir='logs/image_inpainting')
    # celtic_spiral_knot
    parser.add_argument('--data_path', type=str, default='data/image_inpainting/00.jpg',
                        help='path to the image to inpaint')
   
    return parser.parse_args()