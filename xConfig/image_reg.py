import argparse
from xConfig.common import get_opts_common

def get_rgb_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    # parser.set_defaults(kan_hidden_layers=5)
    # parser.set_defaults(kan_hidden_features=64)
    # parser.set_defaults(input_grid_size=8)
    # parser.set_defaults(hidden_grid_size=8)
    # parser.set_defaults(output_grid_size=8)

    parser.set_defaults(batch_size=8192)

    parser.set_defaults(gaussian_a=0.1)

    parser.set_defaults(ffn_scale=100)
    parser.set_defaults(mapping_input=32)
    
    parser.set_defaults(img_wh=[512, 512])
    parser.set_defaults(save_dir='logs/image_regression')

    parser.add_argument('--data_path', type=str, default='data/image_regression/00.jpg',
                        help='path to the image to reconstruct')
    
    return parser.parse_args()