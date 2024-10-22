import argparse
from xConfig.common import get_opts_common


def get_gray_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=1)
    parser.set_defaults(batch_size=8192)

    # RFF Encoding
    parser.set_defaults(ffn_scale=10)
    parser.set_defaults(mapping_input=32)

    parser.set_defaults(save_dir='logs/poisson_gray')
    parser.add_argument('--data_path', type=str, default='data/possion_reconstruction/01.png',
                        help='path to the image to reconstruct')
    return parser.parse_args()


def get_grad_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=1)
    # parser.set_defaults(input_grid_size=8)
    # parser.set_defaults(hidden_grid_size=5)
    # parser.set_defaults(output_grid_size=3)
    parser.set_defaults(batch_size=8192)

    # RFF Encoding
    parser.set_defaults(ffn_scale=10)
    parser.set_defaults(mapping_input=32)

    parser.set_defaults(save_dir='logs/poisson_gradient')
    parser.add_argument('--data_path', type=str, default='data/possion_reconstruction/01.png',
                        help='path to the image to reconstruct')
    return parser.parse_args()

def get_laplace_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=1)
    # parser.set_defaults(batch_size=16384) # 65536=256*256
    parser.set_defaults(batch_size=8192)

    # RFF Encoding
    parser.set_defaults(ffn_scale=10)
    parser.set_defaults(mapping_input=32)

    parser.set_defaults(save_dir='logs/poisson_laplace')
    parser.add_argument('--data_path', type=str, default='data/possion_reconstruction/01.png',
                        help='path to the image to reconstruct')
    return parser.parse_args()