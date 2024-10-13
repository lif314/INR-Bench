import torch.nn as nn
from xPE import PosEncoding
from xModel.xMLP.mlps import CoordinateMLP
from xModel.xKAN.kans import CoordinateKAN

class INR(nn.Module):
    def __init__(self, hparams):
        super().__init__()

        # Positional Encoding
        if hparams.pe == "None":
            pos_encode_configs = {'type': None}
        elif hparams.pe == "NeRF":
            pos_encode_configs = {'type':'frequency',
                                  'use_nyquist': True,
                                  'mapping_input': hparams.batch_size,
                                  'num_frequencies': hparams.num_frequencies}
        elif hparams.pe == "RFF":
            pos_encode_configs = {'type':'gaussian',
                                  'scale_B': hparams.ffn_scale,
                                  'mapping_input': hparams.mapping_input}

        in_features = hparams.in_features
        self.pos_encode = pos_encode_configs['type']
        if self.pos_encode in PosEncoding().encoding_dict.keys():
            self.positional_encoding = PosEncoding(self.pos_encode).run(in_features=hparams.in_features, pos_encode_configs=pos_encode_configs)
            in_features = self.positional_encoding.out_dim
        elif self.pos_encode == None:
            self.pos_encode = False
        else:
            assert "Invalid pos_encode. Choose from: [frequency, gaussian]"

        if self.pos_encode:
            print("PE Dim: ", self.positional_encoding.out_dim)

        # Model
        if hparams.arch == "mlp":
            kwargs = {'a': hparams.a, 'b': hparams.b, 'sine_w0': hparams.sine_w0}

            if hparams.act == "mfn":
                pass
            elif hparams.act == "bacon":
                pass
            else:
                self.net = CoordinateMLP(in_features=in_features,
                            out_features=hparams.out_features,
                            hidden_layers=hparams.mlp_hidden_layers,
                            hidden_features=hparams.mlp_hidden_features,
                            act=hparams.act,
                            act_trainable=hparams.act_trainable,
                            outermost_linear=True,
                            norm_type=hparams.norm,
                            **kwargs
                        )
        elif hparams.arch == 'kan':
            self.net = CoordinateKAN(in_features=in_features,
                        hidden_features=hparams.kan_hidden_features,
                        hidden_layers=hparams.kan_hidden_layers,
                        out_features=hparams.out_features,
                        input_grid_size=hparams.input_grid_size,
                        hidden_grid_size=hparams.hidden_grid_size,
                        output_grid_size=hparams.output_grid_size,
                        basis=hparams.act,
                        norm_type=hparams.norm,
                        outermost_linear=False,
                    )
            
            

    def forward(self, x):
        """
        x: [B, N]
        """
        # Enables us to compute gradients w.r.t. coordinates
        coords_org = x.clone().detach().requires_grad_(True)
        coords = coords_org
        
        output = None
        if x.dim() == 3:
            coords = coords.squeeze(0)
            if self.pos_encode:
                coords = self.positional_encoding(coords)
            output = self.net(coords).unsqueeze(0)
        else:
            if self.pos_encode:
                coords = self.positional_encoding(coords)
            output = self.net(coords)
        
        return {'model_in': coords_org, 'model_out':  output}
    