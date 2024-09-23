from torch import nn
from xPE.frequency_encoding import FrequencyEncoding
from xPE.gaussian_encoding import GaussianEncoding

class PosEncoding(nn.Module):
    def __init__(self, encoding=None):
        self.encoding_dict = {'frequency': FrequencyEncoding,
                              'gaussian': GaussianEncoding
                             }
        if encoding != None:
            self.encoding = self.encoding_dict[encoding]
        
    def run(self, *args, **kwargs):
        return self.encoding(*args, **kwargs)