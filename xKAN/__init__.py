def get_kan_model(kan_basis_type='bspline'):
    if kan_basis_type == 'mlp':
        from xKAN.nerfacto_mlp import Nefacto_MLP
        return Nefacto_MLP
    if kan_basis_type == 'bspline':
        from xKAN.bspine_kan import BSpline_KAN
        return BSpline_KAN
    elif kan_basis_type == 'grbf':
        from xKAN.grbf_kan import GRBF_KAN
        return GRBF_KAN
    elif kan_basis_type == 'rbf':
        from xKAN.rbf_kan import RBF_KAN
        return RBF_KAN
    elif kan_basis_type == 'fourier':
        from xKAN.fourier_kan import Fourier_KAN
        return Fourier_KAN
    elif kan_basis_type == 'fcn':
        from xKAN.fcn_kan import FCN_KAN
        return FCN_KAN
    elif kan_basis_type == 'fcn_inter':
        from xKAN.fcn_kan import FCN_InterpoKAN
        return FCN_InterpoKAN
    elif kan_basis_type == 'chebyshev':
        from xKAN.chebyshev_kan import Chebyshev_KAN
        return Chebyshev_KAN
    elif kan_basis_type == 'jacobi':
        from xKAN.jacobi_kan import Jacobi_KAN
        return Jacobi_KAN
    elif kan_basis_type == 'bessel':
        from xKAN.bessel_kan import Bessel_KAN
        return Bessel_KAN
    elif kan_basis_type == 'chebyshev2':
        from xKAN.chebyshev2_kan import Chebyshev2_KAN
        return Chebyshev2_KAN
    elif kan_basis_type == 'finonacci':
        from xKAN.fibonacci_kan import Fibonacci_KAN
        return Fibonacci_KAN
    elif kan_basis_type == 'hermite':
        from xKAN.hermite_kan import Hermite_KAN
        return Hermite_KAN
    elif kan_basis_type == 'legendre':
        from xKAN.legendre_kan import Legendre_kan
        return Legendre_kan
    elif kan_basis_type == 'gegenbauer':
        from xKAN.gegenbauer_kan import Gegenbauer_KAN
        return Gegenbauer_KAN
    elif kan_basis_type == 'lucas':
        from xKAN.lucas_kan import Lucas_KAN
        return Lucas_KAN
    elif kan_basis_type == 'laguerre':
        from xKAN.laguerre_kan import Laguerre_KAN
        return Laguerre_KAN
    elif kan_basis_type == 'mexican_hat':
        from xKAN.wav_kan import Mexican_Hat_KAN
        return Mexican_Hat_KAN
    elif kan_basis_type == 'morlet':
        from xKAN.wav_kan import Morlet_KAN
        return Morlet_KAN
    elif kan_basis_type == 'dog':
        from xKAN.wav_kan import Dog_KAN
        return Dog_KAN
    elif kan_basis_type == 'meyer':
        from xKAN.wav_kan import Meyer_KAN
        return Meyer_KAN
    elif kan_basis_type == 'shannon':
        from xKAN.wav_kan import Shannon_KAN
        return Shannon_KAN
    elif kan_basis_type == 'bump':
        from xKAN.wav_kan import Bump_KAN
        return Bump_KAN
    else:
        print("Not Implemented!!!")

def get_kan_layer(kan_basis_type='bspline'):
    if kan_basis_type == 'bspline':
        from xKAN.bspine_kan import SplineKANLayer
        return SplineKANLayer
    elif kan_basis_type == 'grbf':
        from xKAN.grbf_kan import GRBFKANLayer
        return GRBFKANLayer
    elif kan_basis_type == 'rbf':
        from xKAN.rbf_kan import RBFKANLayer
        return RBFKANLayer
    elif kan_basis_type == 'fourier':
        from xKAN.fourier_kan import FourierKANLayer
        return FourierKANLayer
    elif kan_basis_type == 'taylor':
        from xKAN.taylor_kan import TaylorLayer
        return TaylorLayer
    elif kan_basis_type == 'fcn':
        from xKAN.fcn_kan import FCNKANLayer
        return FCNKANLayer
    elif kan_basis_type == 'fcn_interpo':
        from xKAN.fcn_kan import FCNKANInterpoLayer
        return FCNKANInterpoLayer
    elif kan_basis_type == 'chebyshev':
        from xKAN.chebyshev_kan import ChebyKANLayer
        return ChebyKANLayer
    elif kan_basis_type == 'jacobi':
        from xKAN.jacobi_kan import JacobiKANLayer
        return JacobiKANLayer
    elif kan_basis_type == 'bessel':
        from xKAN.bessel_kan import BesselKANLayer
        return BesselKANLayer
    elif kan_basis_type == 'chebyshev2':
        from xKAN.chebyshev2_kan import Cheby2KANLayer
        return Cheby2KANLayer
    elif kan_basis_type == 'finonacci':
        from xKAN.fibonacci_kan import FibonacciKANLayer
        return FibonacciKANLayer
    elif kan_basis_type == 'hermite':
        from xKAN.hermite_kan import HermiteKANLayer
        return HermiteKANLayer
    elif kan_basis_type == 'legendre':
        from xKAN.legendre_kan import LegendreKANLayer
        return LegendreKANLayer
    elif kan_basis_type == 'gegenbauer':
        from xKAN.gegenbauer_kan import GegenbauerKANLayer
        return GegenbauerKANLayer
    elif kan_basis_type == 'lucas':
        from xKAN.lucas_kan import LucasKANLayer
        return LucasKANLayer
    elif kan_basis_type == 'laguerre':
        from xKAN.laguerre_kan import LaguerreKANLayer
        return LaguerreKANLayer
    # TODO add wavelet kans
    elif kan_basis_type == 'mexican_hat':
        from xKAN.wav_kan import MexicanHatKANLayer
        return MexicanHatKANLayer
    elif kan_basis_type == 'morlet':
        from xKAN.wav_kan import MorletKANLayer
        return MorletKANLayer
    elif kan_basis_type == 'dog':
        from xKAN.wav_kan import DoGKANLayer
        return DoGKANLayer
    elif kan_basis_type == 'meyer':
        from xKAN.wav_kan import MeyerKANLayer
        return MeyerKANLayer
    elif kan_basis_type == 'shannon':
        from xKAN.wav_kan import ShannonKANLayer
        return ShannonKANLayer
    elif kan_basis_type == 'bump':
        from xKAN.wav_kan import BumpKANLayer
        return BumpKANLayer
    else:
        print("Not Implemented!!!")