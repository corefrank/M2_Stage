import torch
import torch.nn as nn
from einops import rearrange

class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        """
        1D Fourier layer. It does FFT, linear transform, and inverse FFT.
        """
        self.out_channels, self.modes = out_channels, modes
        
        self.scale = (1 / (in_channels * out_channels)) # normalization of the weights by in_chan * out_chan, helps to avoid the explosion of the weights during training.
        #self.weights1 = nn.Parameter(self.scale * torch.rand(self.in_channels, self.out_channels, self.modes, dtype=torch.cfloat)) # TODO: Is this inizialization optimal? probably not at all! probably yes, it initialize as the input!
        self.weights1_real = nn.Parameter(self.scale * torch.randn(in_channels, out_channels, modes))
        self.weights1_imag = nn.Parameter(self.scale * torch.randn(in_channels, out_channels, modes))
        #self.weights1 = nn.Parameter(torch.complex(self.weights1_real, self.weights1_imag))

    # Complex multiplication
    def compl_mul1d(self, input, real, imag):
        """
        Performs element-wise complex multiplication between input and weights.
        """
        # (batch, in_channel, x ), (in_channel, out_channel, x) -> (batch, out_channel, x)
        #print(f"[DEBUG] input shape: {input.shape}, weights shape: {real.shape}, {imag.shape}")
        weights = torch.complex(real, imag)
        #assert input.dim() == 3 and weights.dim() == 3, f"Unexpected shapes: input {input.shape}, weights {weights.shape}"
        return torch.einsum("bix,iox->box", input, weights)
    
    def forward(self, x):
        batchsize = x.shape[0]
        # x.shape == [batch_size, in_channels, number of grid points]

        # Compute Fourier coefficients
        x_ft = torch.fft.rfft(x)

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-1) // 2 + 1, device=x.device, dtype=torch.cfloat)
        out_ft[:, :, :self.modes] = self.compl_mul1d(x_ft[:, :, :self.modes], self.weights1_real, self.weights1_imag)

        # Return to physical space
        x = torch.fft.irfft(out_ft, n=x.size(-1))
        return x

class FNO1d(nn.Module):
    def __init__(self, device, modes, width, in_channels):
        super().__init__()
        """
        The overall network. It contains 4 layers of the Fourier layer.
        1. Lift the input to the desire channel dimension by self.fc0 .
        2. 4 layers of the integral operators u' = (W + K)(u).
            W defined by self.w; K defined by self.conv .
        3. Project from the channel space to the output space by self.fc1 and self.fc2 .

        input: the solution of the initial condition and location (a(x), x)
        input shape: (batchsize, x=s, c=2)
        output: the solution of a later timestep
        output shape: (batchsize, x=s, c=1)
        """

        self.padding = 1 # Pad the domain if input is non-periodic
        self.linear_p = nn.Linear(in_channels, width) # input channel is 2: (u0(x), x) --> GRID IS INCLUDED! 
        
        self.spect1 = SpectralConv1d(width, width, modes)
        self.spect2 = SpectralConv1d(width, width, modes)
        self.spect3 = SpectralConv1d(width, width, modes)

        self.lin0 = nn.Conv1d(width, width, 1) # the kernel size is 1 meaning that this is a pointwise linear transformation and we use conv because we want this linear transformation to be the same at every mesh point. It performs (Wf)(x) = W(f(x)).
        self.lin1 = nn.Conv1d(width, width, 1)
        self.lin2 = nn.Conv1d(width, width, 1)

        self.linear_q = nn.Linear(width, 32)
        self.output_layer = nn.Linear(32, 1)

        self.activation = torch.nn.Tanh()

        self.to(device)

    def fourier_layer(self, x, spectral_layer, conv_layer):
        return self.activation(spectral_layer(x) + conv_layer(x))
    
    def linear_layer(self, x, linear_transformation):
        return self.activation(linear_transformation(x))
    
    def forward(self, x, return_features=False):
        # grid = self.get_grid(x.shape, x.device)
        # x = torch.cat((x, grid), dim=-1)

        ####################################
        #     Added for Burgers_nu0.001    #
        x = rearrange(x, 'B C N -> B N C')
        ####################################

        x = self.linear_p(x) # lifting
        x = x.permute(0, 2, 1) # [batch, x, width] --> [batch, width, x] for convolutions

        # x = F.pad(x, [0, self.padding])  # pad the domain if input is non-periodic

        x = self.fourier_layer(x, self.spect1, self.lin0)
        x = self.fourier_layer(x, self.spect2, self.lin1)
        x = self.fourier_layer(x, self.spect2, self.lin2)

        if return_features:
            return x # shape: [B, C, H, W] 

        # x = x[..., :-self.padding]  # pad the domain if input is non-periodic
        x = x.permute(0, 2, 1)

        x = self.linear_layer(x, self.linear_q) # projection
        x = self.output_layer(x)
        return x.squeeze(-1) # squeeze added to macth the target of burgers_nu0.001
 