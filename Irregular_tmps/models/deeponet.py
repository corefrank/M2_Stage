import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DeepONet(nn.Module):
    """
    Deep Operator Network (DeepONet) implementation for 1D time-series prediction.
    
    This implementation is adapted for your Burgers equation dataset where:
    - Branch net processes the input function (previous time step)
    - Trunk net processes the spatial coordinates
    - Output is the predicted next time step
    
    Args:
        layer_sizes_branch: List of integers for branch network layer sizes
        layer_sizes_trunk: List of integers for trunk network layer sizes
        activation: Activation function ('relu', 'tanh', 'sigmoid', etc.)
        num_outputs: Number of outputs (default: 1)
        input_dim: Input dimension for branch net (default: 1024 for your dataset)
        coord_dim: Coordinate dimension for trunk net (default: 1 for 1D)
    """
    
    def __init__(self, 
                 layer_sizes_branch=[1024, 512, 256, 128], 
                 layer_sizes_trunk=[1, 64, 128, 128],
                 activation='relu',
                 num_outputs=1,
                 input_dim=1024,
                 coord_dim=1):
        super(DeepONet, self).__init__()
        
        self.layer_sizes_branch = layer_sizes_branch
        self.layer_sizes_trunk = layer_sizes_trunk
        self.activation = activation
        self.num_outputs = num_outputs
        self.input_dim = input_dim
        self.coord_dim = coord_dim
        
        # Ensure branch and trunk nets have same output dimension
        if layer_sizes_branch[-1] != layer_sizes_trunk[-1]:
            raise ValueError("Branch and trunk nets must have the same output dimension")
        
        self.p = layer_sizes_branch[-1]  # Common dimension
        
        # Build networks
        self.branch_net = self.build_branch_net()
        self.trunk_net = self.build_trunk_net()
        
        # Bias term
        self.bias = nn.Parameter(torch.zeros(1))
        
        # Initialize spatial coordinates for your dataset
        self.register_buffer('x_coords', torch.linspace(0, 1, input_dim).unsqueeze(1))
        
    def build_branch_net(self):
        """Build the branch network that processes input functions"""
        layers = []
        
        for i in range(len(self.layer_sizes_branch) - 1):
            layers.append(nn.Linear(self.layer_sizes_branch[i], self.layer_sizes_branch[i + 1]))
            if i < len(self.layer_sizes_branch) - 2:  # No activation on last layer
                layers.append(self.get_activation())
        
        return nn.Sequential(*layers)
    
    def build_trunk_net(self):
        """Build the trunk network that processes spatial coordinates"""
        layers = []
        
        for i in range(len(self.layer_sizes_trunk) - 1):
            layers.append(nn.Linear(self.layer_sizes_trunk[i], self.layer_sizes_trunk[i + 1]))
            if i < len(self.layer_sizes_trunk) - 2:  # No activation on last layer
                layers.append(self.get_activation())
        
        return nn.Sequential(*layers)
    
    def get_activation(self):
        """Get activation function"""
        if self.activation == 'relu':
            return nn.ReLU()
        elif self.activation == 'tanh':
            return nn.Tanh()
        elif self.activation == 'sigmoid':
            return nn.Sigmoid()
        elif self.activation == 'gelu':
            return nn.GELU()
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")
    
    def forward(self, x):
        """
        Forward pass of DeepONet
        
        Args:
            x: Input tensor of shape (batch_size, window_size, spatial_dim)
               For your dataset: (batch_size, 1, 1024)
        
        Returns:
            output: Predicted next time step of shape (batch_size, spatial_dim)
        """
        batch_size = x.shape[0]
        
        # Handle input shape - flatten the window dimension if needed
        if x.dim() == 3:
            x = x.squeeze(1)  # Remove window dimension: (batch_size, 1024)
        
        # Branch network: process input function
        branch_out = self.branch_net(x)  # (batch_size, p)
        
        # Trunk network: process spatial coordinates
        # Repeat coordinates for each batch
        coords_batch = self.x_coords.repeat(batch_size, 1, 1)  # (batch_size, 1024, 1)
        coords_flat = coords_batch.view(-1, self.coord_dim)  # (batch_size * 1024, 1)
        
        trunk_out = self.trunk_net(coords_flat)  # (batch_size * 1024, p)
        trunk_out = trunk_out.view(batch_size, self.input_dim, self.p)  # (batch_size, 1024, p)
        
        # Dot product between branch and trunk outputs
        # branch_out: (batch_size, p) -> (batch_size, 1, p)
        # trunk_out: (batch_size, 1024, p)
        branch_out = branch_out.unsqueeze(1)  # (batch_size, 1, p)
        
        # Element-wise multiplication and sum over p dimension
        output = torch.sum(branch_out * trunk_out, dim=2)  # (batch_size, 1024)
        
        # Add bias
        output = output + self.bias
        
        return output


class DeepONetConfig:
    """Configuration class for DeepONet"""
    def __init__(self, 
                 layer_sizes_branch=[1024, 512, 256, 128],
                 layer_sizes_trunk=[1, 64, 128, 128],
                 activation='relu',
                 num_outputs=1,
                 input_dim=1024,
                 coord_dim=1):
        self.layer_sizes_branch = layer_sizes_branch
        self.layer_sizes_trunk = layer_sizes_trunk
        self.activation = activation
        self.num_outputs = num_outputs
        self.input_dim = input_dim
        self.coord_dim = coord_dim


def create_deeponet(config=None):
    """Factory function to create DeepONet with default or custom config"""
    if config is None:
        config = DeepONetConfig()
    
    return DeepONet(
        layer_sizes_branch=config.layer_sizes_branch,
        layer_sizes_trunk=config.layer_sizes_trunk,
        activation=config.activation,
        num_outputs=config.num_outputs,
        input_dim=config.input_dim,
        coord_dim=config.coord_dim
    )


# Example usage and test
if __name__ == "__main__":
    # Test the model with your dataset dimensions
    batch_size = 16
    window_size = 1
    spatial_dim = 1024
    
    # Create model
    model = create_deeponet()
    
    # Test input (matching your dataset format)
    x = torch.randn(batch_size, window_size, spatial_dim)
    
    # Forward pass
    with torch.no_grad():
        output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Test that output matches expected shape
    assert output.shape == (batch_size, spatial_dim), f"Expected {(batch_size, spatial_dim)}, got {output.shape}"
    print("✓ Model test passed!")
