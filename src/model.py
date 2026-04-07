import numpy as np
import torch
from torch import nn

#-----------------------------------------------------------------#
#                Human Pose Prediction World Model                #
#-----------------------------------------------------------------#

#----------------------------Pipeline-----------------------------#
# pose sequence
#  → pose embedding
#  → temporal world model
#  → latent future states
#  → decoded future poses
#-----------------------------------------------------------------#

# Version 1, direct future prediction (no rollout)
# [B, T, J*D]
# → frame encoder == small MLP over joint coordinates per frame
# → temporal model == transformer encoder over the sequence
# → decoder == MLP to reconstruct future joint coordinates
# → [B, T_future, J*D]

# Where: B = batch, T = input time steps (frames), J = number of joints, D = 2 or 3 coordinates


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
    

class PoseWorld(nn.Module):
    def __init__(self, input_dim = 51, latent_dim = 128, pred_len = 10):
        super().__init__()

        self.input_dim = input_dim
        self.pred_len = pred_len

        self.encoder = nn.Linear(input_dim, latent_dim)
        self.pos_encoder = PositionalEncoding(d_model = latent_dim)

        transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model = latent_dim, 
                nhead = 4,
                dim_feedforward = 2 * latent_dim,
                dropout=0.1,
                batch_first = True
                ), 
            num_layers = 3
            )
        self.dynamics_model = transformer_encoder

        self.pred_head = nn.Linear(latent_dim, pred_len * input_dim)  # past sequence latent -> future sequence latent

    
    def forward(self, x):
        # x: (B, T, input_dim)
        B, _, _ = x.shape 

        z_initial = self.encoder(x)                 # (B, T, input_dim) -> (B, T, latent_dim)
        z_pos = self.pos_encoder(z_initial)
        z_dyn = self.dynamics_model(z_pos)       # (B, T, latent_dim) -> (B, T, latent_dim) w/ attention
        z_last = z_dyn[:, -1, :]                       # last token contains information about previous ones
        z_pred = self.pred_head(z_last)             # predict 10 next frames
        out = z_pred.view(B, self.pred_len, self.input_dim)
        
        return out
