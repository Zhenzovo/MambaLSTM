import torch
import torch.nn as nn
import numpy as np
from Mymodel.MambaLSTM import MambaLSTM

class SinusoidalTimeEncoding(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.fc = nn.Linear(5, embed_dim)

    def forward(self, time_features):
        """
        :param time_features: (B, T, 32) -> (B, T, 24+7+1)
        :return: (B, T, embed_dim)
        """
        hour_ids = time_features[:, :, :24].argmax(dim=-1).float()  # (B, T)
        weekday_ids = time_features[:, :, 24:31].argmax(dim=-1).float()  # (B, T)
        holiday_ids = time_features[:, :, 31].float()  # (B, T) 0 or 1

        hour_norm = hour_ids / 24.0
        weekday_norm = weekday_ids / 7.0

        hour_sin = torch.sin(2 * np.pi * hour_norm)  # (B, T)
        hour_cos = torch.cos(2 * np.pi * hour_norm)  # (B, T)
        week_sin = torch.sin(2 * np.pi * weekday_norm)  # (B, T)
        week_cos = torch.cos(2 * np.pi * weekday_norm)  # (B, T)

        time_emb = torch.stack([hour_sin, hour_cos, week_sin, week_cos, holiday_ids], dim=-1)  # (B, T, 5)
        time_emb = self.fc(time_emb)  # (B, T, embed_dim)

        return time_emb

class SETimeFusion(nn.Module):
    def __init__(self, embed_dim, reduction=4):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),       # (B, C, 1, 1)
            nn.Flatten(start_dim=1)        # (B, C)
        )
        
        self.shared_fc = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim // reduction),
            nn.ReLU()
        )
        
        self.se_gate = nn.Sequential(
            self.shared_fc,
            nn.Linear(embed_dim // reduction, embed_dim),
            nn.Sigmoid()
        )

    def forward(self, x, t):
        """
        :param x: (B, C, H, W)
        :param t: (B, C)
        """
        B, C, H, W = x.shape
        
        spatial_compressed = self.pool(x)  # (B, C)
        fused = torch.cat([spatial_compressed, t], dim=1)  # (B, 2C)
        se_weights = self.se_gate(fused).view(B, C, 1, 1)  # (B, C, 1, 1)
        
        return x * (1 + se_weights)

class MambaLSTMPredictor(nn.Module):
    """MambaLSTM predictor with time-aware feature fusion."""
    def __init__(self, img_size, patch_size, in_chans, embed_dim, depths, pre_len, drop_rate, drop_path_rate):
        super().__init__()

        self.states = None
        self.dynamic_proj = nn.Sequential(
            nn.Linear(in_chans, embed_dim*2),
            nn.GELU(),
            nn.LayerNorm(embed_dim*2),
            nn.Linear(embed_dim*2, embed_dim)
        )
        self.MambaLSTM = MambaLSTM(
            img_size, patch_size, embed_dim, embed_dim, depths,drop_rate, drop_path_rate
        )
        self.fc = nn.Linear(embed_dim, pre_len)
        self.time_embed_pro = nn.Linear(32, embed_dim)
        self.time_embed = SinusoidalTimeEncoding(embed_dim)
        self.se_time_fusion = SETimeFusion(embed_dim)

    def forward(self, x, time_features, targets_len=1):
        x=x.permute(0,1,3,4,2)
        x=self.dynamic_proj(x)
        x=x.permute(0,1,4,2,3)

        """
        x: (batch_size, seq_len, channels, height, width)
        time_features:(B, seq_len+1,32)
        targets_len: number of future steps to predict
        """
        if self.states != None:
            self.states = None
            
        long_out=[]
        outputs = []
        inputs_len = x.shape[1]

        assert time_features.shape[1] == inputs_len + targets_len, (
            f"Expected input plus target time features, got {time_features.shape[1]}"
        )
        last_input = x[:, -1]
        time_embeding=self.time_embed(time_features)

        for i in range(6):
            x_step=x[:, i]
            t_step = time_embeding[:, i]
            x_step = self.se_time_fusion(x_step, t_step)
            output, self.states = self.MambaLSTM(x_step, self.states)
            long_out.append(output)

        for i in range(6,inputs_len - 1):
            x_step=x[:, i]
            t_step = time_embeding[:, i]
            x_step = self.se_time_fusion(x_step, t_step)
            output, self.states = self.MambaLSTM(x_step, self.states)
            outputs.append(output)

        t_step = time_embeding[:, inputs_len-1]
        last_input =self.se_time_fusion(last_input, t_step)
        output, self.states = self.MambaLSTM(last_input, self.states)

        dec_out=output
        out = self.fc(dec_out.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()
        return out

class ML_MambaLSTM(nn.Module):
    def __init__(self, 
                 c_h, c_w, c_static_feat, c_semantic_mats, c_grid_node_map, c_valid_mask,
                 input_dim=4, lstm_hidden=64, pre_len=1):
        super().__init__()
        self.MambaLSTM = MambaLSTMPredictor(img_size=c_h, patch_size=1,in_chans=input_dim,embed_dim=lstm_hidden, 
                                         depths=2, pre_len=pre_len, drop_rate=0.0, drop_path_rate=0.1)

    def forward(self, input,time_feature):

        out=self.MambaLSTM(input,time_feature)

        return out

    def c_parameters(self):
        return list(self.MambaLSTM.parameters())
