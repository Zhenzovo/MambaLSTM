import torch
import torch.nn as nn
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from Mymodel.mamba import MambaSp


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super(Mlp, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.
        patch_size (int): Patch token size.
        in_chans (int): Number of input image channels.
        embed_dim (int): Number of linear projection output channels.
    """

    def __init__(self, img_size, patch_size, in_chans, embed_dim):
        super(PatchEmbed, self).__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)


        self.branch1 = nn.Conv2d(in_chans, embed_dim, kernel_size=1, stride=1)

        self.branch2 = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1)
        )

        self.branch3 = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=5, stride=1, padding=2)
        )

        self.merge = nn.Conv2d(embed_dim * 3, embed_dim, kernel_size=1, stride=1)


    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        

        x1 = self.branch1(x)  # (B, embed_dim, H, W)
        x2 = self.branch2(x)  # (B, embed_dim, H, W)
        x3 = self.branch3(x)  # (B, embed_dim, H, W)

        x = torch.cat([x1, x2, x3], dim=1)  # (B, 3*embed_dim, H, W)
        x = self.merge(x).flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x 

class PatchInflated(nn.Module):
    r""" Tensor to Patch Inflating

    Args:
        in_chans (int): Number of input image channels.
        embed_dim (int): Number of linear projection output channels.
        input_resolution (tuple[int]): Input resulotion.
    """

    def __init__(self, in_chans, embed_dim, input_resolution, stride=2, padding=1, output_padding=1):
        super(PatchInflated, self).__init__()

        stride = to_2tuple(stride)
        padding = to_2tuple(padding)
        output_padding = to_2tuple(output_padding)
        self.input_resolution = input_resolution

        self.proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, stride=1)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)
        x = x.permute(0, 3, 1, 2)
        x=self.proj(x)

        return x

class MambaBlock(nn.Module):
    def __init__(self, dim, input_resolution, mlp_ratio=4., drop=0., drop_path=0.):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution

        self.mlp_ratio = mlp_ratio

        self.norm1 = nn.LayerNorm(dim)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=nn.GELU, drop=drop)
        self.red = nn.Linear(2 * dim, dim)

        self.mamba=MambaSp(d_model=dim)


    def forward(self, x, hx=None):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        shortcut = x
        x = self.norm1(x)

        if hx is not None:
            hx = self.norm1(hx)
            x = torch.cat((x, hx), -1)
            x = self.red(x)

        x=self.mamba(x)
        x = shortcut +self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class MambaBlocks(nn.Module):
    def __init__(self, dim, input_resolution, depth, mlp_ratio=4.,drop=0., drop_path=0.):
        super(MambaBlocks, self).__init__()
        self.layers = nn.ModuleList([
            MambaBlock(dim=dim, 
                       input_resolution=input_resolution,
                       mlp_ratio=mlp_ratio,
                       drop=drop, 
                       drop_path=drop_path)
            for i in range(depth)])

    def forward(self, xt, hx):
        outputs = []
        for index, layer in enumerate(self.layers):
            if index == 0:
                x = layer(xt, hx)
                outputs.append(x)

            else:
                if index % 2 == 0:
                    x = layer(outputs[-1], xt)
                    outputs.append(x)

                if index % 2 == 1:
                    x = layer(outputs[-1], None)
                    outputs.append(x)

        return outputs[-1]

class MambaLSTMCell(nn.Module):
    def __init__(self, dim, input_resolution, depth,
                 mlp_ratio=4., drop=0.,drop_path=0.):
        super(MambaLSTMCell, self).__init__()

        self.Mamba = MambaBlocks(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            mlp_ratio=mlp_ratio,
            drop=drop,
            drop_path=drop_path
        )

        self.gate_mlp = nn.Sequential(
            nn.Linear(dim, dim*4),
            nn.ReLU(),
            nn.Linear(dim*4, dim*4),
            nn.LayerNorm(dim*4),
            nn.Dropout(drop)
        )
        
        self.init_weights()

    def init_weights(self):
        for name, param in self.named_parameters():
            if 'gate_linear' in name:
                if 'weight' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0.1)

    def forward(self, xt, hidden_states):
        B, L, C = xt.shape
        
        if hidden_states is None:
            hx = torch.zeros(B, L, C).to(xt.device)
            cx = torch.zeros(B, L, C).to(xt.device)
        else:
            hx, cx = hidden_states
            hx = hx.to(xt.device)
            cx = cx.to(xt.device)

        swin_out = self.Mamba(xt, hx)
        
        gates = self.gate_mlp(swin_out)
        gates = gates.chunk(4, dim=-1)
        
        input_gate = torch.sigmoid(gates[0])
        forget_gate = torch.sigmoid(gates[1])
        cell_gate = torch.tanh(gates[2])
        output_gate = torch.sigmoid(gates[3])

        cy = (forget_gate * cx) + (input_gate * cell_gate)
        hy = output_gate * torch.tanh(cy)

        return hy, (hy, cy)

class ST(nn.Module):
    def __init__(self, img_size, patch_size, in_chans, embed_dim, depths, 
                 mlp_ratio=4., drop_rate=0.,drop_path_rate=0.1):

        super(ST, self).__init__()

        self.embed_dim = embed_dim
        self.mlp_ratio = mlp_ratio
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                      in_chans=in_chans, embed_dim=embed_dim)
        
        patches_resolution = self.patch_embed.patches_resolution

        self.PatchInflated = PatchInflated(in_chans=in_chans, embed_dim=embed_dim, input_resolution=patches_resolution)

        self.MambaLSTMCell = MambaLSTMCell(dim=embed_dim,
                                 input_resolution=(patches_resolution[0], patches_resolution[1]),
                                 depth=depths,
                                 mlp_ratio=self.mlp_ratio,
                                 drop=drop_rate, 
                                 drop_path=drop_path_rate
                                 )


    def forward(self, x, h):
        x = self.patch_embed(x)
        x, hidden_state = self.MambaLSTMCell(x, h)
        x = torch.sigmoid(self.PatchInflated(x))
        return hidden_state, x

class MambaLSTM(nn.Module):
    def __init__(self, img_size, patch_size, in_chans, embed_dim, depths,drop_rate, drop_path_rate):
        super(MambaLSTM, self).__init__()

        self.ST = ST(img_size=img_size, patch_size=patch_size, in_chans=in_chans,
                            embed_dim=embed_dim, depths=depths,
                            drop_rate=drop_rate,drop_path_rate=drop_path_rate)

    def forward(self, input, states):
        states_next, output = self.ST(input, states)
        return output, states_next
