"""Experimental MH-ViT feature pooling and an independent spectral classifier.

Chen, Li & Hu (2025), Fig. 4, eqs. 1-5. Frozen ViT-B/16 instead of ViT-S.
No use of demographic information, CLAHE, or classifier probabilities as features.
"""
import torch
from torch import nn
from torch.nn import functional as F


def scales(tokens):
    if tokens.ndim != 3 or tokens.shape[1] != 197:
        raise ValueError("Expected a CLS and a 14 by 14 grid")
    grid = tokens[:, 1:].transpose(1,2).reshape(len(tokens),-1,14,14)
    yield tokens
    for k in (2,7):
        patches = F.max_pool2d(grid,k,k).flatten(2).transpose(1,2)
        yield torch.cat((tokens[:,:1],patches),dim=1)


def multiscale(vit, pixels):
    """Retain the single-scale CLS for a controlled ablation."""
    tokens = vit.embeddings(pixels)
    states = []
    for seq in scales(tokens):
        out = vit.encoder(seq).last_hidden_state
        states.append(vit.layernorm(out[:,0]))
    return states[0], sum(states)


def spectrum(pixels):
    """Windowed log magnitude, directional differences and local residual statistics."""
    if pixels.ndim != 4 or pixels.shape[1:] != (3,224,224):
        raise ValueError("Expected normalized RGB patches")
    x = pixels.float()
    window = torch.hann_window(224, periodic=False, device=x.device)
    centered = x - x.mean((2,3),keepdim=True)
    fft = torch.fft.fft2(centered * window[:,None] * window[None,:],norm="ortho")
    amplitude = torch.fft.fftshift(fft.abs(),dim=(-2,-1)).clamp_min(1e-6).log()
    blocks = F.avg_pool2d(amplitude,14,14)
    parts = [blocks.flatten(1),blocks.mean(2).flatten(1),blocks.mean(3).flatten(1)]
    for k in (3,7,15):
        smooth = F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
        energy = F.avg_pool2d((x-smooth).abs(),16,16).flatten(2)
        parts.extend((energy.mean(2),energy.std(2),energy.amax(2)))
    return torch.cat(parts,dim=1)


class FrequencyHead(nn.Module):
    """Linear probe. Normalization statistics must be fit on training features only."""
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean",torch.zeros(width))
        self.register_buffer("spread",torch.ones(width))
        self.linear = nn.Linear(width,1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        z = ((x-self.mean)/self.spread).clamp(-6,6)
        return self.linear(z).flatten()


def fit(train, valid, epochs=180):
    x,y = train
    vx,vy = valid
    net = FrequencyHead(x.shape[1]).to(x.device)
    net.mean.copy_(x.mean(0))
    net.spread.copy_(x.std(0).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.1)
    best = float("inf")
    for epoch in range(epochs+1):
        if epoch:
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(net(x),y)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            value = F.binary_cross_entropy_with_logits(net(vx),vy).item()
            if value < best:
                best = value
                selected = epoch
                weights = {k:v.clone() for k,v in net.state_dict().items()}
    net.load_state_dict(weights)
    return net.eval(),dict(epoch=selected,validation_loss=best)
