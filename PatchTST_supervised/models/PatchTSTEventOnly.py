"""PatchTST event-only model for peak/trough amplitude and timing."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from layers.PatchTST_backbone import PatchTST_backbone


class Model(nn.Module):
    """Shared PatchTST encoder with four independent event heads."""

    def __init__(
        self,
        configs,
        max_seq_len: Optional[int] = 1024,
        d_k: Optional[int] = None,
        d_v: Optional[int] = None,
        norm: str = "BatchNorm",
        attn_dropout: float = 0.0,
        act: str = "gelu",
        key_padding_mask: bool = "auto",
        padding_var: Optional[int] = None,
        attn_mask: Optional[Tensor] = None,
        res_attention: bool = True,
        pre_norm: bool = False,
        store_attn: bool = False,
        pe: str = "zeros",
        learn_pe: bool = True,
        pretrain_head: bool = False,
        head_type: str = "flatten",
        verbose: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        if int(configs.decomposition):
            raise ValueError("PatchTSTEventOnly requires decomposition=0")
        if int(configs.individual):
            raise ValueError("PatchTSTEventOnly requires individual=0")

        act = getattr(configs, "activation", act)
        self.model = PatchTST_backbone(
            c_in=configs.enc_in,
            context_window=configs.seq_len,
            target_window=configs.pred_len,
            patch_len=configs.patch_len,
            stride=configs.stride,
            max_seq_len=max_seq_len,
            n_layers=configs.e_layers,
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_k=d_k,
            d_v=d_v,
            d_ff=configs.d_ff,
            norm=norm,
            attn_dropout=attn_dropout,
            dropout=configs.dropout,
            act=act,
            key_padding_mask=key_padding_mask,
            padding_var=padding_var,
            attn_mask=attn_mask,
            res_attention=res_attention,
            pre_norm=pre_norm,
            store_attn=store_attn,
            pe=pe,
            learn_pe=learn_pe,
            fc_dropout=configs.fc_dropout,
            head_dropout=configs.head_dropout,
            padding_patch=configs.padding_patch,
            pretrain_head=pretrain_head,
            head_type=head_type,
            individual=configs.individual,
            revin=configs.revin,
            affine=configs.affine,
            subtract_last=configs.subtract_last,
            verbose=verbose,
            **kwargs,
        )
        hidden = int(getattr(configs, "stage1_head_hidden", 64))
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(configs.d_model, hidden),
                    nn.GELU(),
                    nn.Dropout(configs.head_dropout),
                    nn.Linear(hidden, 1),
                )
                for _ in range(4)
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        model = self.model
        z = x.permute(0, 2, 1)
        if model.revin:
            z = z.permute(0, 2, 1)
            z = model.revin_layer(z, "norm")
            z = z.permute(0, 2, 1)
        if model.padding_patch == "end":
            z = model.padding_patch_layer(z)
        z = z.unfold(dimension=-1, size=model.patch_len, step=model.stride)
        z = z.permute(0, 1, 3, 2)
        representation = model.backbone(z)
        ssn_representation = representation[:, -1, :, :].mean(dim=-1)
        return torch.cat(
            [head(ssn_representation) for head in self.heads],
            dim=1,
        )
