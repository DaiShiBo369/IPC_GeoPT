"""Input feature dimension audit for GeoPT stage0 / Transolver interface.

Stage0 (rest SDF) layout:

    model input  = pos (3, separate) + fx (24)
    fx           = vel (3) + mat (5) + load (12) + sdf (4)
    sdf          = phi_rest (1) + unit_normal (3)
    deformable   = pos (3) + vel (3) + mat (5)  → 11D internal layout

Pretrain baseline remains pos (3) + fx (22) in ``scripts.pretrain.features``.
"""

from __future__ import annotations

from dataclasses import dataclass

from scripts.pretrain.features import (
    FX_DIM as PRETRAIN_FX_DIM,
    INPUT_DEFORMABLE_DIM as PRETRAIN_INPUT_DEFORMABLE_DIM,
    LOAD_DIM,
    MODEL_OUT_DIM,
    OUTPUT_DIM,
    STRAIN_DIM,
)

POS_DIM = 3
VEL_DIM = 3

# Stage0 mat: log_k, log_c, mass, dt, friction (no thickness / body_type).
STAGE0_MAT_DIM = 5
STAGE0_PHI_DIM = 1
STAGE0_SDF_NORMAL_DIM = 3
STAGE0_SDF_DIM = STAGE0_PHI_DIM + STAGE0_SDF_NORMAL_DIM
STAGE0_INPUT_DEFORMABLE_DIM = POS_DIM + VEL_DIM + STAGE0_MAT_DIM
STAGE0_FX_DIM = VEL_DIM + STAGE0_MAT_DIM + LOAD_DIM + STAGE0_SDF_DIM

# Backward-compatible aliases used by stage0 modules.
MAT_DIM = STAGE0_MAT_DIM
FX_DIM = STAGE0_FX_DIM
INPUT_DEFORMABLE_DIM = STAGE0_INPUT_DEFORMABLE_DIM

# Contact-load compatibility encoding: small offsets added to log_e channel (index 11).
CONTACT_SOURCE_GROUND = 0.0
CONTACT_SOURCE_VOLUME = 0.01
CONTACT_SOURCE_CLOTH = 0.02

assert STAGE0_FX_DIM == (STAGE0_INPUT_DEFORMABLE_DIM - POS_DIM) + LOAD_DIM + STAGE0_SDF_DIM


@dataclass(frozen=True)
class FeatureSchema:
    pos_dim: int = POS_DIM
    vel_dim: int = VEL_DIM
    mat_dim: int = STAGE0_MAT_DIM
    sdf_dim: int = STAGE0_SDF_DIM
    deformable_dim: int = STAGE0_INPUT_DEFORMABLE_DIM
    load_dim: int = LOAD_DIM
    fx_dim: int = STAGE0_FX_DIM
    model_out_dim: int = MODEL_OUT_DIM
    output_acc_dim: int = OUTPUT_DIM
    strain_dim: int = STRAIN_DIM

    @property
    def transolver_pos_plus_fx(self) -> int:
        return self.pos_dim + self.fx_dim

    @property
    def deformable_plus_load_internal(self) -> int:
        return self.deformable_dim + self.load_dim

    def summary_lines(self) -> list[str]:
        return [
            f"pos (Transolver separate): {self.pos_dim}D",
            (
                f"fx (Transolver): {self.fx_dim}D = vel({self.vel_dim}) + mat({self.mat_dim}) "
                f"+ load({self.load_dim}) + sdf({self.sdf_dim})"
            ),
            (
                f"deformable internal: {self.deformable_dim}D = pos({self.pos_dim}) + "
                f"vel({self.vel_dim}) + mat({self.mat_dim})"
            ),
            f"sdf rest: phi({STAGE0_PHI_DIM}) + unit_normal({STAGE0_SDF_NORMAL_DIM})",
            f"load / contact: {self.load_dim}D",
            f"model output: {self.model_out_dim}D = acc({self.output_acc_dim}) + strain({self.strain_dim})",
            f"Transolver total per point: {self.transolver_pos_plus_fx}D (pos + fx)",
            f"pretrain baseline fx_dim: {PRETRAIN_FX_DIM}D (unchanged)",
        ]


FEATURE_SCHEMA = FeatureSchema()


def assert_feature_schema(*, deformable: object | None = None, load: object | None = None, fx: object | None = None) -> None:
    """Runtime checks to catch silent dimension drift."""
    import torch

    s = FEATURE_SCHEMA
    if deformable is not None:
        t = torch.as_tensor(deformable)
        assert t.shape[-1] == s.deformable_dim, (
            f"deformable last dim {t.shape[-1]} != {s.deformable_dim}; "
            + "; ".join(s.summary_lines())
        )
    if load is not None:
        t = torch.as_tensor(load)
        assert t.shape[-1] == s.load_dim, f"load last dim {t.shape[-1]} != {s.load_dim}"
    if fx is not None:
        t = torch.as_tensor(fx)
        assert t.shape[-1] == s.fx_dim, f"fx last dim {t.shape[-1]} != {s.fx_dim}"


def log_feature_schema(prefix: str = "feature_schema") -> str:
    lines = [f"{prefix}:"] + [f"  {ln}" for ln in FEATURE_SCHEMA.summary_lines()]
    msg = "\n".join(lines)
    print(msg, flush=True)
    return msg
