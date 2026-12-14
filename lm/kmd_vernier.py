"""Multi-Base Kendrick Mass Defect (KMD) Vernier for First-Principles MS/MS Structure Elucidation.

Computes smooth, wrap-discontinuity-free circular Kendrick Mass Defect (`KMD_b`) and repeat-unit vernier
phase encodings in float64 across 8 fundamental biosynthetic/organic repeat bases:
  1. CH2     (14.01565006 Da, N=14) : homologous alkyl / lipid / methylation series
  2. O       (15.99491462 Da, N=16) : hydroxylation / epoxidation / monooxygenase series
  3. NH      (15.01089904 Da, N=15) : amine / alkaloid / amide nitrogen-defect vernier
  4. CO      (27.99491462 Da, N=28) : carbonyl / formyl / lactone / retro-CO cleavage
  5. C2H2O   (42.01056468 Da, N=42) : ketene / polyketide / O-acetylation series
  6. C5H8    (68.06260026 Da, N=68) : isoprene / prenyl / terpene biosynthetic unit
  7. C6H10O5 (162.05282342 Da, N=162): hexose glycoside cleavage unit
  8. H2      (2.01565006 Da, N=2)   : unsaturation / RDBE ring-and-double-bond vernier

Key identity:
  KM_b(M_0 + k * R_b) = M_0 * (N_b / R_b) + k * N_b   (k, N_b integers!)
  => (sin(2*pi * KM_b(m)), cos(2*pi * KM_b(m))) is EXACTLY invariant across any homologous series
     M_0 + k * R_b for arbitrary scaffold mass M_0, with zero wrap-around jump at +/-0.5 Da!
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

KMD_EXACT_MASSES: Tuple[float, ...] = (
    14.01565006,
    15.99491462,
    15.01089904,
    27.99491462,
    42.01056468,
    68.06260026,
    162.05282342,
    2.01565006,
)
KMD_NOMINAL_MASSES: Tuple[float, ...] = (14.0, 16.0, 15.0, 28.0, 42.0, 68.0, 162.0, 2.0)
KMD_N_BASES: int = len(KMD_EXACT_MASSES)
KMD_SINGLE_DIM: int = 4 * KMD_N_BASES  # 32 dims: sin(KM), cos(KM), sin(m/R), cos(m/R)


class MultiBaseKMDVernier(nn.Module):
    """Zero-init residual adapter injecting 8-base float64 KMD & neutral-loss vernier phases into memory."""

    def __init__(
        self,
        d_model: int = 640,
        n_prec_tokens: int = 4,
        with_delta_mass: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_prec_tokens = n_prec_tokens
        self.with_delta_mass = with_delta_mass

        r_exact = torch.tensor(KMD_EXACT_MASSES, dtype=torch.float64)
        n_nom = torch.tensor(KMD_NOMINAL_MASSES, dtype=torch.float64)
        self.register_buffer("r_exact", r_exact, persistent=False)
        self.register_buffer("km_scale", n_nom / r_exact, persistent=False)

        glob_in = KMD_SINGLE_DIM * (2 if with_delta_mass else 1)
        self.glob_proj = nn.Sequential(
            nn.Linear(glob_in, d_model // 4),
            nn.SiLU(),
            nn.Linear(d_model // 4, n_prec_tokens * d_model),
        )
        nn.init.zeros_(self.glob_proj[2].weight)
        nn.init.zeros_(self.glob_proj[2].bias)

        self.peak_proj = nn.Sequential(
            nn.Linear(KMD_SINGLE_DIM, d_model // 4),
            nn.SiLU(),
            nn.Linear(d_model // 4, d_model),
        )
        nn.init.zeros_(self.peak_proj[2].weight)
        nn.init.zeros_(self.peak_proj[2].bias)

    @torch.no_grad()
    def compute_vernier_features(
        self,
        feat_scaled: torch.Tensor,
        mzs: torch.Tensor,
        feat_median: torch.Tensor,
        feat_scale: torch.Tensor,
        delta_mass_da: Optional[torch.Tensor] = None,
        has_delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dev = feat_scaled.device
        if orig_dev.type == "mps":
            r_s_cpu = torch.tensor(KMD_EXACT_MASSES, dtype=torch.float64)
            km_s_cpu = torch.tensor(KMD_NOMINAL_MASSES, dtype=torch.float64) / r_s_cpu
            f_c = feat_scaled.detach().cpu()
            m_c = mzs.detach().cpu()
            fm_c = feat_median.detach().cpu()
            fs_c = feat_scale.detach().cpu()
            dm_c = delta_mass_da.detach().cpu() if delta_mass_da is not None else None
            hd_c = has_delta.detach().cpu() if has_delta is not None else None
            prec_mz = f_c[:, 1:2].double() * fs_c[1].double() + fm_c[1].double()
            nm = f_c[:, 7:8].double() * fs_c[7].double() + fm_c[7].double()
            two_pi = 2.0 * math.pi
            km_s = km_s_cpu.view(1, KMD_N_BASES)
            r_s = r_s_cpu.view(1, KMD_N_BASES)
            phi_km_nm = two_pi * (nm * km_s)
            phi_u_nm = two_pi * (nm / r_s)
            g_parts = [torch.sin(phi_km_nm), torch.cos(phi_km_nm), torch.sin(phi_u_nm), torch.cos(phi_u_nm)]
            if self.with_delta_mass:
                if dm_c is not None:
                    dm64 = dm_c.double().view(-1, 1)
                    phi_km_dm = two_pi * (dm64 * km_s)
                    phi_u_dm = two_pi * (dm64 / r_s)
                    dm_vec = torch.cat([torch.sin(phi_km_dm), torch.cos(phi_km_dm), torch.sin(phi_u_dm), torch.cos(phi_u_dm)], dim=-1)
                    if hd_c is not None:
                        dm_vec = dm_vec * hd_c.view(-1, 1).double()
                else:
                    dm_vec = torch.zeros((f_c.shape[0], KMD_SINGLE_DIM), dtype=torch.float64)
                g_parts.append(dm_vec)
            g_kmd = torch.cat(g_parts, dim=-1).float().to(orig_dev)
            mz64 = m_c.double().unsqueeze(-1)
            nl64 = (prec_mz.unsqueeze(-1) - mz64).clamp(min=0.0)
            km_p = km_s_cpu.view(1, 1, KMD_N_BASES)
            r_p = r_s_cpu.view(1, 1, KMD_N_BASES)
            phi_km_pk = two_pi * (mz64 * km_p)
            phi_u_nl = two_pi * (nl64 / r_p)
            p_kmd = torch.cat([torch.sin(phi_km_pk), torch.cos(phi_km_pk), torch.sin(phi_u_nl), torch.cos(phi_u_nl)], dim=-1).float().to(orig_dev)
            return g_kmd, p_kmd

        with torch.amp.autocast("cuda", enabled=False):
            prec_mz = feat_scaled[:, 1:2].double() * feat_scale[1].double() + feat_median[1].double()
            nm = feat_scaled[:, 7:8].double() * feat_scale[7].double() + feat_median[7].double()

            two_pi = 2.0 * math.pi
            km_s = self.km_scale.view(1, KMD_N_BASES)
            r_s = self.r_exact.view(1, KMD_N_BASES)

            phi_km_nm = two_pi * (nm * km_s)
            phi_u_nm = two_pi * (nm / r_s)
            g_parts = [
                torch.sin(phi_km_nm),
                torch.cos(phi_km_nm),
                torch.sin(phi_u_nm),
                torch.cos(phi_u_nm),
            ]
            if self.with_delta_mass:
                if delta_mass_da is not None:
                    dm64 = delta_mass_da.double().view(-1, 1)
                    phi_km_dm = two_pi * (dm64 * km_s)
                    phi_u_dm = two_pi * (dm64 / r_s)
                    dm_vec = torch.cat(
                        [torch.sin(phi_km_dm), torch.cos(phi_km_dm), torch.sin(phi_u_dm), torch.cos(phi_u_dm)],
                        dim=-1,
                    )
                    if has_delta is not None:
                        dm_vec = dm_vec * has_delta.view(-1, 1).double()
                else:
                    dm_vec = torch.zeros((feat_scaled.shape[0], KMD_SINGLE_DIM), dtype=torch.float64, device=feat_scaled.device)
                g_parts.append(dm_vec)
            g_kmd = torch.cat(g_parts, dim=-1).float()

            mz64 = mzs.double().unsqueeze(-1)
            nl64 = (prec_mz.unsqueeze(-1) - mz64).clamp(min=0.0)
            km_p = self.km_scale.view(1, 1, KMD_N_BASES)
            r_p = self.r_exact.view(1, 1, KMD_N_BASES)
            phi_km_pk = two_pi * (mz64 * km_p)
            phi_u_nl = two_pi * (nl64 / r_p)
            p_kmd = torch.cat(
                [torch.sin(phi_km_pk), torch.cos(phi_km_pk), torch.sin(phi_u_nl), torch.cos(phi_u_nl)],
                dim=-1,
            ).float()
        return g_kmd, p_kmd

    def forward(
        self,
        feat_scaled: torch.Tensor,
        mzs: torch.Tensor,
        valid_pk: torch.Tensor,
        feat_median: torch.Tensor,
        feat_scale: torch.Tensor,
        out_dtype: torch.dtype,
        delta_mass_da: Optional[torch.Tensor] = None,
        has_delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = feat_scaled.shape[0]
        g_kmd, p_kmd = self.compute_vernier_features(
            feat_scaled, mzs, feat_median, feat_scale, delta_mass_da=delta_mass_da, has_delta=has_delta
        )
        prec_d = self.glob_proj(g_kmd.to(out_dtype)).view(bsz, self.n_prec_tokens, self.d_model)
        peak_d = self.peak_proj(p_kmd.to(out_dtype)) * valid_pk
        return prec_d, peak_d
