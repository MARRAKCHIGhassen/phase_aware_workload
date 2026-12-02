# -*- coding: utf-8 -*-
"""
Phase‑Aware Scattering‑Inspired Encoder–Decoders: Scattering Physics Metrics
===========================================================================

This module implements metrics for analyzing the mathematical and physical 
properties of the scattering transform. It provides tools to quantify sparsity, 
energy distribution across orders, preservation of signal energy, and the 
numerical tightness of the wavelet filter bank.
"""

# -------------------------------------------------------------------------------------------------------------------

# Importing Global Libraries
from __future__ import annotations

import logging
from pyexpat import model
from re import L
import torch
from torchmetrics import Metric, MetricCollection, MeanMetric
from typing import Dict, Final, List, Optional, Union, Callable, cast, Any

# Import custom libraries
from ._baseline import BaseMetric
from ..registry import KIND_METRIC
from ...utils._internal.core import ElementSpec, VariantSpec, HyperparamSpec

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# LOGGERS
# ---------------------------------------------------------------------

debug_logger = logging.getLogger(f"{__name__.split('.')[0]}.debug")
semantic_logger = logging.getLogger(f"{__name__.split('.')[0]}.semantic")

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# IMPLEMENTATION
# ---------------------------------------------------------------------

# == ScatteringMetrics ==
class ScatteringMetrics(BaseMetric):
    """
    Evaluator for the physical and structural properties of scattering transforms.

    This class computes several diagnostic measures:
    - Sparsity (Hoyer Index): Concentration of energy in coefficients.
    - Energy Decay: Ratio of energy between second and first orders.
    - Frame Error: Deviation from the Littlewood-Paley tight frame condition.
    - Energy Preservation: Ratio of output energy to input signal energy.
    - Anisotropy: Variance of energy across different orientations.

    Attributes
    ----------
    collection : MetricCollection
        The internal container for the registered MeanMetric components.
    callables : List[Callable]
        A list of registered computation functions.
    """
    
    # ===========

    # -- __init__
    def __init__(
        self,
        filters: Dict[str, Any],
        include_frame_error: bool = False,
        local_frame_error_metrics: bool = False,
        in_channels: int = 1, J: int = 3, L: int = 8,
        **unused: Any
    ) -> None:
        """
        Initializes the scattering metrics suite.

        Parameters
        ----------
        include_frame_error : bool, default=False
            Whether to include the Littlewood-Paley frame condition check.
        **unused : Any
            Captured arguments for compatibility with builder dispatchers.
        """
        # ------------------------------------------------

        super().__init__()
        
        semantic_logger.info("Initializing Scattering Physics metrics suite.")

        self.in_channels = in_channels
        self.J = J
        self.L = L

        self.filters = filters

        # 1. Register base metrics
        _raw_metrics: Dict[str, Metric] = {
            "sparsity_hoyer": MeanMetric(),
            "energy_decay": MeanMetric(),
            "energy_preservation": MeanMetric(),
            "anisotropy": MeanMetric(),
        }

        # 2. Conditional registration
        if not include_frame_error and local_frame_error_metrics:
            semantic_logger.warning(
                "Requested local frame error metrics, while computation is disabled. Ignoring local frame metrics."
            )
        
        if include_frame_error:
            debug_logger.debug("Frame error metric enabled.")
            _raw_metrics["frame_error_global"] = MeanMetric()
            if local_frame_error_metrics:
                _raw_metrics["frame_error_local_mse"] = MeanMetric()
                _raw_metrics["frame_error_local_var"] = MeanMetric()
                _raw_metrics["frame_error_local_excess"] = MeanMetric()
                _raw_metrics["frame_error_local_coverage"] = MeanMetric()
            
        self.collection: MetricCollection = MetricCollection(cast(Dict[str, Union[Metric, MetricCollection]], _raw_metrics))
        self.callables: List[Callable[..., torch.Tensor]] = []
        
        debug_logger.debug("Scattering MetricCollection established.")


    # -- update
    def update(
            self,
            y_pred=None,      # ← Ignore (standard torchmetrics pred)
            y=None,           # ← Ignore (standard torchmetrics target)
            coeffs: Optional[Dict[str, Any]] = None,  
            input_x: Optional[torch.Tensor] = None,     
            filters: Optional[Dict[str, Any]] = None, 
            **kwargs
        ) -> None:
        """
        Updates the internal metrics with scattering coefficients and filter data.

        Parameters
        ----------
        coeffs : Dict[str, Any]
            Dictionary of scattering coefficients (e.g., {'S0': ..., 'S1': ...}).
        input_img : torch.Tensor
            The original input image tensor used to compute preservation.
        filters : Dict[str, torch.Tensor]
            Dictionary containing 'phi' and 'psi' filters in the Fourier domain.
        **kwargs : Any
            Additional metadata for the update step.
        """
        # ------------------------------------------------

        # --- A. Data Extraction ---
        # input_x = kwargs.get('input_x', None)

        current_filters = filters if filters is not None else self.filters
        # current_filters = self.filters
        # if current_filters:
        #     print(f"=== FILTERS DEBUG ===")
        #     print(f"FILTERS KEYS: {list(current_filters.keys())}")
        #     for k, v in current_filters.items():
        #         print(f"{k}: shape={v.shape if hasattr(v, 'shape') else type(v)}, dtype={v.dtype if hasattr(v, 'dtype') else type(v)}, norm={torch.norm(v):.3f}")
            
        #     if 'phi_global' in current_filters:
        #         phi = current_filters['phi_global']
        #         E_phi = (phi.abs()**2).mean()
        #         print(f"phi_global energy: {E_phi:.4f}")
            
        #     if 'psi' in current_filters:
        #         psi = current_filters['psi']
        #         E_psi = (psi.abs()**2).sum(dim=0).mean()
        #         print(f"psi total energy: {E_psi:.4f}")
            
        #     print("==================")
        #     raise SystemExit(0)

        # 1. Global Presence Validation
        if coeffs is None and current_filters is None and input_x is None: 
            debug_logger.warning("No 'coeffs', 'current_filters', or 'input_x' keys found. Skipping update.")
            # raise ValueError("No 'preds' key found in preds for RestorationMetrics.")
            return

        if coeffs is not None:
            coeffs = self.adapter_metrics(coeffs)
        
        # 2. Coefficient-based updates
        if coeffs is None and \
            set(["sparsity_hoyer", "energy_decay", "anisotropy"]).intersection(self.collection.keys()): 
            debug_logger.warning("Scattering coefficients missing. Skipping coefficient-based metrics.")
        elif not set(["sparsity_hoyer", "energy_decay", "anisotropy"]).intersection(self.collection.keys()):
            debug_logger.warning("Scattering coefficients have not been instantiated. Skipping coefficient-based metrics.")
        else:
            if coeffs is not None:
                debug_logger.info("Updating coefficient-based scattering metrics.")
                self.collection["sparsity_hoyer"].update(self.compute_hoyer_sparsity(coeffs))
                self.collection["energy_decay"].update(self.compute_energy_decay(coeffs))
                self.collection["anisotropy"].update(self.compute_anisotropy(coeffs))
        
        # 3. Preservation updates
        if (coeffs is None or input_x is None) and "energy_preservation" in self.collection.keys(): 
            debug_logger.warning("Input image missing. Skipping energy preservation metric.")
        elif not "energy_preservation" in self.collection.keys(): 
            debug_logger.warning("Energy preservation have not been instantiated. Skipping energy preservation metric.")
        else:
            if coeffs is not None and input_x is not None:
                debug_logger.info("Updating energy preservation metrics.")
                self.collection["energy_preservation"].update(self.compute_energy_preservation(coeffs, input_x))

        # 4. Filter bank updates
        if current_filters is None and "frame_error_global" in self.collection.keys(): 
            debug_logger.warning("current_filters missing. Skipping frame error metric.")
        elif "frame_error_global" not in self.collection.keys(): 
            debug_logger.warning("Frame error have not been instantiated. Skipping energy preservation metric.")
        else:
            if current_filters is not None:
                self.collection["frame_error_global"].update(self.compute_frame_error(current_filters))

        if current_filters is None and "frame_error_local_mse" in self.collection.keys():
            debug_logger.warning("current_filters missing. Skipping local frame error metric.")
        elif "frame_error_local_mse" not in self.collection.keys():
            debug_logger.warning("Local frame error have not been instantiated. Skipping local frame error metric.")
        else:
            psi = current_filters.get('psi') 
            phi_global = current_filters.get('phi')         # Canonical global phi_J
            phi_local = current_filters.get('phi_local')    # Your scale-dependent phi

            if psi is not None and phi_global is not None and phi_local is not None:
                self.collection["frame_error_local_mse"].update(
                    self.compute_localized_frame_error(phi_local, psi)
                )
                self.collection["frame_error_local_var"].update(
                    self.compute_local_frame_variance(phi_local, psi)
                )
                self.collection["frame_error_local_excess"].update(
                    self.compute_local_frame_excess(phi_local, psi)
                )
                self.collection["frame_error_local_coverage"].update(
                    self.compute_local_frame_coverage(phi_local, psi)
                )
            else:
                debug_logger.warning("Either 'phi_global' or 'phi_local' is missing. Skipping local frame metrics metric.")
    
    # -- compute_hoyer_sparsity
    def compute_hoyer_sparsity(self, coeffs: Dict[str, Any]) -> torch.Tensor:
        """
        Computes the Hoyer Sparsity Measure for the coefficient set.

        Formula: H(x) = (sqrt(n) - ||x||_1 / ||x||_2) / (sqrt(n) - 1).

        Parameters
        ----------
        coeffs : Dict[str, Any]
            Dictionary of scattering coefficients.

        Returns
        -------
        torch.Tensor
            Sparsity index in [0, 1].
        """
        # ------------------------------------------------

        # Flatten coefficients while excluding metadata
        # Handle both Dict and single Tensor
        if isinstance(coeffs, dict):
            flat_list = [v.flatten() for k, v in coeffs.items() if isinstance(v, torch.Tensor)]
        elif isinstance(coeffs, torch.Tensor):
            flat_list = [coeffs.flatten()]  # ← Single tensor case (your model)
        else:
            return torch.tensor(0.0)
        
        if not flat_list:
            return torch.tensor(0.0)
        
        x = torch.cat(tuple(flat_list))
        n = x.numel()
        device = x.device
        dtype = x.dtype
        
        if n <= 1: 
            return torch.zeros((), device=device, dtype=dtype)

        l1 = torch.norm(x, p=1)
        l2 = torch.norm(x, p=2)
        if l2 < 1e-8: 
            return torch.tensor(0.0, device=device, dtype=dtype)
    
        sqrt_n = x.new_tensor(n).sqrt()
        numerator = sqrt_n - (l1 / (l2 + 1e-8))
        denominator = sqrt_n - 1 + 1e-8
        sparsity = numerator / denominator
        return torch.clamp(sparsity, 0.0, 1.0)


    # -- compute_energy_decay
    def compute_energy_decay(self, coeffs: Dict[str, Any]) -> torch.Tensor:
        """
        Computes the Energy Decay Rate between second and first orders.

        Parameters
        ----------
        coeffs : Dict[str, Any]
            Dictionary containing 'S1' and 'S2' tensors.

        Returns
        -------
        torch.Tensor
            Ratio ||S2||^2 / ||S1||^2.
        """
        # ------------------------------------------------

        if isinstance(coeffs, dict):
            s1 = coeffs.get('S1', None)
            s2 = coeffs.get('S2', None)
        elif isinstance(coeffs, torch.Tensor):
            in_ch, J, L = self.in_channels, self.J, self.L
            total_C = in_ch * J * L
            C_s0 = in_ch
            C_s1 = total_C
            s1 = coeffs[:, C_s0:C_s0+C_s1, ...] if C_s1 <= total_C else None
            s2 = coeffs[:, C_s0+C_s1:, ...] if total_C > C_s0+C_s1 else None
        else:
            return torch.tensor(0.0)
        
        if s1 is None or s2 is None:
            debug_logger.debug("One or more scattering orders missing for decay calculation.")
            return torch.tensor(0.0)

        e1 = torch.norm(s1)**2 if s1 is not None else torch.tensor(0.0)
        e2 = torch.norm(s2)**2 if s2 is not None else torch.tensor(0.0)
        
        # if e1 < 1e-8:
        #     return torch.tensor(0.0)
        # return e2 / e1
    
        return e2 / (e1 + 1e-8)
    
    
    # -- compute_energy_preservation
    def compute_energy_preservation(self, coeffs: Dict[str, Any], input_img: torch.Tensor) -> torch.Tensor:
        """
        Computes the ratio of total coefficient energy to input signal energy.

        Parameters
        ----------
        coeffs : Dict[str, Any]
            Dictionary of all scattering coefficients.
        input_img : torch.Tensor
            The reference input image.

        Returns
        -------
        torch.Tensor
            The preservation ratio.
        """
        # ------------------------------------------------

        # if isinstance(coeffs, dict) and 'S0' in coeffs:
        #     s0 = coeffs['S0']
        # elif isinstance(coeffs, torch.Tensor) and not isinstance(coeffs, dict):
        #     # Extract S0 block from flat tensor
        #     in_ch = getattr(self, 'in_channels', 1)
        #     s0 = coeffs[:, :in_ch, ...]
        # else:
        #     s0 = torch.zeros_like(input_img)
    
        if isinstance(coeffs, dict):
            # out_energy = sum(torch.norm(v)**2 for v in coeffs.values() if isinstance(v, torch.Tensor))
            out_energy = torch.tensor(0.0, device=input_img.device)
            for v in coeffs.values():
                if isinstance(v, torch.Tensor):
                    out_energy += torch.norm(v)**2
        elif isinstance(coeffs, torch.Tensor):
            out_energy = torch.norm(coeffs)**2  # ← Single tensor total energy
        else:
            return torch.tensor(0.0, device=input_img.device)
        
        # out_energy = torch.tensor(0.0, device=input_img.device)
        # for v in coeffs.values():
        #     if isinstance(v, torch.Tensor):
        #         out_energy += torch.norm(v)**2
        
        in_energy = torch.norm(input_img)**2

        if in_energy < 1e-8:
            return torch.tensor(1.0, device=input_img.device)
    
        return out_energy / in_energy
    
    
    # -- compute_anisotropy
    def compute_anisotropy(self, coeffs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Computes directional anisotropy of the scattering representation.

        Parameters
        ----------
        coeffs : Dict[str, torch.Tensor]
            Dictionary containing 'S2' coefficients.

        Returns
        -------
        torch.Tensor
            Mean directional variance relative to mean energy.
        """
        # ------------------------------------------------

        if isinstance(coeffs, dict):
            s2 = coeffs.get('S2')
        elif isinstance(coeffs, torch.Tensor):
            return torch.tensor(0.0)

        # s2 = coeffs.get('S2')
        if s2 is None: 
            return torch.tensor(0.0)

        # Standard deviation of energy across orientations vs the mean
        energy_per_channel = torch.mean(s2**2, dim=(2, 3)) 
        std_e = torch.std(energy_per_channel, dim=1)
        mean_e = torch.mean(energy_per_channel, dim=1)
        
        return torch.mean(std_e / (mean_e + 1e-8))
    
    
    # -- compute_frame_error
    def compute_frame_error(self, filters: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Computes the spectral tiling error (Littlewood-Paley Condition).

        Parameters
        ----------
        filters : Dict[str, torch.Tensor]
            Dictionary containing Fourier domain 'phi' and 'psi' filters.

        Returns
        -------
        torch.Tensor
            MSE deviation from the ideal identity frame condition.
        """
        # ------------------------------------------------

        phi_hat = filters.get('phi')
        psi_hats = filters.get('psi')
        
        if phi_hat is None or psi_hats is None:
            return torch.tensor(0.0)
        
        device = phi_hat[0].device if isinstance(phi_hat, list) else phi_hat.device
        dtype = phi_hat[0].dtype if isinstance(phi_hat, list) else phi_hat.dtype

        # -- get_energy
        def get_energy(t):
            """Internal energy magnitude helper."""
            if t.is_complex():
                return t.abs()**2
            else:
                return t[..., 0]**2 + t[..., 1]**2

        # Accumulate energy density across frequencies
        E_omega = get_energy(phi_hat)
        
        if isinstance(psi_hats, list):
            for p in psi_hats:
                E_omega = E_omega + get_energy(p)
        else:
            num_psi_filters = psi_hats.shape[0]
            E_omega = E_omega + get_energy(psi_hats).sum(dim=0) / num_psi_filters
            
        one = torch.ones((), device=device, dtype=dtype)
        mse = torch.mean((E_omega - one)**2)
        
        return mse

    def compute_localized_frame_error(self, phi_local: torch.Tensor, psi_hats: torch.Tensor) -> torch.Tensor:
        """Raw MSE for localized phi (reuse existing logic)."""
        return self.compute_frame_error({'phi': phi_local, 'psi': psi_hats})

    def compute_local_frame_variance(self, phi_local: torch.Tensor, psi_hats: torch.Tensor) -> torch.Tensor:
        """Variance of E_omega with localized phi."""
        E_omega = self._build_energy_density(phi_local, psi_hats)
        return torch.var(E_omega)

    def compute_local_frame_excess(self, phi_local: torch.Tensor, psi_hats: torch.Tensor) -> torch.Tensor:
        """Mean excess energy: mean(E_omega - 1)."""
        E_omega = self._build_energy_density(phi_local, psi_hats)
        return torch.mean(E_omega - 1.0)

    def compute_local_frame_coverage(self, phi_local: torch.Tensor, psi_hats: torch.Tensor) -> torch.Tensor:
        """Fraction of frequencies where |E_omega - 1| < epsilon."""
        epsilon = 0.1
        E_omega = self._build_energy_density(phi_local, psi_hats)
        coverage = torch.mean((torch.abs(E_omega - 1.0) < epsilon).float()).item()
        return torch.tensor(coverage, device=E_omega.device, dtype=E_omega.dtype)

    def _build_energy_density(self, phi_hat: torch.Tensor, psi_hats: torch.Tensor) -> torch.Tensor:
        """Helper: reuse get_energy from compute_frame_error."""
        def get_energy(t):
            if t.is_complex():
                return t.abs()**2
            else:
                return t[..., 0]**2 + t[..., 1]**2
        
        E_omega = get_energy(phi_hat)
        if isinstance(psi_hats, list):
            for p in psi_hats:
                E_omega += get_energy(p)
        else:
            E_omega += get_energy(psi_hats).sum(dim=0)
        return E_omega

    def adapter_metrics(self, raw_output):
        """
        Adapts the output to the flat structure expected by Metrics.
        Handles BOTH the nested Dictionary AND the flattened Bottleneck Tensor.
        """
        flat_coeffs = {}

        # ---------------------------------------------------------------------
        # SCENARIO 1: Input is the Flattened Bottleneck Tensor (The "Apocalypse" Output)
        # ---------------------------------------------------------------------
        if isinstance(raw_output, torch.Tensor):
            # We must slice the tensor blindly based on J, L, and in_channels.
            tensor = raw_output
            B, Total_C, H, W = tensor.shape
            
            C = self.in_channels
            L = self.L
            J = self.J
            
            # 1. Extract S0 (First C channels)
            flat_coeffs["S0"] = tensor[:, :C, ...]
            
            # 2. Determine Block Sizes
            # S1 size per scale = C * L
            block_s1 = C * L
            
            # Check if S2 exists by looking at remaining channels
            remaining_channels = Total_C - C
            if J > 0:
                channels_per_scale = remaining_channels // J
            else:
                channels_per_scale = 0

            # S2 size per scale = Total per scale - S1 size
            block_s2 = channels_per_scale - block_s1
            
            # 3. Iterate and Collect
            s1_list = []
            s2_list = []
            
            current_idx = C # Start after S0
            
            for j in range(J):
                # Slice S1
                end_s1 = current_idx + block_s1
                if end_s1 > Total_C: break # Safety break
                s1_list.append(tensor[:, current_idx:end_s1, ...])
                current_idx = end_s1
                
                # Slice S2 (if it exists)
                if block_s2 > 0:
                    end_s2 = current_idx + block_s2
                    s2_list.append(tensor[:, current_idx:end_s2, ...])
                    current_idx = end_s2
            
            # 4. Stack and Assign
            if s1_list:
                flat_coeffs["S1"] = torch.cat(s1_list, dim=1) # Cat along channels
            if s2_list:
                flat_coeffs["S2"] = torch.cat(s2_list, dim=1)
                
            return flat_coeffs

        # ---------------------------------------------------------------------
        # SCENARIO 2: Input is the Dictionary (Standard Output)
        # ---------------------------------------------------------------------
        # Extract S0
        if "S0" in raw_output:
            flat_coeffs["S0"] = raw_output["S0"]
        elif "S" in raw_output and isinstance(raw_output["S"], dict) and "S0" in raw_output["S"]:
            flat_coeffs["S0"] = raw_output["S"]["S0"]

        # CASE A: Output is {"S": {"S1": [...], "S2": [...]}}
        if "S" in raw_output and isinstance(raw_output["S"], dict):
            s_data = raw_output["S"]
            if "S1" in s_data:
                val = s_data["S1"]
                flat_coeffs["S1"] = torch.cat(val, dim=2) if isinstance(val, list) else val
            if "S2" in s_data:
                val = s_data["S2"]
                flat_coeffs["S2"] = torch.cat(val, dim=2) if isinstance(val, list) else val

        # CASE B: Output is {"scale_0": ..., "scale_1": ...}
        elif any(isinstance(k, str) and k.startswith("scale_") for k in raw_output.keys()):
            s1_list = []
            s2_list = []
            # Sort keys to maintain scale order
            scale_keys = sorted([k for k in raw_output.keys() if isinstance(k, str) and k.startswith("scale_")])
            
            for key in scale_keys:
                scale_dict = raw_output[key]
                if "S1" in scale_dict:
                    s1_list.append(scale_dict["S1"])
                if "S2" in scale_dict:
                    val = scale_dict["S2"]
                    if isinstance(val, list): s2_list.extend(val)
                    elif isinstance(val, torch.Tensor): s2_list.append(val)
            
            if s1_list: flat_coeffs["S1"] = torch.cat(s1_list, dim=2)
            if s2_list: flat_coeffs["S2"] = torch.cat(s2_list, dim=2)

        return flat_coeffs

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# BUILDERS
# ---------------------------------------------------------------------

# -- scattering_metrics_standard_builder
def scattering_metrics_standard_builder(**kwargs) -> ScatteringMetrics:
    """
    Builder function to instantiate ScatteringMetrics from project config.

    Parameters
    ----------
    **kwargs : Any
        Dynamic parameters including 'scat_check_frame'.

    Returns
    -------
    ScatteringMetrics
        The constructed physics metric suite.
    """
    # ------------------------------------------------

    semantic_logger.info("Builder: Configuring standard scattering physics metrics.")

    include_frame_error = kwargs.pop('include_frame_error', None)
    if include_frame_error is None:
        debug_logger.warning("No 'include_frame_error' provided. Defaulting to False.")
        include_frame_error = False

    J = kwargs.pop('J', None)
    if J is None:
        debug_logger.warning(f"No passed J parameter value FOR SCATTERING METRIC. Switching to default '3'.")
        semantic_logger.warning(f"No passed J parameter value FOR SCATTERING METRIC. Switching to default '3'.")
        J = 3

    L = kwargs.pop('L', None)
    if L is None:
        debug_logger.warning(f"No passed L parameter value FOR SCATTERING METRIC. Switching to default '8'.")
        semantic_logger.warning(f"No passed L parameter value FOR SCATTERING METRIC. Switching to default '8'.")
        L = 8

    in_channels = kwargs.pop('in_channels', None)
    if in_channels is None:
        debug_logger.error("No passed in_channels parameter value FOR SCATTERING METRIC..")
        semantic_logger.error("No passed in_channels parameter value FOR SCATTERING METRIC..")
        in_channels = 1
    
    model_filters = kwargs.pop('filters', None)
    if model_filters is None and include_frame_error:
        # Fallback for cases where factory is just being initialized (rare)
        # But generally, we expect params here.
        debug_logger.warning("No 'params' found in builder kwargs. Ignoring frame error computation.")
        include_frame_error = False
    
    local_frame_error_metrics = False
    if include_frame_error:
        if model_filters is not None and model_filters.get("phi_local", None) is not None:
            local_frame_error_metrics = True

    debug_logger.debug(f"Resolved builder args -> include_frame_error: {include_frame_error}")

    return ScatteringMetrics(
        model_filters if model_filters is not None else {},
        include_frame_error=include_frame_error,
        local_frame_error_metrics=local_frame_error_metrics,
        J=J,
        L=L,
        in_channels=in_channels,
        **kwargs
    )


_INTERNAL_BUILDERS = {
    "scattering_metrics_standard": scattering_metrics_standard_builder,
}

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# SPECS
# ---------------------------------------------------------------------

VARIANTS: Final[Optional[Dict[str, VariantSpec]]] = {
    "scattering_metrics_standard": VariantSpec(
        id="scattering_metrics",
        name="scattering_metrics_standard",
        label="Standard Scattering Physics",
        description=(
            "Evaluation variant for quantifying the mathematical properties of "
            "scattering transforms. Covers Hoyer sparsity, inter-order energy "
            "decay, and Littlewood-Paley frame conservation."
        ),
        hyperparams=[
        ],
        components=[] 
    ),
}

SPEC: Final[ElementSpec] = ElementSpec(
    kind=KIND_METRIC,
    id="scattering_metrics",
    label="Scattering Physics Metrics",
    description=(
        "Registry of metrics for analyzing the signal processing behavior of "
        "scattering layers. Measures how energy is preserved, spread across scales, "
        "and concentrated in the feature space."
    ),
    variants=VARIANTS,
    default_variant="scattering_metrics_standard",
)

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# FACTORY
# ---------------------------------------------------------------------

# -- ScatteringMetricsFactory
def ScatteringMetricsFactory(
        variant_id: str,
        **kwargs
) -> BaseMetric:
    """
    Public factory dispatcher for scattering physics metrics.

    Parameters
    ----------
    variant_id : str
        The identifier for the requested metric variant.
    **kwargs : Any
        Dynamic parameters passed to the builder.

    Returns
    -------
    BaseMetric
        The constructed scattering metric instance.

    Raises
    ------
    ValueError
        If the variant_id is not registered in the internal builders.
    """
    # ------------------------------------------------

    if variant_id not in _INTERNAL_BUILDERS:
        semantic_logger.error(f"Scattering Metric Variant '{variant_id}' is unknown.")
        raise ValueError(f"Variant '{variant_id}' not found in ScatteringMetrics registry.")
        
    debug_logger.debug(f"Factory dispatching variant: {variant_id}")
    return _INTERNAL_BUILDERS[variant_id](**kwargs)


FACTORY: Final[Callable[..., BaseMetric]] = ScatteringMetricsFactory

# -------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

# -- validate_spec
def validate_spec() -> None:
    """Validates the Scattering ElementSpec against the core framework standards."""
    # ------------------------------------------------
    from ...utils._internal.core import validate_element_spec
    validate_element_spec(SPEC)


# -- validate_variant_spec
def validate_variant_spec(
        variant_id: str,
) -> None:
    """
    Validates a specific scattering variant's specification.

    Parameters
    ----------
    variant_id : str
        The variant key to validate.
    """
    # ------------------------------------------------
    from ...utils._internal.core import validate_variant_spec
    if variant_id not in VARIANTS.keys():
        raise ValueError(
            f"{variant_id} not found in registered Scattering VARIANTS."
        )
    validate_variant_spec(VARIANTS[variant_id]) 


# -- get_spec
def get_spec() -> ElementSpec: 
    """Returns the top-level scattering metric specification."""
    # ------------------------------------------------
    return SPEC


# -- get_variant_spec
def get_variant_spec(variant_id: str) -> Optional[VariantSpec]: 
    """Returns the specification for a specific scattering variant."""
    # ------------------------------------------------
    return VARIANTS.get(variant_id) if (VARIANTS and variant_id in VARIANTS) else None


# -- get_factory
def get_factory() -> Callable[..., BaseMetric]: 
    """Returns the public factory for the scattering metrics."""
    # ------------------------------------------------
    return FACTORY