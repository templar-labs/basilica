//! Canonical multi-vendor accelerator classification (`Nvidia`, `HabanaGaudi`, `AmdRocm`).
//!
//! Single source of truth shared across `basilica-aggregator`, `basilica-autoscaler`,
//! `basilica-api`, `basilica-operator`, `basilica-billing-daemon`, and `basilica-billing`
//! so model canonicalization, K8s extended resource keys, node taints, node labels,
//! CUDA applicability, and quota accounting never drift across services.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Kubernetes node label key stamping the node's accelerator hardware vendor.
///
/// Values: `"nvidia"`, `"habana"`, `"amd"`.
/// Legacy NVIDIA nodes joined before multi-vendor support may lack this label;
/// NVIDIA pods use `NotIn ["habana", "amd"]` for backward compatibility while
/// non-NVIDIA pods strictly require `In ["habana"]` or `In ["amd"]`.
pub const ACCELERATOR_VENDOR_LABEL: &str = "basilica.ai/accelerator-vendor";

/// Supported hardware accelerator vendors in Basilica K3s clusters.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum AcceleratorVendor {
    /// NVIDIA CUDA GPUs (A100, H100, H200, B200, B300, L40S, etc.).
    #[default]
    Nvidia,
    /// Intel Habana Gaudi HPUs (GAUDI2, GAUDI3).
    HabanaGaudi,
    /// AMD Instinct ROCm GPUs (MI300X, MI325X, MI355X).
    AmdRocm,
}

/// Failure when resolving a single `AcceleratorVendor` from a list of GPU models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MixedVendorError {
    /// Two or more models map to different accelerator vendors (e.g. `["A100", "GAUDI2"]`).
    MixedVendors {
        first: AcceleratorVendor,
        second: AcceleratorVendor,
    },
    /// An unrecognized model was combined with a non-NVIDIA vendor model, which is
    /// ambiguous and must fail closed rather than silently routing to either vendor.
    UnknownModelWithNonNvidia {
        vendor: AcceleratorVendor,
        model: String,
    },
}

impl fmt::Display for MixedVendorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MixedVendors { first, second } => write!(
                f,
                "cannot mix accelerator vendors '{}' and '{}' in a single workload or session; \
                 compose heterogeneous fleets using separate per-vendor sessions",
                first.node_label_value(),
                second.node_label_value()
            ),
            Self::UnknownModelWithNonNvidia { vendor, model } => write!(
                f,
                "unrecognized accelerator model '{}' cannot be combined with '{}' models in a single workload",
                model,
                vendor.node_label_value()
            ),
        }
    }
}

impl std::error::Error for MixedVendorError {}

/// Canonical accelerator model tokens in strict specificity order.
///
/// Order is load-bearing: any token MUST appear before every token that is a
/// substring of it (e.g. `"A4000"` before `"A40"`, `"A100"` before `"A10"`,
/// `"L40S"` before `"L40"`, `"GAUDI3"` before `"GAUDI2"`), AND longer
/// multi-vendor tokens (`GAUDI*`, `MI3*X`) MUST appear before 2-character
/// NVIDIA tokens like `"T4"` so strings such as `"AMD Instinct 4x MI300X"`
/// (`AMDINSTINCT4XMI300X`) never collide with `"T4"`.
pub const CANONICAL_ACCELERATOR_MODELS: &[&str] = &[
    // Intel Habana Gaudi HPUs (longest/multi-char first to avoid short-token collisions)
    "GAUDI3", "GAUDI2", // AMD Instinct ROCm GPUs
    "MI355X", "MI325X", "MI300X", // NVIDIA Datacenter — Blackwell / Hopper
    "B300", "B200", "H200", "H100", // NVIDIA Datacenter — Ada
    "L40S", "L40",  // NVIDIA Datacenter — Ampere (A100 before A10)
    "A100", // NVIDIA Workstation / RTX A-series (before A40)
    "A6000", "A5000", "A4000", // NVIDIA Datacenter — Ampere shorter tokens
    "A40", "A30", "A10", // NVIDIA Consumer / Turing
    "4090", "4080", "3090", "T4",
];

/// Map a free-text accelerator model string to its canonical token, if known.
///
/// Uppercases and strips non-alphanumeric characters, then matches the first
/// token in [`CANONICAL_ACCELERATOR_MODELS`].
pub fn canonical_accelerator_model(model: &str) -> Option<&'static str> {
    let upper: String = model
        .to_uppercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect();
    CANONICAL_ACCELERATOR_MODELS
        .iter()
        .find(|token| upper.contains(*token))
        .copied()
}

/// Normalize an accelerator model string for consistent cross-provider matching.
///
/// Examples:
/// - `"GAUDI2 96GB"` -> `"GAUDI2"`
/// - `"Intel Gaudi 2"` -> `"GAUDI2"`
/// - `"AMD Instinct MI300X 192GB"` -> `"MI300X"`
/// - `"NVIDIA A100-SXM4-80GB"` -> `"A100"`
/// - `"RTX 6000 ADA"` -> `"RTX6000ADA"` (unrecognized fallback)
pub fn normalize_accelerator_model(model: &str) -> String {
    if let Some(canon) = canonical_accelerator_model(model) {
        return canon.to_string();
    }
    model
        .to_uppercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

impl AcceleratorVendor {
    /// All supported vendors in canonical order.
    pub const fn all() -> [Self; 3] {
        [Self::Nvidia, Self::HabanaGaudi, Self::AmdRocm]
    }

    /// All Kubernetes extended resource names across supported vendors.
    pub const fn all_k8s_resources() -> [&'static str; 3] {
        ["nvidia.com/gpu", "habana.ai/gaudi", "amd.com/gpu"]
    }

    /// All Kubernetes ResourceQuota request keys across supported vendors.
    pub const fn all_quota_request_keys() -> [&'static str; 3] {
        [
            "requests.nvidia.com/gpu",
            "requests.habana.ai/gaudi",
            "requests.amd.com/gpu",
        ]
    }

    /// All Kubernetes node taint keys across supported vendors.
    pub const fn all_taint_keys() -> [&'static str; 3] {
        ["nvidia.com/gpu", "habana.ai/gaudi", "amd.com/gpu"]
    }

    /// Kubernetes extended resource key advertised by this vendor's device plugin.
    pub const fn k8s_resource_name(self) -> &'static str {
        match self {
            Self::Nvidia => "nvidia.com/gpu",
            Self::HabanaGaudi => "habana.ai/gaudi",
            Self::AmdRocm => "amd.com/gpu",
        }
    }

    /// Kubernetes node taint key applied to nodes of this vendor.
    pub const fn taint_key(self) -> &'static str {
        self.k8s_resource_name()
    }

    /// Kubernetes ResourceQuota request key for this vendor.
    pub const fn quota_request_key(self) -> &'static str {
        match self {
            Self::Nvidia => "requests.nvidia.com/gpu",
            Self::HabanaGaudi => "requests.habana.ai/gaudi",
            Self::AmdRocm => "requests.amd.com/gpu",
        }
    }

    /// Canonical value for the `basilica.ai/accelerator-vendor` node label and
    /// `BASILICA_RL_ACCELERATOR_VENDOR` session environment variable.
    pub const fn node_label_value(self) -> &'static str {
        match self {
            Self::Nvidia => "nvidia",
            Self::HabanaGaudi => "habana",
            Self::AmdRocm => "amd",
        }
    }

    /// Non-NVIDIA vendor label values used by NVIDIA pods' backward-compatible
    /// `NotIn ["habana", "amd"]` anti-affinity rule.
    pub const fn non_nvidia_label_values() -> [&'static str; 2] {
        ["habana", "amd"]
    }

    /// Scheduler `NodeResourcesFit` insufficiency message substring for this vendor.
    pub const fn insufficient_resource_msg(self) -> &'static str {
        match self {
            Self::Nvidia => "Insufficient nvidia.com/gpu",
            Self::HabanaGaudi => "Insufficient habana.ai/gaudi",
            Self::AmdRocm => "Insufficient amd.com/gpu",
        }
    }

    /// Returns `true` if the kube-scheduler message indicates insufficient
    /// capacity for ANY supported accelerator vendor.
    pub fn message_indicates_insufficient_accelerator(msg: &str) -> bool {
        Self::all()
            .iter()
            .any(|v| msg.contains(v.insufficient_resource_msg()))
    }

    /// Whether this vendor uses NVIDIA CUDA drivers and CUDA version floors.
    pub const fn requires_cuda(self) -> bool {
        matches!(self, Self::Nvidia)
    }

    /// Whether this vendor is NVIDIA.
    pub const fn is_nvidia(self) -> bool {
        matches!(self, Self::Nvidia)
    }

    /// Parse a vendor from its `basilica.ai/accelerator-vendor` label value.
    pub fn from_label_value(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "nvidia" => Some(Self::Nvidia),
            "habana" | "habana_gaudi" | "gaudi" => Some(Self::HabanaGaudi),
            "amd" | "amd_rocm" | "rocm" => Some(Self::AmdRocm),
            _ => None,
        }
    }

    /// Parse a vendor from a Kubernetes extended resource name.
    pub fn from_k8s_resource(resource: &str) -> Option<Self> {
        match resource {
            "nvidia.com/gpu" => Some(Self::Nvidia),
            "habana.ai/gaudi" => Some(Self::HabanaGaudi),
            "amd.com/gpu" => Some(Self::AmdRocm),
            _ => None,
        }
    }

    /// Classify a single GPU/HPU model string into its hardware vendor.
    ///
    /// Returns `None` for unknown model strings so callers can choose between
    /// fail-closed rejection and legacy NVIDIA fallback explicitly.
    pub fn from_gpu_model(model: &str) -> Option<Self> {
        let canon = canonical_accelerator_model(model)?;
        match canon {
            "GAUDI2" | "GAUDI3" => Some(Self::HabanaGaudi),
            "MI300X" | "MI325X" | "MI355X" => Some(Self::AmdRocm),
            _ => Some(Self::Nvidia),
        }
    }

    /// Classify a single GPU/HPU model string, falling back to `Nvidia` only for
    /// unrecognized free-text strings (preserving legacy NVIDIA SKUs such as
    /// `"RTX 6000 ADA"`).
    pub fn from_gpu_model_or_nvidia(model: &str) -> Self {
        Self::from_gpu_model(model).unwrap_or(Self::Nvidia)
    }

    /// Resolve a single `AcceleratorVendor` from a list of requested models.
    ///
    /// - Empty list -> `Ok(AcceleratorVendor::Nvidia)` (legacy GPU-agnostic default).
    /// - Single vendor across all known models -> `Ok(vendor)`.
    /// - Mixed vendors (e.g. `["A100", "GAUDI2"]`) -> `Err(MixedVendorError::MixedVendors)`.
    /// - Unknown model mixed with a non-NVIDIA vendor -> `Err(MixedVendorError::UnknownModelWithNonNvidia)`.
    /// - Unknown model(s) alone or with NVIDIA models -> `Ok(AcceleratorVendor::Nvidia)`.
    pub fn from_gpu_models<'a, I>(models: I) -> Result<Self, MixedVendorError>
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut resolved: Option<Self> = None;
        let mut first_unknown: Option<String> = None;

        for raw in models {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            match Self::from_gpu_model(trimmed) {
                Some(v) => {
                    if let Some(prev) = resolved {
                        if prev != v {
                            return Err(MixedVendorError::MixedVendors {
                                first: prev,
                                second: v,
                            });
                        }
                    } else {
                        resolved = Some(v);
                    }
                }
                None => {
                    if first_unknown.is_none() {
                        first_unknown = Some(trimmed.to_string());
                    }
                }
            }
        }

        match (resolved, first_unknown) {
            (Some(v), Some(unknown)) if !v.is_nvidia() => {
                Err(MixedVendorError::UnknownModelWithNonNvidia {
                    vendor: v,
                    model: unknown,
                })
            }
            (Some(v), _) => Ok(v),
            (None, _) => Ok(Self::Nvidia),
        }
    }
}

impl fmt::Display for AcceleratorVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.node_label_value())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalizes_nvidia_gaudi_and_amd_models() {
        assert_eq!(normalize_accelerator_model("GAUDI2 96GB"), "GAUDI2");
        assert_eq!(normalize_accelerator_model("Intel Gaudi 2"), "GAUDI2");
        assert_eq!(normalize_accelerator_model("gaudi-3 128gb"), "GAUDI3");
        assert_eq!(
            normalize_accelerator_model("AMD Instinct MI300X 192GB"),
            "MI300X"
        );
        assert_eq!(normalize_accelerator_model("MI325X"), "MI325X");
        assert_eq!(normalize_accelerator_model("MI355X 288GB"), "MI355X");
        assert_eq!(normalize_accelerator_model("NVIDIA A100-SXM4-80GB"), "A100");
        assert_eq!(normalize_accelerator_model("RTX-A4000"), "A4000");
        assert_eq!(normalize_accelerator_model("A40 48GB PCIE"), "A40");
        assert_eq!(normalize_accelerator_model("L40S"), "L40S");
        assert_eq!(normalize_accelerator_model("RTX 6000 ADA"), "RTX6000ADA");
    }

    #[test]
    fn resolves_vendor_per_model_and_rejects_mixed_vendors() {
        assert_eq!(
            AcceleratorVendor::from_gpu_model("GAUDI2 96GB"),
            Some(AcceleratorVendor::HabanaGaudi)
        );
        assert_eq!(
            AcceleratorVendor::from_gpu_model("GAUDI3"),
            Some(AcceleratorVendor::HabanaGaudi)
        );
        assert_eq!(
            AcceleratorVendor::from_gpu_model("MI300X"),
            Some(AcceleratorVendor::AmdRocm)
        );
        assert_eq!(
            AcceleratorVendor::from_gpu_model("H100"),
            Some(AcceleratorVendor::Nvidia)
        );
        assert_eq!(AcceleratorVendor::from_gpu_model("RTX 6000 ADA"), None);

        assert_eq!(
            AcceleratorVendor::from_gpu_models(["GAUDI2", "GAUDI3"]),
            Ok(AcceleratorVendor::HabanaGaudi)
        );
        assert_eq!(
            AcceleratorVendor::from_gpu_models(["MI300X", "MI325X"]),
            Ok(AcceleratorVendor::AmdRocm)
        );
        assert_eq!(
            AcceleratorVendor::from_gpu_models(["A100", "H100"]),
            Ok(AcceleratorVendor::Nvidia)
        );
        assert_eq!(
            AcceleratorVendor::from_gpu_models(["MI300X", "AMD Instinct 4x MI300X"]),
            Ok(AcceleratorVendor::AmdRocm)
        );
        assert_eq!(
            canonical_accelerator_model("AMD Instinct 4x MI300X"),
            Some("MI300X")
        );
        assert_eq!(
            AcceleratorVendor::from_gpu_models(std::iter::empty::<&str>()),
            Ok(AcceleratorVendor::Nvidia)
        );
        assert!(matches!(
            AcceleratorVendor::from_gpu_models(["A100", "GAUDI2"]),
            Err(MixedVendorError::MixedVendors {
                first: AcceleratorVendor::Nvidia,
                second: AcceleratorVendor::HabanaGaudi,
            })
        ));
        assert!(matches!(
            AcceleratorVendor::from_gpu_models(["GAUDI2", "MI300X"]),
            Err(MixedVendorError::MixedVendors {
                first: AcceleratorVendor::HabanaGaudi,
                second: AcceleratorVendor::AmdRocm,
            })
        ));
        assert!(matches!(
            AcceleratorVendor::from_gpu_models(["GAUDI2", "CUSTOM_UNKNOWN"]),
            Err(MixedVendorError::UnknownModelWithNonNvidia {
                vendor: AcceleratorVendor::HabanaGaudi,
                ..
            })
        ));
    }

    #[test]
    fn k8s_resources_and_cuda_applicability() {
        assert_eq!(
            AcceleratorVendor::Nvidia.k8s_resource_name(),
            "nvidia.com/gpu"
        );
        assert_eq!(
            AcceleratorVendor::HabanaGaudi.k8s_resource_name(),
            "habana.ai/gaudi"
        );
        assert_eq!(
            AcceleratorVendor::AmdRocm.k8s_resource_name(),
            "amd.com/gpu"
        );

        assert!(AcceleratorVendor::Nvidia.requires_cuda());
        assert!(!AcceleratorVendor::HabanaGaudi.requires_cuda());
        assert!(!AcceleratorVendor::AmdRocm.requires_cuda());

        assert!(
            AcceleratorVendor::message_indicates_insufficient_accelerator(
                "0/5 nodes are available: 1 Insufficient habana.ai/gaudi"
            )
        );
        assert!(
            AcceleratorVendor::message_indicates_insufficient_accelerator(
                "0/5 nodes are available: 1 Insufficient amd.com/gpu"
            )
        );
        assert!(
            AcceleratorVendor::message_indicates_insufficient_accelerator(
                "0/5 nodes are available: 1 Insufficient nvidia.com/gpu"
            )
        );
        assert!(
            !AcceleratorVendor::message_indicates_insufficient_accelerator(
                "0/5 nodes are available: 1 Insufficient cpu"
            )
        );
    }
}
