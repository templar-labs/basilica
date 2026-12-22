//! Kubernetes resource quantity parsing utilities
//!
//! This module provides functions for parsing and formatting Kubernetes resource
//! quantities such as CPU (millicores) and memory (bytes).

use tracing::warn;

/// Parse a Kubernetes CPU resource string to millicores.
///
/// Accepts formats:
/// - Millicores: "500m" -> 500
/// - Cores (integer): "2" -> 2000
/// - Cores (decimal): "0.5" -> 500
///
/// Returns 0 on parse failure with warning log.
pub fn parse_cpu_to_milli(cpu: &str) -> i64 {
    let cpu = cpu.trim();
    if cpu.is_empty() {
        return 0;
    }
    if cpu.ends_with('m') {
        let value = cpu.trim_end_matches('m');
        match value.parse::<i64>() {
            Ok(v) => v,
            Err(_) => {
                warn!("Failed to parse CPU millicores: {}", cpu);
                0
            }
        }
    } else if cpu.contains('.') {
        match cpu.parse::<f64>() {
            Ok(v) => (v * 1000.0).round() as i64,
            Err(_) => {
                warn!("Failed to parse CPU cores (float): {}", cpu);
                0
            }
        }
    } else {
        match cpu.parse::<i64>() {
            Ok(v) => v.saturating_mul(1000),
            Err(_) => {
                warn!("Failed to parse CPU cores: {}", cpu);
                0
            }
        }
    }
}

/// Parse a GPU count string to integer, supporting fractional values.
///
/// Accepts formats:
/// - Integer: "2" -> 2
/// - Fractional: "0.5" -> 1 (rounds up)
///
/// Returns 0 on parse failure with warning log.
pub fn parse_gpu_count(gpu: &str) -> u32 {
    let gpu = gpu.trim();
    if gpu.is_empty() {
        return 0;
    }
    if gpu.contains('.') {
        match gpu.parse::<f64>() {
            Ok(v) => v.ceil() as u32,
            Err(_) => {
                warn!("Failed to parse GPU count (float): {}", gpu);
                0
            }
        }
    } else {
        match gpu.parse::<u32>() {
            Ok(v) => v,
            Err(_) => {
                warn!("Failed to parse GPU count: {}", gpu);
                0
            }
        }
    }
}

/// Parse a Kubernetes memory resource string to bytes.
///
/// Accepts formats:
/// - Binary units: "Ki", "Mi", "Gi", "Ti" (1024-based)
/// - Decimal units: "K"/"k", "M", "G", "T" (1000-based)
/// - Raw bytes: "1073741824"
///
/// Returns 0 on parse failure with warning log.
pub fn parse_memory_to_bytes(memory: &str) -> i64 {
    let memory = memory.trim();
    if memory.is_empty() {
        return 0;
    }

    let parse_with_warn = |value: &str, unit: &str| -> i64 {
        match value.parse::<i64>() {
            Ok(v) => v,
            Err(_) => {
                warn!(
                    "Failed to parse memory value '{}' with unit '{}'",
                    value, unit
                );
                0
            }
        }
    };

    if memory.ends_with("Ki") {
        parse_with_warn(memory.trim_end_matches("Ki"), "Ki").saturating_mul(1024)
    } else if memory.ends_with("Mi") {
        parse_with_warn(memory.trim_end_matches("Mi"), "Mi").saturating_mul(1024 * 1024)
    } else if memory.ends_with("Gi") {
        parse_with_warn(memory.trim_end_matches("Gi"), "Gi").saturating_mul(1024 * 1024 * 1024)
    } else if memory.ends_with("Ti") {
        parse_with_warn(memory.trim_end_matches("Ti"), "Ti")
            .saturating_mul(1024_i64 * 1024 * 1024 * 1024)
    } else if memory.ends_with('T') {
        parse_with_warn(memory.trim_end_matches('T'), "T")
            .saturating_mul(1000_i64 * 1000 * 1000 * 1000)
    } else if memory.ends_with('K') || memory.ends_with('k') {
        parse_with_warn(memory.trim_end_matches(['K', 'k']), "K").saturating_mul(1000)
    } else if memory.ends_with('M') {
        parse_with_warn(memory.trim_end_matches('M'), "M").saturating_mul(1000 * 1000)
    } else if memory.ends_with('G') {
        parse_with_warn(memory.trim_end_matches('G'), "G").saturating_mul(1000 * 1000 * 1000)
    } else {
        match memory.parse() {
            Ok(v) => v,
            Err(_) => {
                warn!("Failed to parse memory value: {}", memory);
                0
            }
        }
    }
}

/// Error from strict Kubernetes quantity parsing.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QuantityError {
    #[error("quantity is empty")]
    Empty,
    #[error("invalid quantity '{0}'")]
    Invalid(String),
    #[error("quantity '{0}' must not be negative")]
    Negative(String),
    #[error("quantity '{0}' is out of range")]
    OutOfRange(String),
}

/// Parse a Kubernetes quantity to `scale` units, rounding up.
///
/// Implements the apimachinery grammar: optional sign, decimal digits with an
/// optional fractional part, then one suffix: binary SI (`Ki Mi Gi Ti Pi Ei`),
/// decimal SI (`n u m k M G T P E`, or none), or a decimal exponent
/// (`e<int>` / `E<int>`). `scale` is the multiplier of the base unit the result
/// is expressed in (1000 for millicores, 1 for bytes).
fn parse_quantity(input: &str, scale: u128) -> Result<i64, QuantityError> {
    let raw = input.trim();
    if raw.is_empty() {
        return Err(QuantityError::Empty);
    }
    let invalid = || QuantityError::Invalid(input.to_string());
    let range = || QuantityError::OutOfRange(input.to_string());

    let (negative, body) = match raw.as_bytes()[0] {
        b'-' => (true, &raw[1..]),
        b'+' => (false, &raw[1..]),
        _ => (false, raw),
    };

    let num_end = body
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(body.len());
    let (number, suffix) = body.split_at(num_end);
    let (int_part, frac_part) = match number.split_once('.') {
        Some((i, f)) => (i, f),
        None => (number, ""),
    };
    if (int_part.is_empty() && frac_part.is_empty())
        || frac_part.contains('.')
        || !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(invalid());
    }
    if frac_part.len() > 30 || int_part.len() > 30 {
        return Err(range());
    }

    // mantissa = digits without the dot; value = mantissa / 10^frac_len * mult
    let digits = format!("{int_part}{frac_part}");
    let mantissa: u128 = digits.parse().map_err(|_| range())?;

    // multiplier as (numerator, denominator)
    let (mut mul_num, mut mul_den): (u128, u128) = (1, 1);
    match suffix {
        "" => {}
        "Ki" => mul_num = 1 << 10,
        "Mi" => mul_num = 1 << 20,
        "Gi" => mul_num = 1 << 30,
        "Ti" => mul_num = 1 << 40,
        "Pi" => mul_num = 1 << 50,
        "Ei" => mul_num = 1 << 60,
        "n" => mul_den = 1_000_000_000,
        "u" => mul_den = 1_000_000,
        "m" => mul_den = 1_000,
        "k" => mul_num = 1_000,
        "M" => mul_num = 1_000_000,
        "G" => mul_num = 1_000_000_000,
        "T" => mul_num = 1_000_000_000_000,
        "P" => mul_num = 1_000_000_000_000_000,
        "E" => mul_num = 1_000_000_000_000_000_000,
        exp if exp.starts_with('e') || exp.starts_with('E') => {
            let e: i32 = exp[1..].parse().map_err(|_| invalid())?;
            if !(-30..=30).contains(&e) {
                return Err(range());
            }
            if e >= 0 {
                mul_num = 10u128.checked_pow(e as u32).ok_or_else(range)?;
            } else {
                mul_den = 10u128.checked_pow((-e) as u32).ok_or_else(range)?;
            }
        }
        _ => return Err(invalid()),
    }

    let den = 10u128
        .checked_pow(frac_part.len() as u32)
        .and_then(|d| d.checked_mul(mul_den))
        .ok_or_else(range)?;
    let num = mantissa
        .checked_mul(mul_num)
        .and_then(|n| n.checked_mul(scale))
        .ok_or_else(range)?;
    // Round up, as Kubernetes does when a quantity is finer than the unit.
    let value = num / den + u128::from(num % den != 0);
    let value = i64::try_from(value).map_err(|_| range())?;

    if negative && value != 0 {
        return Err(QuantityError::Negative(input.to_string()));
    }
    Ok(value)
}

/// Strict CPU quantity to millicores. Unlike [`parse_cpu_to_milli`] an
/// unparseable value is an error, never 0.
pub fn try_parse_cpu_to_milli(cpu: &str) -> Result<i64, QuantityError> {
    parse_quantity(cpu, 1000)
}

/// Strict memory/storage quantity to bytes. Unlike [`parse_memory_to_bytes`]
/// an unparseable value is an error, never 0.
pub fn try_parse_memory_to_bytes(memory: &str) -> Result<i64, QuantityError> {
    parse_quantity(memory, 1)
}

/// Format bytes as human-readable Kubernetes memory quantity.
///
/// Returns the largest appropriate binary unit (Gi, Mi, Ki, or raw bytes).
pub fn format_bytes(bytes: i64) -> String {
    const GI: i64 = 1024 * 1024 * 1024;
    const MI: i64 = 1024 * 1024;
    const KI: i64 = 1024;

    if bytes >= GI {
        format!("{}Gi", bytes / GI)
    } else if bytes >= MI {
        format!("{}Mi", bytes / MI)
    } else if bytes >= KI {
        format!("{}Ki", bytes / KI)
    } else {
        format!("{}", bytes)
    }
}

/// Format millicores as human-readable Kubernetes CPU quantity.
///
/// Returns cores format for whole numbers (>=1000m), otherwise millicores.
/// Examples: 2000 -> "2", 500 -> "500m", 1500 -> "1500m"
pub fn format_milli_cpu(milli: i64) -> String {
    if milli >= 1000 && milli % 1000 == 0 {
        format!("{}", milli / 1000)
    } else {
        format!("{}m", milli)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_cpu_millicores() {
        assert_eq!(parse_cpu_to_milli("500m"), 500);
        assert_eq!(parse_cpu_to_milli("1000m"), 1000);
        assert_eq!(parse_cpu_to_milli("100m"), 100);
        assert_eq!(parse_cpu_to_milli("0m"), 0);
    }

    #[test]
    fn test_parse_cpu_cores() {
        assert_eq!(parse_cpu_to_milli("1"), 1000);
        assert_eq!(parse_cpu_to_milli("2"), 2000);
        assert_eq!(parse_cpu_to_milli("4"), 4000);
        assert_eq!(parse_cpu_to_milli("0"), 0);
    }

    #[test]
    fn test_parse_cpu_with_whitespace() {
        assert_eq!(parse_cpu_to_milli("  500m  "), 500);
        assert_eq!(parse_cpu_to_milli("  2  "), 2000);
    }

    #[test]
    fn test_parse_cpu_invalid() {
        assert_eq!(parse_cpu_to_milli("invalid"), 0);
        assert_eq!(parse_cpu_to_milli(""), 0);
        assert_eq!(parse_cpu_to_milli("abc"), 0);
    }

    #[test]
    fn test_parse_memory_binary_units() {
        assert_eq!(parse_memory_to_bytes("1Ki"), 1024);
        assert_eq!(parse_memory_to_bytes("1Mi"), 1024 * 1024);
        assert_eq!(parse_memory_to_bytes("1Gi"), 1024 * 1024 * 1024);
        assert_eq!(parse_memory_to_bytes("512Mi"), 512 * 1024 * 1024);
        assert_eq!(parse_memory_to_bytes("2Gi"), 2 * 1024 * 1024 * 1024);
    }

    #[test]
    fn test_parse_memory_decimal_units() {
        assert_eq!(parse_memory_to_bytes("1K"), 1000);
        assert_eq!(parse_memory_to_bytes("1k"), 1000);
        assert_eq!(parse_memory_to_bytes("1M"), 1000 * 1000);
        assert_eq!(parse_memory_to_bytes("1G"), 1000 * 1000 * 1000);
        assert_eq!(parse_memory_to_bytes("1T"), 1000_i64 * 1000 * 1000 * 1000);
        assert_eq!(
            parse_memory_to_bytes("2T"),
            2 * 1000_i64 * 1000 * 1000 * 1000
        );
    }

    #[test]
    fn test_parse_memory_raw_bytes() {
        assert_eq!(parse_memory_to_bytes("1024"), 1024);
        assert_eq!(parse_memory_to_bytes("1073741824"), 1073741824);
    }

    #[test]
    fn test_parse_memory_with_whitespace() {
        assert_eq!(parse_memory_to_bytes("  512Mi  "), 512 * 1024 * 1024);
    }

    #[test]
    fn test_parse_memory_invalid() {
        assert_eq!(parse_memory_to_bytes("invalid"), 0);
        assert_eq!(parse_memory_to_bytes(""), 0);
    }

    #[test]
    fn test_format_bytes_gi() {
        assert_eq!(format_bytes(1024 * 1024 * 1024), "1Gi");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2Gi");
    }

    #[test]
    fn test_format_bytes_mi() {
        assert_eq!(format_bytes(512 * 1024 * 1024), "512Mi");
        assert_eq!(format_bytes(1024 * 1024), "1Mi");
    }

    #[test]
    fn test_format_bytes_ki() {
        assert_eq!(format_bytes(512 * 1024), "512Ki");
        assert_eq!(format_bytes(1024), "1Ki");
    }

    #[test]
    fn test_format_bytes_raw() {
        assert_eq!(format_bytes(512), "512");
        assert_eq!(format_bytes(100), "100");
        assert_eq!(format_bytes(0), "0");
    }

    #[test]
    fn test_cpu_overflow_protection() {
        // Large value that could overflow without saturating_mul
        let large = parse_cpu_to_milli("9223372036854775");
        // The result is close to i64::MAX due to integer core -> milli conversion
        assert!(large > 0); // Should not overflow to negative
        assert!(large >= 9223372036854775000); // Should be very large
    }

    #[test]
    fn test_memory_overflow_protection() {
        // Large Ti value that could overflow
        let large = parse_memory_to_bytes("8388608Ti");
        assert_eq!(large, i64::MAX); // Should saturate to MAX
    }

    #[test]
    fn test_parse_cpu_float_cores() {
        assert_eq!(parse_cpu_to_milli("0.5"), 500);
        assert_eq!(parse_cpu_to_milli("1.5"), 1500);
        assert_eq!(parse_cpu_to_milli("0.25"), 250);
        assert_eq!(parse_cpu_to_milli("2.0"), 2000);
    }

    #[test]
    fn test_parse_gpu_count_integer() {
        assert_eq!(parse_gpu_count("1"), 1);
        assert_eq!(parse_gpu_count("2"), 2);
        assert_eq!(parse_gpu_count("8"), 8);
        assert_eq!(parse_gpu_count("0"), 0);
    }

    #[test]
    fn test_parse_gpu_count_fractional() {
        assert_eq!(parse_gpu_count("0.5"), 1);
        assert_eq!(parse_gpu_count("0.1"), 1);
        assert_eq!(parse_gpu_count("1.5"), 2);
        assert_eq!(parse_gpu_count("2.3"), 3);
    }

    #[test]
    fn test_parse_gpu_count_invalid() {
        assert_eq!(parse_gpu_count(""), 0);
        assert_eq!(parse_gpu_count("invalid"), 0);
    }

    #[test]
    fn test_format_milli_cpu() {
        assert_eq!(format_milli_cpu(500), "500m");
        assert_eq!(format_milli_cpu(1000), "1");
        assert_eq!(format_milli_cpu(2000), "2");
        assert_eq!(format_milli_cpu(1500), "1500m");
        assert_eq!(format_milli_cpu(250), "250m");
    }

    #[test]
    fn strict_cpu_matches_kubernetes_grammar() {
        for (input, milli) in [
            ("500m", 500),
            ("2", 2000),
            ("0.5", 500),
            ("1.5", 1500),
            ("1e2", 100_000),
            ("1E1", 10_000),
            ("2k", 2_000_000),
            ("100000u", 100),
            ("1500000n", 2), // rounds up like Kubernetes
            ("0", 0),
            ("+3", 3000),
            ("  250m ", 250),
        ] {
            assert_eq!(try_parse_cpu_to_milli(input), Ok(milli), "{input}");
        }
    }

    #[test]
    fn strict_memory_matches_kubernetes_grammar() {
        for (input, bytes) in [
            ("1Ki", 1024),
            ("1.5Gi", 1_610_612_736),
            ("64e9", 64_000_000_000),
            ("1Pi", 1 << 50),
            ("2k", 2000),
            ("129M", 129_000_000),
            ("128974848", 128_974_848),
            ("1e3", 1000),
            ("0.5Ki", 512),
        ] {
            assert_eq!(try_parse_memory_to_bytes(input), Ok(bytes), "{input}");
        }
    }

    #[test]
    fn strict_parsing_rejects_garbage_instead_of_returning_zero() {
        for bad in [
            "", "  ", "abc", "1x", "1.2.3", ".", "1e", "1e999", "Gi", "1 Gi", "1GiB", "--1", "1Mi2",
        ] {
            assert!(try_parse_memory_to_bytes(bad).is_err(), "{bad:?}");
            assert!(try_parse_cpu_to_milli(bad).is_err(), "{bad:?}");
        }
        assert!(matches!(
            try_parse_cpu_to_milli("-1"),
            Err(QuantityError::Negative(_))
        ));
        assert!(matches!(
            try_parse_memory_to_bytes("8Ei"),
            Err(QuantityError::OutOfRange(_))
        ));
        assert!(matches!(
            try_parse_memory_to_bytes("99999999999999999999Ei"),
            Err(QuantityError::OutOfRange(_))
        ));
    }

    #[test]
    fn lenient_parsers_still_silently_return_zero_for_the_forms_kubernetes_accepts() {
        // Documents why billing and quota must use the strict parsers.
        assert_eq!(parse_cpu_to_milli("1e2"), 0);
        assert_eq!(parse_memory_to_bytes("1.5Gi"), 0);
        assert_eq!(parse_memory_to_bytes("1Pi"), 0);
    }
}
