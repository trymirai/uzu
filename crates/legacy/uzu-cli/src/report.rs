//! llama.cpp-style startup report: model, context, estimated KV cache and memory headroom.

use std::path::Path;

use serde_json::Value;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// What the KV cache costs for one model, read from its `config.json`.
#[derive(Debug, PartialEq)]
pub struct KvEstimate {
    pub attention_layers: usize,
    pub total_layers: usize,
    /// Bytes per cached token for all attention layers (int8 codes + bf16 scales).
    pub bytes_per_token: u64,
    /// Layers with a sliding window stop growing at that many tokens.
    pub fixed_bytes: u64,
}

impl KvEstimate {
    pub fn bytes_for(
        &self,
        context: u64,
    ) -> u64 {
        self.fixed_bytes + self.bytes_per_token * context
    }
}

/// `bits` is the code width of the cache (8 today). One bf16 scale is stored per key and head.
pub fn estimate_kv(
    config: &Value,
    context: u64,
    bits: u32,
) -> Option<KvEstimate> {
    let layers = config.pointer("/decoder_config/transformer_config/layer_configs")?.as_array()?;
    let mut estimate = KvEstimate {
        attention_layers: 0,
        total_layers: layers.len(),
        bytes_per_token: 0,
        fixed_bytes: 0,
    };
    for layer in layers {
        let Some(body) = layer.pointer("/mixer/body_config") else {
            continue;
        };
        if body.get("type").and_then(Value::as_str) != Some("AttentionConfig") {
            continue;
        }
        let heads = body.get("num_groups")?.as_u64()?;
        let head_dim = body.get("head_dim")?.as_u64()?;
        // K and V: `bits` per channel plus a 2-byte scale per head.
        let per_token = 2 * heads * (head_dim * u64::from(bits) / 8 + 2);
        estimate.attention_layers += 1;
        match body.get("sliding_window_size").and_then(Value::as_u64) {
            Some(window) => estimate.fixed_bytes += per_token * window.min(context),
            None => estimate.bytes_per_token += per_token,
        }
    }
    Some(estimate)
}

fn total_memory_bytes() -> Option<u64> {
    let out = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

pub struct Report<'a> {
    pub model_dir: &'a str,
    pub alias: Option<&'a str>,
    /// `None` when the context was given as `max` or left at the model default.
    pub context: Option<u64>,
    pub kv_bits: u32,
}

/// Prints the report to stderr. Silent when the model is not a local folder with a config.json.
pub fn print(report: &Report) {
    let dir = Path::new(report.model_dir);
    let Ok(config_text) = std::fs::read_to_string(dir.join("config.json")) else {
        return;
    };
    let Ok(config) = serde_json::from_str::<Value>(&config_text) else {
        return;
    };
    let weights = std::fs::metadata(dir.join("model.safetensors")).map(|meta| meta.len()).unwrap_or(0);

    eprintln!("uzu-cli {}", env!("CARGO_PKG_VERSION"));
    eprintln!("model:    {}", report.model_dir);
    if let Some(alias) = report.alias {
        eprintln!("alias:    {alias}");
    }
    eprintln!("weights:  {:.2} GiB (model.safetensors, memory-mapped)", weights as f64 / GIB);

    let Some(context) = report.context else {
        eprintln!("context:  model default / max (KV cache grows with use, it is not reserved up front)");
        return;
    };
    let Some(kv) = estimate_kv(&config, context, report.kv_bits) else {
        eprintln!("context:  {context} tokens");
        return;
    };
    let kv_full = kv.bytes_for(context);
    eprintln!(
        "kv cache: int{}, {} attention layers of {}, {:.1} KiB/token, {:.2} GiB when {context} tokens are used",
        report.kv_bits,
        kv.attention_layers,
        kv.total_layers,
        kv.bytes_per_token as f64 / 1024.0,
        kv_full as f64 / GIB,
    );
    if let Some(memory) = total_memory_bytes() {
        let needed = weights + kv_full;
        let share = needed as f64 / memory as f64;
        eprintln!(
            "memory:   {:.1} GiB of {:.0} GiB used by weights + full KV cache ({:.0}%)",
            needed as f64 / GIB,
            memory as f64 / GIB,
            share * 100.0
        );
        if share > 0.7 {
            eprintln!(
                "warning: weights + a full {context}-token KV cache take {:.0}% of this machine's memory; \
                 macOS will start swapping and everything will feel slow. Use a smaller -c, a smaller model, or a \
                 smaller KV type",
                share * 100.0
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn config() -> Value {
        let attention = json!({"mixer": {"body_config": {"type": "AttentionConfig", "num_groups": 4, "head_dim": 256}}});
        let delta = json!({"mixer": {"body_config": {"type": "DeltaNetConfig"}}});
        let mut layers = vec![delta; 3];
        layers.push(attention);
        json!({"decoder_config": {"transformer_config": {"layer_configs": layers}}})
    }

    #[test]
    fn counts_only_attention_layers() {
        let kv = estimate_kv(&config(), 1000, 8).unwrap();
        assert_eq!((kv.attention_layers, kv.total_layers), (1, 4));
        // 2 (K,V) * 4 heads * (256 bytes + 2-byte scale)
        assert_eq!(kv.bytes_per_token, 2 * 4 * 258);
        assert_eq!(kv.bytes_for(1000), 2 * 4 * 258 * 1000);
    }

    #[test]
    fn four_bit_codes_halve_the_codes_not_the_scales() {
        let kv = estimate_kv(&config(), 1000, 4).unwrap();
        assert_eq!(kv.bytes_per_token, 2 * 4 * (128 + 2));
    }

    #[test]
    fn sliding_window_layers_stop_growing() {
        let mut value = config();
        value["decoder_config"]["transformer_config"]["layer_configs"][3]["mixer"]["body_config"]["sliding_window_size"] =
            json!(128);
        let kv = estimate_kv(&value, 100_000, 8).unwrap();
        assert_eq!(kv.bytes_per_token, 0);
        assert_eq!(kv.fixed_bytes, 2 * 4 * 258 * 128);
    }
}
