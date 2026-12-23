// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Regression tests for Qwen4 Prefill Lane SM partition reservations.

use onecat_ops::DeviceInfo;

use crate::{EngineConfig, ModelConfig, PrefillLanePlan};

const GIB: u64 = 1024 * 1024 * 1024;

fn v100_32gb(sm_count: i32) -> DeviceInfo {
    DeviceInfo {
        device_id: 0,
        sm_major: 7,
        sm_minor: 0,
        sm_count,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * GIB,
        free_vram_bytes: 20 * GIB,
        nvlink_peers_mask: 0b1110,
        ecc_uncorrected: 0,
        name: "Tesla V100-PCIE-32GB".into(),
    }
}

fn qwen4_35b_config() -> ModelConfig {
    ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe",
        "vocab_size": 248320,
        "hidden_size": 2048,
        "intermediate_size": 512,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8
    }))
    .expect("qwen4 35b config")
}

#[test]
fn qwen4_tp2_and_tp1_reserve_64_main_sms_for_qsa_coop_merge_replay() {
    let gpu_80 = v100_32gb(80);
    let qwen4_cfg = qwen4_35b_config();

    for tp_size in [2usize, 1usize] {
        let cfg = EngineConfig {
            tp_size,
            max_concurrency: 16,
            ..EngineConfig::default()
        };
        let plan = PrefillLanePlan::resolve_for_plan(&cfg, &gpu_80, &qwen4_cfg, true, 12 * GIB);
        assert!(plan.enabled, "expected Qwen4 TP={tp_size} lane enabled");
        assert_eq!(plan.restricted_sms, 16);
        assert_eq!(plan.decode_reserved_sms(), 64);
        assert_eq!(plan.chunk_restricted, 512);
    }

    // A 64-SM SM70 GPU cannot reserve 64 Main SMs and still give Prefill Lane >= min_sm (8).
    let gpu_64 = v100_32gb(64);
    let cfg_tp2 = EngineConfig {
        tp_size: 2,
        max_concurrency: 16,
        ..EngineConfig::default()
    };
    let disabled = PrefillLanePlan::resolve_for_plan(&cfg_tp2, &gpu_64, &qwen4_cfg, true, 12 * GIB);
    assert!(!disabled.enabled);
    assert!(
        disabled
            .disabled_reason
            .as_deref()
            .is_some_and(|r| r.contains("64-SM Qwen4"))
    );
}
