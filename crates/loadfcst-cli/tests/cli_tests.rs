//! Integration tests for the `loadfcst` CLI binary:
//! `demo`, `estimate`, `parity`, `bench`, subcommands, and invalid-argument error exit codes.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use loadfcst_core::io::JsonValue;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_loadfcst")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("loadfcst_cli_test_{prefix}_{pid}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("spawn loadfcst binary")
}

fn json_field<'a>(obj: &'a JsonValue, key: &str) -> &'a JsonValue {
    match obj {
        JsonValue::Object(entries) => entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("missing JSON key '{key}'")),
        _ => panic!("expected JSON object when looking up '{key}'"),
    }
}

fn json_str(val: &JsonValue) -> &str {
    match val {
        JsonValue::String(s) => s.as_str(),
        _ => panic!("expected JSON string, got {val:?}"),
    }
}

fn json_num(val: &JsonValue) -> f64 {
    match val {
        JsonValue::Number(x) => *x,
        JsonValue::Int(i) => *i as f64,
        _ => panic!("expected JSON number, got {val:?}"),
    }
}

#[test]
fn cli_demo_text_and_json_output() {
    let tmp = TempDirGuard::new("demo");
    let out_json = tmp.path("demo.json");

    // Human-readable demo output
    let text_out = run_cli(&["demo", "--synthetic", "720", "--threads", "2"]);
    assert!(
        text_out.status.success(),
        "demo text failed: {}",
        String::from_utf8_lossy(&text_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&text_out.stdout);
    assert!(stdout.contains("Tao Hong (2014) Vanilla"));
    assert!(stdout.contains("Penalized Cubic B-Spline"));
    assert!(stdout.contains("CMIP6 Climate Stress"));

    // JSON output + --output file
    let json_out = run_cli(&[
        "demo",
        "--synthetic",
        "720",
        "--threads",
        "2",
        "--json",
        "--output",
        out_json.to_str().expect("utf8 path"),
    ]);
    assert!(
        json_out.status.success(),
        "demo --json failed: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let file_raw = fs::read_to_string(&out_json).expect("read demo.json");
    let parsed = JsonValue::parse(&file_raw).expect("parse demo.json");
    assert_eq!(json_str(json_field(&parsed, "command")), "demo");
    assert_eq!(json_num(json_field(&parsed, "n_obs")) as usize, 720);
    assert!(json_num(json_field(&parsed, "tao_hong_r_squared")) > 0.85);
    assert!(matches!(json_field(&parsed, "cmip6_impacts"), JsonValue::Array(a) if a.len() == 3));
}

#[test]
fn cli_estimate_synthetic_and_real_eia_panel_csv() {
    let tmp = TempDirGuard::new("estimate");
    let synth_json = tmp.path("est_synth.json");
    let eia_json = tmp.path("est_eia.json");

    let out1 = run_cli(&[
        "estimate",
        "--synthetic",
        "720",
        "--threads",
        "2",
        "--output",
        synth_json.to_str().expect("path"),
    ]);
    assert!(
        out1.status.success(),
        "estimate synthetic failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let doc1 = JsonValue::parse(&fs::read_to_string(&synth_json).expect("read")).expect("json");
    assert_eq!(json_str(json_field(&doc1, "command")), "estimate");
    assert_eq!(
        json_str(json_field(&doc1, "dataset_kind")),
        "hourly_load_temp"
    );
    assert!(json_num(json_field(json_field(&doc1, "tao_hong"), "r_squared")) > 0.85);
    let _ = json_field(&doc1, "penalized_spline");
    let _ = json_field(&doc1, "hdd_cdd");
    let _ = json_field(&doc1, "temperature_bins");
    let _ = json_field(&doc1, "cmip6_stress");

    // Real EIA state monthly panel CSV
    let eia_csv = repo_root()
        .join("benchmarks")
        .join("data")
        .join("eia_state_monthly_panel_real.csv");
    let out2 = run_cli(&[
        "estimate",
        "--input",
        eia_csv.to_str().expect("eia csv"),
        "--threads",
        "2",
        "--output",
        eia_json.to_str().expect("path"),
    ]);
    assert!(
        out2.status.success(),
        "estimate eia failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let doc2 = JsonValue::parse(&fs::read_to_string(&eia_json).expect("read")).expect("json");
    assert_eq!(
        json_str(json_field(&doc2, "dataset_kind")),
        "eia_state_panel"
    );
    assert_eq!(json_num(json_field(&doc2, "n_obs")) as usize, 250);
    assert!(json_num(json_field(&doc2, "r_squared")) > 0.70);
    let _ = json_field(&doc2, "std_errors_driscoll_kraay_l2");
    let _ = json_field(&doc2, "quantiles");
}

#[test]
fn cli_parity_synthetic_and_real_eia_panel_csv() {
    let tmp = TempDirGuard::new("parity");
    let synth_json = tmp.path("parity_synth.json");

    let out1 = run_cli(&[
        "parity",
        "--synthetic",
        "720",
        "--threads",
        "2",
        "--output",
        synth_json.to_str().expect("path"),
    ]);
    assert!(
        out1.status.success(),
        "parity synthetic failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let doc1 = JsonValue::parse(&fs::read_to_string(&synth_json).expect("read")).expect("json");
    assert_eq!(json_str(json_field(&doc1, "command")), "parity");
    let _ = json_field(&doc1, "tao_hong_vanilla");
    let _ = json_field(&doc1, "penalized_spline_fixed");
    let _ = json_field(&doc1, "hdd_cdd_quadratic");
    let _ = json_field(&doc1, "temperature_bins");
    let _ = json_field(&doc1, "multi_quantile_pinball");
    let _ = json_field(&doc1, "dshw_fixed");
    let _ = json_field(&doc1, "cmip6_point_stress");

    // Parity on real EIA CSV emitting directly to stdout
    let eia_csv = repo_root()
        .join("benchmarks")
        .join("data")
        .join("eia_state_monthly_panel_real.csv");
    let out2 = run_cli(&[
        "parity",
        "--input",
        eia_csv.to_str().expect("eia csv"),
        "--threads",
        "2",
    ]);
    assert!(
        out2.status.success(),
        "parity eia failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let doc2 = JsonValue::parse(&String::from_utf8_lossy(&out2.stdout)).expect("stdout json");
    assert_eq!(
        json_str(json_field(&doc2, "dataset_kind")),
        "eia_state_panel"
    );
    let _ = json_field(&doc2, "se_nw_bart_L4");
    let _ = json_field(&doc2, "se_dk_L2");
    let _ = json_field(&doc2, "qr");
}

#[test]
fn cli_bench_synthetic_and_real_eia_panel_csv() {
    let tmp = TempDirGuard::new("bench");
    let bench_json = tmp.path("bench.json");

    let out1 = run_cli(&[
        "bench",
        "--synthetic",
        "504",
        "--runs",
        "2",
        "--threads",
        "2",
        "--output",
        bench_json.to_str().expect("path"),
    ]);
    assert!(
        out1.status.success(),
        "bench synthetic failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let doc1 = JsonValue::parse(&fs::read_to_string(&bench_json).expect("read")).expect("json");
    assert_eq!(json_str(json_field(&doc1, "command")), "bench");
    assert_eq!(json_num(json_field(&doc1, "runs")) as usize, 2);
    assert!(json_num(json_field(&doc1, "cold_ms")) >= 0.0);
    assert!(json_num(json_field(&doc1, "median_ms")) >= 0.0);
    assert!(matches!(json_field(&doc1, "warm_runs_ms"), JsonValue::Array(a) if a.len() == 2));

    let eia_csv = repo_root()
        .join("benchmarks")
        .join("data")
        .join("eia_state_monthly_panel_real.csv");
    let out2 = run_cli(&[
        "bench",
        "--input",
        eia_csv.to_str().expect("eia csv"),
        "--runs",
        "2",
        "--threads",
        "2",
    ]);
    assert!(
        out2.status.success(),
        "bench eia failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let doc2 = JsonValue::parse(&String::from_utf8_lossy(&out2.stdout)).expect("stdout json");
    assert_eq!(
        json_str(json_field(&doc2, "dataset_kind")),
        "eia_state_panel"
    );
}

#[test]
fn cli_help_version_info_and_single_model_subcommands() {
    let help = run_cli(&["--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("PRODUCTION COMMANDS:"));

    let ver = run_cli(&["--version"]);
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).starts_with("loadfcst "));

    let info = run_cli(&["info", "--json"]);
    assert!(info.status.success());
    let info_json = JsonValue::parse(&String::from_utf8_lossy(&info.stdout)).expect("info json");
    assert_eq!(
        json_num(json_field(&info_json, "external_dependencies")) as usize,
        0
    );

    let th = run_cli(&["tao-hong", "--synthetic", "720", "--threads", "2", "--json"]);
    assert!(th.status.success());
    let th_json = JsonValue::parse(&String::from_utf8_lossy(&th.stdout)).expect("th json");
    assert_eq!(json_str(json_field(&th_json, "model")), "tao_hong");

    let bt = run_cli(&[
        "backtest",
        "--folds",
        "4",
        "--horizon",
        "24",
        "--threads",
        "2",
        "--json",
    ]);
    assert!(bt.status.success());
    let bt_json = JsonValue::parse(&String::from_utf8_lossy(&bt.stdout)).expect("bt json");
    assert_eq!(json_num(json_field(&bt_json, "n_folds")) as usize, 4);
}

#[test]
fn cli_invalid_arguments_and_bad_inputs_return_nonzero_exit_code() {
    let tmp = TempDirGuard::new("bad");
    let bad_csv = tmp.path("malformed.csv");
    fs::write(&bad_csv, "col_a,col_b\n1,2\n").expect("write malformed csv");

    let cases: Vec<Vec<&str>> = vec![
        vec!["nonexistent-subcommand"],
        vec!["bench", "--runs", "0"],
        vec!["bench", "--threads", "not_a_number"],
        vec![
            "estimate",
            "--input",
            "/definitely/missing/file_does_not_exist.csv",
        ],
        vec!["estimate", "--input", bad_csv.to_str().expect("path")],
        vec!["tao-hong", "--lag-hours", "99"],
        vec!["parity", "--synthetic", "5"],
    ];

    for args in cases {
        let out = run_cli(&args);
        assert!(
            !out.status.success(),
            "expected non-zero exit for args {args:?}, got success with stdout: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected 'error:' on stderr for {args:?}, got: '{stderr}'"
        );
    }
}
