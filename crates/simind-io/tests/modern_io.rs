use ndarray::Array3;
use simind_io::{
    read_nifti_f32, write_mhd_f32, write_nifti_f32, write_spectrum_csv, write_summary_json,
    PhysicsDatabase, SimSpec, SimulationSummary,
};
use std::path::Path;

#[test]
fn embedded_physics_pack_loads_all_tables() {
    let db = PhysicsDatabase::embedded().expect("load embedded physics.pack");
    assert_eq!(db.toc().format_version, 2);
    assert_eq!(db.toc().materials.len(), 90);
    assert_eq!(db.toc().isotopes.len(), 223);
    assert_eq!(db.toc().collimators.len(), 113);
    assert_eq!(db.toc().ct_units.len(), 8);

    let h2o = db.material("h2o").expect("h2o");
    assert!((h2o.density_g_cm3 - 1.0).abs() < 1e-3);
    assert!(h2o.lookup_unmasked(140.0).total > 0.14);

    let nai = db.material("nai").expect("nai");
    assert!(nai.fluorescence_yield[0] > 0.85);

    let tc99m = db.isotope("tc99m").expect("tc99m");
    assert!(!tc99m.lines.is_empty());

    let legp = db.collimator("ge-legp").expect("ge-legp");
    assert!((legp.length_cm - 4.1).abs() < 0.2);
}

#[test]
fn sim_spec_toml_roundtrip_and_example() {
    let db = PhysicsDatabase::embedded().expect("db");
    let example_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simind.toml");
    let spec = SimSpec::from_file(&example_path).expect("parse examples/simind.toml");

    let serialized = spec.to_toml_string().expect("serialize toml");
    let reparsed = SimSpec::from_toml_str(&serialized, "roundtrip").expect("reparse toml");
    assert_eq!(reparsed.simulation.histories, 10_000_000);
    assert_eq!(reparsed.detector.crystal, "nai");

    let (cfg, ini, _erf, _wins) = reparsed.to_engine_configs(&db).expect("lower to engine");
    assert!((cfg.params.photon_energy_kev() - 140.0).abs() < 1e-9);
    assert_eq!(ini.max_scatter_phantom, 3);
}

#[test]
fn nifti_gzip_and_mhd_roundtrip() {
    let mut vol = Array3::<f32>::zeros((4, 6, 8));
    vol[[1, 2, 3]] = 42.5;
    vol[[3, 5, 7]] = -1.25;
    let spacing = [0.44, 0.44, 0.5];

    let tmp_dir = std::env::temp_dir().join("simind_rs_nifti_test");
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    let nii_path = tmp_dir.join("test_vol.nii.gz");
    let mhd_path = tmp_dir.join("test_vol.mhd");

    write_nifti_f32(&nii_path, &vol, spacing).expect("write nii.gz");
    let (loaded, loaded_spacing) = read_nifti_f32(&nii_path).expect("read nii.gz");
    assert_eq!(loaded.dim(), vol.dim());
    assert!((loaded[[1, 2, 3]] - 42.5).abs() < 1e-5);
    assert!((loaded[[3, 5, 7]] - (-1.25)).abs() < 1e-5);
    for k in 0..3 {
        assert!((loaded_spacing[k] - spacing[k]).abs() < 1e-4);
    }

    write_mhd_f32(&mhd_path, &vol, spacing).expect("write mhd");
    assert!(mhd_path.exists());
    assert!(mhd_path.with_extension("raw").exists());
}

#[test]
fn summary_json_and_spectrum_csv_output() {
    let tmp_dir = std::env::temp_dir().join("simind_rs_out_test");
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    let summary = SimulationSummary {
        input_name: "examples/simind.toml".to_owned(),
        output_name: "out".to_owned(),
        total_histories: 1000,
        detector_hits: 3500,
        elapsed_secs: 0.01,
        acceptance_angle_deg: 4.0275,
        initial_weight: 1000.0,
        max_value_spectrum: 1.5,
        max_value_projection: 2.0,
        count_rate_spectrum: 107.0,
        count_rate_ewindow: 47.5,
        scatter_to_primary: 0.64,
        scatter_to_total: 0.39,
        scatter_order_pct: vec![81.5, 16.6, 1.9],
        efficiency_ewindow: 0.428,
        efficiency_spectrum: 0.966,
        sensitivity_cps_mbq: 47.5,
        sensitivity_cpm_uci: 105.45,
        rng_name: "xoshiro256++".to_owned(),
        command_line: "simind-rs examples/simind.toml".to_owned(),
    };
    let json_path = tmp_dir.join("summary.json");
    let csv_path = tmp_dir.join("spectrum.csv");
    write_summary_json(&json_path, &summary).expect("write json");
    write_spectrum_csv(&csv_path, &[0.0, 1.25, 2.5], 0.5).expect("write csv");

    let json_text = std::fs::read_to_string(&json_path).expect("read json");
    assert!(json_text.contains("\"sensitivity_cps_mbq\": 47.5"));
    let csv_text = std::fs::read_to_string(&csv_path).expect("read csv");
    assert!(csv_text.starts_with("channel,energy_kev,counts\n"));
}
