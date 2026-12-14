//! Integration tests verifying `simind-io` parsers against the live `smc_dir/` and `tutorial/` files.

use simind_io::{aux, collim, cr4, ini, isd, smc};
use std::fs;
use std::path::Path;

const ROOT: &str = "/home/malte/Archive/simind";

#[test]
fn parse_simind_smc_and_roundtrip() {
    let path = Path::new(ROOT).join("simind.smc");
    let cfg = smc::read_smc_file(&path).expect("parse simind.smc");
    assert_eq!(cfg.title, "Test simulation as a benchmark");
    assert!((cfg.params.photon_energy_kev() - 140.0).abs() < 1e-9);
    assert!((cfg.params.detector_thickness_z_cm() - 0.953).abs() < 1e-9);
    assert_eq!(cfg.params.resolved_energy_window_kev(), (126.0, 154.0));
    assert_eq!(cfg.collimator_code(), "ge-legp");
    assert_eq!(cfg.phantom_material_primary(), "h2o");
    assert_eq!(cfg.crystal_material(), "nai");
    assert_eq!(cfg.backscatter_material(), "pmt");
    assert!(cfg.flags.terminal_output());
    assert!(!cfg.flags.write_image());
    assert!(cfg.flags.write_spectrum());
    assert!(cfg.flags.use_collimator());
    assert!(cfg.flags.simulate_backscatter());
    assert!(cfg.flags.simulate_phantom_scatter());
    assert!(cfg.flags.simulate_resolution());

    // Round-trip serialize -> re-parse
    let serialized = smc::format_smc_v2(&cfg);
    let reparsed = smc::parse_smc(&serialized, Path::new("roundtrip.smc")).expect("reparse");
    assert_eq!(cfg.title, reparsed.title);
    assert_eq!(cfg.flags, reparsed.flags);
    assert_eq!(cfg.text_vars, reparsed.text_vars);
    assert_eq!(cfg.data_files, reparsed.data_files);
    for (a, b) in cfg
        .params
        .as_slice()
        .iter()
        .zip(reparsed.params.as_slice().iter())
    {
        assert!((a - b).abs() <= 1e-5 * a.abs().max(1.0), "{a} vs {b}");
    }
}

#[test]
fn parse_all_tutorial_smc_files() {
    let dir = Path::new(ROOT).join("tutorial");
    let mut count = 0;
    for entry in fs::read_dir(dir).expect("read tutorial dir") {
        let p = entry.expect("entry").path();
        if p.extension().and_then(|s| s.to_str()) == Some("smc") {
            let meta = fs::metadata(&p).expect("meta");
            if meta.len() == 0 {
                continue; // jaszak_mw.smc is 0 bytes in original distribution
            }
            let cfg = smc::read_smc_file(&p).expect(&format!("parse {}", p.display()));
            assert!(cfg.params.photon_energy_kev().abs() > 0.0);
            count += 1;
        }
    }
    assert!(count >= 12, "expected at least 12 non-empty tutorial .smc files, got {count}");
}

#[test]
fn parse_simind_ini_and_ctunits() {
    let smc_dir = Path::new(ROOT).join("smc_dir");
    let ini_cfg = ini::read_ini_file(smc_dir.join("simind.ini")).expect("parse simind.ini");
    assert_eq!(ini_cfg.print_interval_k, 1000);
    assert_eq!(ini_cfg.max_scatter_phantom, 3);
    assert_eq!(ini_cfg.max_scatter_backscatter, 10);
    assert!(ini_cfg.linear_theta_sampling);
    assert_eq!(ini_cfg.default_collimator_material, "pb_sb2");
    assert_eq!(ini_cfg.spe_delimiter, ';');

    let ct_units = ini::read_ct_units(smc_dir.join("ctunits.ini")).expect("parse ctunits.ini");
    assert_eq!(ct_units.len(), 8);
    assert!((ct_units[3].effective_energy_kev - 58.1).abs() < 1e-9);
}

#[test]
fn parse_all_cr4_and_isd_files() {
    let smc_dir = Path::new(ROOT).join("smc_dir");
    let mut cr4_count = 0;
    let mut isd_count = 0;
    for entry in fs::read_dir(&smc_dir).expect("read smc_dir") {
        let p = entry.expect("entry").path();
        match p.extension().and_then(|s| s.to_str()) {
            Some("cr4") => {
                let tbl = cr4::read_cr4_file(&p).expect(&format!("parse {}", p.display()));
                assert!(tbl.photo.len() >= 1000);
                cr4_count += 1;
            }
            Some("isd") => {
                let iso = isd::read_isd_file(&p).expect(&format!("parse {}", p.display()));
                assert!(!iso.lines.is_empty());
                isd_count += 1;
            }
            _ => {}
        }
    }
    assert_eq!(cr4_count, 90);
    assert_eq!(isd_count, 223);
}

#[test]
fn parse_collim_db_and_aux_files() {
    let smc_dir = Path::new(ROOT).join("smc_dir");
    let cols = collim::read_collim_db(smc_dir.join("collim.col")).expect("parse collim.col");
    assert!(cols.len() > 50);
    let legp = collim::find_collimator(&cols, "ge-legp").expect("ge-legp present");
    assert!((legp.hole_diam_cm - 0.25).abs() < 1e-9);
    assert!((legp.length_cm - 4.1).abs() < 1e-9);

    let erf = aux::read_erf_file(smc_dir.join("simind.erf")).expect("parse simind.erf");
    assert_eq!(erf.model_id, 2);

    let mut ranmar = aux::read_ranmar_state(smc_dir.join("ranmar.num")).expect("parse ranmar.num");
    let v = simind_core::SimRng::uniform(&mut ranmar);
    assert!((0.0..1.0).contains(&v));

    let tut = Path::new(ROOT).join("tutorial");
    let wins = aux::read_win_file(tut.join("jaszak.win")).expect("parse jaszak.win");
    assert_eq!(wins.len(), 7);
    let spheres = aux::read_jaszak_inp(tut.join("jaszak.inp")).expect("parse jaszak.inp");
    assert_eq!(spheres.len(), 6);
    let organs = aux::read_zub_file(tut.join("phantom.zub")).expect("parse phantom.zub");
    assert!(organs.len() > 40);
}
