use byteorder::{LittleEndian, WriteBytesExt};
use flate2::{write::GzEncoder, Compression};
use ndarray::Array3;
use simind_core::{
    CollimatorRoutine, CtUnit, HoleShape, IsotopeLine, IsotopeTable, MaterialRecord, PackEntry,
    PhantomType, PhysicsPack, PhysicsPackToc, SourceType,
};
use simind_io::{
    read_nifti_f32, spec::JaszczakSphereSpec, write_mhd_f32, write_nifti_f32, write_spectrum_csv,
    write_summary_json, PhysicsDatabase, Result, SimSpec, SimulationSummary,
};
use std::io::{Cursor, Write};
use std::path::Path;

fn gzip_vec(data: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
    let _ = enc.write_all(data);
    enc.finish().unwrap_or_default()
}

#[test]
fn embedded_physics_pack_loads_and_validates_all_tables() -> Result<()> {
    let db = PhysicsDatabase::embedded()?;
    assert_eq!(db.toc().format_version, 2);
    assert_eq!(db.toc().materials.len(), 90);
    assert_eq!(db.toc().isotopes.len(), 223);
    assert_eq!(db.toc().collimators.len(), 113);
    assert_eq!(db.toc().ct_units.len(), 8);

    // Every embedded material table must satisfy CrossSectionTable::validate() and positive density
    let h2o = db.material(" H2O ")?;
    assert!(h2o.validate().is_ok());
    assert!((h2o.density_g_cm3 - 1.0).abs() < 1e-3);
    assert!(h2o.lookup_unmasked(140.0).total > 0.14);

    let nai = db.material("nai")?;
    assert!(nai.fluorescence_yield[0] > 0.85);

    let tc99m = db.isotope(" TC99M ")?;
    assert!(tc99m.lines.iter().any(|l| l.abundance > 0.8));

    let legp = db.collimator(" GE-LEGP ")?;
    assert!((legp.length_cm - 4.1).abs() < 0.2);

    assert!(db.ct_unit(4).is_some());
    assert!(db.ct_unit(9999).is_none());

    // Unknown lookup rejections
    assert!(db.material("unobtainium").is_err());
    assert!(db.isotope("tc999z").is_err());
    assert!(db.collimator("no-such-collimator").is_err());
    Ok(())
}

#[test]
fn physics_pack_v2_roundtrip_and_corruption_resilience() -> Result<()> {
    let db_emb = PhysicsDatabase::embedded()?;
    let h2o_table = db_emb.material("h2o")?;
    let pack = PhysicsPack {
        format_version: 2,
        materials: vec![MaterialRecord::from_table(&h2o_table)],
        isotopes: vec![IsotopeTable {
            name: "test_iso".to_owned(),
            halflife_hours: 6.0,
            energy_levels: 2,
            lines: vec![IsotopeLine {
                energy_kev: 140.5,
                abundance: 0.89,
                level_from: 1,
                level_to: 0,
                is_primary_peak: true,
            }],
        }],
        collimators: vec![db_emb.collimator("ge-legp")?.clone()],
        ct_units: vec![CtUnit {
            id: 1,
            kvp: 120,
            effective_energy_kev: 70.0,
            manufacturer: "TestCT".to_owned(),
        }],
    };

    let tmp_dir = std::env::temp_dir().join("simind_rs_pack_v2_test");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let pack_path = tmp_dir.join("custom.pack");

    // Round-trip invariant: write_v2 -> from_file reproduces exact material, isotope, collimator, ct_unit
    PhysicsDatabase::write_v2(&pack_path, &pack)?;
    let db = PhysicsDatabase::from_file(&pack_path)?;
    assert!((db.material("h2o")?.density_g_cm3 - h2o_table.density_g_cm3).abs() < 1e-5);
    assert_eq!(db.isotope("test_iso")?.lines.len(), 1);
    assert_eq!(db.collimator("ge-legp")?.code.to_ascii_lowercase(), "ge-legp");
    assert_eq!(db.ct_unit(1).map(|u| u.kvp), Some(120));

    // Error paths: missing file & unwriteable path
    assert!(PhysicsDatabase::from_file(tmp_dir.join("missing.pack")).is_err());
    assert!(PhysicsDatabase::write_v2(tmp_dir.join("no_dir/out.pack"), &pack).is_err());

    // Corrupt header (< 8 bytes or bad magic)
    let bad_hdr = tmp_dir.join("bad_hdr.pack");
    let _ = std::fs::write(&bad_hdr, b"BAD!");
    assert!(PhysicsDatabase::from_file(&bad_hdr).is_err());

    // Truncated ToC length exceeding file
    let trunc_toc = tmp_dir.join("trunc_toc.pack");
    let mut buf = Vec::from(&b"SPK2"[..]);
    let _ = buf.write_u32::<LittleEndian>(9999);
    let _ = std::fs::write(&trunc_toc, &buf);
    assert!(PhysicsDatabase::from_file(&trunc_toc).is_err());

    // Corrupt gzip ToC
    let bad_gz_toc = tmp_dir.join("bad_gz_toc.pack");
    let mut buf = Vec::from(&b"SPK2"[..]);
    let _ = buf.write_u32::<LittleEndian>(4);
    buf.extend_from_slice(b"xxxx");
    let _ = std::fs::write(&bad_gz_toc, &buf);
    assert!(PhysicsDatabase::from_file(&bad_gz_toc).is_err());

    // Valid gzip ToC containing invalid postcard bytes
    let bad_pc_toc = tmp_dir.join("bad_pc_toc.pack");
    let gz_junk = gzip_vec(&[0xFF, 0xFF, 0xFF]);
    let mut buf = Vec::from(&b"SPK2"[..]);
    let _ = buf.write_u32::<LittleEndian>(gz_junk.len() as u32);
    buf.extend_from_slice(&gz_junk);
    let _ = std::fs::write(&bad_pc_toc, &buf);
    assert!(PhysicsDatabase::from_file(&bad_pc_toc).is_err());

    // Corrupt entry offsets & corrupt entry payloads for material & isotope
    let gz_bad_post = gzip_vec(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
    let mut payload = Vec::new();
    payload.extend_from_slice(b"notg"); // offset 0..4: invalid gzip
    let off_bad_pc = payload.len() as u32;
    let len_bad_pc = gz_bad_post.len() as u32;
    payload.extend_from_slice(&gz_bad_post);

    let toc = PhysicsPackToc {
        format_version: 2,
        materials: vec![
            PackEntry { name: "oob_mat".to_owned(), offset: 9999, len: 10 },
            PackEntry { name: "badgz_mat".to_owned(), offset: 0, len: 4 },
            PackEntry { name: "badpc_mat".to_owned(), offset: off_bad_pc, len: len_bad_pc },
        ],
        isotopes: vec![
            PackEntry { name: "oob_iso".to_owned(), offset: 9999, len: 10 },
            PackEntry { name: "badgz_iso".to_owned(), offset: 0, len: 4 },
            PackEntry { name: "badpc_iso".to_owned(), offset: off_bad_pc, len: len_bad_pc },
        ],
        collimators: Vec::new(),
        ct_units: Vec::new(),
    };
    let toc_gz = gzip_vec(&postcard::to_stdvec(&toc)?);
    let corrupt_entries_path = tmp_dir.join("corrupt_entries.pack");
    let mut cbuf = Vec::from(&b"SPK2"[..]);
    let _ = cbuf.write_u32::<LittleEndian>(toc_gz.len() as u32);
    cbuf.extend_from_slice(&toc_gz);
    cbuf.extend_from_slice(&payload);
    let _ = std::fs::write(&corrupt_entries_path, &cbuf);

    let cdb = PhysicsDatabase::from_file(&corrupt_entries_path)?;
    assert!(cdb.material("oob_mat").is_err());
    assert!(cdb.material("badgz_mat").is_err());
    assert!(cdb.material("badpc_mat").is_err());
    assert!(cdb.isotope("oob_iso").is_err());
    assert!(cdb.isotope("badgz_iso").is_err());
    assert!(cdb.isotope("badpc_iso").is_err());

    // Unsupported format_version (!= 2) must be rejected on load
    let mut bad_ver_toc = toc.clone();
    bad_ver_toc.format_version = 99;
    let bv_gz = gzip_vec(&postcard::to_stdvec(&bad_ver_toc)?);
    let bv_path = tmp_dir.join("bad_version.pack");
    let mut bv_buf = Vec::from(&b"SPK2"[..]);
    let _ = bv_buf.write_u32::<LittleEndian>(bv_gz.len() as u32);
    bv_buf.extend_from_slice(&bv_gz);
    let _ = std::fs::write(&bv_path, &bv_buf);
    assert!(PhysicsDatabase::from_file(&bv_path).is_err());

    // Malformed MaterialRecord with mismatched cross-section vector lengths must return Err, not panic
    let mut bad_mat = MaterialRecord::from_table(&h2o_table);
    bad_mat.compton.truncate(2);
    let bad_mat_gz = gzip_vec(&postcard::to_stdvec(&bad_mat)?);
    let bad_mat_toc = PhysicsPackToc {
        format_version: 2,
        materials: vec![PackEntry {
            name: "mismatched".to_owned(),
            offset: 0,
            len: bad_mat_gz.len() as u32,
        }],
        isotopes: Vec::new(),
        collimators: Vec::new(),
        ct_units: Vec::new(),
    };
    let bmt_gz = gzip_vec(&postcard::to_stdvec(&bad_mat_toc)?);
    let bmt_path = tmp_dir.join("bad_mat_len.pack");
    let mut bmt_buf = Vec::from(&b"SPK2"[..]);
    let _ = bmt_buf.write_u32::<LittleEndian>(bmt_gz.len() as u32);
    bmt_buf.extend_from_slice(&bmt_gz);
    bmt_buf.extend_from_slice(&bad_mat_gz);
    let _ = std::fs::write(&bmt_path, &bmt_buf);
    let bmt_db = PhysicsDatabase::from_file(&bmt_path)?;
    assert!(bmt_db.material("mismatched").is_err());
    Ok(())
}

#[test]
fn sim_spec_toml_roundtrip_overrides_and_lowering_invariants() -> Result<()> {
    let db = PhysicsDatabase::embedded()?;
    let example_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/simind.toml");
    let spec = SimSpec::from_file(&example_path)?;
    assert_eq!(JaszczakSphereSpec::default().activity_rel, 1.0);

    let tmp_dir = std::env::temp_dir().join("simind_rs_spec_test");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let saved_toml = tmp_dir.join("saved.toml");
    spec.to_file(&saved_toml)?;
    let reparsed = SimSpec::from_file(&saved_toml)?;
    assert_eq!(reparsed.simulation.histories, 10_000_000);
    assert_eq!(reparsed.detector.crystal, "nai");

    let (cfg, ini, _erf, _wins) = reparsed.to_engine_configs(&db)?;
    assert!((cfg.params.photon_energy_kev() - 140.0).abs() < 1e-9);
    assert_eq!(ini.max_scatter_phantom, 3);

    // Exhaustive lowering checks: all source kinds, phantom kinds, collimator overrides, hole shapes & modes
    for (src_kind, expected_src) in [
        ("ellipsoid", SourceType::Ellipsoid),
        ("box", SourceType::RectangularBox),
        ("vertical_cylinder", SourceType::VerticalCylinder),
        ("horizontal_cylinder", SourceType::HorizontalCylinder),
        ("voxel", SourceType::VoxelMap),
        ("point", SourceType::Point),
    ] {
        let mut s = SimSpec::default();
        s.source.kind = src_kind.to_owned();
        let (c, _, _, _) = s.to_engine_configs(&db)?;
        assert_eq!(c.params.source_type(), expected_src);
    }

    for (ph_kind, expected_ph) in [
        ("ellipsoid", PhantomType::Ellipsoid),
        ("box", PhantomType::RectangularBox),
        ("vertical_cylinder", PhantomType::VerticalCylinder),
        ("voxel", PhantomType::VoxelMap),
        ("horizontal_cylinder", PhantomType::HorizontalCylinder),
    ] {
        let mut s = SimSpec::default();
        s.phantom.kind = ph_kind.to_owned();
        let (c, _, _, _) = s.to_engine_configs(&db)?;
        assert_eq!(c.params.phantom_type(), expected_ph);
    }

    for (shape_str, expected_shape, mode_str, expected_mode) in [
        ("circular", HoleShape::Circular, "monte_carlo", CollimatorRoutine::MonteCarlo),
        ("square", HoleShape::Square, "dual", CollimatorRoutine::Dual),
        ("hexagonal_rotated", HoleShape::HexagonalRotated, "analytical", CollimatorRoutine::Analytical),
        ("hexagonal", HoleShape::Hexagonal, "none", CollimatorRoutine::Analytical),
    ] {
        let mut s = SimSpec::default();
        s.collimator.preset = None;
        s.collimator.mode = mode_str.to_owned();
        s.collimator.hole_x_cm = Some(0.25);
        s.collimator.hole_y_cm = Some(0.28);
        s.collimator.septa_x_cm = Some(0.03);
        s.collimator.septa_y_cm = Some(0.04);
        s.collimator.shift_x_cm = Some(0.01);
        s.collimator.shift_y_cm = Some(0.02);
        s.collimator.thickness_cm = Some(3.5);
        s.collimator.hole_shape = Some(shape_str.to_owned());
        s.detector.cover_material = Some("al".to_owned());
        s.detector.cover_thickness_cm = 0.1;
        let (c, _, _, _) = s.to_engine_configs(&db)?;
        assert_eq!(c.params.hole_shape(), expected_shape);
        assert_eq!(c.params.collimator_routine(), expected_mode);
        assert_eq!(c.flags.use_collimator(), mode_str != "none");
        assert!(c.flags.simulate_cover());
    }

    // Error boundaries: missing file, malformed TOML, u64::MAX (> i64::MAX in TOML), unwriteable file, unknown preset
    assert!(SimSpec::from_file(tmp_dir.join("missing.toml")).is_err());
    assert!(SimSpec::from_toml_str("not = [valid toml", "bad.toml").is_err());
    let mut bad_u64 = SimSpec::default();
    bad_u64.simulation.histories = u64::MAX;
    assert!(bad_u64.to_file(tmp_dir.join("never.toml")).is_err());
    assert!(spec.to_file(tmp_dir.join("no_dir/out.toml")).is_err());
    let mut bad_preset = SimSpec::default();
    bad_preset.collimator.preset = Some("unknown-col".to_owned());
    assert!(bad_preset.to_engine_configs(&db).is_err());

    // Non-hex preset (GE-HEGP, hole_shape_code = 2) must NOT elongate hole_y_cm by 1/cos(pi/6)
    let mut hegp_spec = SimSpec::default();
    hegp_spec.collimator.preset = Some("ge-hegp".to_owned());
    let (hegp_cfg, hegp_ini, _, _) = hegp_spec.to_engine_configs(&db)?;
    assert!((hegp_cfg.params.collimator_hole_x_cm() - 0.40).abs() < 1e-9);
    assert!(
        (hegp_cfg.params.collimator_hole_y_cm() - 0.40).abs() < 1e-9,
        "hole_y_cm was {}",
        hegp_cfg.params.collimator_hole_y_cm()
    );
    assert_eq!(hegp_cfg.collimator_code(), "GE-HEGP");
    assert_eq!(hegp_cfg.phantom_material_primary(), "h2o");
    assert_eq!(hegp_cfg.crystal_material(), "nai");
    assert_eq!(hegp_ini.default_collimator_material, "pb_sb2");

    // Rotated hex preset (SY-LEAP, hole_shape_code = -3) swaps flat-to-flat and vertex-to-vertex axes
    let mut sy_spec = SimSpec::default();
    sy_spec.collimator.preset = Some("sy-leap".to_owned());
    let (sy_cfg, _, _, _) = sy_spec.to_engine_configs(&db)?;
    assert!((sy_cfg.params.collimator_hole_y_cm() - 0.145).abs() < 1e-9);
    assert!(
        (sy_cfg.params.collimator_hole_x_cm() - 0.145 / (std::f64::consts::PI / 6.0).cos()).abs()
            < 1e-9
    );

    // Special source kinds, isotope mode, collimator types, and scorer lowering
    let mut adv = SimSpec::default();
    adv.source.kind = "jaszczak".to_owned();
    adv.source.isotope = Some("i131".to_owned());
    adv.collimator.mode = "pinhole".to_owned();
    adv.scoring.listmode = true;
    let (adv_cfg, _, _, _) = adv.to_engine_configs(&db)?;
    assert_eq!(adv_cfg.params.source_type(), SourceType::Jaszczak);
    assert!(adv_cfg.params.is_isotope_mode());
    assert_eq!(
        adv_cfg.params.collimator_type(),
        simind_core::CollimatorType::Pinhole
    );
    assert_eq!(adv_cfg.params.scorer_kind(), simind_core::ScorerKind::Listmode);

    let mut myo = SimSpec::default();
    myo.source.kind = "myocardium".to_owned();
    let (myo_cfg, _, _, _) = myo.to_engine_configs(&db)?;
    assert_eq!(myo_cfg.params.source_type(), SourceType::Myocardium);

    let mut trans = SimSpec::default();
    trans.source.kind = "transmission".to_owned();
    let (tr_cfg, _, _, _) = trans.to_engine_configs(&db)?;
    assert!(tr_cfg.flags.transmission_spect());

    // Isotope primary photopeak & photons_per_decay lowering + negative percentage window centering
    let mut i131_spec = SimSpec::default();
    i131_spec.source.isotope = Some("i131".to_owned());
    i131_spec.scoring.energy_window_low_kev = -20.0;
    i131_spec.scoring.energy_window_high_kev = -20.0;
    let (i131_cfg, _, _, _) = i131_spec.to_engine_configs(&db)?;
    assert!((i131_cfg.params.photon_energy_kev().abs() - 364.489).abs() < 0.5);
    assert!(i131_cfg.params.photons_per_decay() > 1.04 && i131_cfg.params.photons_per_decay() < 1.07);
    let (i131_lo, i131_hi) = i131_cfg.params.resolved_energy_window_kev();
    assert!((i131_lo - 364.489 * 0.9).abs() < 0.5 && (i131_hi - 364.489 * 1.1).abs() < 0.5);

    // `preset = "none"` clears default preset, and custom circular override omits hexagonal shift/hole_y pollution
    let mut custom_circ = SimSpec::default();
    custom_circ.collimator.preset = Some("none".to_owned());
    custom_circ.collimator.hole_shape = Some("circular".to_owned());
    custom_circ.collimator.hole_x_cm = Some(0.30);
    custom_circ.collimator.septa_x_cm = Some(0.05);
    custom_circ.collimator.thickness_cm = Some(4.0);
    let (cc_cfg, _, _, _) = custom_circ.to_engine_configs(&db)?;
    assert_eq!(cc_cfg.collimator_code(), "none");
    assert!((cc_cfg.params.collimator_hole_y_cm() - 0.30).abs() < 1e-9);
    assert!((cc_cfg.params.collimator_septa_y_cm() - 0.05).abs() < 1e-9);
    assert_eq!(cc_cfg.params.collimator_shift_x_cm(), 0.0);
    assert_eq!(cc_cfg.params.collimator_shift_y_cm(), 0.0);

    // Strict validation rejects unknown enums, inverted energy windows, and mismatched orbit.radii_cm
    for bad_fn in [
        |s: &mut SimSpec| s.source.kind = "sphere".to_owned(),
        |s: &mut SimSpec| s.phantom.kind = "sphere".to_owned(),
        |s: &mut SimSpec| s.collimator.mode = "fan-beam".to_owned(),
        |s: &mut SimSpec| s.collimator.hole_shape = Some("octagon".to_owned()),
        |s: &mut SimSpec| s.detector.model = "cdte".to_owned(),
        |s: &mut SimSpec| {
            s.scoring.energy_window_low_kev = 160.0;
            s.scoring.energy_window_high_kev = 120.0;
        },
        |s: &mut SimSpec| {
            s.orbit.spect_mode = true;
            s.orbit.num_projections = 4;
            s.orbit.radii_cm = Some(vec![20.0, 22.0]);
        },
    ] {
        let mut bs = SimSpec::default();
        bad_fn(&mut bs);
        assert!(bs.to_engine_configs(&db).is_err());
    }
    Ok(())
}

#[test]
fn nifti_datatypes_scaling_mhd_and_error_invariants() -> Result<()> {
    let mut vol = Array3::<f32>::zeros((2, 3, 4));
    vol[[1, 2, 3]] = 42.5;
    vol[[0, 1, 2]] = -1.25;
    let spacing = [0.44, 0.44, 0.5];

    let tmp_dir = std::env::temp_dir().join("simind_rs_nifti_full_test");
    let _ = std::fs::create_dir_all(&tmp_dir);

    // Both compressed .nii.gz and uncompressed .nii preserve exact shape, values, and spacing
    for ext in ["test_vol.nii.gz", "test_vol.nii"] {
        let p = tmp_dir.join(ext);
        write_nifti_f32(&p, &vol, spacing)?;
        let (loaded, loaded_spacing) = read_nifti_f32(&p)?;
        assert_eq!(loaded.dim(), vol.dim());
        assert!((loaded[[1, 2, 3]] - 42.5).abs() < 1e-5);
        assert!((loaded[[0, 1, 2]] - (-1.25)).abs() < 1e-5);
        for k in 0..3 {
            assert!((loaded_spacing[k] - spacing[k]).abs() < 1e-4);
        }
    }

    // Synthetic NIfTI-1 headers for FLOAT64 (64), INT16 (4), UINT8 (2) with affine scl_slope*v + scl_inter
    for (dt, raw_val_bytes, expected) in [
        (64_i16, 10.0_f64.to_le_bytes().to_vec(), 25.0_f32),
        (4_i16, (-3_i16).to_le_bytes().to_vec(), -1.0_f32),
        (2_i16, vec![7_u8], 19.0_f32),
    ] {
        let mut buf = vec![0_u8; 352];
        {
            let mut cur = Cursor::new(&mut buf[..]);
            let _ = cur.write_i32::<LittleEndian>(348);
            cur.set_position(40);
            for d in [3_i16, 1, 1, 1] {
                let _ = cur.write_i16::<LittleEndian>(d);
            }
            cur.set_position(70);
            let _ = cur.write_i16::<LittleEndian>(dt);
            cur.set_position(76);
            for f in [1.0_f32, 4.0, 4.0, 4.0] {
                let _ = cur.write_f32::<LittleEndian>(f);
            }
            cur.set_position(108);
            for f in [352.0_f32, 2.0, 5.0] {
                // v * 2.0 + 5.0
                let _ = cur.write_f32::<LittleEndian>(f);
            }
        }
        buf.extend_from_slice(&raw_val_bytes);
        let p = tmp_dir.join(format!("dt_{dt}.nii"));
        let _ = std::fs::write(&p, &buf);
        let (arr, _) = read_nifti_f32(&p)?;
        assert!((arr[[0, 0, 0]] - expected).abs() < 1e-5);
    }

    // Corrupt / invalid NIfTI rejection checks
    assert!(read_nifti_f32(tmp_dir.join("missing.nii")).is_err());

    let bad_gz = tmp_dir.join("bad.nii.gz");
    let _ = std::fs::write(&bad_gz, b"not gzip");
    assert!(read_nifti_f32(&bad_gz).is_err());

    let too_small = tmp_dir.join("small.nii");
    let _ = std::fs::write(&too_small, [0_u8; 100]);
    assert!(read_nifti_f32(&too_small).is_err());

    let bad_sizeof = tmp_dir.join("bad_sizeof.nii");
    let _ = std::fs::write(&bad_sizeof, [0_u8; 352]);
    assert!(read_nifti_f32(&bad_sizeof).is_err());

    let mut bad_off = vec![0_u8; 352];
    bad_off[0..4].copy_from_slice(&348_i32.to_le_bytes());
    bad_off[108..112].copy_from_slice(&999.0_f32.to_le_bytes());
    let bad_off_p = tmp_dir.join("bad_off.nii");
    let _ = std::fs::write(&bad_off_p, &bad_off);
    assert!(read_nifti_f32(&bad_off_p).is_err());

    let mut bad_dt = vec![0_u8; 356];
    bad_dt[0..4].copy_from_slice(&348_i32.to_le_bytes());
    bad_dt[40..48].copy_from_slice(&[3, 0, 1, 0, 1, 0, 1, 0]);
    bad_dt[70..72].copy_from_slice(&999_i16.to_le_bytes());
    bad_dt[108..112].copy_from_slice(&352.0_f32.to_le_bytes());
    let bad_dt_p = tmp_dir.join("bad_dt.nii");
    let _ = std::fs::write(&bad_dt_p, &bad_dt);
    assert!(read_nifti_f32(&bad_dt_p).is_err());

    // MHD happy path + write error paths
    let mhd_path = tmp_dir.join("test_vol.mhd");
    write_mhd_f32(&mhd_path, &vol, spacing)?;
    assert!(mhd_path.exists() && mhd_path.with_extension("raw").exists());

    assert!(write_nifti_f32(tmp_dir.join("no_dir/x.nii.gz"), &vol, spacing).is_err());
    assert!(write_mhd_f32(tmp_dir.join("no_dir/x.mhd"), &vol, spacing).is_err());
    let blocked_mhd = tmp_dir.join("blocked.mhd");
    let _ = std::fs::create_dir_all(tmp_dir.join("blocked.raw"));
    assert!(write_mhd_f32(&blocked_mhd, &vol, spacing).is_err());

    // NIfTI-1 spec: scl_slope == 0.0 must NOT apply scl_inter
    let mut zero_slope = vec![0_u8; 356];
    zero_slope[0..4].copy_from_slice(&348_i32.to_le_bytes());
    zero_slope[40..48].copy_from_slice(&[3, 0, 1, 0, 1, 0, 1, 0]);
    zero_slope[70..72].copy_from_slice(&16_i16.to_le_bytes());
    zero_slope[80..84].copy_from_slice(&0.05_f32.to_le_bytes());
    zero_slope[84..88].copy_from_slice(&0.05_f32.to_le_bytes());
    zero_slope[88..92].copy_from_slice(&0.05_f32.to_le_bytes());
    zero_slope[108..112].copy_from_slice(&352.0_f32.to_le_bytes());
    zero_slope[112..116].copy_from_slice(&0.0_f32.to_le_bytes()); // scl_slope = 0
    zero_slope[116..120].copy_from_slice(&999.0_f32.to_le_bytes()); // scl_inter = 999 (must be ignored!)
    zero_slope[123] = 1; // NIFTI_UNITS_METER => 0.05 m = 5.0 cm
    zero_slope[352..356].copy_from_slice(&12.5_f32.to_le_bytes());
    let zs_path = tmp_dir.join("zero_slope.nii");
    let _ = std::fs::write(&zs_path, &zero_slope);
    let (zs_arr, zs_sp) = read_nifti_f32(&zs_path)?;
    assert!((zs_arr[[0, 0, 0]] - 12.5).abs() < 1e-5, "got {}", zs_arr[[0, 0, 0]]);
    assert!((zs_sp[0] - 5.0).abs() < 1e-4, "spacing_cm[0]={}", zs_sp[0]);

    // Truncated voxel payload (2x2x2 f32 needs 32 bytes after vox_offset, only 4 given) must fail
    let mut trunc_vox = vec![0_u8; 356];
    trunc_vox[0..4].copy_from_slice(&348_i32.to_le_bytes());
    trunc_vox[40..48].copy_from_slice(&[3, 0, 2, 0, 2, 0, 2, 0]);
    trunc_vox[70..72].copy_from_slice(&16_i16.to_le_bytes());
    trunc_vox[80..84].copy_from_slice(&1.0_f32.to_le_bytes());
    trunc_vox[84..88].copy_from_slice(&1.0_f32.to_le_bytes());
    trunc_vox[88..92].copy_from_slice(&1.0_f32.to_le_bytes());
    trunc_vox[108..112].copy_from_slice(&352.0_f32.to_le_bytes());
    let tv_path = tmp_dir.join("trunc_vox.nii");
    let _ = std::fs::write(&tv_path, &trunc_vox);
    assert!(read_nifti_f32(&tv_path).is_err());

    // Zero pixdim spacing, non-positive dim, and +Inf scaled voxel value must all be rejected cleanly
    let mut zero_pixdim = zero_slope.clone();
    zero_pixdim[80..84].copy_from_slice(&0.0_f32.to_le_bytes());
    let zp_path = tmp_dir.join("zero_pixdim.nii");
    let _ = std::fs::write(&zp_path, &zero_pixdim);
    assert!(read_nifti_f32(&zp_path).is_err());

    let mut zero_dim = zero_slope.clone();
    zero_dim[42..44].copy_from_slice(&0_i16.to_le_bytes());
    let zd_path = tmp_dir.join("zero_dim.nii");
    let _ = std::fs::write(&zd_path, &zero_dim);
    assert!(read_nifti_f32(&zd_path).is_err());

    let mut inf_vox = zero_slope;
    inf_vox[352..356].copy_from_slice(&f32::INFINITY.to_le_bytes());
    let iv_path = tmp_dir.join("inf_vox.nii");
    let _ = std::fs::write(&iv_path, &inf_vox);
    assert!(read_nifti_f32(&iv_path).is_err());
    Ok(())
}

#[test]
fn summary_json_and_spectrum_csv_output_and_nan_rejection() -> Result<()> {
    let tmp_dir = std::env::temp_dir().join("simind_rs_out_test");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let mut summary = SimulationSummary {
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
    write_summary_json(&json_path, &summary)?;
    write_spectrum_csv(&csv_path, &[0.0, 1.25, 2.5], 0.5)?;

    let json_text = std::fs::read_to_string(&json_path).unwrap_or_default();
    assert!(json_text.contains("\"sensitivity_cps_mbq\": 47.5"));
    let csv_text = std::fs::read_to_string(&csv_path).unwrap_or_default();
    assert!(csv_text.starts_with("channel,energy_kev,counts\n"));

    // Write failures on nonexistent parent directory
    assert!(write_summary_json(tmp_dir.join("no_dir/summary.json"), &summary).is_err());
    assert!(write_spectrum_csv(tmp_dir.join("no_dir/spectrum.csv"), &[1.0], 0.5).is_err());

    // JSON specification invariant: NaN float must be rejected by write_summary_json
    summary.sensitivity_cps_mbq = f64::NAN;
    assert!(write_summary_json(&json_path, &summary).is_err());

    // Strict unknown-key rejection across top-level sections, nested tables, and extra_windows
    for bad_toml in [
        "[unknown_section]\nfoo = 1\n",
        "[simulation]\nhistorys = 1000\n",
        "[source]\nisotop = \"tc99m\"\n",
        "[phantom]\nhalf_dim_cm = [1.0, 2.0, 3.0]\n",
        "[collimator]\nhole_diam_cm = 0.2\n",
        "[detector]\ncrystal_material = \"nai\"\n",
        "[detector.energy_res_model]\nunknown_coeff = 1.0\n",
        "[orbit]\nn_projections = 60\n",
        "[scoring]\nlow_kev = 126.0\n",
        "[scoring]\nextra_windows = [{ lower_kev = 126.0, upper_kev = 154.0, scatter_flag = 0, typo = 1 }]\n",
    ] {
        assert!(
            SimSpec::from_toml_str(bad_toml, "bad.toml").is_err(),
            "expected unknown key in `{bad_toml}` to be rejected"
        );
    }
    Ok(())
}
