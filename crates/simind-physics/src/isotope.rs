//! Isotope photon energy sampling (`isotope_`, `isotope_spectra_`, I-123, I-131, In-111).

use simind_core::{IsotopeTable, SimRng};

/// Photon emission energy sampler replacing `isotope_` jump table.
#[derive(Debug, Clone)]
pub enum IsotopeSampler {
    /// Fixed monoenergetic emission (keV).
    Monoenergetic(f64),
    /// General `.isd` decay table sampled by cumulative abundance.
    Table {
        name: String,
        cdf: Vec<f64>,
        energies_kev: Vec<f64>,
        total_photons_per_decay: f64,
    },
}

impl IsotopeSampler {
    /// Build a table sampler from a parsed `.isd` file (including all positive emission lines).
    pub fn from_table(table: &IsotopeTable) -> Self {
        Self::from_table_with_cutoff(table, 0.0)
    }

    /// Build a table sampler from a parsed `.isd` file, filtering out emission lines at or below
    /// `cutoff_kev` (`isotope_spectra_` `0x44e889` & `0x44f34f`).
    pub fn from_table_with_cutoff(table: &IsotopeTable, cutoff_kev: f64) -> Self {
        let min_e = if cutoff_kev.is_finite() {
            cutoff_kev.max(0.0)
        } else {
            0.0
        };
        let mut cdf = Vec::with_capacity(table.lines.len());
        let mut energies_kev = Vec::with_capacity(table.lines.len());
        let mut sum = 0.0_f64;
        for line in &table.lines {
            if line.abundance > 0.0 && line.energy_kev > min_e {
                sum += line.abundance;
                cdf.push(sum);
                energies_kev.push(line.energy_kev);
            }
        }
        if sum > 0.0 {
            for v in &mut cdf {
                *v /= sum;
            }
        }
        Self::Table {
            name: table.name.clone(),
            cdf,
            energies_kev,
            total_photons_per_decay: sum,
        }
    }

    /// Hardcoded I-123 emission spectrum (`isotope_i123_`, including DDEP high-energy lines).
    pub fn i123() -> Self {
        Self::from_pairs(
            "i123",
            &[
                (27.202, 0.2469),
                (27.4726, 0.4598),
                (31.1044, 0.1316),
                (31.7623, 0.0286),
                (158.970, 0.8325),
                (346.35, 0.001_257),
                (440.02, 0.004_229),
                (505.33, 0.002_660),
                (528.96, 0.0128),
                (538.54, 0.003_788),
            ],
        )
    }

    /// Hardcoded I-131 emission spectrum (`isotope_i131_`).
    pub fn i131() -> Self {
        Self::from_pairs(
            "i131",
            &[
                (80.185, 0.0262),
                (284.305, 0.0614),
                (364.489, 0.817),
                (636.989, 0.0717),
                (722.911, 0.0177),
            ],
        )
    }

    /// Hardcoded In-111 emission spectrum (`isotope_in111_`).
    pub fn in111() -> Self {
        Self::from_pairs(
            "in111",
            &[
                (23.17, 0.680),
                (26.1, 0.145),
                (171.28, 0.906),
                (245.35, 0.941),
            ],
        )
    }

    fn from_pairs(name: &str, pairs: &[(f64, f64)]) -> Self {
        let mut cdf = Vec::with_capacity(pairs.len());
        let mut energies_kev = Vec::with_capacity(pairs.len());
        let mut sum = 0.0_f64;
        for &(e, a) in pairs {
            sum += a;
            cdf.push(sum);
            energies_kev.push(e);
        }
        let inv_sum = sum.recip();
        for v in &mut cdf {
            *v *= inv_sum;
        }
        Self::Table {
            name: name.to_owned(),
            cdf,
            energies_kev,
            total_photons_per_decay: sum,
        }
    }

    /// Sample an emitted photon energy in keV.
    #[inline]
    pub fn sample_energy_kev<R: SimRng>(&self, rng: &mut R) -> f64 {
        match self {
            Self::Monoenergetic(e) => *e,
            Self::Table {
                cdf, energies_kev, ..
            } => {
                if cdf.is_empty() {
                    return 140.0;
                }
                let r = rng.uniform();
                let idx = cdf.partition_point(|&c| c < r).min(energies_kev.len() - 1);
                energies_kev[idx]
            }
        }
    }

    /// Total photon yield per decay (photons/Bq) if from a table.
    pub fn photons_per_decay(&self) -> Option<f64> {
        match self {
            Self::Monoenergetic(_) => None,
            Self::Table {
                total_photons_per_decay,
                ..
            } => Some(*total_photons_per_decay),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simind_core::{IsotopeLine, XoshiroRng};

    #[test]
    fn isotope_samplers_reproduce_branching_ratios_and_handle_empty_tables() {
        let mut rng = XoshiroRng::from_seed_u64(77);

        let mono = IsotopeSampler::Monoenergetic(140.5);
        assert_eq!(mono.photons_per_decay(), None);
        assert_eq!(mono.sample_energy_kev(&mut rng), 140.5);

        // Empty / zero-abundance table falls back safely to 140 keV
        let empty = IsotopeSampler::from_table(&IsotopeTable {
            name: "empty".to_owned(),
            halflife_hours: 1.0,
            energy_levels: 0,
            lines: vec![IsotopeLine {
                energy_kev: 0.0,
                abundance: 0.0,
                level_from: 0,
                level_to: 0,
                is_primary_peak: false,
            }],
        });
        assert_eq!(empty.photons_per_decay(), Some(0.0));
        assert_eq!(empty.sample_energy_kev(&mut rng), 140.0);

        // Populated table + hardcoded clinical presets (I-123, I-131, In-111)
        let tbl = IsotopeSampler::from_table(&IsotopeTable {
            name: "dual".to_owned(),
            halflife_hours: 6.0,
            energy_levels: 2,
            lines: vec![
                IsotopeLine { energy_kev: 100.0, abundance: 0.25, level_from: 1, level_to: 0, is_primary_peak: false },
                IsotopeLine { energy_kev: 200.0, abundance: 0.75, level_from: 2, level_to: 0, is_primary_peak: true },
            ],
        });
        assert_eq!(tbl.photons_per_decay(), Some(1.0));
        let mut n_200 = 0usize;
        for _ in 0..4000 {
            if (tbl.sample_energy_kev(&mut rng) - 200.0).abs() < 1e-9 {
                n_200 += 1;
            }
        }
        assert!(((n_200 as f64) / 4000.0 - 0.75).abs() < 0.02);

        for preset in [IsotopeSampler::i123(), IsotopeSampler::i131(), IsotopeSampler::in111()] {
            assert!(preset.photons_per_decay().unwrap_or(0.0) > 0.9);
            let e = preset.sample_energy_kev(&mut rng);
            assert!(e > 20.0 && e < 800.0);
        }

        // I-123 hardcoded spectrum must include high-energy septal-penetration lines (440, 505, 529, 538 keV)
        if let IsotopeSampler::Table { energies_kev, .. } = IsotopeSampler::i123() {
            assert!(
                energies_kev.iter().any(|&e| (e - 440.02).abs() < 0.5)
                    && energies_kev.iter().any(|&e| (e - 505.33).abs() < 0.5)
                    && energies_kev.iter().any(|&e| (e - 538.54).abs() < 0.5),
                "missing I-123 high-energy septal-penetration lines: {energies_kev:?}"
            );
        }
    }
}
