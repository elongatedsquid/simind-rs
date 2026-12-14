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
    /// Build a table sampler from a parsed `.isd` file.
    pub fn from_table(table: &IsotopeTable) -> Self {
        let mut cdf = Vec::with_capacity(table.lines.len());
        let mut energies_kev = Vec::with_capacity(table.lines.len());
        let mut sum = 0.0_f64;
        for line in &table.lines {
            if line.abundance > 0.0 && line.energy_kev > 0.0 {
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

    /// Hardcoded I-123 emission spectrum (`isotope_i123_`).
    pub fn i123() -> Self {
        Self::from_pairs(
            "i123",
            &[
                (27.202, 0.247),
                (27.472, 0.460),
                (31.0, 0.160),
                (158.97, 0.833),
                (528.96, 0.0139),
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
        if sum > 0.0 {
            for v in &mut cdf {
                *v /= sum;
            }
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
