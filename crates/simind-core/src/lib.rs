//! Core domain types, configuration, physics tables, photon state, and RNG for `simind-rs`.

pub mod config;
pub mod error;
pub mod fast_math;
pub mod photon;
pub mod rng;
pub mod tables;

pub use config::{
    CollimatorRoutine, CollimatorType, HoleShape, IniConfig, IsotopeRoutine, PhantomType,
    ScorerKind, SimConfig, SmcFlags, SmcParams, SourceType,
};
pub use error::{CoreError, Result};
pub use fast_math::{fast_exp, fast_ln};
pub use photon::{InteractionKind, Photon};
pub use rng::{SimRng, XoshiroRng};
pub use tables::{
    CollimatorRecord, CrossSectionSample, CrossSectionTable, CtUnit, EnergyResModel, EnergyWindow,
    IsotopeLine, IsotopeTable, JaszczakSphere, MaterialRecord, PackEntry, PhysicsPack,
    PhysicsPackToc,
};
