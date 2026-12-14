//! Modern 4-format I/O layer for `simind-rs`:
//! 1. `sim.toml` (`spec`) — human-readable simulation specification
//! 2. `physics.pack` (`pack`) — embedded/external compressed physics database
//! 3. NIfTI-1 (`.nii` / `.nii.gz`) & `MetaImage` (`.mhd`) (`nifti_io`) — 3D volumes & projections
//! 4. JSON & CSV (`output`) — structured summaries and spectra

pub mod error;
pub mod nifti_io;
pub mod output;
pub mod pack;
pub mod spec;

pub use error::{IoError, Result};
pub use nifti_io::{read_nifti_f32, write_mhd_f32, write_nifti_f32};
pub use output::{write_spectrum_csv, write_summary_json, SimulationSummary};
pub use pack::PhysicsDatabase;
pub use spec::SimSpec;
