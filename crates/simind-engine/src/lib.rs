//! Parallel Monte Carlo simulation engine replacing `MAIN__`.

pub mod runner;
pub mod tally;

pub use runner::{RunOptions, SimulationContext, SimulationOutput, run_simulation};
pub use tally::Tally;
