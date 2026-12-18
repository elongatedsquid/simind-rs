//! Parallel Monte Carlo simulation engine replacing `MAIN__`.

pub mod runner;
pub mod tally;

pub use runner::{
    ExtraScoringConfig, PhantomModel, RunOptions, SimulationContext, SimulationOutput, SourceModel,
    run_simulation,
};
pub use tally::{Tally, TallyF64};
