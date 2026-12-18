//! Parallel Monte Carlo simulation engine replacing `MAIN__`.

pub mod runner;
pub mod tally;

pub use runner::{
    ExtraScoringConfig, PhantomModel, RunOptions, SimulationContext, SimulationOutput, SourceModel,
    run_simulation, run_simulation_streaming,
};
pub use tally::{Tally, TallyF64};
