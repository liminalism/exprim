//! Agent-facing structured PDF service used by the `exprim` binary and
//! `exprim serve --stdio`.

pub mod analysis;
pub mod bounds;
pub mod cache;
pub mod commands;
mod covered;
pub mod deadline;
pub mod objects;
pub mod open;
mod orient;
pub mod pages;
pub mod parallel;
pub mod schema;
mod straighten;
pub mod views;
pub mod vision;

pub use bounds::Bounds;
pub use cache::SnapshotCache;
pub use open::{DocumentIdentity, open_document};
pub use pages::{PageZero, parse_page_range};
pub use schema::{Envelope, OutputMode, SCHEMA_ID, Status};
