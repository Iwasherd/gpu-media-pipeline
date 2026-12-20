//! Job server of a GPU media pipeline.
//!
//! A project is a list of scenes. The server turns it into a graph of render
//! tasks (keyframes, clips, one compose), queues them, and hands them to GPU
//! workers that pull over HTTP under a lease. Admins review the result at
//! three gates.
//!
//! Layers point inward: `interface` and `infrastructure` depend on
//! `application`, which depends on `domain`. `bootstrap` is the composition
//! root.

pub mod application;
pub mod bootstrap;
pub mod domain;
pub mod infrastructure;
pub mod interface;
