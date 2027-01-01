//! Repository guides tested as an external consumer of the public API.

/// Runs the code on the front page and in the guide as tests.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
#[doc = include_str!("../../../docs/walkthrough.md")]
#[doc = include_str!("../../../docs/your-own-model.md")]
struct Pages;
