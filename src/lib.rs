pub mod audio;
pub mod bench;
pub mod cli;
pub mod config;
pub mod connect;
pub mod control;
pub mod daemon;
pub mod desktop;
pub mod diagnostics;
pub mod frame;
pub mod host;
pub mod i18n;
pub mod mcp;
pub mod models;
pub mod overlay;
#[cfg(feature = "perception")]
pub mod perception;
/// Whether the perception layer is on (`DESKDIVE_PERCEPTION`). What was added for
/// hands-free use (model-free commands, taught lists, undo, the planner's window
/// list and close-up view) runs only then; without it DeskDive behaves as before.
pub(crate) fn hands_free() -> bool {
    #[cfg(feature = "perception")]
    return perception::enabled_socket().is_some();
    #[cfg(not(feature = "perception"))]
    false
}
#[cfg(target_os = "linux")]
pub mod session;
pub mod telemetry;
pub mod tray;
pub mod tui;
#[rustfmt::skip]
pub mod ui_copy;
