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
/// What was said or answered, for the log. The words themselves only when the
/// person asked for a trace (`DESKDIVE_PERCEPTION_TRACE`, set by `handsfree`,
/// which keeps the log on this machine); otherwise just how long it was.
pub(crate) fn traced(text: &str) -> String {
    if std::env::var_os("DESKDIVE_PERCEPTION_TRACE").is_some_and(|v| v != "0") {
        let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
        format!("{:?}", line.chars().take(600).collect::<String>())
    } else {
        format!("{} chars", text.chars().count())
    }
}
static CHOICES: std::sync::Mutex<(Vec<String>, Option<String>)> =
    std::sync::Mutex::new((Vec::new(), None));
fn choice_key(text: &str) -> String {
    text.trim().trim_end_matches(['.', '?', '!']).to_lowercase()
}
/// Options DeskDive itself offered ("Open a new gmail tab in Chrome"), as opposed
/// to options a planner wrote.
pub(crate) fn own_choices(message: &str) {
    if let Some((_, options)) = message.split_once("Choices:") {
        CHOICES.lock().unwrap().0 = options.split('|').map(choice_key).collect();
    }
}
/// An option was picked from the choice ring by a look or a click.
pub(crate) fn picked_choice(text: &str) {
    let mut choices = CHOICES.lock().unwrap();
    let key = choice_key(text);
    choices.1 = (!choices.0.contains(&key)).then_some(key);
}
/// Whether this command is an option a planner wrote and the person only picked:
/// they chose it, but its words are not theirs, so it can't waive a review card.
pub(crate) fn planner_choice(command: &str) -> bool {
    CHOICES.lock().unwrap().1.as_deref() == Some(choice_key(command).as_str())
}
#[cfg(test)]
#[test]
fn only_a_planner_written_choice_is_marked() {
    own_choices("No zebra tab in Chrome. Open one? Choices: Open a new zebra tab in Chrome");
    picked_choice("Open a new zebra tab in Chrome");
    assert!(!planner_choice("open a new zebra tab in chrome."));
    picked_choice("Yes, delete and save");
    assert!(planner_choice("yes, delete and save."));
    assert!(!planner_choice("delete all the text"));
}
#[cfg(target_os = "linux")]
pub mod session;
pub mod telemetry;
pub mod tray;
pub mod tui;
#[rustfmt::skip]
pub mod ui_copy;
