//! "Oops": undo the last desktop action where there is a safe inverse.
//! Scroll goes back, a window switch goes back to the window that was in front,
//! typing, pasting and deleting get Ctrl+Z, but only in the same window and never
//! in a terminal. Launches, clicks and page loads have no safe inverse.
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::{Action, Update};
use crate::desktop::WindowInfo;

/// The inverse, when it was recorded, and the window it must run in (Ctrl+Z only).
static LAST: Mutex<Option<(Update, Instant, Option<String>)>> = Mutex::new(None);
/// The last action when it had no safe inverse, to say what can't be undone.
static STUCK: Mutex<Option<(String, Instant)>> = Mutex::new(None);

/// A few words for an action, for "I can't undo …".
pub(super) fn label(update: &Update) -> String {
    match update {
        Update::Ready(Action::Key { chord }) => chord.join("+"),
        Update::Ready(Action::Click { .. }) => "the click".into(),
        Update::Ready(Action::Text(_)) => "the typing there".into(),
        Update::SemanticAction { intent, target, .. } => {
            format!("{} {target}", intent.replace('_', " "))
        }
        _ => "that".into(),
    }
}

/// Undo is offered this long after the action.
pub(super) const FRESH: Duration = Duration::from_secs(120);
/// A head shake counts as "oops" only this soon after an action.
pub const SHAKE_WINDOW: Duration = Duration::from_secs(4);

/// The inverse of `update`, given the window that was in front before it.
pub(super) fn inverse(update: &Update, before: Option<&WindowInfo>) -> Option<Update> {
    match update {
        Update::Ready(Action::Scroll { target, delta }) => Some(Update::Ready(Action::Scroll {
            target: target.clone(),
            delta: -delta,
        })),
        Update::Ready(Action::Text(_)) => editor(before).then(ctrl_z),
        Update::Ready(Action::Key { chord }) => {
            let keys = chord.join("+").to_ascii_lowercase();
            // Editing keys; never Enter, Tab, shortcuts or navigation.
            (matches!(keys.as_str(), "backspace" | "delete" | "ctrl+v" | "ctrl+x")
                && editor(before))
            .then(ctrl_z)
        }
        Update::SemanticAction { intent, .. } => match intent.to_ascii_lowercase().as_str() {
            "focus_window" => before
                .filter(|w| !w.id.is_empty())
                .map(|w| Update::SemanticAction {
                    intent: "focus_window".into(),
                    target: if w.id.starts_with("0x") {
                        w.id.clone()
                    } else {
                        w.id.parse::<u32>()
                            .map(|id| format!("0x{id:08x}"))
                            .unwrap_or_else(|_| w.title.clone())
                    },
                    expected_effect: format!("{} is in front again", w.title),
                }),
            "clipboard_paste" => editor(before).then(ctrl_z),
            _ => None,
        },
        _ => None,
    }
}

/// Ctrl+Z is an undo only in a known window that is not a terminal (where it
/// suspends the running program).
fn editor(before: Option<&WindowInfo>) -> bool {
    before.is_some_and(|w| {
        let text = format!("{} {}", w.title, w.app.as_deref().unwrap_or("")).to_lowercase();
        !w.id.is_empty()
            && ![
                "terminal",
                "kitty",
                "konsole",
                "alacritty",
                "xterm",
                "tilix",
                "foot",
                "wezterm",
                "ghostty",
                "console",
                "ssh",
            ]
            .iter()
            .any(|t| text.contains(t))
    })
}

/// Whether `inverse` must run in the same window as the action (Ctrl+Z).
pub(super) fn needs_window(inverse: &Update) -> bool {
    matches!(inverse, Update::Ready(Action::Key { chord }) if chord.join("+").eq_ignore_ascii_case("ctrl+z"))
}

fn ctrl_z() -> Update {
    Update::Ready(Action::Key {
        chord: vec!["ctrl".into(), "z".into()],
    })
}

/// Record what undoes the action that just ran in `window` (or clear it if nothing does).
pub(super) fn record(inverse: Option<Update>, window: Option<&WindowInfo>, label: String) {
    *STUCK.lock().unwrap() = inverse.is_none().then(|| (label, Instant::now()));
    *LAST.lock().unwrap() = inverse.map(|u| {
        let window = needs_window(&u)
            .then(|| window.map(|w| w.id.clone()))
            .flatten();
        (u, Instant::now(), window)
    });
}

/// The pending undo and the window it must run in, if fresh enough. Taking it clears it.
/// What the last action was, when it could not be undone.
pub(super) fn stuck(within: Duration) -> Option<String> {
    STUCK
        .lock()
        .unwrap()
        .as_ref()
        .filter(|(_, at)| at.elapsed() <= within)
        .map(|(l, _)| l.clone())
}

pub(super) fn take(within: Duration) -> Option<(Update, Option<String>)> {
    let mut last = LAST.lock().unwrap();
    match last.take() {
        Some((u, at, window)) if at.elapsed() <= within => Some((u, window)),
        _ => None,
    }
}

/// Whether an undo is pending and the action was this recent.
pub fn pending_within(within: Duration) -> bool {
    LAST.lock()
        .unwrap()
        .as_ref()
        .is_some_and(|(_, at, _)| at.elapsed() <= within)
}

/// "oops", "undo", "undo that", "take that back".
pub(super) fn is_undo(text: &str) -> bool {
    let phrase = text
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    matches!(
        phrase.as_str(),
        "oops"
            | "whoops"
            | "undo"
            | "undo that"
            | "undo it"
            | "take that back"
            | "oops undo"
            | "oops undo that"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desktop::NormPoint;
    use crate::models::Target;

    #[test]
    fn inverses_are_safe_and_launches_and_enter_have_none() {
        let scroll = Update::Ready(Action::Scroll {
            target: Target::Point(NormPoint { x: 0.5, y: 0.5 }),
            delta: -5,
        });
        assert!(matches!(
            inverse(&scroll, None),
            Some(Update::Ready(Action::Scroll { delta: 5, .. }))
        ));
        let enter = Update::Ready(Action::Key {
            chord: vec!["Enter".into()],
        });
        assert!(inverse(&enter, None).is_none());
        let editor = WindowInfo {
            id: "7".into(),
            title: "notes.txt - Mousepad".into(),
            app: None,
            editable: None,
            bounds: None,
        };
        let terminal = WindowInfo {
            title: "Terminal".into(),
            ..editor.clone()
        };
        let typed = Update::Ready(Action::Text("hi".into()));
        assert!(inverse(&typed, Some(&editor)).is_some_and(|u| needs_window(&u)));
        assert!(
            inverse(&typed, Some(&terminal)).is_none(),
            "never Ctrl+Z a terminal"
        );
        assert!(
            inverse(&typed, None).is_none(),
            "never Ctrl+Z an unknown window"
        );
        let open_url = Update::SemanticAction {
            intent: "open_url".into(),
            target: "example.com".into(),
            expected_effect: String::new(),
        };
        assert!(inverse(&open_url, None).is_none());
        let launch = Update::SemanticAction {
            intent: "launch_app".into(),
            target: "firefox".into(),
            expected_effect: String::new(),
        };
        assert!(inverse(&launch, None).is_none());
        let before = WindowInfo {
            id: "52428807".into(),
            title: "Terminal".into(),
            app: None,
            editable: None,
            bounds: None,
        };
        let focus = Update::SemanticAction {
            intent: "focus_window".into(),
            target: "Mousepad".into(),
            expected_effect: String::new(),
        };
        assert!(matches!(
            inverse(&focus, Some(&before)),
            Some(Update::SemanticAction { target, .. }) if target == "0x03200007"
        ));
        assert!(is_undo("Oops!") && is_undo("undo that") && !is_undo("undo the last three"));
    }
}
