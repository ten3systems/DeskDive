//! "Oops": undo the last desktop action where there is a safe inverse.
//! Scroll goes back, a window switch goes back to the window that was in front,
//! typing and editing keys get Ctrl+Z, a page load gets Back. Launches and clicks
//! have no safe inverse and clear the slot.
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::{Action, Update};
use crate::desktop::WindowInfo;

static LAST: Mutex<Option<(Update, Instant)>> = Mutex::new(None);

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
        Update::Ready(Action::Text(_)) => Some(ctrl_z()),
        Update::Ready(Action::Key { chord }) => {
            let keys = chord.join("+").to_ascii_lowercase();
            // Editing keys; never Enter, shortcuts or navigation.
            matches!(
                keys.as_str(),
                "backspace" | "delete" | "ctrl+v" | "ctrl+x" | "tab"
            )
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
            "open_url" => Some(Update::Ready(Action::Key {
                chord: vec!["alt".into(), "Left".into()],
            })),
            "clipboard_paste" => Some(ctrl_z()),
            _ => None,
        },
        _ => None,
    }
}

fn ctrl_z() -> Update {
    Update::Ready(Action::Key {
        chord: vec!["ctrl".into(), "z".into()],
    })
}

/// Record what undoes the action that just ran (or clear it if nothing does).
pub(super) fn record(inverse: Option<Update>) {
    *LAST.lock().unwrap() = inverse.map(|u| (u, Instant::now()));
}

/// The pending undo, if fresh enough. Taking it clears it.
pub(super) fn take(within: Duration) -> Option<Update> {
    let mut last = LAST.lock().unwrap();
    match last.take() {
        Some((u, at)) if at.elapsed() <= within => Some(u),
        _ => None,
    }
}

/// Whether an undo is pending and the action was this recent.
pub fn pending_within(within: Duration) -> bool {
    LAST.lock()
        .unwrap()
        .as_ref()
        .is_some_and(|(_, at)| at.elapsed() <= within)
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
