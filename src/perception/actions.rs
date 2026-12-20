//! Radial-menu selections from ddperc mapped onto DeskDive controls.
//!
//! Only `menu_select` events act. Built-in ids map to existing control-plane
//! calls (the same ones the HUD and tray use); an item with a `command` is
//! sent as a command, so it goes through the Brain and the local Gate/Confirm
//! exactly like a spoken one. Nothing here injects input or approves a Confirm.
//! "dictate" is handled inside ddperc (it opens the mic gate once).
use tokio::sync::broadcast::error::RecvError;

use super::{PerceptionEvent, PerceptionHandle};
use crate::control::{ControlHandle, SessionState};

#[derive(Debug, PartialEq, Eq)]
pub(super) enum MenuAction {
    ToggleMute,
    PauseResume,
    Stop,
    Command(String),
    /// Handled by ddperc, or unknown: nothing to do here.
    None,
}

pub(super) fn action_for(id: &str, command: Option<&str>) -> MenuAction {
    if let Some(text) = command.map(str::trim).filter(|t| !t.is_empty()) {
        return MenuAction::Command(text.to_owned());
    }
    match id {
        "mute" => MenuAction::ToggleMute,
        "pause_resume" => MenuAction::PauseResume,
        "stop" => MenuAction::Stop,
        _ => MenuAction::None,
    }
}

/// Run until the perception client stops.
pub fn spawn_menu_actions(perception: PerceptionHandle, control: ControlHandle) {
    tokio::spawn(async move {
        let mut events = perception.subscribe();
        loop {
            let ev = match events.recv().await {
                Ok(ev) => ev,
                Err(RecvError::Lagged(_)) => continue,
                Err(RecvError::Closed) => return,
            };
            let PerceptionEvent::MenuSelect { id, command, .. } = ev else {
                continue;
            };
            let action = action_for(&id, command.as_deref());
            tracing::info!("Perception menu: {id} -> {action:?}");
            let result = match action {
                // Read the real state each time: the tray or panel may have
                // changed it since the last petal pick.
                MenuAction::ToggleMute => match control.status().await {
                    Ok(s) => control.set_muted(!s.muted).await,
                    Err(e) => Err(e),
                },
                MenuAction::PauseResume => match control.status().await {
                    Ok(s) if s.state == SessionState::Paused => control.resume().await,
                    Ok(_) => control.pause().await,
                    Err(e) => Err(e),
                },
                MenuAction::Stop => control.stop().await,
                MenuAction::Command(text) => control.command(text).await,
                MenuAction::None => Ok(()),
            };
            if let Err(e) = result {
                tracing::warn!("Perception menu action {id} failed: {e}");
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_builtins_and_commands() {
        assert_eq!(action_for("mute", None), MenuAction::ToggleMute);
        assert_eq!(action_for("pause_resume", None), MenuAction::PauseResume);
        assert_eq!(action_for("stop", None), MenuAction::Stop);
        assert_eq!(action_for("dictate", None), MenuAction::None);
        assert_eq!(
            action_for("x", Some("  open the terminal ")),
            MenuAction::Command("open the terminal".into())
        );
        assert_eq!(action_for("mute", Some("   ")), MenuAction::ToggleMute);
        assert_eq!(action_for("anything", None), MenuAction::None);
    }
}
