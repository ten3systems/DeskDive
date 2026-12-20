//! Radial-menu selections from ddperc mapped onto DeskDive controls.
//!
//! Only `menu_select` events act. Built-in ids map to existing control-plane
//! calls (the same ones the HUD and tray use); an item with a `command` is
//! sent as a command, so it goes through the Brain and the local Gate/Confirm
//! exactly like a spoken one. Nothing here injects input or approves a Confirm.
//! "dictate" is handled inside ddperc (it opens the mic gate once).
//!
//! Gesture intents use the same table plus two more:
//! - `scroll_up` / `scroll_down` are submitted as a DeskDive `scroll` action at
//!   the point you're looking at, so they pass the Gate and the platform input
//!   backend (the shared hands layer on Wayland) like any other action.
//! - `workspace_next` / `workspace_prev` are submitted as a `key` action with
//!   your workspace chord, through the same Gate (so dry-run holds them too).
use tokio::sync::broadcast::error::RecvError;

use super::{PerceptionEvent, PerceptionHandle};
use crate::control::{Action, ControlHandle, Envelope, SessionState, Update};
use crate::desktop::{CaptureRequest, NormPoint};
use crate::models::Target;

/// Wheel ticks per flick (positive scrolls up, as in DeskDive's scroll action).
const SCROLL_TICKS: i32 = 5;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum MenuAction {
    ToggleMute,
    PauseResume,
    Stop,
    Scroll(i32),
    Workspace(i32),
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
        "scroll_up" => MenuAction::Scroll(SCROLL_TICKS),
        "scroll_down" => MenuAction::Scroll(-SCROLL_TICKS),
        "workspace_next" => MenuAction::Workspace(1),
        "workspace_prev" => MenuAction::Workspace(-1),
        _ => MenuAction::None,
    }
}

/// Key chord that moves `dir` workspaces. `DESKDIVE_PERCEPTION_WORKSPACE_NEXT` /
/// `_PREV` (e.g. `super+pagedown`) override; niri's default binds are used
/// under niri. Elsewhere there is no safe default, so it must be configured.
pub(super) fn workspace_chord(
    dir: i32,
    env: impl Fn(&str) -> Option<String>,
) -> Option<Vec<String>> {
    let key = if dir > 0 {
        "DESKDIVE_PERCEPTION_WORKSPACE_NEXT"
    } else {
        "DESKDIVE_PERCEPTION_WORKSPACE_PREV"
    };
    let chord = env(key).or_else(|| {
        env("NIRI_SOCKET").map(|_| {
            if dir > 0 {
                "super+pagedown"
            } else {
                "super+pageup"
            }
            .to_string()
        })
    })?;
    let keys: Vec<String> = chord
        .split('+')
        .map(|k| k.trim().to_ascii_lowercase())
        .filter(|k| !k.is_empty())
        .collect();
    (!keys.is_empty()).then_some(keys)
}

/// Submit one action through DeskDive's Gate (and so dry-run, step-confirm and
/// the platform input backend), against a fresh observation.
async fn submit_action(
    control: &ControlHandle,
    action: impl FnOnce(&crate::desktop::Observation) -> Action,
) -> Result<(), String> {
    let obs = control
        .observe(CaptureRequest::default())
        .await
        .map_err(|e| e.to_string())?;
    let action = action(&obs);
    let status = control.status().await.map_err(|e| e.to_string())?;
    let envelope = Envelope {
        session_id: status.session_id,
        generation_id: status.generation_id,
        scene_revision: status.scene_revision,
        command_id: format!("perception-{}", status.next_seq),
        seq: status.next_seq,
        observation_id: Some(obs.observation_id),
    };
    let result = control
        .submit(envelope, Update::Ready(action))
        .await
        .map_err(|e| e.to_string())?;
    tracing::debug!("Perception action result: {result:?}");
    Ok(())
}

async fn switch_workspace(control: &ControlHandle, dir: i32) -> Result<(), String> {
    let Some(chord) = workspace_chord(dir, |k| std::env::var(k).ok()) else {
        return Err(
            "set DESKDIVE_PERCEPTION_WORKSPACE_NEXT/_PREV to your workspace key chords".into(),
        );
    };
    submit_action(control, |_| Action::Key { chord }).await
}

/// Map a desktop point (from ddperc) into an observation's normalised space.
pub(super) fn norm_in(bounds: &crate::desktop::Rect, x: f64, y: f64) -> Option<NormPoint> {
    let nx = (x - f64::from(bounds.x)) / f64::from(bounds.width.max(1));
    let ny = (y - f64::from(bounds.y)) / f64::from(bounds.height.max(1));
    ((0.0..1.0).contains(&nx) && (0.0..1.0).contains(&ny)).then_some(NormPoint { x: nx, y: ny })
}

/// Scroll where you're looking (or the centre), through DeskDive's Gate.
async fn scroll(
    control: &ControlHandle,
    perception: &PerceptionHandle,
    delta: i32,
) -> Result<(), String> {
    let gaze = perception
        .gaze()
        .filter(|g| g.at.elapsed() <= std::time::Duration::from_secs(3));
    submit_action(control, |obs| {
        let target = gaze
            .and_then(|g| norm_in(&obs.bounds, g.x, g.y))
            .unwrap_or(NormPoint { x: 0.5, y: 0.5 });
        Action::Scroll {
            target: Target::Point(target),
            delta,
        }
    })
    .await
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
            let (id, action) = match ev {
                PerceptionEvent::MenuSelect { id, command, .. } => {
                    let action = action_for(&id, command.as_deref());
                    (id, action)
                }
                // A gesture acts only through its mapped intent; plain commands
                // are not accepted from gestures.
                PerceptionEvent::Gesture {
                    gesture,
                    intent: Some(intent),
                    ..
                } => (format!("{gesture}:{intent}"), action_for(&intent, None)),
                _ => continue,
            };
            tracing::info!("Perception: {id} -> {action:?}");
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
                MenuAction::Scroll(delta) => {
                    if let Err(e) = scroll(&control, &perception, delta).await {
                        tracing::warn!("Perception scroll failed: {e}");
                    }
                    Ok(())
                }
                MenuAction::Workspace(dir) => {
                    if let Err(e) = switch_workspace(&control, dir).await {
                        tracing::warn!("Perception workspace switch failed: {e}");
                    }
                    Ok(())
                }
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
        assert_eq!(
            action_for("scroll_down", None),
            MenuAction::Scroll(-SCROLL_TICKS)
        );
        assert_eq!(
            action_for("workspace_prev", None),
            MenuAction::Workspace(-1)
        );
    }

    #[test]
    fn workspace_chords() {
        let env = |set: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                set.iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| v.to_string())
            }
        };
        assert_eq!(
            workspace_chord(1, env(&[("NIRI_SOCKET", "/s")])).unwrap(),
            ["super", "pagedown"]
        );
        assert_eq!(
            workspace_chord(
                -1,
                env(&[
                    ("NIRI_SOCKET", "/s"),
                    ("DESKDIVE_PERCEPTION_WORKSPACE_PREV", "Ctrl+Alt+Left")
                ])
            )
            .unwrap(),
            ["ctrl", "alt", "left"]
        );
        assert_eq!(
            workspace_chord(1, env(&[("HYPRLAND_INSTANCE_SIGNATURE", "x")])),
            None
        );
        assert_eq!(
            workspace_chord(1, env(&[("DESKDIVE_PERCEPTION_WORKSPACE_NEXT", " + ")])),
            None
        );
    }

    #[test]
    fn gaze_point_normalised_into_observation() {
        let b = crate::desktop::Rect {
            x: 2560,
            y: 0,
            width: 2560,
            height: 1440,
        };
        let p = norm_in(&b, 3840.0, 720.0).unwrap();
        assert!((p.x - 0.5).abs() < 1e-9 && (p.y - 0.5).abs() < 1e-9);
        assert!(norm_in(&b, 100.0, 720.0).is_none());
    }
}
