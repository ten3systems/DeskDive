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
//! - `reading_scroll` (reading mode) scrolls the same way, but leaves the pointer
//!   where it is when that is already over the column you're reading.
//! - `focus_window` (a wink, tsk and so on) focuses that window by id.
//! - `workspace_next` / `workspace_prev` are submitted as a `key` action with
//!   your workspace chord, through the same Gate (so dry-run holds them too).
use tokio::sync::broadcast::{
    Receiver,
    error::{RecvError, TryRecvError},
};

use super::{PerceptionEvent, PerceptionHandle};
use crate::control::{
    Action, CommandOrigin, ControlError, ControlHandle, Envelope, ExecutionMode, ResultMsg,
    SessionEvent, SessionState, Update,
};
use crate::desktop::{CaptureRequest, NormPoint, Observation};
use crate::models::Target;

/// Wheel ticks per flick (positive scrolls up, as in DeskDive's scroll action).
const SCROLL_TICKS: i32 = 5;
/// Most wheel ticks one perception event may ask for; the sidecar is not
/// trusted to bound this (a huge value would wedge the control job).
pub(super) const MAX_SCROLL_TICKS: i32 = 20;

pub(super) fn clamp_ticks(ticks: i32) -> i32 {
    ticks.clamp(-MAX_SCROLL_TICKS, MAX_SCROLL_TICKS)
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum MenuAction {
    ToggleMute,
    PauseResume,
    Stop,
    Scroll(i32),
    Workspace(i32),
    Mode(ExecutionMode),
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
        "mode:standard" => MenuAction::Mode(ExecutionMode::Standard),
        "mode:step_confirm" => MenuAction::Mode(ExecutionMode::StepConfirm),
        "mode:dry_run" => MenuAction::Mode(ExecutionMode::DryRun),
        "mode:guide" => MenuAction::Mode(ExecutionMode::Guide),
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

/// A fresh observation, and the envelope for one action against it.
async fn fresh(control: &ControlHandle) -> Result<(Observation, Envelope), String> {
    let obs = control
        .observe(CaptureRequest::default())
        .await
        .map_err(|e| e.to_string())?;
    let status = control.status().await.map_err(|e| e.to_string())?;
    let envelope = Envelope {
        session_id: status.session_id,
        generation_id: status.generation_id,
        scene_revision: status.scene_revision,
        command_id: format!("perception-{}", status.next_seq),
        seq: status.next_seq,
        observation_id: Some(obs.observation_id),
    };
    Ok((obs, envelope))
}

fn outcome(result: Result<ResultMsg, ControlError>) -> Result<(), String> {
    match result.map_err(|e| e.to_string())? {
        ResultMsg::Failed(reason) | ResultMsg::Nack { reason, .. } => Err(format!("{reason:?}")),
        _ => Ok(()),
    }
}

/// Scroll through DeskDive's Gate (and so dry-run, step-confirm and the
/// platform input backend), at the point `at` picks on a fresh observation.
async fn scroll_at(
    control: &ControlHandle,
    delta: i32,
    at: impl FnOnce(&Observation) -> Option<NormPoint>,
) -> Result<(), String> {
    let delta = clamp_ticks(delta);
    if delta == 0 {
        return Ok(());
    }
    let (obs, envelope) = fresh(control).await?;
    let target = at(&obs).unwrap_or(NormPoint { x: 0.5, y: 0.5 });
    let scroll = Action::Scroll {
        target: Target::Point(target),
        delta,
    };
    outcome(
        control
            .act_for_person(envelope, Update::Ready(scroll))
            .await,
    )
}

/// Focus one window by its id, through the same Gate.
async fn focus_window(control: &ControlHandle, id: String) -> Result<(), String> {
    if !is_window_id(&id) {
        return Err("not a window id".into());
    }
    let (_, envelope) = fresh(control).await?;
    let focus = Update::SemanticAction {
        intent: "focus_window".into(),
        target: id,
        expected_effect: "The window you were looking at has focus".into(),
    };
    outcome(control.act_for_person(envelope, focus).await)
}

async fn switch_workspace(control: &ControlHandle, dir: i32) -> Result<(), String> {
    let Some(chord) = workspace_chord(dir, |k| std::env::var(k).ok()) else {
        return Err(
            "set DESKDIVE_PERCEPTION_WORKSPACE_NEXT/_PREV to your workspace key chords".into(),
        );
    };
    let (_, envelope) = fresh(control).await?;
    outcome(
        control
            .submit(envelope, Update::Ready(Action::Key { chord }))
            .await,
    )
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
    scroll_at(control, delta, |obs| {
        gaze.and_then(|g| norm_in(&obs.bounds, g.x, g.y))
    })
    .await
}

/// Where to scroll for reading mode: the pointer if it's already over the
/// column (`area`: x, y, w, h), else the line you just read. None if that is
/// outside the captured screen.
pub(super) fn reading_target(
    bounds: &crate::desktop::Rect,
    pointer: Option<NormPoint>,
    area: [f64; 4],
    line: (f64, f64),
) -> Option<NormPoint> {
    let [x, y, w, h] = area;
    let over_column = pointer.filter(|p| {
        let px = f64::from(bounds.x) + p.x * f64::from(bounds.width);
        let py = f64::from(bounds.y) + p.y * f64::from(bounds.height);
        (x..x + w).contains(&px) && (y..y + h).contains(&py)
    });
    over_column.or_else(|| norm_in(bounds, line.0, line.1))
}

/// Whatever arrived while an action ran is stale (a burst of scrolls) and is
/// dropped, except a Stop, which must never be lost.
async fn catch_up(events: &mut Receiver<PerceptionEvent>, control: &ControlHandle) {
    let mut stop = false;
    loop {
        match events.try_recv() {
            Ok(ev) => stop |= is_stop(&ev),
            Err(TryRecvError::Lagged(_)) => {}
            Err(_) => break,
        }
    }
    if stop && let Err(e) = control.cancel_task().await {
        tracing::warn!("Perception stop failed: {e}");
    }
}

/// A refused wink or swipe looks like a broken one: say why at the dot, at most
/// every 20 seconds, since some winks are only blinks.
async fn say_if_stopped(
    perception: &PerceptionHandle,
    control: &ControlHandle,
    told: &mut Option<std::time::Instant>,
) {
    if told.is_some_and(|at| at.elapsed() < std::time::Duration::from_secs(20)) {
        return;
    }
    let text = match control.status().await.map(|s| s.state) {
        Ok(SessionState::Paused) => "Paused. Look at the dot and pick Carry on.",
        Ok(SessionState::Terminated) => "Stopped. Look at the dot and pick Carry on.",
        _ => return,
    };
    *told = Some(std::time::Instant::now());
    let msg = serde_json::json!({"type": "say", "text": text});
    if let Err(e) = perception.tell(msg, "say").await {
        tracing::debug!("Perception did not show it: {e}");
    }
}

fn is_stop(ev: &PerceptionEvent) -> bool {
    matches!(ev, PerceptionEvent::MenuSelect { id, command, .. }
        if action_for(id, command.as_deref()) == MenuAction::Stop)
}

/// An X11 window id as ddperc sends it. Anything else (a title, say) is refused:
/// the sidecar may name one window, not search for one.
fn is_window_id(id: &str) -> bool {
    id.strip_prefix("0x")
        .is_some_and(|hex| u32::from_str_radix(hex, 16).is_ok())
}

/// Pause while the screen is locked, so no input reaches the lock screen, and
/// resume at unlock only if DeskDive was idle when it locked (a task cut off
/// by the lock stays paused for you to look at). ddperc says when; before resuming,
/// DeskDive asks the desktop itself, so the sidecar can't undo a pause.
pub fn spawn_lock_pause(perception: &PerceptionHandle, control: ControlHandle) {
    let mut sleep = perception.sleep_state();
    tokio::spawn(async move {
        let mut ours = false;
        let mut was = false;
        loop {
            let locked = sleep.borrow_and_update().locked;
            if locked != was {
                was = locked;
                let result = match control.status().await.map(|s| s.state) {
                    Ok(SessionState::Terminated) => Ok(()),
                    Ok(SessionState::Paused) if !locked && ours => {
                        ours = false;
                        if screen_unlocked().await {
                            tracing::info!("Perception: screen unlocked, resuming");
                            control.resume().await
                        } else {
                            tracing::warn!(
                                "Perception: can't confirm that the screen is unlocked; DeskDive stays paused."
                            );
                            Ok(())
                        }
                    }
                    Ok(SessionState::Paused) => Ok(()),
                    Ok(state) if locked => {
                        ours = idle_before_lock(state);
                        tracing::info!("Perception: screen locked, pausing");
                        control.pause().await
                    }
                    Ok(_) => {
                        ours = false;
                        Ok(())
                    }
                    Err(e) => Err(e),
                };
                if let Err(e) = result {
                    tracing::warn!("Perception lock handling failed: {e}");
                }
            }
            if sleep.changed().await.is_err() {
                return;
            }
        }
    });
}

/// Only a DeskDive that was doing nothing may carry on by itself after an unlock.
fn idle_before_lock(state: SessionState) -> bool {
    matches!(state, SessionState::Ready | SessionState::Listening)
}

/// Ask the desktop's lock service (the same two ddperc follows).
async fn screen_unlocked() -> bool {
    for (name, path) in [
        ("org.gnome.ScreenSaver", "/org/gnome/ScreenSaver"),
        (
            "org.freedesktop.ScreenSaver",
            "/org/freedesktop/ScreenSaver",
        ),
    ] {
        let method = format!("{name}.GetActive");
        let asked = tokio::process::Command::new("gdbus")
            .args(["call", "--session", "--timeout", "2", "--dest", name])
            .args(["--object-path", path, "--method", &method])
            .kill_on_drop(true)
            .output()
            .await;
        if let Ok(out) = asked
            && out.status.success()
        {
            return String::from_utf8_lossy(&out.stdout).contains("false");
        }
    }
    false
}

/// Keep ddperc's Mode page right: tell it the mode each time it connects.
pub fn spawn_mode_reports(perception: &PerceptionHandle, mode: ExecutionMode) {
    let mut connected = perception.connected();
    super::mode_is(mode);
    tokio::spawn(async move {
        while connected.changed().await.is_ok() {
            if *connected.borrow_and_update() {
                super::send_mode();
            }
        }
    });
}

/// Show what DeskDive says next to the dot, and whether it is working, paused or
/// muted: the person looks at the screen, not at the terminal it runs in.
pub fn spawn_captions(perception: PerceptionHandle, control: ControlHandle) {
    tokio::spawn(async move {
        let Ok(mut events) = control.events().await else {
            return;
        };
        let mut connected = perception.connected();
        let mut tick = tokio::time::interval(std::time::Duration::from_millis(300));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let (mut said, mut fresh, mut shown) = (String::new(), false, None);
        let mut held = None; // the turn whose "Choices:" are being held back
        loop {
            let msg = tokio::select! {
                event = events.recv() => {
                    match event {
                        Ok(SessionEvent::Text(text)) => {
                            said.push_str(&text);
                            fresh = true;
                        }
                        // Without this a failed step looks like being ignored.
                        Ok(SessionEvent::Error(reason)) => {
                            said.push_str(&format!(" {reason} "));
                            fresh = true;
                        }
                        Err(RecvError::Closed) => return,
                        _ => {}
                    }
                    continue;
                }
                Ok(()) = connected.changed() => {
                    shown = None; // a new sidecar knows nothing yet
                    continue;
                }
                _ = tick.tick() => {
                    let Ok(status) = control.status().await else {
                        return;
                    };
                    let now = (status.state, status.muted);
                    // An answer streams in pieces: show it once it pauses.
                    if shown != Some(now) {
                        shown = Some(now);
                        serde_json::json!({"type": "state", "state": now.0, "muted": now.1})
                    } else if fresh || said.trim().is_empty() {
                        fresh = false;
                        continue;
                    } else if status.state == SessionState::Running
                        && said.to_ascii_lowercase().contains("choices:")
                    {
                        // The options may still be coming in. But if a new turn has
                        // started since, they belong to one that was cut off: an old
                        // question must not come back glued to the next answer.
                        if *held.get_or_insert(status.generation_id) != status.generation_id {
                            tracing::info!("Dropped the choices of a turn that was cut off");
                            said.clear();
                            held = None;
                        }
                        continue;
                    } else {
                        held = None;
                        // The options end with their line: whatever was said after
                        // them (an error, the next answer) is not part of the last one.
                        let (mut answer, mut after) = (said.as_str(), "");
                        if let Some(at) = said.to_ascii_lowercase().rfind("choices:")
                            && let Some(end) = said[at..].find('\n')
                        {
                            (answer, after) = said.split_at(at + end);
                        }
                        // The planner may end with "Log: show" or "Log: hide".
                        let (answer, log) = split_log(answer);
                        if let Some(show) = log {
                            crate::perception::log_window(show);
                        }
                        let words: Vec<_> = answer.split_whitespace().collect();
                        let (text, options) = split_choices(&words.join(" "));
                        let text = if options.is_empty() {
                            format!("{text} {}", after.split_whitespace().collect::<Vec<_>>().join(" "))
                        } else {
                            text
                        };
                        let text: String = text.chars().take(400).collect();
                        said.clear();
                        tracing::info!("Shown at the dot: {}", crate::traced(&text));
                        if options.is_empty() {
                            serde_json::json!({"type": "say", "text": text})
                        } else {
                            // Around the spot you were looking at when you asked.
                            let at = crate::perception::command_gaze().map(|g| [g.x.round(), g.y.round()]);
                            tracing::info!("Offering choices: {}", crate::traced(&options.join(" | ")));
                            serde_json::json!({"type": "choices", "question": text, "options": options, "at": at})
                        }
                    }
                }
            };
            let kind = msg["type"].as_str().unwrap_or_default().to_owned();
            if *connected.borrow()
                && let Err(e) = perception.tell(msg, &kind).await
            {
                tracing::debug!("Perception did not show it: {e}");
            }
        }
    });
}

/// The planner's answer, without its last "Choices: a | b | c" part, and those options.
/// Fewer than two options are no choice: the text is left as it was.
/// The planner's "Log: show" or "Log: hide", on a line of its own or after the
/// last sentence, taken out of what it said.
pub(super) fn split_log(text: &str) -> (String, Option<bool>) {
    let mut log = None;
    let lines: Vec<String> = text
        .lines()
        .map(|line| {
            let end = line.trim_end_matches(['.', '!', '*', ' ']);
            let lower = end.to_ascii_lowercase();
            for (tail, show) in [("log: show", true), ("log: hide", false)] {
                if lower.ends_with(tail) {
                    log = Some(show);
                    return end[..end.len() - tail.len()].trim_end_matches(['*', ' ']).to_owned();
                }
            }
            line.to_owned()
        })
        .collect();
    (lines.join("\n"), log)
}

#[test]
fn the_planners_log_line_is_taken_out() {
    assert_eq!(split_log("Here it is. Log: show."), ("Here it is.".into(), Some(true)));
    assert_eq!(split_log("Done.\n**Log: hide**\nChoices: a | b"), ("Done.\n\nChoices: a | b".into(), Some(false)));
    assert_eq!(split_log("The log: show me which one?"), ("The log: show me which one?".into(), None));
}

pub(super) fn split_choices(text: &str) -> (String, Vec<String>) {
    let Some(at) = text.to_ascii_lowercase().rfind("choices:") else {
        return (text.to_owned(), Vec::new());
    };
    let options: Vec<String> = text[at + "choices:".len()..]
        .split('|')
        .map(|o| {
            o.trim_matches(['*', ' '])
                .trim_end_matches(['.', '?', '!'])
                .trim()
                .to_owned()
        })
        .filter(|o| !o.is_empty())
        .map(|o| o.chars().take(60).collect())
        .take(5)
        .collect();
    let question = text[..at].trim().trim_end_matches('*').trim();
    // One option only after a yes/no question: "No gmail tab. Open one? Choices: Open a new gmail tab".
    if options.len() < 2 && !(options.len() == 1 && question.ends_with('?')) {
        return (text.to_owned(), Vec::new());
    }
    (question.to_owned(), options)
}

/// Run until the perception client stops.
pub fn spawn_menu_actions(perception: PerceptionHandle, control: ControlHandle) {
    tokio::spawn(async move {
        let connected = perception.connected();
        let sleep = perception.sleep_state();
        let mut events = perception.subscribe();
        let mut told = None;
        loop {
            let ev = match events.recv().await {
                Ok(ev) => ev,
                Err(RecvError::Lagged(_)) => continue,
                Err(RecvError::Closed) => return,
            };
            // Fail closed for actions too: nothing queued before a disconnect
            // or stall acts afterwards.
            if !*connected.borrow() {
                continue;
            }
            // Nor does anything sent before a sleep, except a Stop.
            if sleep.borrow().asleep {
                if is_stop(&ev)
                    && let Err(e) = control.cancel_task().await
                {
                    tracing::warn!("Perception stop failed: {e}");
                }
                continue;
            }
            if let PerceptionEvent::ReadingScroll {
                ticks, x, y, area, ..
            } = ev
            {
                let scrolled = scroll_at(&control, ticks, |obs| {
                    let pointer = obs.pointer.as_ref().map(|p| p.point);
                    reading_target(&obs.bounds, pointer, area, (x, y))
                })
                .await;
                if let Err(e) = scrolled {
                    tracing::warn!("Reading scroll failed: {e}");
                }
                catch_up(&mut events, &control).await;
                continue;
            }
            if let PerceptionEvent::FocusWindow { id, by, .. } = ev {
                tracing::info!("Perception: {by:?} -> focus {id:?}");
                if let Err(e) = focus_window(&control, id).await {
                    tracing::warn!("Window focus failed: {e}");
                    say_if_stopped(&perception, &control, &mut told).await;
                }
                catch_up(&mut events, &control).await;
                continue;
            }
            let (id, action) = match ev {
                PerceptionEvent::MenuSelect { id, command, .. } => {
                    let action = action_for(&id, command.as_deref());
                    if id.starts_with("choice:")
                        && let MenuAction::Command(text) = &action
                    {
                        crate::picked_choice(text);
                    }
                    (id, action)
                }
                // A gesture acts only through its mapped intent; plain commands
                // are not accepted from gestures.
                PerceptionEvent::Gesture {
                    gesture,
                    intent: Some(intent),
                    ..
                } => (format!("{gesture}:{intent}"), action_for(&intent, None)),
                // A head shake right after an action means "oops". At any other
                // time it is conversation and is ignored.
                PerceptionEvent::Gesture { gesture, .. }
                    if gesture == "shake"
                        && crate::control::undo::pending_within(
                            crate::control::undo::SHAKE_WINDOW,
                        ) =>
                {
                    ("shake:undo".into(), MenuAction::Command("undo".into()))
                }
                PerceptionEvent::TargetPick { id, .. } if super::client::picked(id) => {
                    ("show_me:pick".into(), MenuAction::Command("click".into()))
                }
                _ => continue,
            };
            tracing::info!(
                "Perception: {id} -> {}",
                match &action {
                    MenuAction::Command(t) => format!("Command({} chars)", t.chars().count()),
                    a => format!("{a:?}"),
                }
            );
            let result = match action {
                // Read the real state each time: the tray or panel may have
                // changed it since the last petal pick.
                MenuAction::ToggleMute => match control.status().await {
                    Ok(s) => control.set_muted(!s.muted).await,
                    Err(e) => Err(e),
                },
                // The petal says "Carry on" while paused or stopped, so it must.
                // A locked screen never gets here: ddperc is asleep then.
                MenuAction::PauseResume => match control.status().await {
                    // Stopped too: with the daemon, DeskDive is still there to carry on.
                    Ok(s) if matches!(s.state, SessionState::Paused | SessionState::Terminated) => {
                        control.resume().await
                    }
                    Ok(_) => control.pause().await,
                    Err(e) => Err(e),
                },
                // The menu's Stop drops the task in hand; DeskDive keeps listening.
                // Quitting DeskDive stays with Escape twice, "stop" or the terminal.
                MenuAction::Stop => control.cancel_task().await,
                MenuAction::Scroll(delta) => {
                    if let Err(e) = scroll(&control, &perception, delta).await {
                        tracing::warn!("Perception scroll failed: {e}");
                        say_if_stopped(&perception, &control, &mut told).await;
                    }
                    Ok(())
                }
                MenuAction::Workspace(dir) => {
                    if let Err(e) = switch_workspace(&control, dir).await {
                        tracing::warn!("Perception workspace switch failed: {e}");
                        say_if_stopped(&perception, &control, &mut told).await;
                    }
                    Ok(())
                }
                // ddperc asks first before Standard, the only one with fewer checks.
                MenuAction::Mode(mode) => control.set_execution_mode(mode).await,
                MenuAction::Command(text) => {
                    control.command_as(CommandOrigin::Perception, text).await
                }
                MenuAction::None => Ok(()),
            };
            if let Err(e) = result {
                tracing::warn!("Perception menu action {id} failed: {e}");
            }
            catch_up(&mut events, &control).await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecar_scroll_is_clamped() {
        assert_eq!(clamp_ticks(i32::MAX), MAX_SCROLL_TICKS);
        assert_eq!(clamp_ticks(i32::MIN), -MAX_SCROLL_TICKS);
        assert_eq!(clamp_ticks(-3), -3);
    }

    #[test]
    fn only_an_idle_session_resumes_after_unlock() {
        assert!(idle_before_lock(SessionState::Ready));
        assert!(idle_before_lock(SessionState::Listening));
        assert!(!idle_before_lock(SessionState::Running));
        assert!(!idle_before_lock(SessionState::Reviewing));
    }

    #[test]
    fn focus_takes_only_window_ids() {
        assert!(is_window_id("0x3a00007"));
        for bad in ["Terminal", "-k", "0x", "0xzz", "12345", "0x1234567890"] {
            assert!(!is_window_id(bad), "{bad}");
        }
    }

    #[test]
    fn a_stop_is_recognised_in_the_backlog() {
        let pick = |id: &str| PerceptionEvent::MenuSelect {
            t: 1,
            id: id.into(),
            label: String::new(),
            command: None,
        };
        assert!(is_stop(&pick("stop")));
        assert!(!is_stop(&pick("mute")));
    }

    #[test]
    fn choices_are_taken_off_the_answer() {
        let (text, options) =
            split_choices("Which file? Choices: notes.txt | todo.txt | Both of them.");
        assert_eq!(text, "Which file?");
        assert_eq!(options, ["notes.txt", "todo.txt", "Both of them"]);
        let (text, options) =
            split_choices("Which? **Choices:** Close the terminal | Close the editor");
        assert_eq!(
            (text.as_str(), options[0].as_str()),
            ("Which?", "Close the terminal")
        );
        let (text, options) = split_choices("Close it? choices: Save first|Close without saving");
        assert_eq!((text.as_str(), options.len()), ("Close it?", 2));
        let (text, options) =
            split_choices("No gmail tab. Open one? Choices: Open a new gmail tab");
        assert_eq!(
            (text.as_str(), options.len()),
            ("No gmail tab. Open one?", 1)
        );
        for plain in ["No choices: here", "Done.", "Pick one. Choices: only one"] {
            assert_eq!(split_choices(plain), (plain.to_owned(), vec![]));
        }
    }

    #[test]
    fn maps_builtins_and_commands() {
        assert_eq!(action_for("mute", None), MenuAction::ToggleMute);
        assert_eq!(action_for("pause_resume", None), MenuAction::PauseResume);
        assert_eq!(action_for("stop", None), MenuAction::Stop);
        assert_eq!(action_for("dictate", None), MenuAction::None);
        assert_eq!(
            action_for("mode:guide", None),
            MenuAction::Mode(ExecutionMode::Guide)
        );
        assert_eq!(action_for("mode:off", None), MenuAction::None);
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

    #[test]
    fn reading_scroll_leaves_a_pointer_over_the_column_alone() {
        let b = crate::desktop::Rect {
            x: 0,
            y: 0,
            width: 5000,
            height: 1000,
        };
        let area = [1000.0, 0.0, 1000.0, 1000.0];
        let over = NormPoint { x: 0.3, y: 0.2 };
        assert_eq!(
            reading_target(&b, Some(over), area, (1500.0, 700.0)),
            Some(over)
        );
        let line = Some(NormPoint { x: 0.3, y: 0.7 });
        let sidebar = NormPoint { x: 0.1, y: 0.2 };
        assert_eq!(
            reading_target(&b, Some(sidebar), area, (1500.0, 700.0)),
            line
        );
        assert_eq!(reading_target(&b, None, area, (1500.0, 700.0)), line);
        assert_eq!(reading_target(&b, None, area, (9000.0, 700.0)), None);
    }
}
