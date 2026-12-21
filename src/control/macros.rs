//! Taught step lists: "teach gmail: open chrome, press ctrl+shift+a, type gmail, press enter",
//! or "remember that as gmail" after a command that worked. Saying the name replays the
//! steps directly, without a model; each step is still admitted and checked like any
//! other, and a failed step stops the rest.
use std::{collections::BTreeMap, path::PathBuf, sync::Mutex, time::Duration};

use serde::{Deserialize, Serialize};

use super::{Action, Update};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Macro {
    /// What the person said when teaching it: the command the steps carry out.
    pub said: String,
    pub steps: Vec<Update>,
}

/// Steps of the current command that went through, for "remember that as …".
static RECORDED: Mutex<(String, Vec<Update>)> = Mutex::new((String::new(), Vec::new()));

/// Whether the last desktop step went through: a replay stops at the first that didn't.
static STEP_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Set while a taught list replays: its keys go to any window (not only a
/// browser), and a step that errors stops the list instead of the session.
static REPLAYING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn set_replaying(on: bool) {
    REPLAYING.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(super) fn replaying() -> bool {
    REPLAYING.load(std::sync::atomic::Ordering::SeqCst)
}

pub(super) fn step_done(ok: bool) {
    STEP_OK.store(ok, std::sync::atomic::Ordering::SeqCst);
}

pub(super) fn step_ok() -> bool {
    STEP_OK.load(std::sync::atomic::Ordering::SeqCst)
}

pub(super) fn start_recording(command: &str) {
    *RECORDED.lock().unwrap() = (command.to_string(), Vec::new());
}

pub(super) fn record_step(update: &Update) {
    RECORDED.lock().unwrap().1.push(update.clone());
}

fn path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("deskdive").join("macros.json"))
}

fn load() -> BTreeMap<String, Macro> {
    path()
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

fn save(all: &BTreeMap<String, Macro>) -> Result<(), String> {
    let path = path().ok_or("No config folder")?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(
        &tmp,
        serde_json::to_vec_pretty(all).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    std::fs::rename(tmp, path).map_err(|e| e.to_string())
}

/// Lower-case words only, so "Gmail!" and "gmail" are one name.
fn key(name: &str) -> String {
    name.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// What a teaching phrase asks for.
#[derive(Debug, PartialEq)]
pub(super) enum Teach {
    /// "teach NAME: steps" / "learn NAME: steps".
    Steps(String, String),
    /// "remember that as NAME" / "save that as NAME".
    Last(String),
    /// "forget NAME".
    Forget(String),
}

pub(super) fn teach(text: &str) -> Option<Teach> {
    let t = text.trim();
    let lower = t.to_lowercase();
    for p in ["teach ", "learn "] {
        if let Some(rest) = lower.strip_prefix(p)
            && let Some((name, _)) = rest.split_once(':')
            && let Some((_, steps)) = t.split_once(':')
        {
            return Some(Teach::Steps(key(name), steps.trim().to_string()));
        }
    }
    for p in [
        "remember that as ",
        "remember this as ",
        "save that as ",
        "save this as ",
        "learn that as ",
        "learn this as ",
    ] {
        if let Some(name) = lower.strip_prefix(p) {
            return Some(Teach::Last(key(name)));
        }
    }
    lower.strip_prefix("forget ").map(|n| Teach::Forget(key(n)))
}

/// One spoken step as an action. `resolve` turns "open X" / "switch to X" /
/// "go to X" into a native action (the fast path), or None.
pub(super) fn step(text: &str, resolve: impl Fn(&str) -> Option<Update>) -> Option<Update> {
    let t = text.trim().trim_end_matches('.');
    let lower = t.to_lowercase();
    for p in ["press ", "hit ", "push "] {
        if let Some(keys) = lower.strip_prefix(p) {
            let chord: Vec<String> = keys
                .split(|c: char| c == '+' || c == '-' || c.is_whitespace())
                .filter(|k| !k.is_empty() && *k != "and")
                .map(|k| match k {
                    "control" => "ctrl".into(),
                    "enter" | "return" => "Enter".into(),
                    "escape" | "esc" => "Escape".into(),
                    "tab" => "Tab".into(),
                    "space" => "space".into(),
                    "backspace" => "BackSpace".into(),
                    "windows" | "win" | "meta" => "super".into(),
                    k => k.to_string(),
                })
                .collect();
            return (!chord.is_empty() && chord.len() <= 4)
                .then_some(Update::Ready(Action::Key { chord }));
        }
    }
    for p in ["type ", "write ", "enter text "] {
        if lower.starts_with(p) {
            let words = t[p.len()..].trim().trim_matches(['"', '\'', '“', '”']);
            return (!words.is_empty()).then(|| Update::Ready(Action::Text(words.into())));
        }
    }
    if let Some(rest) = lower.strip_prefix("wait ") {
        let n: f64 = rest.split_whitespace().next()?.parse().ok()?;
        return (n > 0.0 && n <= 30.0)
            .then(|| Update::Ready(Action::Wait(Duration::from_secs_f64(n))));
    }
    resolve(t)
}

/// Split "a, then b; c and then d" into steps.
fn split_steps(steps: &str) -> Vec<String> {
    let mut s = steps.to_string();
    for sep in [" and then ", " then ", ";"] {
        s = s.replace(sep, ",");
    }
    s.split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(String::from)
        .collect()
}

/// Learn NAME from spoken steps. `taken` says whether a name already means
/// something else (a built-in command). Returns what to tell the person.
pub(super) fn learn(
    name: &str,
    steps: &str,
    taken: impl Fn(&str) -> bool,
    resolve: impl Fn(&str) -> Option<Update>,
) -> Result<String, String> {
    check_name(name, &taken)?;
    let parts = split_steps(steps);
    if parts.is_empty() || parts.len() > 12 {
        return Err("Give me between 1 and 12 steps, separated by commas.".into());
    }
    let mut out = Vec::new();
    for p in &parts {
        out.push(step(p, &resolve).ok_or_else(|| {
            format!("I don't know how to do \"{p}\". Steps can be: open, switch to, go to, press, type or wait.")
        })?);
    }
    store(name, format!("{name}: {steps}"), out.clone())?;
    Ok(learned(name, out.len()))
}

fn learned(name: &str, steps: usize) -> String {
    let s = if steps == 1 { "" } else { "s" };
    format!("Learned \"{name}\" ({steps} step{s}). Say \"{name}\" to run it.")
}

/// Learn NAME as the steps of the last command that went through.
pub(super) fn learn_last(name: &str, taken: impl Fn(&str) -> bool) -> Result<String, String> {
    check_name(name, &taken)?;
    let (said, steps) = RECORDED.lock().unwrap().clone();
    if steps.is_empty() {
        return Err("There's nothing to remember yet: no steps ran in the last command.".into());
    }
    store(name, said, steps.clone())?;
    Ok(learned(name, steps.len()))
}

pub(super) fn forget(name: &str) -> Result<String, String> {
    let mut all = load();
    all.remove(name)
        .ok_or_else(|| format!("I don't know \"{name}\"."))?;
    save(&all)?;
    Ok(format!("Forgot \"{name}\"."))
}

fn check_name(name: &str, taken: impl Fn(&str) -> bool) -> Result<(), String> {
    if name.is_empty() || name.split_whitespace().count() > 5 {
        return Err("Give it a short name, up to five words.".into());
    }
    if taken(name) {
        return Err(format!(
            "\"{name}\" already means something. Pick another name."
        ));
    }
    Ok(())
}

fn store(name: &str, said: String, steps: Vec<Update>) -> Result<(), String> {
    let mut all = load();
    all.insert(name.to_string(), Macro { said, steps });
    save(&all)
}

/// The taught list for "NAME", "do NAME" or "run NAME".
pub(super) fn find(text: &str) -> Option<(String, Macro)> {
    let k = key(text);
    let name = ["do ", "run "]
        .iter()
        .find_map(|p| k.strip_prefix(p))
        .unwrap_or(&k);
    let all = load();
    all.get(name)
        .or_else(|| all.get(&k))
        .map(|m| (name.to_string(), m.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teaching_phrases_and_steps_parse() {
        assert_eq!(
            teach("Teach Gmail: press ctrl+shift+a, type gmail, press enter"),
            Some(Teach::Steps(
                "gmail".into(),
                "press ctrl+shift+a, type gmail, press enter".into()
            ))
        );
        assert_eq!(
            teach("remember that as switch to mail"),
            Some(Teach::Last("switch to mail".into()))
        );
        assert_eq!(teach("forget gmail"), Some(Teach::Forget("gmail".into())));
        assert_eq!(teach("open gmail"), None);
        let none = |_: &str| None;
        assert_eq!(
            step("press Control Shift A", none),
            Some(Update::Ready(Action::Key {
                chord: vec!["ctrl".into(), "shift".into(), "a".into()]
            }))
        );
        assert_eq!(
            step("press enter", none),
            Some(Update::Ready(Action::Key {
                chord: vec!["Enter".into()]
            }))
        );
        assert_eq!(
            step("type \"Gmail\"", none),
            Some(Update::Ready(Action::Text("Gmail".into())))
        );
        assert_eq!(
            step("wait 2 seconds", none),
            Some(Update::Ready(Action::Wait(Duration::from_secs(2))))
        );
        assert_eq!(step("dance", none), None);
        assert_eq!(
            split_steps("open chrome, press ctrl+shift+a then type gmail and then press enter"),
            vec![
                "open chrome",
                "press ctrl+shift+a",
                "type gmail",
                "press enter"
            ]
        );
    }

    #[test]
    fn learned_lists_are_found_by_name_and_saved() {
        let dir = std::env::temp_dir().join(format!("dd-macros-{}", std::process::id()));
        // SAFETY: test-only; no other test reads XDG_CONFIG_HOME concurrently in this module.
        unsafe { std::env::set_var("XDG_CONFIG_HOME", &dir) };
        let none = |_: &str| None;
        assert!(
            learn(
                "gmail",
                "press ctrl+shift+a, type gmail, press enter",
                |_| false,
                none
            )
            .is_ok()
        );
        assert!(learn("scroll down", "press enter", |n| n == "scroll down", none).is_err());
        assert!(learn("bad", "dance", |_| false, none).is_err());
        let (name, m) = find("do Gmail").expect("found");
        assert_eq!((name.as_str(), m.steps.len()), ("gmail", 3));
        assert!(find("gmail please").is_none());
        assert!(forget("gmail").is_ok());
        assert!(find("gmail").is_none());
        let _ = std::fs::remove_dir_all(dir);
    }
}
