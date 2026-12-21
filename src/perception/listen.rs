//! Listening sleep: asleep, the microphone stays on for the wake word alone.
//!
//! While ddperc sleeps, DeskDive normally closes the microphone. With
//! listening sleep, it keeps hearing but acts only on an utterance that calls
//! it by name ("…, computer, open my calendar") or says "wake up". A named
//! command runs once and DeskDive stays asleep; "wake up" wakes ddperc.
//!
//! This only ever happens when transcription runs on this machine and the
//! brain doesn't take raw audio: nothing said while asleep leaves the machine
//! unless it starts with the wake word. Otherwise sleep stays fully deaf.
//!
//! `DESKDIVE_PERCEPTION_LISTEN_ASLEEP=0` turns it off. Wake words are the
//! configured `wake_words`, else `DESKDIVE_PERCEPTION_WAKE_WORD` (comma
//! separated), else "computer".
use std::sync::atomic::{AtomicBool, Ordering};

static LOCAL_ONLY: AtomicBool = AtomicBool::new(false);

/// Record whether the current speech pipeline keeps audio on this machine.
/// Called each time DeskDive opens its microphone.
pub fn set_local_pipeline(local: bool) {
    if LOCAL_ONLY.swap(local, Ordering::AcqRel) != local {
        super::send_mode(); // the overlay says what sleep still hears
    }
}

fn enabled() -> bool {
    !std::env::var("DESKDIVE_PERCEPTION_LISTEN_ASLEEP").is_ok_and(|v| v == "0")
}

/// Listening sleep may run: enabled and the pipeline is local.
pub fn allowed() -> bool {
    enabled() && LOCAL_ONLY.load(Ordering::Acquire)
}

/// Asleep and listening for the wake word right now.
pub fn active() -> bool {
    allowed()
        && super::shared().is_some_and(|h| {
            let s = *h.sleep_state().borrow();
            s.asleep && !s.locked
        })
}

pub fn wake_words(configured: &[String]) -> Vec<String> {
    if configured.iter().any(|w| !w.trim().is_empty()) {
        return configured.to_vec();
    }
    let from_env: Vec<String> = std::env::var("DESKDIVE_PERCEPTION_WAKE_WORD")
        .unwrap_or_default()
        .split(',')
        .map(|w| w.trim().to_string())
        .filter(|w| !w.is_empty())
        .collect();
    if from_env.is_empty() {
        vec!["computer".into()]
    } else {
        from_env
    }
}

/// "wake up" (optionally "please"), said on its own.
pub fn is_wake_up(text: &str) -> bool {
    let words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    matches!(
        words.as_slice(),
        ["wake", "up"]
            | ["wake", "up", "please"]
            | ["please", "wake", "up"]
            | ["wake", "up", "now"]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wake_up_phrases() {
        assert!(is_wake_up("Wake up."));
        assert!(is_wake_up("wake up please"));
        assert!(!is_wake_up("I wake up at seven"));
        assert!(!is_wake_up("wake"));
    }

    #[test]
    fn wake_word_defaults() {
        assert_eq!(wake_words(&["Dive".into()]), ["Dive"]);
        assert_eq!(wake_words(&[" ".into()]).len(), 1);
    }
}
