use evdev::{EventType, InputEvent as Raw};
use std::os::unix::fs::PermissionsExt;

use super::*;

fn key(code: KeyCode, value: i32) -> EventSummary {
    Raw::new(EventType::KEY.0, code.code(), value).destructure()
}

fn rel(axis: RelativeAxisCode, value: i32) -> EventSummary {
    Raw::new(EventType::RELATIVE.0, axis.0, value).destructure()
}

#[test]
fn physical_event_pauses() {
    let event = convert(false, rel(RelativeAxisCode::REL_X, 4)).unwrap();
    assert_eq!(event.source, InputSource::Physical);
    assert_eq!(event.kind, InputKind::Motion { dx: 4.0, dy: 0.0 });
    let event = convert(false, key(KeyCode::KEY_A, 1)).unwrap();
    assert_eq!(event.source, InputSource::Physical);
    assert_eq!(
        event.kind,
        InputKind::Key {
            key: "Key".into(),
            pressed: true
        }
    );
}

#[test]
fn virtual_device_events_ignored() {
    // A uinput-style device reports Synthetic, which the takeover logic ignores.
    let event = convert(true, key(KeyCode::BTN_LEFT, 1)).unwrap();
    assert_eq!(event.source, InputSource::Synthetic);
    for name in [
        "wdotool virtual keyboard",
        "DeskDive virtual pointer",
        "ydotoold virtual device",
    ] {
        let kind = classify(BusType::BUS_USB, name, true, false, false);
        assert!(kind.synthetic, "{name}");
    }
    assert!(classify(BusType::BUS_VIRTUAL, "anything", true, false, false).synthetic);
    assert!(!classify(BusType::BUS_USB, "Logitech USB Receiver", true, true, true).synthetic);
}

#[test]
fn escape_is_named_and_repeats_and_touch_buttons_are_dropped() {
    let esc = convert(false, key(KeyCode::KEY_ESC, 1)).unwrap();
    assert_eq!(
        esc.kind,
        InputKind::Key {
            key: "Escape".into(),
            pressed: true
        }
    );
    assert!(convert(false, key(KeyCode::KEY_ESC, 2)).is_none(), "repeat");
    assert!(convert(false, key(KeyCode::BTN_TOUCH, 1)).is_none());
    assert!(convert(false, rel(RelativeAxisCode::REL_X, 0)).is_none());
    let wheel = convert(false, rel(RelativeAxisCode::REL_WHEEL, -3)).unwrap();
    assert_eq!(wheel.kind, InputKind::Scroll { delta: -1 });
}

#[test]
fn unreadable_evdev_disables_input() {
    let dir = tempfile::tempdir().unwrap();
    let node = dir.path().join("event0");
    std::fs::write(&node, b"").unwrap();
    std::fs::set_permissions(&node, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::File::open(&node).is_ok() {
        eprintln!("running as root: permissions cannot be tested here");
        return;
    }
    let probe = probe_dir(dir.path()).unwrap();
    assert_eq!(probe.denied, [node]);
    let reason = probe.verdict().unwrap_err();
    assert!(reason.contains("`input` group"), "{reason}");
    assert!(reason.contains("read raw keystrokes"), "{reason}");
}

#[test]
fn no_devices_also_disables_input() {
    let dir = tempfile::tempdir().unwrap();
    let probe = probe_dir(dir.path()).unwrap();
    assert_eq!(probe, Probe::default());
    assert!(probe.verdict().is_err());
}

#[test]
fn a_keyboard_and_a_pointer_are_both_required() {
    let only_keys = Probe {
        keyboards: 1,
        ..Probe::default()
    };
    assert!(only_keys.verdict().is_err());
    assert!(
        Probe {
            keyboards: 1,
            pointers: 1,
            denied: vec![]
        }
        .verdict()
        .is_ok()
    );
}

#[test]
fn a_missing_input_directory_is_an_error_not_a_pass() {
    let dir = tempfile::tempdir().unwrap();
    assert!(probe_dir(&dir.path().join("nope")).is_err());
}
