//! Read-only watch of the physical keyboards and pointers, so DeskDive can pause
//! when the human touches the real mouse or keyboard.
//!
//! A Wayland client cannot listen to input that goes to other windows, so this
//! reads `/dev/input/event*` through evdev. That needs read access to those nodes
//! (membership of the `input` group or a udev rule). **Without it the input
//! backend is not enabled at all**: DeskDive never injects without the watch.
//!
//! The `input` group trade-off: any process the user runs with that group can
//! read raw keystrokes from every keyboard. `deskdive doctor` says so.
//!
//! Virtual devices created by the compositor for our own `zwlr_virtual_pointer`
//! and `zwp_virtual_keyboard` have no evdev node, so our own events never show
//! up here. Devices on the virtual bus (uinput tools such as ydotool) are
//! reported as `Synthetic`, matching the X11 XTEST rule.

use std::{
    collections::HashSet,
    io,
    path::{Path, PathBuf},
    time::Duration,
};

use evdev::{BusType, Device, EventSummary, KeyCode, RelativeAxisCode};
use futures::stream;
use tokio::sync::mpsc;

use super::*;

const RESCAN: Duration = Duration::from_secs(2);
const INPUT_DIR: &str = "/dev/input";

pub(crate) const GROUP_NOTE: &str = "Fix: add your user to the `input` group (`sudo usermod -aG input $USER`, then log in again) \
or install a narrower udev rule that grants read access to your keyboard and mouse. \
Trade-off: any process you run with `input` access can read raw keystrokes.";

/// What a device is, from its evdev capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceKind {
    pub keyboard: bool,
    pub pointer: bool,
    pub synthetic: bool,
}

pub(crate) fn classify(
    bus: BusType,
    name: &str,
    has_letter_keys: bool,
    has_rel_motion: bool,
    has_buttons: bool,
) -> DeviceKind {
    let lower = name.to_ascii_lowercase();
    DeviceKind {
        keyboard: has_letter_keys,
        pointer: has_rel_motion || has_buttons,
        synthetic: bus == BusType::BUS_VIRTUAL
            || lower.contains("deskdive")
            || lower.contains("wdotool")
            || lower.contains("virtual"),
    }
}

fn kind_of(device: &Device) -> DeviceKind {
    let keys = device.supported_keys();
    let has = |k: KeyCode| keys.is_some_and(|set| set.contains(k));
    let rel = device.supported_relative_axes();
    classify(
        device.input_id().bus_type(),
        device.name().unwrap_or(""),
        has(KeyCode::KEY_A) && has(KeyCode::KEY_ENTER),
        rel.is_some_and(|r| r.contains(RelativeAxisCode::REL_X)),
        has(KeyCode::BTN_LEFT),
    )
}

/// Turn one evdev event into a DeskDive event. Repeats and everything that is
/// not motion, a mouse button, the wheel or a key are dropped.
pub(crate) fn convert(synthetic: bool, summary: EventSummary) -> Option<InputEvent> {
    let kind = match summary {
        EventSummary::RelativeAxis(_, axis, value) => match axis {
            RelativeAxisCode::REL_X if value != 0 => InputKind::Motion {
                dx: f64::from(value),
                dy: 0.0,
            },
            RelativeAxisCode::REL_Y if value != 0 => InputKind::Motion {
                dx: 0.0,
                dy: f64::from(value),
            },
            RelativeAxisCode::REL_WHEEL if value != 0 => InputKind::Scroll {
                delta: value.signum(),
            },
            _ => return None,
        },
        EventSummary::Key(_, key, value) => {
            // 2 is a key repeat: holding Escape must not count as many taps.
            let pressed = match value {
                0 => false,
                1 => true,
                _ => return None,
            };
            let button = match key {
                KeyCode::BTN_LEFT => Some(MouseButton::Left),
                KeyCode::BTN_RIGHT => Some(MouseButton::Right),
                KeyCode::BTN_MIDDLE => Some(MouseButton::Middle),
                _ => None,
            };
            match button {
                Some(button) => InputKind::Button {
                    button,
                    pressed,
                    on_overlay: false,
                },
                // Other BTN_* codes (touch, pen, extra buttons) are not a key press.
                None if key.code() >= 0x100 => return None,
                // Report key activity without collecting text from other apps.
                None => InputKind::Key {
                    key: if key == KeyCode::KEY_ESC {
                        "Escape"
                    } else {
                        "Key"
                    }
                    .into(),
                    pressed,
                },
            }
        }
        _ => return None,
    };
    Some(InputEvent {
        source: if synthetic {
            InputSource::Synthetic
        } else {
            InputSource::Physical
        },
        at: Instant::now(),
        server_time_ms: None,
        kind,
    })
}

/// The outcome of looking at `/dev/input`.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Probe {
    pub keyboards: usize,
    pub pointers: usize,
    pub denied: Vec<PathBuf>,
}

impl Probe {
    /// `Ok` only when every node is readable and a keyboard and a pointer are
    /// both watched. Anything less means a human touch could go unseen.
    pub(crate) fn verdict(&self) -> Result<(), String> {
        if !self.denied.is_empty() {
            let shown: Vec<_> = self
                .denied
                .iter()
                .take(3)
                .map(|p| p.display().to_string())
                .collect();
            return Err(format!(
                "cannot read {} of the input devices (for example {}). {GROUP_NOTE}",
                self.denied.len(),
                shown.join(", ")
            ));
        }
        if self.keyboards == 0 || self.pointers == 0 {
            return Err(format!(
                "found {} keyboard(s) and {} pointer(s) under {INPUT_DIR}; both are needed to notice a human taking over. {GROUP_NOTE}",
                self.keyboards, self.pointers
            ));
        }
        Ok(())
    }
}

fn event_nodes(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut nodes: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("event"))
        })
        .collect();
    nodes.sort();
    Ok(nodes)
}

pub(crate) fn probe_dir(dir: &Path) -> Result<Probe, String> {
    let nodes = event_nodes(dir)
        .map_err(|e| format!("cannot list {}: {e}. {GROUP_NOTE}", dir.display()))?;
    let mut probe = Probe::default();
    for node in nodes {
        match Device::open(&node) {
            Ok(device) => {
                let kind = kind_of(&device);
                if !kind.synthetic {
                    probe.keyboards += usize::from(kind.keyboard);
                    probe.pointers += usize::from(kind.pointer);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => probe.denied.push(node),
            // A node that vanished between listing and opening is hot-unplug.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("cannot open {}: {e}", node.display())),
        }
    }
    Ok(probe)
}

pub(crate) fn probe() -> Result<(), String> {
    probe_dir(Path::new(INPUT_DIR))?.verdict()
}

fn spawn_reader(
    path: PathBuf,
    tx: mpsc::UnboundedSender<Result<InputEvent, DesktopError>>,
) -> bool {
    let Ok(device) = Device::open(&path) else {
        return false;
    };
    let synthetic = kind_of(&device).synthetic;
    let Ok(mut events) = device.into_event_stream() else {
        return false;
    };
    tokio::spawn(async move {
        loop {
            match events.next_event().await {
                Ok(event) => {
                    if let Some(event) = convert(synthetic, event.destructure())
                        && tx.send(Ok(event)).is_err()
                    {
                        return;
                    }
                }
                // Unplugged: the rescan picks the device up again if it returns.
                Err(_) => return,
            }
        }
    });
    true
}

enum Phase {
    Start,
    Run(mpsc::UnboundedReceiver<Result<InputEvent, DesktopError>>),
    Done,
}

/// Stream of physical input events. Rescans for hot-plugged devices; dropping
/// the stream stops every reader.
pub(crate) fn subscribe() -> stream::BoxStream<'static, Result<InputEvent, DesktopError>> {
    Box::pin(stream::unfold(Phase::Start, |phase| async move {
        match phase {
            Phase::Done => None,
            Phase::Start => {
                if let Err(reason) = probe() {
                    return Some((Err(DesktopError::Unavailable(reason)), Phase::Done));
                }
                let (tx, mut rx) = mpsc::unbounded_channel();
                let scan_tx = tx.clone();
                tokio::spawn(async move {
                    let mut watched: HashSet<PathBuf> = HashSet::new();
                    loop {
                        if scan_tx.is_closed() {
                            return;
                        }
                        if let Ok(nodes) = event_nodes(Path::new(INPUT_DIR)) {
                            watched.retain(|p| nodes.contains(p));
                            for node in nodes {
                                if !watched.contains(&node)
                                    && spawn_reader(node.clone(), scan_tx.clone())
                                {
                                    watched.insert(node);
                                }
                            }
                        }
                        tokio::time::sleep(RESCAN).await;
                    }
                });
                drop(tx);
                let first = rx.recv().await?;
                Some((first, Phase::Run(rx)))
            }
            Phase::Run(mut rx) => {
                let next = rx.recv().await?;
                Some((next, Phase::Run(rx)))
            }
        }
    }))
}

#[cfg(test)]
mod tests;
