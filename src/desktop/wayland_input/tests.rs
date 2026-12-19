use std::{collections::VecDeque, sync::atomic::AtomicUsize};

use async_trait::async_trait;
use wdotool_core::{Capabilities as WCaps, OutputInfo, WindowId};

use super::*;

#[derive(Clone, Debug, PartialEq)]
enum Call {
    Key(String, KeyDirection),
    TypeText(String),
    Move(String, i32, i32),
    Button(WButton, KeyDirection),
    Scroll(f64, f64),
}

type Window = Option<(&'static str, &'static str, &'static str)>;
type KeyHook = Box<dyn Fn(&str, KeyDirection) -> Option<WdoError> + Send + Sync>;

struct Fake {
    calls: Mutex<Vec<Call>>,
    /// Successive answers to active_window; the last one repeats.
    focus: Mutex<VecDeque<Window>>,
    focus_reads: AtomicUsize,
    caps: WCaps,
    key_hook: Mutex<Option<KeyHook>>,
    /// Key calls yield once, so two concurrent callers could interleave.
    yielding: bool,
    /// A key call for this keysym never completes.
    hang_on: Option<&'static str>,
}

fn caps() -> WCaps {
    WCaps {
        key_input: true,
        text_input: true,
        pointer_move_absolute: true,
        pointer_move_relative: true,
        pointer_button: true,
        scroll: true,
        list_windows: true,
        active_window: true,
        activate_window: true,
        close_window: true,
        pointer_position: false,
        list_outputs: true,
        window_geometry: false,
    }
}

impl Fake {
    fn new(focus: &[Window]) -> Arc<Self> {
        Arc::new(Self {
            calls: Mutex::default(),
            focus: Mutex::new(focus.iter().copied().collect()),
            focus_reads: AtomicUsize::new(0),
            caps: caps(),
            key_hook: Mutex::new(None),
            yielding: false,
            hang_on: None,
        })
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }

    fn taps(&self) -> String {
        self.calls()
            .iter()
            .filter_map(|c| match c {
                Call::Key(k, KeyDirection::PressRelease) => Some(k.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

const FIREFOX: (&str, &str, &str) = ("1", "Notes - Firefox", "firefox");
const CHROME: (&str, &str, &str) = ("2", "Inbox - Chrome", "google-chrome");

#[async_trait]
impl Backend for Fake {
    fn name(&self) -> &'static str {
        "fake"
    }
    fn capabilities(&self) -> WCaps {
        self.caps.clone()
    }
    async fn key(&self, keysym: &str, dir: KeyDirection) -> wdotool_core::Result<()> {
        if self.yielding {
            tokio::task::yield_now().await;
        }
        if self.hang_on == Some(keysym) {
            self.calls
                .lock()
                .unwrap()
                .push(Call::Key(keysym.into(), dir));
            std::future::pending::<()>().await;
        }
        if let Some(hook) = &*self.key_hook.lock().unwrap()
            && let Some(error) = hook(keysym, dir)
        {
            return Err(error);
        }
        self.calls
            .lock()
            .unwrap()
            .push(Call::Key(keysym.into(), dir));
        Ok(())
    }
    /// What wdotool really does: a transient keymap behind a fixed 20 ms sleep.
    /// On a slow compositor this is where "11234561578" came from. DeskDive
    /// must never get here.
    async fn type_text(&self, text: &str, _: Duration) -> wdotool_core::Result<()> {
        self.calls.lock().unwrap().push(Call::TypeText(text.into()));
        Ok(())
    }
    async fn mouse_move(&self, _: i32, _: i32, _: bool) -> wdotool_core::Result<()> {
        panic!("DeskDive must move per output");
    }
    async fn mouse_move_to_output(&self, output: &str, x: i32, y: i32) -> wdotool_core::Result<()> {
        self.calls
            .lock()
            .unwrap()
            .push(Call::Move(output.into(), x, y));
        Ok(())
    }
    async fn mouse_button(&self, btn: WButton, dir: KeyDirection) -> wdotool_core::Result<()> {
        self.calls.lock().unwrap().push(Call::Button(btn, dir));
        Ok(())
    }
    async fn scroll(&self, dx: f64, dy: f64) -> wdotool_core::Result<()> {
        self.calls.lock().unwrap().push(Call::Scroll(dx, dy));
        Ok(())
    }
    async fn list_windows(&self) -> wdotool_core::Result<Vec<WWindow>> {
        Ok(vec![])
    }
    async fn active_window(&self) -> wdotool_core::Result<Option<WWindow>> {
        self.focus_reads.fetch_add(1, Ordering::SeqCst);
        let mut queue = self.focus.lock().unwrap();
        let next = if queue.len() > 1 {
            queue.pop_front().unwrap()
        } else {
            queue.front().copied().flatten().map(Some).unwrap_or(None)
        };
        Ok(next.map(|(id, title, app)| WWindow {
            id: WindowId(id.into()),
            title: title.into(),
            app_id: Some(app.into()),
            pid: None,
        }))
    }
    async fn activate_window(&self, _: &WindowId) -> wdotool_core::Result<()> {
        Ok(())
    }
    async fn close_window(&self, _: &WindowId) -> wdotool_core::Result<()> {
        Ok(())
    }
    async fn list_outputs(&self) -> wdotool_core::Result<Vec<OutputInfo>> {
        Ok(vec![
            OutputInfo {
                name: "DP-1".into(),
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale: 1,
            },
            OutputInfo {
                name: "DP-2".into(),
                x: 1920,
                y: 0,
                width: 1920,
                height: 1080,
                scale: 1,
            },
        ])
    }
}

fn us() -> Layout {
    // Keep the test independent of the developer's own XKB_DEFAULT_* settings.
    Layout::from_names("evdev", "pc105", "us", "").expect("xkeyboard-config is installed")
}

fn input(fake: &Arc<Fake>) -> WlrInput {
    WlrInput::new(fake.clone(), us()).with_focus_wait(Duration::from_millis(120))
}

fn rect(x: i32, w: u32) -> MonitorInfo {
    MonitorInfo {
        id: if x == 0 { "DP-1" } else { "DP-2" }.into(),
        bounds: Rect {
            x,
            y: 0,
            width: w,
            height: 1080,
        },
        scale_factor: 1.0,
        primary: x == 0,
        work_area: None,
    }
}

// ---- keymap / layout (card requirement 3) ----

#[test]
fn hello_wayland_plans_layout_keys_only() {
    let plan = plan_text(&us(), "hello wayland").unwrap();
    let names: Vec<&str> = plan.iter().map(|s| s.keysym.as_str()).collect();
    assert_eq!(
        names,
        [
            "h", "e", "l", "l", "o", "space", "w", "a", "y", "l", "a", "n", "d"
        ]
    );
    assert!(plan.iter().all(|s| !s.shift), "lowercase needs no Shift");
}

#[test]
fn capitals_and_symbols_plan_shift_and_the_unshifted_key() {
    let plan = plan_text(&us(), "Hi!").unwrap();
    assert_eq!(
        plan,
        [
            Stroke {
                keysym: "H".into(),
                shift: true
            },
            Stroke {
                keysym: "i".into(),
                shift: false
            },
            Stroke {
                keysym: "exclam".into(),
                shift: true
            },
        ]
    );
}

#[test]
fn newline_and_tab_are_return_and_tab_keys() {
    let plan = plan_text(&us(), "a\n\tb").unwrap();
    let names: Vec<&str> = plan.iter().map(|s| s.keysym.as_str()).collect();
    assert_eq!(names, ["a", "Return", "Tab", "b"]);
}

#[test]
fn a_character_off_the_layout_refuses_the_whole_text() {
    let error = plan_text(&us(), "caf\u{e9} \u{1f600}").unwrap_err();
    assert!(matches!(error, DesktopError::InvalidInput(_)), "{error}");
    assert!(error.to_string().contains("Nothing was typed"), "{error}");
}

#[test]
fn control_characters_other_than_return_tab_backspace_refuse() {
    assert!(plan_text(&us(), "a\u{1b}b").is_err());
}

#[tokio::test]
async fn hello_wayland_sends_exactly_those_keys_and_never_wdotool_type_text() {
    let fake = Fake::new(&[Some(FIREFOX)]);
    let input = input(&fake);
    input.pin_target(Some("firefox".into()));
    input.type_text("hello wayland").await.unwrap();
    assert_eq!(fake.taps(), "h e l l o space w a y l a n d");
    assert!(
        !fake.calls().iter().any(|c| matches!(c, Call::TypeText(_))),
        "wdotool's keymap-swap type_text must never be used"
    );
}

/// The failure that produced "11234561578": a compositor that has not applied a
/// freshly uploaded keymap reads evdev codes 2..11 through the old layout, as
/// digits. Whatever the compositor's speed, DeskDive uploads no keymap, so the
/// only thing it can emit is the layout keys for the requested text.
#[tokio::test]
async fn slow_keymap_never_garbles() {
    let fake = Fake::new(&[Some(FIREFOX)]);
    let input = input(&fake);
    input.pin_target(Some("firefox".into()));
    input.type_text("hello wayland").await.unwrap();
    let typed: String = fake
        .calls()
        .iter()
        .filter_map(|c| match c {
            Call::Key(k, KeyDirection::PressRelease) if k == "space" => Some(" ".to_string()),
            Call::Key(k, KeyDirection::PressRelease) => Some(k.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(typed, "hello wayland");
    assert_ne!(typed, "11234561578");
}

#[tokio::test]
async fn an_off_layout_character_types_nothing_at_all() {
    let fake = Fake::new(&[Some(FIREFOX)]);
    let input = input(&fake);
    input.pin_target(Some("firefox".into()));
    let error = input.type_text("hello \u{e9}").await.unwrap_err();
    assert!(matches!(error, DesktopError::InvalidInput(_)), "{error}");
    assert!(
        fake.calls().is_empty(),
        "no partial text: {:?}",
        fake.calls()
    );
}

// ---- focus (card requirement 2) ----

#[tokio::test]
async fn refuses_when_target_not_focused() {
    let fake = Fake::new(&[Some(CHROME)]);
    let input = input(&fake);
    input.pin_target(Some("firefox".into()));
    let error = input.type_text("secret").await.unwrap_err();
    assert!(matches!(error, DesktopError::FocusMismatch(_)), "{error}");
    assert!(
        fake.calls().is_empty(),
        "typed into Chrome: {:?}",
        fake.calls()
    );
}

#[tokio::test]
async fn focus_never_arrives_refuses() {
    let fake = Fake::new(&[None]);
    let input = input(&fake);
    input.pin_target(Some("firefox".into()));
    let error = input.type_text("x").await.unwrap_err();
    assert!(matches!(error, DesktopError::FocusMismatch(_)), "{error}");
    assert!(
        fake.focus_reads.load(Ordering::SeqCst) > 1,
        "should have polled"
    );
    assert!(fake.calls().is_empty());
}

#[tokio::test]
async fn focus_that_arrives_in_time_lets_typing_proceed() {
    let fake = Fake::new(&[Some(CHROME), Some(CHROME), Some(FIREFOX)]);
    let input = input(&fake).with_focus_wait(Duration::from_secs(2));
    input.pin_target(Some("Firefox".into()));
    input.type_text("ok").await.unwrap();
    assert_eq!(fake.taps(), "o k");
}

#[tokio::test]
async fn without_a_pin_the_observed_window_must_still_be_the_focused_one() {
    let fake = Fake::new(&[Some(FIREFOX), Some(CHROME)]);
    let input = input(&fake);
    input.observe_focus().unwrap(); // sees Firefox
    let error = input.type_text("x").await.unwrap_err(); // Chrome now
    assert!(matches!(error, DesktopError::FocusMismatch(_)), "{error}");
    assert!(fake.calls().is_empty());
}

#[tokio::test]
async fn with_no_observation_and_no_pin_it_refuses_rather_than_guess() {
    let fake = Fake::new(&[Some(FIREFOX)]);
    let error = input(&fake).type_text("x").await.unwrap_err();
    assert!(matches!(error, DesktopError::FocusMismatch(_)), "{error}");
    assert!(fake.calls().is_empty());
}

#[tokio::test]
async fn stale_focus_reply_sends_no_keys() {
    // Right window for the first gate, then focus moves before the next 16.
    let fake = Fake::new(&[Some(FIREFOX), Some(CHROME)]);
    let input = input(&fake);
    input.pin_target(Some("firefox".into()));
    let text = "a".repeat(FOCUS_RECHECK_EVERY + 5);
    let error = input.type_text(&text).await.unwrap_err();
    assert!(matches!(error, DesktopError::FocusMismatch(_)), "{error}");
    assert!(
        error
            .to_string()
            .contains(&format!("typed {FOCUS_RECHECK_EVERY} of")),
        "{error}"
    );
    assert_eq!(fake.taps().split(' ').count(), FOCUS_RECHECK_EVERY);
}

#[tokio::test]
async fn focus_checked_per_call() {
    let fake = Fake::new(&[Some(FIREFOX)]);
    let input = input(&fake);
    input.pin_target(Some("firefox".into()));
    input.type_text("a").await.unwrap();
    let after_first = fake.focus_reads.load(Ordering::SeqCst);
    input.type_text("a").await.unwrap();
    assert!(fake.focus_reads.load(Ordering::SeqCst) > after_first);
}

#[test]
fn key_presses_are_gated_by_focus_too() {
    let fake = Fake::new(&[Some(CHROME)]);
    let input = input(&fake);
    input.pin_target(Some("firefox".into()));
    assert!(matches!(
        input.before_key(true),
        Err(DesktopError::FocusMismatch(_))
    ));
    // Releasing never needs focus: a held key must always be liftable.
    input.before_key(false).unwrap();
}

#[test]
fn a_click_unpins_so_typing_into_the_clicked_window_works() {
    let verdict = focus_verdict(
        Some(&Focused {
            id: "2".into(),
            title: "Inbox".into(),
            app: None,
        }),
        &Expect {
            observed: Some(Focused {
                id: "2".into(),
                title: "Inbox".into(),
                app: None,
            }),
            pinned: None,
        },
    );
    assert!(verdict.is_ok());
}

// ---- failure paths ----

#[tokio::test]
async fn cancel_mid_type_releases_held_modifiers() {
    let mut fake = Arc::try_unwrap(Fake::new(&[Some(FIREFOX)])).ok().unwrap();
    fake.hang_on = Some("H");
    let fake = Arc::new(fake);
    let input = input(&fake);
    input.pin_target(Some("firefox".into()));
    // Shift goes down, then the tap hangs; the caller cancels.
    let cancelled = tokio::time::timeout(Duration::from_millis(300), input.type_text("H")).await;
    assert!(cancelled.is_err(), "the hung tap should have timed out");
    let calls = fake.calls();
    assert_eq!(
        calls.first(),
        Some(&Call::Key(SHIFT.into(), KeyDirection::Press))
    );
    assert_eq!(
        calls.last(),
        Some(&Call::Key(SHIFT.into(), KeyDirection::Release)),
        "Shift left down after cancel: {calls:?}"
    );
}

#[tokio::test]
async fn partial_type_reports_progress_and_releases() {
    let fake = Fake::new(&[Some(FIREFOX)]);
    *fake.key_hook.lock().unwrap() = Some(Box::new(|k, dir| {
        (k == "C" && dir == KeyDirection::PressRelease).then(|| WdoError::Backend {
            backend: "fake",
            source: "compositor said no".into(),
        })
    }));
    let input = input(&fake);
    input.pin_target(Some("firefox".into()));
    let error = input.type_text("abCd").await.unwrap_err();
    assert!(error.to_string().contains("typed 2 of 4"), "{error}");
    let calls = fake.calls();
    assert_eq!(
        calls.last(),
        Some(&Call::Key(SHIFT.into(), KeyDirection::Release)),
        "Shift must be lifted after a failed shifted tap: {calls:?}"
    );
    assert!(!fake.taps().contains('d'), "no retry past the failure");
}

#[tokio::test]
async fn dead_connection_errors_not_hangs() {
    let fake = Fake::new(&[Some(FIREFOX)]);
    *fake.key_hook.lock().unwrap() = Some(Box::new(|_, _| {
        Some(WdoError::Backend {
            backend: "fake",
            source: "worker thread is gone".into(),
        })
    }));
    let input = input(&fake);
    input.pin_target(Some("firefox".into()));
    let first = input.type_text("a").await.unwrap_err();
    assert!(
        matches!(
            first,
            DesktopError::Backend(_) | DesktopError::Unavailable(_)
        ),
        "{first}"
    );
    let before = fake.calls().len();
    let second = input.type_text("a").await.unwrap_err();
    assert!(matches!(second, DesktopError::Unavailable(_)), "{second}");
    assert_eq!(
        fake.calls().len(),
        before,
        "a dead connection must not be retried"
    );
    assert!(matches!(input.wheel(1), Err(DesktopError::Unavailable(_))));
}

#[tokio::test]
async fn concurrent_type_text_do_not_interleave() {
    let mut fake = Arc::try_unwrap(Fake::new(&[Some(FIREFOX)])).ok().unwrap();
    fake.yielding = true;
    let fake = Arc::new(fake);
    let input = Arc::new(input(&fake));
    input.pin_target(Some("firefox".into()));
    let (a, b) = (input.clone(), input.clone());
    let one = tokio::spawn(async move { a.type_text("aaaaaaaa").await });
    let two = tokio::spawn(async move { b.type_text("bbbbbbbb").await });
    one.await.unwrap().unwrap();
    two.await.unwrap().unwrap();
    let taps = fake.taps();
    assert!(
        taps == "a a a a a a a a b b b b b b b b" || taps == "b b b b b b b b a a a a a a a a",
        "interleaved: {taps}"
    );
}

#[test]
fn a_compositor_without_the_protocols_is_refused_with_their_names() {
    let mut fake = Arc::try_unwrap(Fake::new(&[])).ok().unwrap();
    fake.caps.key_input = false;
    fake.caps.text_input = false;
    fake.caps.active_window = false;
    let error = WlrInput::from_backend(Arc::new(fake), us())
        .err()
        .expect("refused");
    let text = error.to_string();
    assert!(text.contains("zwp_virtual_keyboard_manager_v1"), "{text}");
    assert!(text.contains("zwlr_foreign_toplevel_manager_v1"), "{text}");
    assert!(!text.contains("zwlr_virtual_pointer_manager_v1"), "{text}");
}

// ---- pointer, wheel, key names ----

#[test]
fn moves_land_on_the_right_output_in_output_local_pixels() {
    let fake = Fake::new(&[]);
    let input = input(&fake);
    let monitors = [rect(0, 1920), rect(1920, 1920)];
    input.move_to(2000, 100, &monitors).unwrap();
    assert_eq!(fake.calls(), [Call::Move("DP-2".into(), 80, 100)]);
    assert_eq!(input.pointer(), Some((2000, 100, false, false)));
    assert!(input.move_to(99999, 0, &monitors).is_err());
}

#[test]
fn buttons_track_pointer_state_and_wheel_sign_matches_wl_pointer() {
    let fake = Fake::new(&[]);
    let input = input(&fake);
    input.move_to(5, 5, &[rect(0, 1920)]).unwrap();
    input.button(MouseButton::Left, true).unwrap();
    assert_eq!(input.pointer(), Some((5, 5, true, false)));
    input.button(MouseButton::Left, false).unwrap();
    input.wheel(1).unwrap(); // up
    input.wheel(-1).unwrap(); // down
    let calls = fake.calls();
    assert!(calls.contains(&Call::Scroll(0.0, -15.0)));
    assert!(calls.contains(&Call::Scroll(0.0, 15.0)));
    assert_eq!(input.pointer(), Some((5, 5, false, false)));
}

#[test]
fn deskdive_key_names_map_to_xkb_keysyms() {
    for (key, sym) in [
        ("Ctrl", "Control_L"),
        ("Enter", "Return"),
        ("PageDown", "Next"),
        ("f5", "F5"),
        ("v", "v"),
        ("Escape", "Escape"),
    ] {
        assert_eq!(keysym_name(key).as_deref(), Some(sym), "{key}");
    }
    assert_eq!(keysym_name("f99"), None);
    assert_eq!(keysym_name("nonsense"), None);
}

#[test]
fn the_focus_target_matches_id_title_substring_or_app() {
    let w = Focused {
        id: "7".into(),
        title: "Notes - Firefox".into(),
        app: Some("firefox".into()),
    };
    for want in ["7", "firefox", "NOTES", "- Firefox"] {
        assert!(w.matches(want), "{want}");
    }
    for want in ["", "chrome", "8"] {
        assert!(!w.matches(want), "{want}");
    }
}
