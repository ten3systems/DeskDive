//! Native Wayland input for wlroots-style compositors (Hyprland, niri, Sway ...).
//!
//! Pointer and keyboard events go through `zwlr_virtual_pointer_v1` and
//! `zwp_virtual_keyboard_v1`, driven by `wdotool-core`'s wlr backend. This
//! module adds the three things DeskDive needs on top of it:
//!
//! * a **focus gate**: keys are only sent while the window the action was
//!   planned against is the compositor's activated toplevel, otherwise the
//!   call is refused and nothing is sent;
//! * a **layout planner**: text is typed as keys of the active xkb layout, never
//!   through wdotool's transient per-character keymap, whose fixed 20 ms settle
//!   delay is what turned "hello wayland" into "11234561578" on niri;
//! * **fail-closed** error mapping: a lost compositor connection marks the input
//!   dead instead of hanging or silently doing nothing.
//!
//! The backend is injected as `Arc<dyn wdotool_core::Backend>`, so every rule
//! here is unit-tested against a fake without a compositor.

use std::{
    collections::HashMap,
    future::Future,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use wdotool_core::{
    Backend, KeyDirection, MouseButton as WButton, WdoError, WindowInfo as WWindow,
};
use xkbcommon::xkb;

use super::*;

/// Characters typed between two focus re-checks.
pub(crate) const FOCUS_RECHECK_EVERY: usize = 16;
const FOCUS_WAIT: Duration = Duration::from_millis(1500);
const FOCUS_POLL: Duration = Duration::from_millis(50);
const SHIFT: &str = "Shift_L";

/// Which keysyms the active layout can produce, and whether Shift is needed.
///
/// First match wins in keycode order, level 0 before level 1, which is the
/// order `wdotool-core` resolves a key name, so the planner and the sender
/// always agree about Shift.
#[derive(Clone, Debug, Default)]
pub(crate) struct Layout {
    /// keysym -> needs Shift
    syms: HashMap<u32, bool>,
    name: String,
}

impl Layout {
    /// The layout the compositor will use for the virtual keyboard: wdotool
    /// compiles `XKB_DEFAULT_*` from the environment, and so do we.
    pub(crate) fn from_env() -> Result<Self, DesktopError> {
        Self::from_names("", "", "", "")
    }

    pub(crate) fn from_names(
        rules: &str,
        model: &str,
        layout: &str,
        variant: &str,
    ) -> Result<Self, DesktopError> {
        let ctx = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        let keymap = xkb::Keymap::new_from_names(
            &ctx,
            rules,
            model,
            layout,
            variant,
            None,
            xkb::KEYMAP_COMPILE_NO_FLAGS,
        )
        .ok_or_else(|| {
            DesktopError::Unavailable(format!(
                "cannot compile the xkb keymap (rules={rules:?} model={model:?} \
                 layout={layout:?} variant={variant:?}); check XKB_DEFAULT_* and xkeyboard-config"
            ))
        })?;
        Ok(Self::from_keymap(&keymap, layout))
    }

    fn from_keymap(keymap: &xkb::Keymap, name: &str) -> Self {
        let mut syms = HashMap::new();
        for code in keymap.min_keycode().raw()..=keymap.max_keycode().raw() {
            for level in 0..=1 {
                for sym in keymap.key_get_syms_by_level(xkb::Keycode::new(code), 0, level) {
                    syms.entry(sym.raw()).or_insert(level == 1);
                }
            }
        }
        Self {
            syms,
            name: if name.is_empty() {
                "default".into()
            } else {
                name.into()
            },
        }
    }

    fn find(&self, c: char) -> Option<Stroke> {
        let sym = xkb::utf32_to_keysym(u32::from(c));
        let shift = *self.syms.get(&sym.raw())?;
        Some(Stroke {
            keysym: xkb::keysym_get_name(sym),
            shift,
        })
    }

    /// Whether the layout has a key for the named keysym (no Shift planning).
    fn has_named(&self, name: &str) -> bool {
        let sym = xkb::keysym_from_name(name, xkb::KEYSYM_NO_FLAGS);
        sym.raw() != 0 && self.syms.contains_key(&sym.raw())
    }
}

/// One key tap, with Shift held around it when the layout needs it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stroke {
    pub keysym: String,
    pub shift: bool,
}

/// Turn text into key strokes of the active layout, or refuse the whole text.
///
/// This is the pure core of the keymap/layout fix. It never plans a keymap
/// swap: a character the layout cannot type is an error, and nothing at all
/// is typed, because a half-typed string is worse than none.
pub(crate) fn plan_text(layout: &Layout, text: &str) -> Result<Vec<Stroke>, DesktopError> {
    let mut plan = Vec::with_capacity(text.len());
    for c in text.chars() {
        let named = match c {
            '\n' | '\r' => Some("Return"),
            '\t' => Some("Tab"),
            '\u{8}' => Some("BackSpace"),
            _ => None,
        };
        if let Some(name) = named {
            if !layout.has_named(name) {
                return Err(DesktopError::InvalidInput(format!(
                    "layout {} has no {name} key",
                    layout.name
                )));
            }
            plan.push(Stroke {
                keysym: name.into(),
                shift: false,
            });
            continue;
        }
        if c.is_control() {
            return Err(DesktopError::InvalidInput(format!(
                "control character U+{:04X} cannot be typed",
                u32::from(c)
            )));
        }
        let Some(stroke) = layout.find(c) else {
            return Err(DesktopError::InvalidInput(format!(
                "character {c:?} (U+{:04X}) is not on the active keyboard layout ({}). \
                 Nothing was typed; paste it through the clipboard instead",
                u32::from(c),
                layout.name
            )));
        };
        plan.push(stroke);
    }
    Ok(plan)
}

/// DeskDive key names to xkb keysym names.
pub(crate) fn keysym_name(key: &str) -> Option<String> {
    let lower = key.to_ascii_lowercase();
    let named = match lower.as_str() {
        "ctrl" | "control" => "Control_L",
        "shift" => SHIFT,
        "alt" => "Alt_L",
        "super" | "win" | "meta" | "cmd" => "Super_L",
        "esc" | "escape" => "Escape",
        "enter" | "return" => "Return",
        "backspace" => "BackSpace",
        "delete" | "del" => "Delete",
        "tab" => "Tab",
        "space" => "space",
        "home" => "Home",
        "left" | "arrowleft" => "Left",
        "up" | "arrowup" => "Up",
        "right" | "arrowright" => "Right",
        "down" | "arrowdown" => "Down",
        "pageup" => "Prior",
        "pagedown" => "Next",
        "end" => "End",
        "insert" => "Insert",
        _ => "",
    };
    if !named.is_empty() {
        return Some(named.into());
    }
    if let Some(n) = lower.strip_prefix('f').and_then(|n| n.parse::<u32>().ok())
        && (1..=24).contains(&n)
    {
        return Some(format!("F{n}"));
    }
    let mut chars = key.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) if !c.is_control() => {
            let sym = xkb::utf32_to_keysym(u32::from(c));
            (sym.raw() != 0).then(|| xkb::keysym_get_name(sym))
        }
        _ => None,
    }
}

/// A toplevel as the compositor reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Focused {
    pub id: String,
    pub title: String,
    pub app: Option<String>,
}

impl From<WWindow> for Focused {
    fn from(w: WWindow) -> Self {
        Self {
            id: w.id.0,
            title: w.title,
            app: w.app_id,
        }
    }
}

impl Focused {
    fn matches(&self, want: &str) -> bool {
        // Same rule as the `focus_window` predicate: the title contains the target.
        !want.is_empty()
            && (self.id == want
                || self.title.to_lowercase().contains(&want.to_lowercase())
                || self
                    .app
                    .as_deref()
                    .is_some_and(|a| a.eq_ignore_ascii_case(want)))
    }

    fn describe(&self) -> String {
        format!(
            "{:?} (app {}, id {})",
            self.title,
            self.app.as_deref().unwrap_or("?"),
            self.id
        )
    }
}

/// What the focus gate compares the live compositor state against.
#[derive(Clone, Debug, Default)]
pub(crate) struct Expect {
    /// Window the last observation showed as active.
    pub observed: Option<Focused>,
    /// Window the caller pinned (id, title or app). Wins over `observed`.
    pub pinned: Option<String>,
}

/// The gate itself. `Ok` means keys may be sent now.
pub(crate) fn focus_verdict(live: Option<&Focused>, expect: &Expect) -> Result<(), String> {
    let Some(live) = live else {
        return Err("no window is focused".into());
    };
    if let Some(want) = &expect.pinned {
        return if live.matches(want) {
            Ok(())
        } else {
            Err(format!(
                "focused window is {}, expected {want:?}",
                live.describe()
            ))
        };
    }
    match &expect.observed {
        Some(seen) if seen.id == live.id => Ok(()),
        Some(seen) => Err(format!(
            "focus moved from {} to {} since the screen was observed",
            seen.describe(),
            live.describe()
        )),
        None => Err("no observation of the focused window yet; observe before typing".into()),
    }
}

#[derive(Default)]
struct Pointer {
    at: Option<(i32, i32)>,
    left: bool,
    right: bool,
}

/// The wlr input driver state shared by every clone of `WaylandDesktop`.
pub(crate) struct WlrInput {
    backend: Arc<dyn Backend>,
    layout: Layout,
    dead: AtomicBool,
    expect: Mutex<Expect>,
    pointer: Mutex<Pointer>,
    /// Text sessions never interleave: a second call waits for the first.
    typing: tokio::sync::Mutex<()>,
    focus_wait: Duration,
}

impl WlrInput {
    pub(crate) fn new(backend: Arc<dyn Backend>, layout: Layout) -> Self {
        Self {
            backend,
            layout,
            dead: AtomicBool::new(false),
            expect: Mutex::default(),
            pointer: Mutex::default(),
            typing: tokio::sync::Mutex::new(()),
            focus_wait: FOCUS_WAIT,
        }
    }

    #[cfg(test)]
    fn with_focus_wait(mut self, wait: Duration) -> Self {
        self.focus_wait = wait;
        self
    }

    /// Connect to the compositor. Refuses unless both protocols and the
    /// foreign-toplevel manager (the only source of the focused window) exist.
    pub(crate) async fn connect() -> Result<Self, DesktopError> {
        let layout = Layout::from_env()?;
        // Forced: never fall through to libei or uinput, which this build lacks
        // and whose safety story is different.
        let backend = wdotool_core::detector::build(
            &wdotool_core::detector::Environment::detect(),
            Some(wdotool_core::detector::BackendKind::WlrProtocols),
        )
        .await
        .map_err(|e| DesktopError::Unavailable(format!("wlr input: {e}")))?;
        Self::from_backend(Arc::from(backend), layout)
    }

    pub(crate) fn from_backend(
        backend: Arc<dyn Backend>,
        layout: Layout,
    ) -> Result<Self, DesktopError> {
        let caps = backend.capabilities();
        let mut missing = Vec::new();
        if !(caps.pointer_move_absolute && caps.pointer_button && caps.scroll) {
            missing.push("zwlr_virtual_pointer_manager_v1");
        }
        if !(caps.key_input && caps.text_input) {
            missing.push("zwp_virtual_keyboard_manager_v1");
        }
        if !caps.active_window {
            missing.push("zwlr_foreign_toplevel_manager_v1 (needed to verify focus)");
        }
        if !missing.is_empty() {
            return Err(DesktopError::Unavailable(format!(
                "the compositor does not advertise {}",
                missing.join(", ")
            )));
        }
        Ok(Self::new(backend, layout))
    }

    /// Pin the window input must go to (id, title or app id), or clear the pin.
    pub(crate) fn pin_target(&self, target: Option<String>) {
        self.expect.lock().unwrap().pinned = target.filter(|t| !t.is_empty());
    }

    fn alive(&self) -> Result<(), DesktopError> {
        if self.dead.load(Ordering::Relaxed) {
            Err(DesktopError::Unavailable(
                "the Wayland input connection was lost; restart DeskDive".into(),
            ))
        } else {
            Ok(())
        }
    }

    fn fail(&self, e: WdoError) -> DesktopError {
        let text = e.to_string();
        match e {
            WdoError::InvalidArg(m) | WdoError::Keysym { reason: m, .. } => {
                DesktopError::InvalidInput(m)
            }
            WdoError::Backend { .. }
                if [
                    "worker thread is gone",
                    "worker dropped",
                    "Broken pipe",
                    "ConnectionReset",
                ]
                .iter()
                .any(|s| text.contains(s)) =>
            {
                self.dead.store(true, Ordering::Relaxed);
                DesktopError::Unavailable(format!("the Wayland input connection was lost: {text}"))
            }
            _ => DesktopError::Backend(text),
        }
    }

    fn wait<T>(
        &self,
        fut: impl Future<Output = wdotool_core::Result<T>>,
    ) -> Result<T, DesktopError> {
        self.alive()?;
        futures::executor::block_on(fut).map_err(|e| self.fail(e))
    }

    async fn call<T>(
        &self,
        fut: impl Future<Output = wdotool_core::Result<T>>,
    ) -> Result<T, DesktopError> {
        self.alive()?;
        fut.await.map_err(|e| self.fail(e))
    }

    // ---- focus ----

    fn read_focus_blocking(&self) -> Result<Option<Focused>, DesktopError> {
        Ok(self.wait(self.backend.active_window())?.map(Focused::from))
    }

    async fn read_focus(&self) -> Result<Option<Focused>, DesktopError> {
        Ok(self
            .call(self.backend.active_window())
            .await?
            .map(Focused::from))
    }

    /// The window the compositor reports as active; remembered as what the
    /// next key input is expected to reach.
    pub(crate) fn observe_focus(&self) -> Result<Option<WindowInfo>, DesktopError> {
        let live = self.read_focus_blocking()?;
        self.expect.lock().unwrap().observed = live.clone();
        Ok(live.map(|f| WindowInfo {
            id: f.id,
            title: f.title,
            app: f.app,
            editable: None,
            bounds: None,
        }))
    }

    fn check_focus_once(&self, live: Option<&Focused>) -> Result<(), DesktopError> {
        let expect = self.expect.lock().unwrap().clone();
        focus_verdict(live, &expect).map_err(DesktopError::FocusMismatch)
    }

    /// Wait up to `focus_wait` for the target to take focus; refuse otherwise.
    async fn require_focus(&self) -> Result<(), DesktopError> {
        let started = std::time::Instant::now();
        loop {
            let live = self.read_focus().await?;
            match self.check_focus_once(live.as_ref()) {
                Ok(()) => return Ok(()),
                Err(e) if started.elapsed() >= self.focus_wait => return Err(e),
                Err(_) => tokio::time::sleep(FOCUS_POLL).await,
            }
        }
    }

    fn require_focus_blocking(&self) -> Result<(), DesktopError> {
        let started = std::time::Instant::now();
        loop {
            let live = self.read_focus_blocking()?;
            match self.check_focus_once(live.as_ref()) {
                Ok(()) => return Ok(()),
                Err(e) if started.elapsed() >= self.focus_wait => return Err(e),
                Err(_) => std::thread::sleep(FOCUS_POLL),
            }
        }
    }

    // ---- pointer ----

    pub(crate) fn pointer(&self) -> Option<(i32, i32, bool, bool)> {
        let p = self.pointer.lock().unwrap();
        p.at.map(|(x, y)| (x, y, p.left, p.right))
    }

    pub(crate) fn move_to(
        &self,
        x: i32,
        y: i32,
        monitors: &[MonitorInfo],
    ) -> Result<(), DesktopError> {
        let monitor = monitors
            .iter()
            .find(|m| m.bounds.contains(x, y))
            .ok_or_else(|| {
                DesktopError::InvalidInput(format!("({x}, {y}) is outside every monitor"))
            })?;
        let outputs = self.wait(self.backend.list_outputs())?;
        let output = outputs
            .iter()
            .find(|o| o.name == monitor.id)
            .or_else(|| (outputs.len() == 1).then(|| &outputs[0]))
            .ok_or_else(|| {
                DesktopError::InvalidInput(format!(
                    "the compositor has no output named {}",
                    monitor.id
                ))
            })?;
        self.wait(self.backend.mouse_move_to_output(
            &output.name,
            x - monitor.bounds.x,
            y - monitor.bounds.y,
        ))?;
        self.pointer.lock().unwrap().at = Some((x, y));
        Ok(())
    }

    pub(crate) fn button(&self, button: MouseButton, pressed: bool) -> Result<(), DesktopError> {
        let mapped = match button {
            MouseButton::Left => WButton::Left,
            MouseButton::Right => WButton::Right,
            MouseButton::Middle => WButton::Middle,
        };
        self.wait(self.backend.mouse_button(mapped, direction(pressed)))?;
        let mut p = self.pointer.lock().unwrap();
        match button {
            MouseButton::Left => p.left = pressed,
            MouseButton::Right => p.right = pressed,
            MouseButton::Middle => {}
        }
        Ok(())
    }

    /// One notch. Positive `delta` scrolls up (content moves down).
    pub(crate) fn wheel(&self, delta: i32) -> Result<(), DesktopError> {
        // wl_pointer axis: a negative value is "up".
        self.wait(self.backend.scroll(0.0, -15.0 * f64::from(delta.signum())))
    }

    // ---- keyboard ----

    /// Called before a key goes down: refuse if the target is not focused.
    pub(crate) fn before_key(&self, pressed: bool) -> Result<(), DesktopError> {
        if pressed {
            self.require_focus_blocking()?;
        }
        Ok(())
    }

    pub(crate) fn key(&self, key: &str, pressed: bool) -> Result<(), DesktopError> {
        let sym = keysym_name(key)
            .ok_or_else(|| DesktopError::InvalidInput(format!("unknown key {key:?}")))?;
        self.wait(self.backend.key(&sym, direction(pressed)))
    }

    async fn stroke(&self, stroke: &Stroke) -> Result<(), DesktopError> {
        let mut shift = None;
        if stroke.shift {
            self.call(self.backend.key(SHIFT, KeyDirection::Press))
                .await?;
            shift = Some(ShiftGuard(self.backend.clone()));
        }
        let tapped = self
            .call(self.backend.key(&stroke.keysym, KeyDirection::PressRelease))
            .await;
        if let Some(guard) = shift {
            // Always lift Shift, even when the tap failed.
            let lifted = guard.release().await;
            tapped?;
            return lifted.map_err(|e| self.fail(e));
        }
        tapped
    }

    /// Type `text` into the focused window.
    ///
    /// Order matters: plan first (a character the layout cannot type refuses
    /// before any key is sent), then wait for focus, then send, re-checking
    /// focus every [`FOCUS_RECHECK_EVERY`] characters.
    pub(crate) async fn type_text(&self, text: &str) -> Result<(), DesktopError> {
        self.alive()?;
        let plan = plan_text(&self.layout, text)?;
        let _one_at_a_time = self.typing.lock().await;
        self.require_focus().await?;
        let total = plan.len();
        for (done, stroke) in plan.iter().enumerate() {
            if done > 0 && done % FOCUS_RECHECK_EVERY == 0 {
                let live = self.read_focus().await?;
                self.check_focus_once(live.as_ref()).map_err(|e| match e {
                    DesktopError::FocusMismatch(m) => DesktopError::FocusMismatch(format!(
                        "{m}; typed {done} of {total} characters before stopping"
                    )),
                    other => other,
                })?;
            }
            self.stroke(stroke).await.map_err(|e| {
                DesktopError::Backend(format!("typed {done} of {total} characters, then: {e}"))
            })?;
            tokio::task::yield_now().await;
        }
        Ok(())
    }
}

/// Lifts Shift if the typing future is dropped (action cancelled or aborted)
/// between pressing Shift and releasing it.
struct ShiftGuard(Arc<dyn Backend>);

impl ShiftGuard {
    async fn release(self) -> wdotool_core::Result<()> {
        let result = self.0.key(SHIFT, KeyDirection::Release).await;
        std::mem::forget(self);
        result
    }
}

impl Drop for ShiftGuard {
    fn drop(&mut self) {
        let _ = futures::executor::block_on(self.0.key(SHIFT, KeyDirection::Release));
    }
}

fn direction(pressed: bool) -> KeyDirection {
    if pressed {
        KeyDirection::Press
    } else {
        KeyDirection::Release
    }
}

#[cfg(test)]
mod tests;
