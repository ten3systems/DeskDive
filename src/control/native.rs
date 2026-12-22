//! Fixed native launchers only. Never pass model text to a command interpreter
//! or let a child inherit the MCP transport.
use std::process::Stdio;

use tokio::process::Command;
use url::Url;

use super::*;

pub(super) fn focused(observation: &Observation, target: &str) -> bool {
    observation.active_window.as_ref().is_some_and(|window| {
        !target.is_empty()
            && (window.id == target
                || window.title.eq_ignore_ascii_case(target)
                || window
                    .app
                    .as_deref()
                    .is_some_and(|app| app.eq_ignore_ascii_case(target)))
    })
}

/// The open windows' titles (wmctrl), for the planner: a screenshot shows only
/// what's in front, and focus_window needs a title. Window titles are untrusted.
#[cfg(target_os = "linux")]
pub(super) fn window_titles() -> Option<String> {
    let out = std::process::Command::new("wmctrl")
        .arg("-l")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let titles: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        // "0x01e00003  0 host Title words": id, desktop, host, then the title.
        .map(|l| l.split_whitespace().skip(3).collect::<Vec<_>>().join(" "))
        .map(|t| {
            t.chars()
                .filter(|c| !c.is_control())
                .take(80)
                .collect::<String>()
        })
        .filter(|t| !t.is_empty() && t != "ddperc-overlay")
        .take(25)
        .collect();
    (!titles.is_empty()).then(|| serde_json::json!(titles).to_string())
}

/// Snap a gaze point (global px) to the centre of the nearest clickable element
/// through the accessibility tree: eye trackers are off by about a centimetre.
/// Gives up after 400 ms or when nothing clickable is within 60 px.
#[cfg(all(target_os = "linux", feature = "perception"))]
pub(super) fn snap(x: f64, y: f64, title: Option<&str>) -> Option<(f64, f64, String)> {
    run_snap(
        &[
            format!("{x:.0}"),
            format!("{y:.0}"),
            "60".into(),
            title.unwrap_or("").to_lowercase(),
        ],
        400,
    )
}

/// The centre of the clickable element called `name` in the focused window
/// (accessibility tree), for "click the Search menu" without a screenshot.
#[cfg(target_os = "linux")]
pub(super) fn named(name: &str) -> Option<(f64, f64, String)> {
    run_snap(&["--name".into(), name.into()], 800)
}

/// What can be clicked in the focused window (names containing `words`, or everything),
/// as (name, [x, y, w, h]) in screen pixels.
#[cfg(all(target_os = "linux", feature = "perception"))]
pub(super) fn clickable(words: &str) -> Vec<(String, [f64; 4])> {
    #[derive(serde::Deserialize)]
    struct Item {
        name: String,
        rect: [f64; 4],
    }
    let args = ["--list".to_string(), words.to_string()];
    let items: Option<Vec<Item>> =
        snap_output(&args, 1800).and_then(|out| serde_json::from_str(&out).ok());
    items
        .unwrap_or_default()
        .into_iter()
        .map(|i| (i.name, i.rect))
        .collect()
}

#[cfg(target_os = "linux")]
fn run_snap(args: &[String], cap_ms: u64) -> Option<(f64, f64, String)> {
    let text = snap_output(args, cap_ms)?;
    let mut parts = text.trim().splitn(3, ' ');
    let sx = parts.next()?.parse().ok()?;
    let sy = parts.next()?.parse().ok()?;
    Some((sx, sy, parts.next().unwrap_or("").to_string()))
}

/// Run perception/scripts/snap.py with `args`, killed after `cap_ms`.
#[cfg(target_os = "linux")]
fn snap_output(args: &[String], cap_ms: u64) -> Option<String> {
    const SCRIPT: &str = include_str!("../../perception/scripts/snap.py");
    let mut child = std::process::Command::new("/usr/bin/python3")
        .args(["-I", "-c", SCRIPT])
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .ok()?;
    let start = std::time::Instant::now();
    while child.try_wait().ok()?.is_none() {
        if start.elapsed() > std::time::Duration::from_millis(cap_ms) {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let out = child.wait_with_output().ok()?;
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Open windows as (title, class) from `wmctrl -lx`.
#[cfg(target_os = "linux")]
fn windows() -> Vec<(String, String)> {
    let Ok(out) = std::process::Command::new("wmctrl")
        .arg("-lx")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            // id desktop class host title...
            let mut parts = l.split_whitespace();
            let (_, _, class, _) = (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
            let title = parts.collect::<Vec<_>>().join(" ");
            (!title.is_empty() && title != "ddperc-overlay").then(|| (title, class.to_lowercase()))
        })
        .collect()
}

/// The middle of the open window with this title, in desktop pixels.
#[cfg(target_os = "linux")]
pub(super) fn window_centre(title: &str) -> Option<(f64, f64)> {
    let out = std::process::Command::new("wmctrl")
        .arg("-lG")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).lines().find_map(|l| {
        // id desktop x y width height host title...
        let parts: Vec<_> = l.split_whitespace().collect();
        let n = |i: usize| parts.get(i)?.parse::<f64>().ok();
        (parts.len() > 7 && parts[7..].join(" ") == title)
            .then(|| Some((n(2)? + n(4)? / 2.0, n(3)? + n(5)? / 2.0)))?
    })
}

/// The virtual screen as one rectangle (X11 root), for a gaze point before any capture.
#[cfg(target_os = "linux")]
pub(super) fn screen_bounds() -> Option<crate::desktop::Rect> {
    let out = std::process::Command::new("xdotool")
        .arg("getdisplaygeometry")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut it = text.split_whitespace().map(str::parse::<u32>);
    Some(crate::desktop::Rect {
        x: 0,
        y: 0,
        width: it.next()?.ok()?,
        height: it.next()?.ok()?,
    })
}

/// The verb and name of "open firefox", "switch to the terminal", "go to example.com".
#[cfg(target_os = "linux")]
pub(super) fn fast_phrase(text: &str) -> Option<(&'static str, String)> {
    let lower = text.trim().trim_end_matches(['.', '!']).to_lowercase();
    if lower.len() > 60
        || [" and ", " then ", ",", ";"]
            .iter()
            .any(|c| lower.contains(c))
    {
        return None;
    }
    let (verb, rest) = [
        "switch to ",
        "focus on ",
        "focus ",
        "go to ",
        "open up ",
        "open ",
        "launch ",
        "start ",
        "show me ",
        "show ",
    ]
    .iter()
    .find_map(|v| lower.strip_prefix(v).map(|r| (v.trim(), r)))?;
    let name = rest
        .trim()
        .trim_start_matches("the ")
        .trim_end_matches(" window")
        .trim_end_matches(" app")
        .trim();
    (!name.is_empty() && name.split_whitespace().count() <= 4).then(|| (verb, name.to_string()))
}

/// "In Firefox, go to example.com" (or the other way round): the browser and the address.
#[cfg(target_os = "linux")]
pub(super) fn browse(text: &str) -> Option<(String, String)> {
    let lower = text.trim().trim_end_matches(['.', '!']).to_lowercase();
    let (browser, address) = if let Some(rest) = lower.strip_prefix("in ") {
        let (browser, address) = rest.split_once(" go to ")?;
        (browser.trim_end_matches(','), address)
    } else {
        let (address, browser) = lower.strip_prefix("go to ")?.split_once(" in ")?;
        (browser, address)
    };
    let browser = browser.trim().trim_start_matches("the ");
    let known = [
        "firefox",
        "chrome",
        "google chrome",
        "chromium",
        "brave",
        "browser",
        "web browser",
    ];
    (known.contains(&browser)
        && matches!(
            fast_resolve("go to", address, &[], |_| false),
            Some(("open_url", _))
        ))
    .then(|| (browser.to_string(), address.to_string()))
}

/// What a fast-path phrase does, given the open windows as (title, class) and
/// whether an app of that name is installed. Launch verbs never act on a title
/// word ("open files" must not focus a browser tab titled "files").
#[cfg(target_os = "linux")]
fn fast_resolve(
    verb: &str,
    name: &str,
    open: &[(String, String)],
    installed: impl Fn(&str) -> bool,
) -> Option<(&'static str, String)> {
    let host = name
        .trim_start_matches("https://")
        .trim_start_matches("http://");
    let looks_like_url = !name.contains(' ')
        && Url::parse(&format!("https://{host}"))
            .is_ok_and(|u| u.host_str().is_some_and(|h| h.contains('.')));
    if looks_like_url && matches!(verb, "go to" | "open" | "open up" | "show" | "show me") {
        return Some(("open_url", name.to_string()));
    }
    let launch = matches!(verb, "open" | "open up" | "launch" | "start");
    // Kinds of app by their usual window classes: "the text editor", "the browser".
    let kinds: &[&str] = match name {
        "text editor" | "editor" => &[
            "mousepad",
            "gedit",
            "gnome-text-editor",
            "texteditor",
            "kate",
            "xed",
            "pluma",
            "code",
        ],
        "browser" | "web browser" => &[
            "firefox",
            "navigator",
            "chrome",
            "google-chrome",
            "chromium",
            "brave-browser",
        ],
        "file manager" => &["nautilus", "thunar", "nemo", "dolphin", "pcmanfm"],
        _ => &[],
    };
    let by_class = open.iter().find(|(title, class)| {
        title.to_lowercase() == name || class.split('.').any(|c| c == name || kinds.contains(&c))
    });
    let by_title = || {
        open.iter().find(|(title, _)| {
            title
                .to_lowercase()
                .split(|c: char| !c.is_alphanumeric())
                .any(|w| w == name)
        })
    };
    if let Some((title, _)) = by_class.or_else(|| if launch { None } else { by_title() }) {
        return Some(("focus_window", title.clone()));
    }
    (launch && installed(name)).then(|| ("launch_app", name.to_string()))
}

/// The X window class of a Chromium-family browser the person named, or None.
#[cfg(target_os = "linux")]
pub(super) fn tab_browser(name: &str) -> Option<(&'static str, &'static str)> {
    match name {
        "chrome" | "google chrome" | "browser" | "web browser" => Some(("Chrome", "google-chrome")),
        "chromium" => Some(("Chromium", "chromium")),
        "brave" => Some(("Brave", "brave-browser")),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn xdo(args: &[&str]) -> Option<String> {
    let out = std::process::Command::new("xdotool")
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// The strip of a window where the browser draws its tab search, as raw pixels.
#[cfg(target_os = "linux")]
fn tab_search_strip(id: &str) -> Option<Vec<u8>> {
    let out = std::process::Command::new("import")
        .args(["-window", id, "-crop", "100%x180+0+40", "-depth", "8", "rgb:-"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    (out.status.success() && !out.stdout.is_empty()).then_some(out.stdout)
}

/// Bring a tab forward with the browser's own tab search (Ctrl+Shift+A, the
/// words, Enter): it searches the titles and addresses of every window's tabs,
/// and recently closed ones. Each of `queries` is tried in turn: a web app's
/// address first ("mail.google.com"), since its title may not hold its name
/// ("Inbox - you@work - Work Mail"), then the name. Some(true) when a tab came
/// forward or the one in front already matches; Some(false) when nothing matched
/// (the search is closed again); None when the browser isn't open.
/// Blocking: about two seconds a query.
#[cfg(target_os = "linux")]
pub(super) fn find_tab(class: &str, queries: &[String]) -> Option<bool> {
    let pause = |ms| std::thread::sleep(std::time::Duration::from_millis(ms));
    let front = || {
        let id = xdo(&["getactivewindow"])?;
        let title = xdo(&["getwindowname", &id])?;
        Some((id, title))
    };
    let ids = xdo(&["search", "--onlyvisible", "--class", class])?;
    let ids: Vec<&str> = ids.lines().collect();
    let current = front();
    let id = match &current {
        Some((id, _)) if ids.contains(&id.as_str()) => id.clone(),
        _ => ids.last()?.to_string(),
    };
    xdo(&["windowactivate", "--sync", &id])?;
    pause(200);
    let before = front()?;
    let title = before.1.to_lowercase();
    if queries.iter().any(|q| title.contains(q.as_str())) {
        return Some(true);
    }
    for query in queries {
        xdo(&["key", "ctrl+shift+a"])?;
        pause(800);
        xdo(&["type", "--delay", "20", query])?;
        pause(600);
        xdo(&["key", "Return"])?;
        pause(800);
        if front().is_some_and(|now| now != before) {
            return Some(true);
        }
        // Same window, same title: either nothing matched and the search is still
        // open, or the match is the tab already in front and Enter closed it.
        // Escape changes the picture only in the first case.
        let open = tab_search_strip(&before.0);
        xdo(&["key", "Escape"]);
        pause(400);
        if let (Some(open), Some(closed)) = (open, tab_search_strip(&before.0))
            && open == closed
        {
            return Some(true);
        }
    }
    Some(false)
}

/// "Open firefox", "switch to the terminal", "go to example.com": done directly,
/// without the planner, when the name matches an open window, an installed app
/// or a web address. Anything else (or anything longer) goes to the planner.
#[cfg(target_os = "linux")]
pub(super) fn fast_path(text: &str) -> Option<(&'static str, String)> {
    let (verb, name) = fast_phrase(text)?;
    fast_resolve(verb, &name, &windows(), |n| desktop_id(n).is_some())
}

#[cfg(all(test, target_os = "linux"))]
mod fast_tests {
    use super::*;

    #[test]
    fn an_address_in_a_named_browser_is_recognised() {
        let hit = Some(("firefox".to_string(), "example.com".to_string()));
        assert_eq!(browse("In Firefox, go to example.com."), hit);
        assert_eq!(browse("go to example.com in the firefox"), hit);
        assert_eq!(browse("in the terminal, go to example.com"), None);
        assert_eq!(browse("in firefox, go to the settings"), None);
    }

    #[test]
    fn plain_names_resolve_and_launch_verbs_ignore_title_words() {
        let open = vec![
            (
                "Files - Mozilla Firefox".to_string(),
                "navigator.firefox".to_string(),
            ),
            ("Terminal".to_string(), "kitty.kitty".to_string()),
        ];
        let run = |t: &str, installed: bool| {
            let (v, n) = fast_phrase(t)?;
            fast_resolve(v, &n, &open, |_| installed)
        };
        assert_eq!(
            run("Open Firefox.", false),
            Some(("focus_window", "Files - Mozilla Firefox".into()))
        );
        assert_eq!(
            run("switch to the terminal", false),
            Some(("focus_window", "Terminal".into()))
        );
        assert_eq!(
            run("go to example.com", false),
            Some(("open_url", "example.com".into()))
        );
        // A title word focuses only for switch/focus, never for open.
        assert_eq!(
            run("switch to files", false),
            Some(("focus_window", "Files - Mozilla Firefox".into()))
        );
        assert_eq!(run("open files", false), None);
        assert_eq!(
            run("open files", true),
            Some(("launch_app", "files".into()))
        );
        assert_eq!(run("open firefox and go to example.com", false), None);
        assert_eq!(
            run("Focus the text editor window.", false),
            None,
            "no editor open in this list"
        );
        assert_eq!(
            run("switch to the browser", false),
            Some(("focus_window", "Files - Mozilla Firefox".into()))
        );
        assert_eq!(run("in firefox, go to example.com", false), None);
    }
}

pub(super) async fn launch(intent: &str, target: &str) -> Result<(), ControlError> {
    #[cfg(target_os = "windows")]
    if intent == "launch_app" {
        return crate::desktop::win32::launch_app(target)
            .await
            .map_err(|err| match err {
                DesktopError::InvalidInput(msg) => ControlError::InvalidRequest(msg),
                other => ControlError::from(other),
            });
    }
    // gtk-launch wants a desktop id ("firefox_firefox"); people say the app's name ("Firefox").
    #[cfg(target_os = "linux")]
    let desktop_id = (intent == "launch_app")
        .then(|| desktop_id(target))
        .flatten();
    #[cfg(target_os = "linux")]
    let target = desktop_id.as_deref().unwrap_or(target);
    let mut command = launcher(intent, target)?;
    let status = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .status()
        .await
        .map_err(|err| DesktopError::Unavailable(err.to_string()))?;
    if !status.success() {
        return Err(DesktopError::Backend(format!("{intent} failed: {status}")).into());
    }
    Ok(())
}

/// The desktop id whose file stem or Name= matches `name`, ignoring case.
#[cfg(target_os = "linux")]
fn desktop_id(name: &str) -> Option<String> {
    let name = name.trim();
    let home = std::env::var("HOME").ok();
    let data =
        std::env::var("XDG_DATA_DIRS").unwrap_or_else(|_| "/usr/local/share:/usr/share".into());
    let dirs = home
        .map(|h| format!("{h}/.local/share"))
        .into_iter()
        .chain(data.split(':').map(String::from))
        .chain(["/var/lib/snapd/desktop".into()]);
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(format!("{dir}/applications")) else {
            continue;
        };
        for path in entries.flatten().map(|e| e.path()) {
            let Some(stem) = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".desktop"))
            else {
                continue;
            };
            let named = || {
                std::fs::read_to_string(&path).is_ok_and(|text| {
                    text.lines()
                        .find_map(|l| l.strip_prefix("Name="))
                        .is_some_and(|n| n.trim().eq_ignore_ascii_case(name))
                })
            };
            if stem.eq_ignore_ascii_case(name) || named() {
                return Some(stem.to_string());
            }
        }
    }
    None
}

fn launcher(intent: &str, target: &str) -> Result<Command, ControlError> {
    if target.trim().is_empty()
        || target.trim().starts_with('-')
        || target.contains(char::is_control)
    {
        return Err(ControlError::InvalidRequest("Invalid native target".into()));
    }
    // "example.com" means the web page.
    let with_scheme;
    let target = if intent == "open_url" && !target.contains("://") {
        with_scheme = format!("https://{target}");
        with_scheme.as_str()
    } else {
        target
    };
    if intent == "open_url"
        && !Url::parse(target)
            .is_ok_and(|url| matches!(url.scheme(), "https" | "http") && url.has_host())
    {
        return Err(ControlError::InvalidRequest(
            "Expected an HTTP or HTTPS URL".into(),
        ));
    }
    #[cfg(not(target_os = "windows"))]
    if intent == "launch_app" && target.contains(['/', '\\']) {
        return Err(ControlError::InvalidRequest(
            "Expected an application name".into(),
        ));
    }
    #[cfg(target_os = "windows")]
    if intent == "launch_app" {
        crate::desktop::win32_plan::app_target(target)
            .map_err(|e| ControlError::InvalidRequest(e.to_string()))?;
        return Err(ControlError::InvalidRequest(
            "Windows launch_app routes directly through desktop::win32::launch_app".into(),
        ));
    }
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
    let mut command;
    #[cfg(target_os = "linux")]
    {
        command = match intent {
            "open_url" => Command::new("xdg-open"),
            "launch_app" => Command::new("gtk-launch"),
            "focus_window" => {
                let mut focus = Command::new("wmctrl");
                // An X11 window id ("0x3a00007") names one window; a title can match several.
                if target
                    .strip_prefix("0x")
                    .is_some_and(|id| u32::from_str_radix(id, 16).is_ok())
                {
                    focus.arg("-i");
                }
                focus.arg("-a");
                focus
            }
            _ => return Err(ControlError::InvalidRequest("Unknown intent".into())),
        };
        command.arg(target);
    }
    #[cfg(target_os = "macos")]
    {
        command = Command::new("open");
        if intent != "open_url" {
            command.arg("-a");
        }
        command.arg(target);
    }
    #[cfg(target_os = "windows")]
    {
        if intent == "focus_window" {
            command = Command::new("powershell.exe");
            command.env("DESKDIVE_FOCUS", target).args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "if (!(New-Object -ComObject WScript.Shell).AppActivate($env:DESKDIVE_FOCUS)) { exit 1 }",
            ]);
        } else {
            command = Command::new("explorer.exe");
            command.arg(target);
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    return Err(DesktopError::Unavailable(format!("Unsupported intent: {intent}")).into());
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
    Ok(command)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn native_commands_keep_targets_in_one_argument() {
        for (intent, target, program, args) in [
            (
                "open_url",
                "https://example.org/?a=1&b=2",
                "xdg-open",
                vec!["https://example.org/?a=1&b=2"],
            ),
            (
                "launch_app",
                "org.example.Editor",
                "gtk-launch",
                vec!["org.example.Editor"],
            ),
            (
                "focus_window",
                "Draft & Notes",
                "wmctrl",
                vec!["-a", "Draft & Notes"],
            ),
        ] {
            let command = launcher(intent, target).unwrap();
            assert_eq!(command.as_std().get_program(), program);
            assert_eq!(command.as_std().get_args().collect::<Vec<_>>(), args);
        }
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_focus_and_url_use_expected_native_commands() {
        let focus = launcher("focus_window", "Notepad").unwrap();
        assert_eq!(focus.as_std().get_program(), "powershell.exe");
        let url = launcher("open_url", "https://example.org").unwrap();
        assert_eq!(url.as_std().get_program(), "explorer.exe");
        assert!(crate::desktop::win32_plan::app_target(r#""C:\Tools\My App.exe""#).is_ok());
    }

    #[test]
    fn invalid_targets_are_rejected_before_creating_a_native_command() {
        for (intent, target) in [
            ("open_url", "file:///tmp/document"),
            ("open_url", "text without a scheme"),
            ("launch_app", "/tmp/program"),
            ("launch_app", "-h"),
            ("launch_app", " -h"),
            ("focus_window", "  "),
            ("focus_window", "foo\nbar"),
        ] {
            assert!(matches!(
                launcher(intent, target),
                Err(ControlError::InvalidRequest(_))
            ));
        }
    }
}
