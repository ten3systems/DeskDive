//! Typed ddperc events. Unknown event types and extra fields are tolerated so
//! the sidecar can evolve ahead of this module.
use serde::Deserialize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateState {
    #[default]
    Closed,
    Armed,
    /// Speech heard; audio is held back until the jaw confirms it is the user.
    Verify,
    Open,
    Hold,
}

impl GateState {
    /// Audio may flow to the Speech role.
    pub fn releasing(self) -> bool {
        matches!(self, Self::Open | Self::Hold)
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PerceptionEvent {
    Face {
        t: i64,
        present: bool,
        #[serde(default)]
        yaw: f64,
        #[serde(default)]
        pitch: f64,
        #[serde(default)]
        intent: f64,
    },
    Gate {
        t: i64,
        state: GateState,
        prev: GateState,
        #[serde(default)]
        reason: String,
    },
    Utterance {
        t: i64,
        #[serde(default)]
        path: String,
    },
    UtteranceDiscarded {
        t: i64,
        #[serde(default)]
        reason: String,
    },
    Fixation {
        t: i64,
        x: f64,
        y: f64,
        /// Window under the fixation (null when none or no locator).
        #[serde(default)]
        window: Option<serde_json::Value>,
    },
    FixationEnd {
        t: i64,
        x: f64,
        y: f64,
        ms: i64,
    },
    DwellProgress {
        t: i64,
        target: String,
        p: f64,
    },
    Dwell {
        t: i64,
        target: String,
    },
    DwellCancel {
        t: i64,
        target: String,
    },
    DwellRearmed {
        t: i64,
        target: String,
    },
    GazeWindow {
        t: i64,
        #[serde(default)]
        window: Option<serde_json::Value>,
        #[serde(default)]
        x: f64,
        #[serde(default)]
        y: f64,
        #[serde(default)]
        source: Option<String>,
    },
    MenuOpen {
        t: i64,
    },
    MenuSelect {
        t: i64,
        id: String,
        #[serde(default)]
        label: String,
        #[serde(default)]
        command: Option<String>,
    },
    MenuClose {
        t: i64,
        #[serde(default)]
        reason: String,
    },
    /// The microphone ddperc listens to (None = the system default).
    Mic {
        t: i64,
        #[serde(default)]
        source: Option<String>,
    },
    /// Live expression state, relative to the user's own resting face.
    /// Context only: nothing acts on it.
    Expression {
        t: i64,
        state: String,
        #[serde(default)]
        reading: Option<String>,
        #[serde(default)]
        confidence: f64,
        #[serde(default)]
        talking: bool,
    },
    /// Reading mode: you finished a line low in the window. `area` is the
    /// column being read (x, y, w, h), `x`/`y` a point on that line.
    ReadingScroll {
        t: i64,
        ticks: i32,
        x: f64,
        y: f64,
        area: [f64; 4],
    },
    /// You asked for focus on the window you were looking at (wink, tsk and so on).
    /// `id` is the window system's own id.
    FocusWindow {
        t: i64,
        id: String,
        #[serde(default)]
        by: String,
    },
    /// How the last words sounded and what the face did, against your usual. Sent only
    /// when you switched cues on. Context for the planner; nothing acts on it.
    Affect {
        t: i64,
        cues: Vec<String>,
        #[serde(default)]
        unsure: f64,
    },
    /// You looked long enough at one of the rings DeskDive offered ("show me").
    TargetPick {
        t: i64,
        id: usize,
    },
    /// ddperc went to sleep or woke. While `locked`, the screen is locked and
    /// nothing wakes it.
    Sleep {
        t: i64,
        asleep: bool,
        #[serde(default)]
        locked: bool,
    },
    /// A head or hand gesture. `intent` is what ddperc's map says it means
    /// (None = report only).
    Gesture {
        t: i64,
        gesture: String,
        #[serde(default)]
        intent: Option<String>,
    },
    #[serde(other)]
    Other,
}

impl PerceptionEvent {
    pub fn parse(line: &str) -> Option<Self> {
        serde_json::from_str(line).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sidecar_lines() {
        let g = PerceptionEvent::parse(
            r#"{"t":5,"type":"gate","state":"verify","prev":"armed","reason":"vad","score":0.33}"#,
        );
        assert_eq!(
            g,
            Some(PerceptionEvent::Gate {
                t: 5,
                state: GateState::Verify,
                prev: GateState::Armed,
                reason: "vad".into()
            })
        );
        let d = PerceptionEvent::parse(r#"{"t":9,"type":"dwell","target":"companion"}"#);
        assert!(matches!(d, Some(PerceptionEvent::Dwell { target, .. }) if target == "companion"));
        let f = PerceptionEvent::parse(
            r#"{"t":1,"type":"face","present":true,"yaw":3.1,"pitch":-2,"intent":0.1,"top":{"jawOpen":0.2},"fps":27}"#,
        );
        assert!(matches!(
            f,
            Some(PerceptionEvent::Face { present: true, .. })
        ));
        assert_eq!(
            PerceptionEvent::parse(r#"{"t":1,"type":"calibrated","yaw0":1}"#),
            Some(PerceptionEvent::Other)
        );
        assert_eq!(PerceptionEvent::parse("not json"), None);
        assert_eq!(
            PerceptionEvent::parse(r#"{"t":1,"type":"target_pick","id":4,"name":"save"}"#),
            Some(PerceptionEvent::TargetPick { t: 1, id: 4 })
        );
        let gs = PerceptionEvent::parse(
            r#"{"t":8,"type":"gesture","gesture":"swipe_left","intent":"workspace_prev","dist":0.3}"#,
        );
        assert!(
            matches!(gs, Some(PerceptionEvent::Gesture { gesture, intent: Some(i), .. }) if gesture == "swipe_left" && i == "workspace_prev")
        );
        let x = PerceptionEvent::parse(
            r#"{"t":7,"type":"expression","state":"brows down","groups":{"brow_down":4.2},"reading":"concentrating","confidence":0.55,"talking":false}"#,
        );
        assert!(
            matches!(x, Some(PerceptionEvent::Expression { state, reading: Some(r), .. }) if state == "brows down" && r == "concentrating")
        );
        let m = PerceptionEvent::parse(
            r#"{"t":4,"type":"menu_select","id":"x","label":"X","command":"open notes"}"#,
        );
        assert!(
            matches!(m, Some(PerceptionEvent::MenuSelect { id, command: Some(c), .. }) if id == "x" && c == "open notes")
        );
        let r = PerceptionEvent::parse(
            r#"{"t":4,"type":"reading_scroll","ticks":-1,"x":1500,"y":900,"area":[1000,0,1000,1400]}"#,
        );
        assert!(matches!(
            r,
            Some(PerceptionEvent::ReadingScroll { ticks: -1, .. })
        ));
        let w = PerceptionEvent::parse(
            r#"{"t":4,"type":"focus_window","id":"0x3a00007","app":"kitty","title":"T","by":"wink"}"#,
        );
        assert!(
            matches!(w, Some(PerceptionEvent::FocusWindow { id, by, .. }) if id == "0x3a00007" && by == "wink")
        );
        let o =
            PerceptionEvent::parse(r#"{"t":4,"type":"menu_open","anchor":[1,2,3,4],"petals":[]}"#);
        assert!(matches!(o, Some(PerceptionEvent::MenuOpen { .. })));
    }
}
