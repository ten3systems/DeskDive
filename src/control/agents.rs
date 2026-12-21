//! Coding jobs by voice or menu: "ask codex to fix the failing test". The daemon
//! hosts the agents and runs the job; this only recognises the request.
use super::CommandOrigin;
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

struct Hosted {
    names: Vec<String>,
    jobs: UnboundedSender<(String, String)>,
}
static HOSTED: Mutex<Option<Hosted>> = Mutex::new(None);
/// "Ask codex" on its own: what is said next is the task.
static ASKED: Mutex<Option<(String, Instant)>> = Mutex::new(None);
const WAIT: Duration = Duration::from_secs(30);

/// The daemon offers its agents and gets the jobs.
pub(crate) fn host(names: Vec<String>) -> UnboundedReceiver<(String, String)> {
    let (jobs, rx) = unbounded_channel();
    *HOSTED.lock().unwrap() = Some(Hosted { names, jobs });
    rx
}

/// Agents a job can go to.
pub(crate) fn names() -> Vec<String> {
    HOSTED
        .lock()
        .unwrap()
        .as_ref()
        .map_or_else(Vec::new, |h| h.names.clone())
}

/// What to call an agent: "codex" for `codex-acp`.
pub(crate) fn spoken(name: &str) -> &str {
    name.split('-').next().unwrap_or(name)
}

#[derive(Debug, PartialEq)]
enum Ask {
    Job(String, String),
    What(String),
}

fn parse(text: &str, names: &[String]) -> Option<Ask> {
    let text = text.trim().trim_end_matches(['.', '!', '?']);
    let (verb, rest) = text.split_once(' ')?;
    if !["ask", "tell", "get", "have"].contains(&verb.to_lowercase().as_str()) {
        return None;
    }
    let (who, task) = rest.trim().split_once(' ').unwrap_or((rest.trim(), ""));
    let who = who.trim_end_matches([',', ':']).to_lowercase();
    let name = names
        .iter()
        .find(|n| **n == who || spoken(n).to_lowercase() == who)?;
    let task = task.trim();
    let task = task
        .split_once(' ')
        .filter(|(to, _)| to.eq_ignore_ascii_case("to"))
        .map_or(task, |(_, t)| t.trim());
    Some(if task.is_empty() || task.eq_ignore_ascii_case("to") {
        Ask::What(name.clone())
    } else {
        Ask::Job(name.clone(), task.into())
    })
}

/// Hand the request to an agent if it is one, and say so. Only the person's own
/// words count: never another agent's or the planner's.
pub(super) fn take(origin: CommandOrigin, text: &str) -> Option<String> {
    use CommandOrigin::*;
    if !matches!(origin, Cli | Tui | LocalText | CommittedSpeech | Perception) {
        return None;
    }
    let waiting = ASKED.lock().unwrap().take();
    let (name, task) = match parse(text, &names()) {
        Some(Ask::Job(name, task)) => (name, task),
        Some(Ask::What(name)) => {
            let message = format!("What should {} do?", spoken(&name));
            *ASKED.lock().unwrap() = Some((name, Instant::now()));
            return Some(message);
        }
        None => {
            let (name, at) = waiting?;
            // A menu pick is a new request, not the task.
            if at.elapsed() > WAIT || origin == Perception {
                return None;
            }
            let said = text.trim().trim_end_matches(['.', '!']).to_lowercase();
            if ["cancel", "never mind", "nevermind", "nothing"].contains(&said.as_str()) {
                return Some("Okay, nothing sent.".into());
            }
            (name, text.trim().into())
        }
    };
    let sent = HOSTED
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|h| h.jobs.send((name.clone(), task.clone())).is_ok());
    Some(if sent {
        format!("Sent to {}: {task}", spoken(&name))
    } else {
        format!("{} is not running.", spoken(&name))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_job_names_an_agent_that_is_hosted() {
        let names = vec!["codex-acp".to_string(), "helper".into()];
        let job = |who: &str, t: &str| Some(Ask::Job(who.into(), t.into()));
        assert_eq!(
            parse("Ask Codex to fix the failing test.", &names),
            job("codex-acp", "fix the failing test")
        );
        assert_eq!(
            parse("tell helper, run the tests", &names),
            job("helper", "run the tests")
        );
        assert_eq!(
            parse("ask codex", &names),
            Some(Ask::What("codex-acp".into()))
        );
        assert_eq!(parse("ask claude to look", &names), None);
        assert_eq!(parse("get the report", &names), None);
        assert_eq!(parse("ask codex to fix it", &[]), None);
    }

    #[test]
    fn asking_first_makes_the_next_words_the_task() {
        let mut jobs = host(vec!["codex-acp".into()]);
        // Another agent can't start one.
        assert_eq!(take(CommandOrigin::Mcp, "ask codex to look"), None);
        assert_eq!(take(CommandOrigin::Model, "ask codex to look"), None);
        assert!(take(CommandOrigin::Perception, "ask codex").is_some());
        assert!(take(CommandOrigin::CommittedSpeech, "Fix the login page").is_some());
        assert_eq!(
            jobs.try_recv().unwrap(),
            ("codex-acp".into(), "Fix the login page".into())
        );
        // Only once, and a cancel sends nothing.
        assert_eq!(take(CommandOrigin::CommittedSpeech, "scroll down"), None);
        take(CommandOrigin::Perception, "ask codex");
        assert!(take(CommandOrigin::CommittedSpeech, "Never mind.").is_some());
        assert!(jobs.try_recv().is_err());
        *HOSTED.lock().unwrap() = None;
    }
}
