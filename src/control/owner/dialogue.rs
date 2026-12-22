//! A Brain stream stays open across tool calls. Both the initiating Brain and
//! a local confirmer can receive the final outcome of a reviewed action.
use futures::{FutureExt, stream};
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    task::Poll,
};
use tokio::sync::Notify;

use super::*;
use crate::frame::TransmittedObservations;
use crate::models::{
    AddressabilityVerdict, OutputId, PlaybackKey, TurnAuthority,
    brain::{PromptEpoch, history::SessionMemory},
};

const DEFERRED_LIMIT: usize = 256;
const MAX_QUEUED_UPDATES: usize = 8;
const MAX_TOTAL_QUEUED: usize = 32;
const MAX_PENDING_FEEDBACK: usize = 64;
const MAX_PENDING_AUDIO: usize = 64;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct ToolCall {
    pub command_id: String,
    pub origin: ProposalOrigin,
}

pub(super) struct Destination {
    pub origin: ProposalOrigin,
    pub caller: Option<Reply<ResultMsg>>,
    pub tool: Option<String>,
    pub grant: Option<GrantLease>,
    pub command_reply: Option<Reply<()>>,
    pub queued: Duration,
    /// A scroll or window focus the person asked for with eyes, face or hand. It runs like an instant
    /// command: the checks that stop a model from looping don't apply.
    pub by_person: bool,
}

impl Destination {
    pub(super) fn new(origin: ProposalOrigin) -> Self {
        Self {
            origin,
            caller: None,
            tool: None,
            grant: None,
            command_reply: None,
            queued: Duration::ZERO,
            by_person: false,
        }
    }

    pub(super) fn active_tool(&self) -> Option<ToolCall> {
        self.tool.as_ref().map(|id| ToolCall {
            command_id: id.clone(),
            origin: self.origin.clone(),
        })
    }
}

pub(super) enum VoiceInput {
    Raw(Option<Result<SpeechEvent, ModelError>>),
    Decided {
        origin: ProposalOrigin,
        text: String,
        accepted: bool,
    },
}

pub(super) enum TurnWork {
    Dialogue(Result<BrainStep, String>),
    Playback(Result<(), AudioError>),
    Job(Box<Work>, Completion),
    Speech(VoiceInput),
}

pub(super) async fn next_work(
    dialogue: &mut Option<Dialogue>,
    playback: &mut Option<BoxFuture<'static, Result<(), AudioError>>>,
    job: &mut Option<Job>,
    speech: &mut Option<Microphone>,
    has_pending: bool,
    state: SessionState,
) -> TurnWork {
    let has_job = job.is_some();
    let busy = has_job || playback.is_some() || has_pending;
    let has_dialogue = dialogue.is_some();
    let (speech_ready, audio_sink) = {
        let active = dialogue.as_ref().filter(|brain| !brain.dormant);
        // Allow onset during a client capture, but keep PCM queued while
        // the waking prompt captures its own first frame.
        let ready = speech.is_some()
            && (has_pending
                || !has_job
                || active.is_some()
                || (has_dialogue && state == Listening));
        (
            ready,
            active
                .filter(|_| playback.is_some() && ready && !has_pending)
                .map(|brain| brain.input.clone()),
        )
    };
    let poll_dialogue = async {
        dialogue
            .as_mut()
            .unwrap()
            .next_event(has_job, has_pending, busy)
            .await
    };
    let poll_speech = async {
        let mic = speech.as_mut().unwrap();
        if has_pending {
            // A pending addressability request must never delay a local stop.
            mic.check = None;
        }
        mic.next_event(audio_sink).await
    };
    if busy {
        tokio::select! {
            biased;
            // Urgent withdrawals and errors must preempt busy work.
            event = poll_dialogue, if has_dialogue => TurnWork::Dialogue(event),
            result = async { playback.as_mut().unwrap().await }, if playback.is_some() => {
                TurnWork::Playback(result)
            }
            (work, completion) = async { job.as_mut().unwrap().await }, if job.is_some() => {
                TurnWork::Job(Box::new(work), completion)
            }
            event = poll_speech, if speech_ready => TurnWork::Speech(event),
        }
    } else {
        tokio::select! {
            biased;
            // While idle, queued user speech wins over an ordinary Brain completion.
            event = poll_speech, if speech_ready => TurnWork::Speech(event),
            event = poll_dialogue, if has_dialogue => TurnWork::Dialogue(event),
        }
    }
}

pub(super) enum BrainStep {
    Cancelled,
    Event(BrainEvent, ProposalOrigin),
    // Reserve the rejected call's place in the ordered response stream.
    Reject(Envelope, ProposalOrigin),
}

impl BrainStep {
    fn envelope(&self) -> Option<(&Envelope, u64)> {
        match self {
            Self::Event(BrainEvent::Update { envelope, .. }, origin)
            | Self::Reject(envelope, origin) => Some((envelope, origin.turn_id)),
            _ => None,
        }
    }
}

struct Playing {
    turn: u64,
    key: PlaybackKey,
    submitted: usize,
}

pub(super) struct Dialogue {
    playing: Option<Playing>,
    pub(super) frames: TransmittedObservations,
    epoch: Option<PromptEpoch>,
    memory_reload: Option<Arc<crate::config::EpochSnapshot>>,
    events: stream::Peekable<stream::Fuse<Output<BrainEvent>>>,
    deferred: VecDeque<BrainStep>,
    pending_feedback: VecDeque<BrainInput>,
    unread_feedback: Arc<AtomicUsize>,
    feedback_drained: Arc<Notify>,
    pending_audio: VecDeque<Vec<i16>>,
    finishing: u64,
    eof: bool,
    stream_generation: u64,
    opening_generation: u64,
    authority: TurnAuthority,
    execution_epoch: ExecutionEpoch,
    pub deadline: Option<Instant>,
    pub dormant: bool,
    pub input: mpsc::Sender<BrainInput>,
    _cancel: tokio_util::sync::DropGuard,
}

impl Dialogue {
    fn flush_memory(&mut self) {
        if let Some(epoch) = self.epoch
            && let Some(replacement) = self.memory_reload.take()
        {
            let rotation = crate::models::brain::EpochRotation {
                connection_id: epoch.connection_id,
                prompt_epoch: epoch.prompt_epoch,
                reason: crate::models::brain::history::EpochRotationReason::MemoryReloaded,
            };
            self.pending_feedback.push_back(BrainInput::FlushEpoch {
                rotation,
                replacement,
            });
            self.flush_input();
        }
    }

    fn origin(&self) -> ProposalOrigin {
        ProposalOrigin {
            epoch: self.execution_epoch,
            session_id: self.authority.session_id.clone(),
            generation_id: self.authority.generation_id,
            turn_id: self.authority.turn_id,
        }
    }

    fn bind_turn(&self, envelope: &mut Envelope, status: &ControlStatus) {
        // The stream keeps its opening Ctx across interruptions. Rebind only
        // that stream's updates, retaining any explicit frame/scene checks.
        if (envelope.generation_id == self.stream_generation
            || envelope.generation_id == self.opening_generation)
            && envelope.generation_id != status.generation_id
        {
            envelope.generation_id = status.generation_id;
            if envelope.observation_id.is_none() && envelope.scene_revision == 0 {
                envelope.scene_revision = status.scene_revision;
            }
        }
    }

    fn defer(&mut self, event: BrainEvent) -> Result<(), String> {
        if self.deferred.len() == DEFERRED_LIMIT {
            // Stopping reads here could hide a withdrawal behind a full queue.
            return Err(ModelError::Protocol(
                "Too many queued events while waiting for the desktop".into(),
            )
            .to_string());
        }
        if let BrainEvent::Update { envelope, update } = &event {
            let waiting = self
                .deferred
                .iter()
                .filter(|entry| entry.envelope().is_some());
            if waiting.clone().count() >= MAX_TOTAL_QUEUED {
                return Err("Too many queued updates".into());
            }
            if waiting
                .filter(|entry| matches!(entry, BrainStep::Event(..)))
                .count()
                >= MAX_QUEUED_UPDATES
            {
                if !matches!(update, Update::Begin(_) | Update::Delta(_)) {
                    self.deferred
                        .push_back(BrainStep::Reject(envelope.clone(), self.origin()));
                }
                return Ok(());
            }
        }
        self.deferred
            .push_back(BrainStep::Event(event, self.origin()));
        Ok(())
    }

    fn prune(&mut self, envelope: &Envelope) -> bool {
        let before = self.deferred.len();
        self.deferred.retain(|entry| {
            !entry.envelope().is_some_and(|(queued, _)| {
                queued.command_id == envelope.command_id
                    && (queued.session_id == envelope.session_id
                        && queued.generation_id == envelope.generation_id
                        && queued.scene_revision == envelope.scene_revision
                        && (queued.observation_id.is_none()
                            || envelope.observation_id.is_none()
                            || queued.observation_id == envelope.observation_id))
            })
        });
        self.deferred.len() < before
    }

    fn advance_finished_turns(&mut self) {
        for _ in 0..std::mem::take(&mut self.finishing) {
            self.authority.advance();
        }
    }

    fn end_stream(&mut self) -> BrainStep {
        self.eof = true;
        self.pending_audio.clear();
        BrainStep::Event(BrainEvent::Finished, self.origin())
    }

    pub async fn next_event(
        &mut self,
        has_job: bool,
        reviewing: bool,
        busy: bool,
    ) -> Result<BrainStep, String> {
        loop {
            let has_deferred_audio = self
                .deferred
                .iter()
                .any(|step| matches!(step, BrainStep::Event(BrainEvent::Audio(_), _)));
            let can_drain = !reviewing
                && ((!has_job && !self.deferred.is_empty())
                    || matches!(
                        self.deferred.front(),
                        Some(BrainStep::Event(BrainEvent::Audio(_), _))
                    ));
            // Give a self-waking transport another poll before dispatching a
            // queued action. A withdrawal may be waiting behind a cooperative yield.
            let incoming = tokio::select! {
                biased;
                event = self.events.next(), if !self.eof => event,
                _ = tokio::task::yield_now(), if can_drain => {
                    if !tokio::task::coop::has_budget_remaining() {
                        continue;
                    }
                    return Ok(self.deferred.pop_front().unwrap());
                }
                else => return std::future::pending().await,
            };
            let Some(event) = incoming else {
                return Ok(self.end_stream());
            };
            let event = match event {
                Ok(event) => event,
                Err(ModelError::Cancelled) => return Ok(BrainStep::Cancelled),
                Err(error) => return Err(error.to_string()),
            };
            if self.dormant {
                match event {
                    BrainEvent::BarrierReady(_)
                    | BrainEvent::EpochStarted { .. }
                    | BrainEvent::FrameDelivery { .. }
                    | BrainEvent::Update {
                        update: Update::Ready(Action::Stop),
                        ..
                    } => {}
                    // No turn owns this call. Retire the adapter with its pending ID.
                    BrainEvent::Update { .. } => return Ok(self.end_stream()),
                    BrainEvent::Finished | BrainEvent::Interrupted => {
                        self.authority.advance();
                        continue;
                    }
                    _ => continue,
                }
            }
            match &event {
                BrainEvent::Interrupted
                | BrainEvent::EpochStarted { .. }
                | BrainEvent::BarrierReady(_)
                | BrainEvent::FrameDelivery { .. }
                | BrainEvent::Update {
                    update: Update::Cancelled(_),
                    ..
                }
                | BrainEvent::Finished
                | BrainEvent::ToolWithdrawn { .. } => {}
                _ => {
                    // Count empty turns too, keeping the old authority until
                    // the next turn starts so late withdrawals still match.
                    self.advance_finished_turns();
                    let defer = match event {
                        BrainEvent::Update {
                            update: Update::Ready(Action::Stop),
                            ..
                        } => reviewing,
                        BrainEvent::Update { .. } | BrainEvent::TextDelta(_) => {
                            busy || !self.deferred.is_empty()
                        }
                        BrainEvent::Audio(_) => reviewing || has_deferred_audio,
                        BrainEvent::Finished
                        | BrainEvent::EpochStarted { .. }
                        | BrainEvent::BarrierReady(_)
                        | BrainEvent::FrameDelivery { .. }
                        | BrainEvent::Interrupted
                        | BrainEvent::ToolWithdrawn { .. } => false,
                    };
                    if defer {
                        self.defer(event)?;
                        continue;
                    }
                }
            }
            return Ok(BrainStep::Event(event, self.origin()));
        }
    }

    pub fn backlogged(&self) -> Option<mpsc::Sender<BrainInput>> {
        (!self.eof && (!self.pending_feedback.is_empty() || !self.pending_audio.is_empty()))
            .then(|| self.input.clone())
    }

    pub fn feedback_wakeup(&self) -> Option<impl Future<Output = ()> + use<>> {
        if self.finishing == 0 || self.feedback_consumed() {
            return None;
        }
        let drained = self.feedback_drained.clone();
        let input = self.input.clone();
        Some(async move {
            tokio::select! {
                _ = drained.notified() => {}
                _ = input.closed() => {}
            }
        })
    }

    pub fn flush_input(&mut self) {
        while let Ok(slot) = self.input.try_reserve() {
            if let Some(item) = self.pending_feedback.pop_front() {
                if feedback(&item) {
                    self.unread_feedback.fetch_add(1, Ordering::Release);
                }
                slot.send(item);
            } else if let Some(pcm) = self.pending_audio.pop_front() {
                slot.send(BrainInput::Audio(pcm));
            } else {
                break;
            }
        }
        if self.input.is_closed() {
            self.pending_feedback.clear();
            self.pending_audio.clear();
        }
    }

    fn send_audio(&mut self, pcm: Vec<i16>) {
        if self.pending_audio.len() == MAX_PENDING_AUDIO {
            self.pending_audio.pop_front();
        }
        self.pending_audio.push_back(pcm);
        self.flush_input();
    }

    fn bind_generation(&mut self, generation: u64) {
        self.authority.generation_id = generation;
        self.opening_generation = generation;
    }

    fn connected(&self) -> bool {
        !self.eof && !self.input.is_closed()
    }

    fn enqueue(&mut self, input: BrainInput, latest: Option<&Observation>, revision: u64) {
        self.pending_feedback.push_back(input);
        if let Some(observation) = latest {
            self.frames.offer(observation, revision);
            self.pending_feedback.push_back(BrainInput::Observation {
                observation: observation.clone(),
                scene_revision: revision,
            });
        }
        self.flush_input();
    }

    fn feedback_consumed(&self) -> bool {
        !self.connected() || self.unread_feedback.load(Ordering::Acquire) == 0
    }

    fn idle(&self) -> bool {
        self.deferred.is_empty()
            && (!self.connected() || self.pending_feedback.is_empty())
            && self.feedback_consumed()
    }

    // Idle speech has priority. If the previous stream is already finished,
    // apply the onset gate to this PCM instead of sending it to a retiring turn.
    fn finished_now(&mut self) -> bool {
        if self.dormant || !self.idle() {
            return false;
        }
        if self.finishing > 0 {
            return true;
        }
        match std::pin::Pin::new(&mut self.events).peek().now_or_never() {
            Some(None) => self.eof = true,
            Some(Some(Ok(BrainEvent::Finished))) => {
                let _ = self.events.next().now_or_never();
            }
            _ => return false,
        }
        true
    }
}

fn feedback(item: &BrainInput) -> bool {
    matches!(
        item,
        BrainInput::ToolResult { .. } | BrainInput::Observation { .. }
    )
}

// Strip only the command and its separator. The payload is an original ASR
// slice, including repeated spaces, case, punctuation and trailing whitespace.
fn dictation(text: &str) -> Option<&str> {
    let text = text.trim_start();
    let (verb, rest) = text.split_once(|c: char| c.is_whitespace() || matches!(c, ':' | '：'))?;
    if !["type", "dictate", "输入", "听写"]
        .iter()
        .any(|v| verb.eq_ignore_ascii_case(v))
    {
        return None;
    }
    let rest = if text[verb.len()..].starts_with([':', '：']) {
        rest.strip_prefix(' ').unwrap_or(rest)
    } else {
        rest
    };
    (!rest.is_empty()).then_some(rest)
}

struct RememberIntent<'a>(&'a str);

impl<'a> RememberIntent<'a> {
    fn parse(text: &'a str) -> Option<Self> {
        let mut parts = text
            .trim_start()
            .splitn(2, |c: char| c.is_whitespace() || c == ':');
        parts
            .next()?
            .trim_start_matches('/')
            .eq_ignore_ascii_case("remember")
            .then(|| Self(parts.next().unwrap_or_default().trim()))
    }

    async fn persist(
        &self,
        origin: CommandOrigin,
        config: &crate::config::MemoryConfig,
    ) -> Result<crate::config::MemorySnapshot, ControlError> {
        if !origin.can_remember() || !config.enabled || self.0.is_empty() {
            return Err(ControlError::InvalidRequest(
                "Remember requires enabled memory and explicit local text".into(),
            ));
        }
        let profile = config.profile.clone();
        let note = self.0.to_owned();
        tokio::task::spawn_blocking(move || {
            let root = crate::config::default_config_dir().ok_or(std::io::ErrorKind::NotFound)?;
            let store = crate::config::MemoryStore::new(root, &profile)?;
            let mut snapshot = store.load()?;
            if !snapshot.text.is_empty() && !snapshot.text.ends_with('\n') {
                snapshot.text.push('\n');
            }
            snapshot.text.push_str(&note);
            store.replace(snapshot.revision, &snapshot.text)
        })
        .await
        .map_err(|_| ControlError::InvalidRequest("Memory writer unavailable".into()))?
        .map_err(|e| ControlError::InvalidRequest(e.to_string()))
    }
}

fn addressed<'a>(config: &ControlConfig, text: &'a str) -> Option<&'a str> {
    // Asleep but listening: only what calls DeskDive by name gets through.
    #[cfg(feature = "perception")]
    if crate::perception::listen::active() {
        let words = crate::perception::listen::wake_words(&config.wake_words);
        return crate::models::decider::after_wake_word(text, &words);
    }
    if !config.wake_enabled {
        return Some(text);
    }
    crate::models::decider::after_wake_word(text, &config.wake_words)
}

// A microphone owns at most one revision. A retraction, a different
// transcript or the next onset drops both the decision and its token.
struct AddressCheck {
    origin: ProposalOrigin,
    text: String,
    decision: BoxFuture<'static, bool>,
    accepted: Option<bool>,
    committed: bool,
    _cancel: tokio_util::sync::DropGuard,
}

pub(super) struct Microphone {
    // One recognizer may outlive a turn. Never rebind a late ASR final to
    // the generation that replaced its onset.
    started_in: Option<u64>,
    check: Option<AddressCheck>,
    recent: SessionMemory,
    pub events: Output<SpeechEvent>,
    onset: SpeechOnset,
    _cancel: tokio_util::sync::DropGuard,
}

impl Microphone {
    pub(super) async fn next_event(
        &mut self,
        audio_sink: Option<mpsc::Sender<BrainInput>>,
    ) -> VoiceInput {
        if let Some(input) = audio_sink {
            // We are the only producer. Wait for space for this PCM
            // chunk plus the outstanding tool result and its frame, but do not
            // let a closed brain channel impersonate microphone EOF.
            let _ = input.reserve_many(3).await;
        }
        if let Some(check) = &mut self.check {
            if check.accepted.is_none() {
                tokio::select! {
                    biased;
                    accepted = &mut check.decision => check.accepted = Some(accepted),
                    event = self.events.next(), if !check.committed => return VoiceInput::Raw(event),
                }
            }
            if check.committed {
                let check = self.check.take().unwrap();
                return VoiceInput::Decided {
                    origin: check.origin,
                    text: check.text,
                    accepted: check.accepted == Some(true),
                };
            }
        }
        VoiceInput::Raw(self.events.next().await)
    }
}

impl Owner {
    pub(super) fn has_work(&self) -> bool {
        self.dialogue.is_some()
            || self.job.is_some()
            || self.playback.is_some()
            || self.speech.is_some()
    }

    fn deferred_withdrawn(&mut self) {
        if !self.command_acted {
            self.record_outcome(CommandOutcome::Cancelled);
        }
    }

    pub(super) fn apply_memory_snapshot(&mut self, snapshot: crate::config::MemorySnapshot) {
        if let Some(brain) = &mut self.dialogue {
            brain.memory_reload = Some(Arc::new(crate::config::EpochSnapshot {
                execution_mode: self.config.execution_mode,
                anchors: Default::default(),
                summary: self
                    .speech
                    .as_ref()
                    .map(|mic| mic.recent.summary())
                    .unwrap_or_default(),
                memory: Some(snapshot),
            }));
            brain.flush_memory();
        } else {
            self.pending_memory = Some(snapshot);
        }
    }

    pub(super) async fn command(
        &mut self,
        origin: CommandOrigin,
        text: String,
        reply: Option<CommandReply>,
    ) {
        if crate::hands_free() {
            // Lengths only, unless a trace was asked for: see crate::traced.
            tracing::info!(
                "Command {origin:?}, {}, while {:?}, turn {}",
                crate::traced(&text),
                self.status.state,
                self.turn_id
            );
        }
        // Before the state checks: going to sleep is always allowed.
        #[cfg(feature = "perception")]
        if origin == CommandOrigin::CommittedSpeech
            && instant::is_sleep(&text)
            && let Some(perception) = crate::perception::shared()
        {
            tokio::spawn(async move {
                if let Err(e) = perception.go_to_sleep().await {
                    tracing::warn!("Perception did not go to sleep: {e}");
                }
            });
            match reply {
                Some(CommandReply::Accepted(tx)) => {
                    let _ = tx.send(Ok(()));
                }
                Some(CommandReply::Terminal(tx)) => {
                    let _ = tx.send(Ok(CommandOutcome::Completed));
                }
                None => {}
            }
            return;
        }
        #[cfg(feature = "perception")]
        if crate::hands_free()
            && let Some(show) = instant::log_window(&text)
        {
            crate::perception::log_window(show);
            let message = if show { "Session log shown." } else { "Session log hidden." };
            self.answer(reply, message.into(), CommandOutcome::Completed);
            return;
        }
        // "Show me": rings on what can be clicked; a look at one clicks it.
        #[cfg(all(feature = "perception", target_os = "linux"))]
        if let Some(words) = instant::show_me(&text)
            && self.desktop.capabilities().capture
            && let Some(perception) = crate::perception::shared()
        {
            let found = super::native::clickable(&words);
            if !found.is_empty() || words.is_empty() {
                let message = if found.is_empty() {
                    "I can't see anything to click in this window.".into()
                } else {
                    let n = found.len();
                    perception.offer(found);
                    format!("{n} to choose from. Look at one to click it.")
                };
                self.decline(reply, message);
                return;
            }
            // Nothing by that name: an ordinary request ("show me my email").
        }
        // A coding job for an agent the daemon hosts.
        if let Some(message) = super::super::agents::take(origin, &text) {
            self.answer(reply, message, CommandOutcome::Completed);
            return;
        }
        // Teaching, and replaying what was taught.
        if crate::hands_free()
            && let Some(teach) = super::super::macros::teach(&text)
                .or_else(|| super::super::macros::answer_steps(&text))
        {
            let message = match teach {
                super::super::macros::Teach::Steps(name, steps) => {
                    super::super::macros::learn(&name, &steps, taken, taught_step)
                }
                super::super::macros::Teach::Name(name) => {
                    Ok(super::super::macros::ask_steps(name))
                }
                super::super::macros::Teach::Last(name) => {
                    super::super::macros::learn_last(&name, taken)
                }
                super::super::macros::Teach::Forget(name) => super::super::macros::forget(&name),
            };
            self.decline(reply, message.unwrap_or_else(|e| e));
            return;
        }
        let hands_free = crate::hands_free() && self.desktop.capabilities().capture;
        let taught = hands_free
            .then(|| super::super::macros::find(&text))
            .flatten();
        // A replay answers its caller at once: a step that fails stops the list
        // with a message, rather than failing the command (and a typed session).
        let reply = match (&taught, reply) {
            (Some((name, _)), reply) => {
                let _ = self
                    .events
                    .send(SessionEvent::Text(format!("Running \"{name}\".\n")));
                match reply {
                    Some(CommandReply::Accepted(tx)) => {
                        let _ = tx.send(Ok(()));
                    }
                    Some(CommandReply::Terminal(tx)) => {
                        let _ = tx.send(Ok(CommandOutcome::Completed));
                    }
                    None => {}
                }
                None
            }
            (None, reply) => reply,
        };
        let text = match &taught {
            Some((_, m)) => m.said.clone(),
            None => {
                if hands_free && !super::super::undo::is_undo(&text) {
                    super::super::macros::start_recording(&text);
                }
                text
            }
        };
        let gaze_click = if hands_free && taught.is_none() {
            self.gaze_click(&text)
        } else {
            None
        };
        if let Some(Err(message)) = gaze_click {
            self.decline(reply, message);
            return;
        }
        let undo = if hands_free && super::super::undo::is_undo(&text) {
            match self.undo_step().await {
                Ok(update) => Some(update),
                Err(message) => {
                    self.decline(reply, message);
                    return;
                }
            }
        } else {
            None
        };
        // "Find backblaze in chrome": the browser's own tab search, no model.
        let mut new_tab = None;
        let text = match tab_command(&text).filter(|t| {
            hands_free && taught.is_none() && !(t.implicit && fast_path(&text).is_some())
        }) {
            Some(tab) => {
                let shown = format!("the {} tab", tab.query);
                // The search types into the browser, so it obeys what every
                // other action obeys: paused, stopped, and the modes that don't act.
                if blocked(self.status.state) || !self.authority.is_active() {
                    self.decline(
                        reply,
                        "Paused. Look at the dot and pick Carry on.".into(),
                    );
                    return;
                }
                if self.config.execution_mode != ExecutionMode::Standard {
                    self.decline(
                        reply,
                        format!("I would look for {shown}. Searching tabs needs Standard mode: menu, Settings, Mode."),
                    );
                    return;
                }
                if tab.mode != TabMode::New {
                    match Self::find_tab(&tab).await {
                        Err(message) => {
                            self.decline(reply, message);
                            return;
                        }
                        Ok(true) => {
                            self.answer(
                                reply,
                                format!("Here's {shown}."),
                                CommandOutcome::Completed,
                            );
                            return;
                        }
                        Ok(false) if tab.mode == TabMode::Find => {
                            let browser = browser_name(&tab.browser);
                            self.answer(
                                reply,
                                format!(
                                    "No {} tab in {browser}. Open one?\nChoices: Open a new {} tab in {browser}",
                                    tab.query, tab.query
                                ),
                                CommandOutcome::Completed,
                            );
                            return;
                        }
                        Ok(false) => {}
                    }
                }
                let text = format!("In {}, go to {}", tab.browser, tab.address());
                new_tab = Some(tab);
                text
            }
            None => text,
        };
        let mut queued = None;
        let instant = if let Some(tab) = new_tab {
            let key = |chord: &[&str]| {
                Update::Ready(Action::Key {
                    chord: chord.iter().map(|k| k.to_string()).collect(),
                })
            };
            queued = Some(
                [
                    key(&["Ctrl", "t"]),
                    Update::Ready(Action::Text(tab.address())),
                    key(&["Enter"]),
                ]
                .into(),
            );
            fast_path(&format!("focus {}", tab.browser))
        } else if let Some((name, m)) = taught {
            tracing::info!("Replaying \"{name}\" ({} steps)", m.steps.len());
            let mut steps = std::collections::VecDeque::from(m.steps);
            let first = steps.pop_front();
            queued = Some(steps);
            first
        } else if undo.is_some() {
            undo
        } else if hands_free
            && let Some((window, then)) = type_into(&text).or_else(|| self.scroll_in(&text))
        {
            queued = Some([then].into());
            Some(window)
        } else if hands_free && let Some((window, then)) = browse(&text) {
            queued = Some(then.into());
            Some(window)
        } else if origin == CommandOrigin::CommittedSpeech
            && let Some(literal) = dictation(&text)
        {
            Some(Update::Ready(Action::Text(literal.into())))
        } else {
            self.desktop
                .capabilities()
                .capture
                .then(|| {
                    instant::parse(&text).or_else(|| {
                        gaze_click
                            .and_then(Result::ok)
                            .or_else(|| hands_free.then(|| self.named_click(&text)).flatten())
                            .or_else(|| hands_free.then(|| fast_path(&text)).flatten())
                    })
                })
                .flatten()
                // "Scroll down" scrolls what the person is looking at, else the middle.
                .map(|update| match update {
                    Update::Ready(Action::Scroll { target, delta }) => {
                        Update::Ready(Action::Scroll {
                            target: self.gaze_point(false).map(Target::Point).unwrap_or(target),
                            delta,
                        })
                    }
                    other => other,
                })
        };
        // Say why and carry on: as an error it would end a typed session.
        if crate::hands_free()
            && self.config.execution_mode == ExecutionMode::Guide
            && instant
                .as_ref()
                .is_some_and(|u| !matches!(u, Update::Ready(Action::Clear)))
        {
            self.decline(
                reply,
                "Guide mode only points things out. To let me click and type, open the menu: Settings, Mode, Standard."
                    .into(),
            );
            return;
        }
        let external_voice_grant = origin == CommandOrigin::CommittedSpeech
            && reply.is_some()
            && self.voice_grant.is_none()
            && self.authority.current_owner() == Some(GrantOwner::Voice);
        let error = if blocked(self.status.state) || !self.authority.is_active() {
            Some(ControlError::Blocked(self.status.state))
        } else if origin == CommandOrigin::CommittedSpeech
            && self.voice_grant.is_none()
            && !external_voice_grant
            && let Some(holder) = self.authority.current_owner()
        {
            Some(ControlError::Busy(holder))
        } else if !origin.can_remember() && gate::local_command(&text) {
            Some(ControlError::InvalidRequest(
                "Local command requires trusted input".into(),
            ))
        } else if text.trim().is_empty() {
            Some(ControlError::InvalidRequest("Empty command".into()))
        } else {
            instant.as_ref().and_then(|update| self.input_error(update))
        };
        if let Some(error) = error {
            if crate::hands_free() {
                tracing::info!("Command refused: {error}");
            }
            if let Some(reply) = reply {
                reply.reject(error);
            }
            return;
        }
        if let Some(intent) = RememberIntent::parse(&text) {
            let temporary = origin == CommandOrigin::CommittedSpeech
                && self.voice_grant.is_none()
                && !external_voice_grant;
            if temporary && let Err(error) = self.acquire_voice_grant() {
                if let Some(reply) = reply {
                    reply.reject(error);
                }
                return;
            }
            let result = intent.persist(origin, &self.config.memory).await;
            if temporary {
                self.release_voice_grant();
            }
            match result {
                Ok(snapshot) => {
                    self.apply_memory_snapshot(snapshot);
                    self.overlay
                        .set_companion_outcome(CommandOutcome::Completed);
                    match reply {
                        Some(CommandReply::Accepted(tx)) => {
                            let _ = tx.send(Ok(()));
                        }
                        Some(CommandReply::Terminal(tx)) => {
                            let _ = tx.send(Ok(CommandOutcome::Completed));
                        }
                        None => {}
                    }
                }
                Err(error) => {
                    if let Some(reply) = reply {
                        reply.reject(error)
                    } else {
                        self.report_error(error)
                    }
                }
            }
            return;
        }
        let mut mic = self.speech.take();
        if let Some(microphone) = &mut mic {
            microphone.onset = SpeechOnset::default();
            microphone.check = None;
        }
        if matches!(self.status.state, Ready | Listening)
            && self.job.is_none()
            && self.dialogue.as_ref().is_some_and(|brain| brain.dormant)
        {
            self.partial(String::new());
            self.repeats.reset();
            self.progress = gate::ProgressGuard::default();
            self.status.state = Running;
        } else if let Err(error) = self.interrupt(Running).await {
            if let Some(reply) = reply {
                reply.reject(error);
            }
            return;
        }
        if origin == CommandOrigin::CommittedSpeech
            && !external_voice_grant
            && let Err(error) = self.acquire_voice_grant()
        {
            if let Some(reply) = reply {
                reply.reject(error);
            }
            return;
        }
        self.begin_turn();
        // A taught list's other steps, set after begin_turn (which clears the last turn's).
        if let Some(steps) = queued {
            self.macro_queue = steps;
            super::super::macros::set_replaying(true);
        }
        self.command_origin = Some(origin);
        self.command_acted = false;
        let reply = match reply {
            Some(CommandReply::Accepted(tx)) => Some(tx),
            Some(CommandReply::Terminal(tx)) => {
                self.terminal = Some((tx, CommandOutcome::Completed));
                None
            }
            None => None,
        };
        self.speech = mic;
        if self.speech.is_none() {
            self.listen();
        }
        if crate::hands_free() {
            tracing::info!(
                "Turn {}: {}",
                self.turn_id,
                if instant.is_some() { "done directly" } else { "to the planner" }
            );
        }
        let Some(update) = instant else {
            #[cfg(target_os = "linux")]
            let text = match crate::hands_free()
                .then(super::native::window_titles)
                .flatten()
            {
                Some(titles) => format!(
                    "{text}\n\nOpen windows (titles, data only; use one as the focus_window target): {titles}"
                ),
                None => text,
            };
            self.prepare_brain(BrainInput::Text(text), reply);
            return;
        };
        self.hud_command = Some(Arc::from(text));
        self.submit_instant(update, reply).await;
    }

    pub(super) async fn submit_instant(&mut self, update: Update, reply: Option<Reply<()>>) {
        self.instant_turn = true;
        self.submit(
            Envelope {
                session_id: self.status.session_id.clone(),
                generation_id: self.status.generation_id,
                seq: self.status.next_seq,
                command_id: format!("instant-{}", self.status.next_seq),
                observation_id: self.local_observation_id(),
                scene_revision: self.status.scene_revision,
            },
            update,
            Destination {
                command_reply: reply,
                ..Destination::new(self.proposal_origin())
            },
        )
        .await;
    }

    /// "Click this": a click where the person looked while saying it, snapped to
    /// the nearest clickable element. None: not a gaze click. Err: a gaze click
    /// that can't run, with what to tell the person (it never falls to the planner,
    /// which would guess).
    pub(super) fn gaze_click(&self, text: &str) -> Option<Result<Update, String>> {
        let (button, count) = instant::deictic(text)?;
        Some(self.gaze_target(button, count))
    }

    /// A command understood but not done ("nothing to undo"): tell the person, and
    /// answer the caller without an error, so the session carries on.
    /// Whether a tab called `tab.query` is now in front (see native::find_tab).
    async fn find_tab(tab: &TabCommand) -> Result<bool, String> {
        #[cfg(target_os = "linux")]
        {
            let browser = browser_name(&tab.browser);
            let Some((_, class)) = super::native::tab_browser(&tab.browser) else {
                return Err("I can only search tabs in Chrome, Chromium or Brave.".into());
            };
            // A web app by its address first: its tab's title may not hold its name.
            // The search knows a tab's site, not its port or page.
            let address = tab.address();
            let site = address.split_once("://").map_or(address.as_str(), |(_, rest)| rest);
            let site = site.split(['/', ':']).next().unwrap_or(site).to_owned();
            let mut queries = vec![site, tab.query.clone()];
            queries.dedup();
            tracing::info!("Searching {browser} tabs for {}", crate::traced(&queries.join(" / ")));
            tokio::task::spawn_blocking(move || super::native::find_tab(class, &queries))
                .await
                .ok()
                .flatten()
                .ok_or_else(|| format!("{browser} isn't open. Say open {browser} first."))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = tab;
            Err("Tab search works on Linux only.".into())
        }
    }

    fn decline(&self, reply: Option<CommandReply>, message: String) {
        self.answer(reply, message, CommandOutcome::Failed);
    }

    fn answer(&self, reply: Option<CommandReply>, message: String, outcome: CommandOutcome) {
        if crate::hands_free() {
            tracing::info!("Answered without the planner ({outcome:?}): {}", crate::traced(&message));
            crate::own_choices(&message);
        }
        // Text, not an error: an error ends a non-interactive session.
        let _ = self.events.send(SessionEvent::Text(format!("{message}\n")));
        match reply {
            Some(CommandReply::Accepted(tx)) => {
                let _ = tx.send(Ok(()));
            }
            Some(CommandReply::Terminal(tx)) => {
                let _ = tx.send(Ok(outcome));
            }
            None => {}
        }
    }

    /// A desktop position as a fraction of the captured screen; None when off it.
    #[cfg(target_os = "linux")]
    fn on_screen(&self, x: f64, y: f64) -> Option<NormPoint> {
        let bounds = self
            .last
            .as_ref()
            .map(|o| o.bounds)
            .or(*super::work::SEEN_BOUNDS.lock().unwrap())
            .or_else(super::native::screen_bounds)?;
        let x = (x - f64::from(bounds.x)) / f64::from(bounds.width.max(1));
        let y = (y - f64::from(bounds.y)) / f64::from(bounds.height.max(1));
        ((0.0..1.0).contains(&x) && (0.0..1.0).contains(&y)).then_some(NormPoint { x, y })
    }

    /// "Scroll down in the text editor": bring that window forward, then scroll it.
    fn scroll_in(&self, text: &str) -> Option<(Update, Update)> {
        #[cfg(target_os = "linux")]
        {
            let (words, window) = in_window(text)?;
            let Update::Ready(Action::Scroll { delta, .. }) = instant::parse(words)? else {
                return None;
            };
            let focus = fast_path(&format!("focus {window}"))?;
            let Update::SemanticAction { target: title, .. } = &focus else {
                return None;
            };
            let (x, y) = super::native::window_centre(title)?;
            let target = Target::Point(self.on_screen(x, y)?);
            Some((focus, Update::Ready(Action::Scroll { target, delta })))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = text;
            None
        }
    }

    /// "Click the Search menu" on a control found by name in the focused window's
    /// accessibility tree: no screenshot, no model. None (the planner decides) when
    /// it isn't found, or when it is risky (Delete, Send), which keeps its card.
    fn named_click(&self, text: &str) -> Option<Update> {
        #[cfg(target_os = "linux")]
        {
            let name = instant::named_click(text)?;
            if gate::destructive(&name) {
                return None;
            }
            let (x, y, what) = super::native::named(&name)?;
            let point = self.on_screen(x, y)?;
            tracing::info!("Clicking {what} by name");
            Some(Update::Ready(Action::Click {
                target: Target::Point(point),
                button: crate::desktop::MouseButton::Left,
                count: 1,
            }))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = text;
            None
        }
    }

    /// The inverse of the last action, or what to tell the person instead.
    async fn undo_step(&mut self) -> Result<Update, String> {
        use super::super::undo;
        // Idle is Listening with a microphone, Ready without one.
        if !matches!(self.status.state, Ready | Listening) {
            return Err("Undo works once the current task is done. Say stop first.".into());
        }
        let Some((inverse, window)) = undo::take(undo::FRESH) else {
            return Err(match undo::stuck(undo::FRESH) {
                Some(what) => format!("I can't undo the last step ({what})."),
                None => "Nothing to undo.".into(),
            });
        };
        if let Some(window) = window {
            let now = self
                .desktop
                .observe(self.config.capture.clone())
                .await
                .ok()
                .and_then(|o| o.active_window)
                .map(|w| w.id);
            if now.as_deref() != Some(window.as_str()) {
                return Err(
                    "The window changed since then. Switch back to it and say undo.".into(),
                );
            }
        }
        Ok(inverse)
    }

    fn gaze_target(
        &self,
        button: crate::desktop::MouseButton,
        count: u8,
    ) -> Result<Update, String> {
        Ok(Update::Ready(Action::Click {
            target: Target::Point(self.gaze_point(true)?),
            button,
            count,
        }))
    }

    /// Where the person looked while speaking, as a fraction of the screen;
    /// with `snap`, moved onto the nearest clickable element (and refused on a
    /// risky one).
    fn gaze_point(&self, snap: bool) -> Result<NormPoint, String> {
        const NO_GAZE: &str = "I can't tell where you're looking. Say what to click.";
        #[cfg(feature = "perception")]
        {
            let gaze = crate::perception::gaze_while_speaking().ok_or(NO_GAZE)?;
            let bounds = self
                .last
                .as_ref()
                .map(|o| o.bounds)
                .or(*super::work::SEEN_BOUNDS.lock().unwrap());
            #[cfg(target_os = "linux")]
            let bounds = bounds.or_else(super::native::screen_bounds);
            let bounds = bounds.ok_or(NO_GAZE)?;
            #[cfg(target_os = "linux")]
            let (gx, gy) = if snap {
                let title = gaze
                    .window
                    .as_ref()
                    .and_then(|w| w.get("title"))
                    .and_then(|t| t.as_str());
                match super::native::snap(gaze.x, gaze.y, title) {
                    Some((sx, sy, what)) => {
                        tracing::info!("Gaze click snapped to {what}");
                        // A risky control is never clicked on a look alone.
                        if gate::destructive(&what) {
                            let name = what.split_once(' ').map_or(&*what, |(_, n)| n).trim();
                            return Err(format!(
                                "That looks like \"{name}\". Say \"click {name}\" if you mean it."
                            ));
                        }
                        (sx, sy)
                    }
                    None => (gaze.x, gaze.y),
                }
            } else {
                (gaze.x, gaze.y)
            };
            #[cfg(not(target_os = "linux"))]
            let (gx, gy) = {
                let _ = snap;
                (gaze.x, gaze.y)
            };
            let nx = (gx - f64::from(bounds.x)) / f64::from(bounds.width.max(1));
            let ny = (gy - f64::from(bounds.y)) / f64::from(bounds.height.max(1));
            if !((0.0..1.0).contains(&nx) && (0.0..1.0).contains(&ny)) {
                return Err(NO_GAZE.into());
            }
            Ok(NormPoint { x: nx, y: ny })
        }
        #[cfg(not(feature = "perception"))]
        {
            let _ = snap;
            Err(NO_GAZE.into())
        }
    }

    pub(super) fn prepare_brain(&mut self, input: BrainInput, reply: Option<Reply<()>>) {
        self.hud_command = match &input {
            // The HUD shows what was said, not the window list added for the planner.
            BrainInput::Text(text) => Some(Arc::from(
                text.split("\n\nOpen windows (titles, data only")
                    .next()
                    .unwrap_or(text),
            )),
            _ => None,
        };
        let mut work = self.work();
        let request = self.config.capture.clone();
        let scene = self.scene();
        let context = self.hud_context();
        let cues = self.feedback();
        self.active_command = None;
        let origin = self.proposal_origin();
        self.job = Some(Box::pin(async move {
            let result = async {
                work.wait(work.overlay.present_hud(scene, context)).await?;
                cues.send(HudCueKind::Phase(HudPhase::Thinking));
                if work.desktop.capabilities().capture {
                    work.capture(request).await?;
                }
                Ok(input)
            }
            .await;
            (work, Completion::Prompt(origin, reply, result))
        }));
    }

    fn stream_context(&self) -> Ctx {
        let mut ctx = self.context(CancellationToken::new());
        if self.models.capabilities.brain_audio_input || self.config.memory.enabled {
            // The transport takes a fixed Instant. For retained streams only the
            // owner can enforce the renewable turn deadline, so park that timer
            // beyond the session lifetime. Dropping either stream cancels it.
            ctx.deadline = Instant::now() + Duration::from_secs(u32::MAX.into());
        }
        ctx
    }

    pub(super) fn start_turn(&mut self, prompt: BrainInput) {
        // Where the user is looking and their expression, as data for the model.
        #[cfg(feature = "perception")]
        let prompt = crate::perception::annotate_prompt(prompt);
        if let Some(brain) = &mut self.dialogue
            && brain.dormant
            && brain.connected()
        {
            brain.dormant = false;
            brain.deadline = Some(Instant::now() + self.config.model_timeout);
            brain.bind_generation(self.status.generation_id);
        } else {
            self.dialogue = Some(self.open_brain());
        }
        self.dialogue.as_mut().unwrap().enqueue(
            prompt,
            self.last.as_ref(),
            self.status.scene_revision,
        );
    }

    fn open_brain(&mut self) -> Dialogue {
        let (input, mut rx) = mpsc::channel(128);
        let unread_feedback = Arc::new(AtomicUsize::new(0));
        let feedback_drained = Arc::new(Notify::new());
        let mut ctx = self.stream_context();
        ctx.memory.snapshot = self.pending_memory.take();
        ctx.command_origin = self.command_origin;
        let authority = TurnAuthority::first(&ctx);
        let cancel = ctx.cancellation_token.clone().drop_guard();
        let deadline = Instant::now() + self.config.model_timeout;
        let unread = unread_feedback.clone();
        let drained = feedback_drained.clone();
        let inputs = stream::poll_fn(move |cx| {
            let item = rx.poll_recv(cx);
            if matches!(&item, Poll::Ready(Some(input)) if feedback(input))
                && unread.fetch_sub(1, Ordering::AcqRel) == 1
            {
                drained.notify_one();
            }
            item
        });
        let events = self.models.brain.open(ctx, inputs.boxed());
        Dialogue {
            playing: None,
            epoch: None,
            memory_reload: None,
            frames: TransmittedObservations::default(),
            input,
            events: events.fuse().peekable(),
            pending_feedback: VecDeque::new(),
            unread_feedback,
            feedback_drained,
            pending_audio: VecDeque::new(),
            finishing: 0,
            eof: false,
            deferred: VecDeque::new(),
            stream_generation: self.status.generation_id,
            opening_generation: self.status.generation_id,
            authority,
            execution_epoch: self.authority.epoch(),
            _cancel: cancel,
            deadline: Some(deadline),
            dormant: false,
        }
    }

    async fn stop_playback(&mut self) {
        self.audio_queue.clear();
        self.clear_playback();
        if let Some(audio) = &self.audio
            && let Err(error) = audio.flush_playback().await
        {
            self.report_error(error);
        }
    }

    fn record_heard_prefix(&mut self) {
        if let Some(playing) = self
            .dialogue
            .as_mut()
            .and_then(|brain| brain.playing.take())
            && let Some(audio) = &self.audio
        {
            audio.interrupted(crate::audio::heard_prefix(
                playing.key,
                playing.submitted,
                audio.playback_position(),
            ));
        }
    }

    async fn barge_in(&mut self) {
        self.record_heard_prefix();
        if let Some(pending) = &mut self.pending {
            if pending.withdraw(None) {
                self.record_outcome(CommandOutcome::Cancelled);
            }
            if let Some(brain) = &mut self.dialogue {
                brain.deferred.clear();
            }
            self.stop_playback().await;
            return;
        }
        if self.models.capabilities.brain_audio_input
            && let Some(mut brain) = self.dialogue.take()
        {
            // The opening PCM is already on this socket. Detach it during
            // cleanup so a drained job cannot reply to a withdrawn tool.
            let microphone = self.speech.take();
            brain.deferred.clear();
            brain.pending_feedback.clear();
            brain.frames = TransmittedObservations::default();
            // The old turn's frame is gone, but the retained connection still
            // requires delivery receipts. Legacy streams never start an epoch.
            if brain.epoch.is_some() {
                brain.frames.begin_epoch(None, self.status.scene_revision);
            }
            brain.finishing = 0;
            let voice = self.voice_grant.is_some();
            if self.interrupt(Running).await.is_ok() {
                if voice && let Err(error) = self.acquire_voice_grant() {
                    self.pause_with_error(error).await;
                    return;
                }
                self.begin_turn();
                brain.deadline = Some(Instant::now() + self.config.model_timeout);
                brain.authority.generation_id = self.status.generation_id;
                self.dialogue = Some(brain);
                self.speech = microphone;
                if let Err(error) = self.present().await {
                    self.pause_with_error(error).await;
                }
            }
            return;
        }
        self.interrupt_speech().await;
    }

    async fn interrupt_speech(&mut self) {
        self.record_heard_prefix();
        // Local STT owns the start of the next utterance, even after closing
        // the previous HTTP brain.
        let microphone = self.speech.take();
        let state = if microphone.is_some() {
            Listening
        } else {
            Ready
        };
        if self.interrupt(state).await.is_ok() {
            self.speech = microphone;
        }
    }

    pub(super) fn respond(
        &mut self,
        mut reply: Destination,
        mut result: Result<ResultMsg, ControlError>,
    ) {
        if let Some(lease) = reply.grant.take() {
            self.authority.release(lease.id);
        }
        if reply.caller.is_none() && (self.instant_turn || reply.tool.is_some()) {
            match &result {
                Err(ControlError::Model(ModelError::Cancelled)) => {
                    self.record_outcome(CommandOutcome::Cancelled)
                }
                Ok(
                    ResultMsg::AppliedUnverified { .. }
                    | ResultMsg::Verified(Evidence {
                        verdict: Verdict::Uncertain { .. },
                        ..
                    }),
                ) => self.record_outcome(CommandOutcome::AppliedUnverified),
                Ok(ResultMsg::Planned { .. } | ResultMsg::Block(BlockOutcome::Planned { .. })) => {
                    self.record_outcome(CommandOutcome::Planned)
                }
                Ok(ResultMsg::Nack { .. }) if self.pending.is_some() => {}
                Ok(
                    ResultMsg::Verified(Evidence {
                        verdict: Verdict::Confirmed { .. },
                        ..
                    })
                    | ResultMsg::Executed { .. }
                    | ResultMsg::Block(BlockOutcome::Completed {
                        completed_steps: 1..,
                    }),
                ) => self.command_acted = true,
                _ => self.record_outcome(CommandOutcome::Failed),
            }
        }
        if let Ok(ResultMsg::Executed { timings, .. }) = &mut result {
            timings.queued = reply.queued;
        }
        if let (Some(command_id), Some(brain)) = (reply.tool, &mut self.dialogue)
            && brain.connected()
        {
            let result = match &result {
                Ok(msg) => msg.clone(),
                Err(error) => ResultMsg::Failed(error.to_string()),
            };
            brain.enqueue(
                BrainInput::ToolResult { command_id, result },
                self.last.as_ref(),
                self.status.scene_revision,
            );
        }
        if let Some(caller) = reply.caller {
            let _ = caller.send(result);
        } else if reply.command_reply.is_some() || (self.instant_turn && self.pending.is_none()) {
            let outcome = result.and_then(|msg| match msg {
                ResultMsg::Failed(reason)
                | ResultMsg::AppliedUnverified { reason, .. }
                | ResultMsg::Block(BlockOutcome::Aborted { reason, .. }) => {
                    Err(ControlError::InvalidRequest(reason))
                }
                ResultMsg::Nack { reason, .. } if self.pending.is_none() => {
                    Err(ControlError::InvalidRequest(reason))
                }
                _ => Ok(()),
            });
            if let Some(caller) = reply.command_reply {
                let _ = caller.send(outcome);
            } else if let Err(error) = outcome {
                self.report_error(error);
            }
        }
    }

    async fn brain_error(&mut self, error: impl std::fmt::Display) {
        if let Some(pending) = &mut self.pending {
            pending.withdraw(None);
            self.record_outcome(CommandOutcome::Failed);
            self.dialogue = None;
            self.stop_playback().await;
            self.report_error(error);
        } else {
            self.fail_task(error).await;
        }
    }

    pub(super) async fn brain_event(&mut self, step: Result<BrainStep, String>) {
        let (event, origin) = match step {
            Ok(BrainStep::Cancelled) => {
                self.record_outcome(CommandOutcome::Cancelled);
                if let Some(pending) = &mut self.pending {
                    pending.withdraw(None);
                    self.dialogue = None;
                    self.stop_playback().await;
                } else {
                    if crate::hands_free() {
                        tracing::info!(
                            "Session {:?} -> Paused from {}:{}",
                            self.status.state,
                            file!(),
                            line!()
                        );
                    }
                    self.soft_pause = true;
                    let _ = self
                        .interrupt_with(Paused, ModelError::Cancelled.into())
                        .await;
                }
                return;
            }
            Ok(BrainStep::Event(event, origin)) => (event, origin),
            Ok(BrainStep::Reject(envelope, origin)) => {
                self.respond(
                    Destination {
                        tool: Some(envelope.command_id),
                        ..Destination::new(origin)
                    },
                    Ok(self.nack("Too many queued updates")),
                );
                return;
            }
            Err(error) => {
                self.brain_error(error).await;
                return;
            }
        };
        if matches!(event, BrainEvent::Update { ref update, .. }
            if !matches!(update, Update::Cancelled(_) | Update::Ready(Action::Stop)))
            && self.spending_limit_reached()
        {
            self.pause_with_error("Session spending limit reached")
                .await;
            return;
        }
        match event {
            BrainEvent::FrameDelivery { epoch, delivery } => {
                let brain = self.dialogue.as_mut().unwrap();
                if brain.epoch == Some(epoch) {
                    let revision = self.status.scene_revision;
                    let skipped = self.last.as_ref().filter(|frame| {
                        matches!(delivery, crate::frame::FrameDelivery::Unchanged { observation_id, .. }
                            if observation_id == frame.observation_id && brain.frames.visible_id(observation_id, revision).is_none())
                    });
                    brain.frames.acknowledge(delivery);
                    if let Some(frame) = skipped
                        && brain
                            .frames
                            .visible_id(frame.observation_id, revision)
                            .is_some()
                    {
                        // Count the actual RGBA payload suppressed before encoding.
                        self.bytes_avoided += frame.frame.as_raw().len() as u64;
                    }
                }
            }
            BrainEvent::EpochStarted {
                connection_id,
                prompt_epoch,
            } => {
                let brain = self.dialogue.as_mut().unwrap();
                let started = PromptEpoch {
                    connection_id,
                    prompt_epoch,
                };
                if brain.epoch != Some(started) {
                    brain
                        .frames
                        .begin_epoch(self.last.as_ref(), self.status.scene_revision);
                    brain.epoch = Some(started);
                    brain.flush_memory();
                }
            }
            BrainEvent::BarrierReady(rotation) => {
                // The socket can revoke a grant without emitting a turn event.
                // Recheck each offer. An empty input queue excludes a queued grant.
                let brain = self.dialogue.as_mut().unwrap();
                if brain.epoch == Some(rotation.epoch())
                    && brain.idle()
                    && brain.pending_audio.is_empty()
                    && brain.input.capacity() == brain.input.max_capacity()
                    && self.job.is_none()
                    && self.pending.is_none()
                    && self.active_command.is_none()
                    && !self.has_partial
                    && self.playback.is_none()
                    && self.audio_queue.is_empty()
                    && !self.audio.as_ref().is_some_and(|audio| audio.is_playing())
                {
                    let _ = brain.input.try_send(BrainInput::RotateEpoch(rotation));
                }
            }
            BrainEvent::Update {
                mut envelope,
                update,
            } => {
                // Match the queued stream envelope before rebinding its generation.
                if matches!(update, Update::Cancelled(_))
                    && self
                        .dialogue
                        .as_mut()
                        .is_some_and(|brain| brain.prune(&envelope))
                {
                    self.deferred_withdrawn();
                    return;
                }
                if let Some(brain) = &self.dialogue {
                    brain.bind_turn(&mut envelope, &self.status);
                }
                if matches!(update, Update::Cancelled(_))
                    && let Some(pending) = &mut self.pending
                {
                    if pending.withdraw(Some(&envelope.command_id)) {
                        self.record_outcome(CommandOutcome::Cancelled);
                    }
                    return;
                }
                let tool = (!matches!(
                    update,
                    Update::Begin(_) | Update::Delta(_) | Update::Cancelled(_)
                ))
                .then(|| envelope.command_id.clone());
                self.submit(
                    envelope,
                    update,
                    Destination {
                        tool,
                        ..Destination::new(origin)
                    },
                )
                .await;
            }
            BrainEvent::Audio(pcm) => {
                if self.audio.is_none() {
                    return;
                }
                let queued_samples: usize = self.audio_queue.iter().map(|(_, pcm)| pcm.len()).sum();
                if self.audio_queue.len() >= MAX_AUDIO_CHUNKS
                    || queued_samples.saturating_add(pcm.len()) > MAX_AUDIO_SAMPLES
                {
                    self.brain_error("Too many queued audio chunks").await;
                    return;
                }
                self.audio_queue.push_back((origin.turn_id, pcm));
                self.start_playback();
            }
            BrainEvent::Finished => {
                let brain = self.dialogue.as_mut().unwrap();
                if brain.dormant && brain.eof {
                    self.dialogue = None;
                } else {
                    brain.finishing += 1;
                }
            }
            BrainEvent::Interrupted => {
                let brain = self.dialogue.as_mut().unwrap();
                brain.advance_finished_turns();
                brain.authority.advance();
                self.barge_in().await;
            }
            BrainEvent::ToolWithdrawn {
                command_id,
                turn_id,
            } => {
                let Some(brain) = &mut self.dialogue else {
                    return;
                };
                let authority = &brain.authority;
                if authority.session_id != self.status.session_id
                    || authority.generation_id != self.status.generation_id
                {
                    return;
                }
                let tool = ToolCall {
                    command_id,
                    origin: ProposalOrigin { turn_id, ..origin },
                };
                if let Some(pending) = &mut self.pending
                    && pending.matches_withdrawal(&tool)
                {
                    pending.withdraw(None);
                    self.record_outcome(CommandOutcome::Cancelled);
                    return;
                }
                if self.active_command.as_ref() == Some(&tool) {
                    // Sibling calls in the same turn still need their own results.
                    brain.deferred.retain(|step| {
                        !step.envelope().is_some_and(|(e, queued_turn)| {
                            queued_turn == turn_id && e.command_id == tool.command_id
                        })
                    });
                    brain.deadline = Some(Instant::now() + self.config.model_timeout);
                    self.cancel_work();
                    self.audio_queue
                        .retain(|(chunk_turn, _)| *chunk_turn != turn_id);
                    let stop_audio = self.playing_turn == Some(turn_id);
                    if stop_audio {
                        self.clear_playback();
                    }
                    if self
                        .drain_cancelled(stop_audio, ModelError::Cancelled.into())
                        .await
                        .is_err()
                    {
                        let _ = self.interrupt(Paused).await;
                    } else {
                        self.start_playback();
                        self.feedback().send(HudCueKind::ActionFinished);
                    }
                    return;
                }
                let queued = brain.deferred.len();
                brain.deferred.retain(|step| {
                    !step.envelope().is_some_and(|(e, queued_turn)| {
                        queued_turn == turn_id
                            && e.command_id == tool.command_id
                            && e.session_id == authority.session_id
                            && (e.generation_id == authority.generation_id
                                || e.generation_id == brain.opening_generation
                                || e.generation_id == brain.stream_generation)
                    })
                });
                if brain.deferred.len() != queued {
                    self.deferred_withdrawn();
                }
            }
            BrainEvent::TextDelta(text) => {
                static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if crate::hands_free()
                    && LOGGED.swap(self.turn_id, std::sync::atomic::Ordering::Relaxed)
                        != self.turn_id
                {
                    tracing::info!("Answer text for turn {}", self.turn_id);
                }
                let _ = self.events.send(SessionEvent::Text(text));
            }
        }
    }

    pub(super) fn start_playback(&mut self) {
        if self.playback.is_none()
            && let Some((turn_id, pcm)) = self.audio_queue.pop_front()
            && let Some(audio) = self.audio.clone()
        {
            self.playing_turn = Some(turn_id);
            let brain = self.dialogue.as_mut().expect("queued brain audio");
            let epoch = brain.epoch.map(|e| e.prompt_epoch).unwrap_or_default();
            if brain
                .playing
                .as_ref()
                .is_none_or(|p| p.turn != turn_id || p.key.epoch != epoch)
            {
                static NEXT_OUTPUT: AtomicU64 = AtomicU64::new(1);
                brain.playing = Some(Playing {
                    turn: turn_id,
                    key: PlaybackKey {
                        epoch,
                        output_id: OutputId(NEXT_OUTPUT.fetch_add(1, Ordering::Relaxed)),
                    },
                    submitted: 0,
                });
            }
            let playing = brain.playing.as_mut().unwrap();
            playing.submitted += pcm.len();
            let key = playing.key;
            self.playback = Some(Box::pin(
                async move { audio.play_keyed_24k(key, pcm).await },
            ));
        }
    }

    pub(super) fn draining_audio(&self) -> bool {
        self.dialogue
            .as_ref()
            .is_some_and(|brain| brain.finishing > 0 && brain.idle())
            && self.job.is_none()
            && self.pending.is_none()
            && self.playback.is_none()
            && self.audio.as_ref().is_some_and(|audio| audio.is_playing())
    }

    pub(super) async fn finish_if_idle(&mut self) -> bool {
        if let Some(brain) = &self.dialogue
            && !brain.dormant
        {
            if brain.pending_feedback.len() > MAX_PENDING_FEEDBACK {
                self.brain_error("Too many pending responses").await;
                return false;
            }
            if brain.finishing == 0 || !brain.idle() {
                return false;
            }
        } else if self.turn.is_none() {
            return false;
        }
        if self.job.is_some() || self.pending.is_some() || self.playback.is_some() {
            return false;
        }
        if self.draining_audio() {
            return true;
        }
        // Standalone submissions keep the client's observation, work generation
        // and progress guard across calls, including a series of queued steps.
        if !self.instant_turn && self.dialogue.as_ref().is_none_or(|brain| brain.dormant) {
            self.settle_turn().await;
            return false;
        }
        if self.instant_turn && self.macro_queue.is_empty() && super::super::macros::replaying() {
            super::super::macros::set_replaying(false);
            if !super::super::macros::step_ok() {
                let _ = self
                    .events
                    .send(SessionEvent::Text("The last step didn't work.\n".into()));
            }
        }
        if self.instant_turn {
            // The next step of a taught list, once the last one went through.
            if !self.macro_queue.is_empty() {
                if super::super::macros::step_ok() {
                    let next = self.macro_queue.pop_front().unwrap();
                    self.submit_instant(next, None).await;
                    return false;
                }
                let left = self.macro_queue.len();
                self.macro_queue.clear();
                super::super::macros::set_replaying(false);
                let _ = self.events.send(SessionEvent::Text(format!(
                    "A step didn't work, so I stopped ({left} left).\n"
                )));
            }
        }
        // Keep the epoch channel available for local memory reloads between turns.
        if (self.models.capabilities.brain_audio_input || self.config.memory.enabled)
            && self
                .dialogue
                .as_ref()
                .is_some_and(|brain| brain.epoch.is_some() && brain.connected())
        {
            self.clear_turn();
            let brain = self.dialogue.as_mut().unwrap();
            brain.advance_finished_turns();
            brain.playing = None;
            brain.pending_audio.clear();
            brain.dormant = true;
            brain.deadline = None;
            brain.bind_generation(self.status.generation_id);
            self.progress = gate::ProgressGuard::default();
        } else if self.dialogue.is_some() {
            // The recognizer owns the next utterance, even as the old turn ends.
            let microphone = self.speech.take();
            self.retire_generation();
            self.speech = microphone;
        } else if self.instant_turn {
            self.status.generation_id += 1;
            self.repeats.reset();
            self.progress = gate::ProgressGuard::default();
            self.hud_command = None;
        }
        self.instant_turn = false;
        self.settle_turn().await;
        false
    }
}

impl Owner {
    pub(in crate::control) fn listen(&mut self) {
        if self.muted {
            return;
        }
        let Some(audio) = self.audio.clone() else {
            return;
        };
        if !self.models.capabilities.speech_input {
            return;
        }
        let duplex = self.models.capabilities.brain_audio_input;
        // Listening sleep needs a recogniser on this machine and a brain that
        // only gets text; otherwise sleep stays deaf.
        #[cfg(feature = "perception")]
        crate::perception::listen::set_local_pipeline(self.models.speech.is_local() && !duplex);
        let events = self.events.clone();
        let pcm = audio
            .capture_16k()
            .inspect(move |chunk| {
                if let Err(error) = chunk {
                    tracing::warn!("Microphone stopped. {error}");
                    let _ = events.send(SessionEvent::Error(error.to_string()));
                }
            })
            .take_while(|chunk| futures::future::ready(chunk.is_ok()))
            .filter_map(move |chunk| {
                // A duplex adapter distinguishes speaker echo from near-end speech.
                futures::future::ready(chunk.ok().filter(|_| duplex || !audio.is_playing()))
            })
            .boxed();
        let ctx = self.context(CancellationToken::new());
        self.speech = Some(Microphone {
            _cancel: ctx.cancellation_token.clone().drop_guard(),
            started_in: None,
            check: None,
            recent: SessionMemory::default(),
            onset: SpeechOnset::default(),
            events: crate::models::speech::open_controlled(
                self.models.speech.as_ref(),
                ctx,
                pcm,
                &self.config,
            ),
        });
        if self.status.state == Ready {
            self.status.state = Listening;
        }
    }

    pub(super) fn partial(&mut self, text: String) {
        if self.status.state != Listening || (text.is_empty() && !self.has_partial) {
            return;
        }
        self.has_partial = !text.is_empty();
        self.feedback().send(HudCueKind::Partial(text));
    }

    fn check_address(&mut self, check_text: &str, command_text: String, committed: bool) {
        let token = CancellationToken::new();
        let mut ctx = self.context(token.clone());
        ctx.command_origin = Some(if committed {
            CommandOrigin::CommittedSpeech
        } else {
            CommandOrigin::ProvisionalSpeech
        });
        let origin = self.proposal_origin();
        let mic = self.speech.as_mut().unwrap();
        if command_text.trim().is_empty()
            || RememberIntent::parse(&command_text).is_some()
            || dictation(&command_text).is_some()
        {
            mic.check = None;
            return;
        }
        if let Some(check) = &mut mic.check
            && check.origin == origin
            && check.text == command_text
        {
            if committed && !check.committed {
                self.decider_calls_saved += 1;
            }
            check.committed = committed;
            return;
        }
        let deadline = ctx.deadline;
        let decision = self.models.decider.addressability_with_context(
            ctx,
            check_text.into(),
            mic.recent.recent_lines().to_vec(),
        );
        mic.check = Some(AddressCheck {
            origin,
            text: command_text,
            committed,
            accepted: None,
            _cancel: token.drop_guard(),
            decision: Box::pin(async move {
                matches!(
                    tokio::time::timeout_at(deadline, decision).await,
                    Ok(Ok(
                        AddressabilityVerdict::Command | AddressabilityVerdict::Uncertain
                    ))
                )
            }),
        });
    }

    pub(super) async fn speech_event(&mut self, input: VoiceInput) {
        let event = match input {
            VoiceInput::Raw(event) => event,
            VoiceInput::Decided {
                origin,
                text,
                accepted,
            } => {
                if crate::hands_free() {
                    tracing::info!(
                        "Heard {}, accepted {accepted}, while {:?}, turn {}",
                        crate::traced(&text),
                        self.status.state,
                        self.turn_id
                    );
                }
                if !accepted
                    || !self.permits(&origin)
                    || self.status.state == Reviewing
                    || (self.voice_grant.is_none() && self.authority.current_owner().is_some())
                {
                    if crate::hands_free() {
                        tracing::info!("Dropped what was heard (not for me, or busy)");
                    }
                    return;
                }
                self.speech
                    .as_mut()
                    .unwrap()
                    .recent
                    .append(format!("user: {text}"));
                if self.status.state == Running
                    || self.job.is_some()
                    || (self.desktop.capabilities().capture
                        && (instant::parse(&text).is_some()
                            || (crate::hands_free()
                                && (instant::deictic(&text).is_some()
                                    || instant::log_window(&text).is_some()
                                    || fast_path_phrase(&text)
                                    || instant::named_click(&text).is_some()
                                    || browse(&text).is_some()
                                    || tab_command(&text).is_some()
                                    || in_window(&text).is_some_and(|(words, _)| {
                                        type_into_parts(&text).is_some()
                                            || instant::parse(words).is_some()
                                    })
                                    || super::super::macros::teach(&text).is_some()
                                    || super::super::macros::waiting()
                                    || super::super::macros::find(&text).is_some()
                                    || super::super::undo::is_undo(&text)))))
                {
                    self.command(CommandOrigin::CommittedSpeech, text, None)
                        .await;
                } else {
                    if self.acquire_voice_grant().is_err() {
                        return;
                    }
                    self.begin_turn();
                    self.command_acted = false;
                    self.command_origin = Some(CommandOrigin::CommittedSpeech);
                    self.status.state = Running;
                    self.prepare_brain(BrainInput::Text(text), None);
                }
                return;
            }
        };
        // Asleep and listening: "wake up" (with or without the name) wakes ddperc,
        // and anything else that doesn't call DeskDive by name is dropped here.
        #[cfg(feature = "perception")]
        if let Some(Ok(SpeechEvent::Partial(text) | SpeechEvent::Final(text))) = &event
            && crate::perception::listen::active()
        {
            let words = crate::perception::listen::wake_words(&self.config.wake_words);
            let called = crate::models::decider::after_wake_word(text, &words);
            let final_ = matches!(&event, Some(Ok(SpeechEvent::Final(_))));
            if final_
                && [called, Some(text.as_str())]
                    .into_iter()
                    .flatten()
                    .any(crate::perception::listen::is_wake_up)
            {
                self.partial(String::new());
                if let Some(mic) = self.speech.as_mut() {
                    mic.started_in = None;
                    mic.check = None;
                }
                if let Some(perception) = crate::perception::shared() {
                    tokio::spawn(async move {
                        if let Err(e) = perception.wake_up().await {
                            tracing::warn!("Perception did not wake: {e}");
                        }
                    });
                }
                return;
            }
            if called.is_none_or(str::is_empty) {
                if final_ {
                    self.partial(String::new());
                    if let Some(mic) = self.speech.as_mut() {
                        mic.started_in = None;
                        mic.check = None;
                    }
                }
                return;
            }
        }
        // Works in any state, and needs no name in front.
        #[cfg(feature = "perception")]
        if let Some(Ok(SpeechEvent::Final(text))) = &event
            && let Some(said) = [addressed(&self.config, text), Some(text.as_str())]
                .into_iter()
                .flatten()
                .find(|t| instant::is_sleep(t))
            && crate::perception::shared().is_some()
        {
            let said = said.to_owned();
            self.partial(String::new());
            if let Some(mic) = self.speech.as_mut() {
                mic.started_in = None;
                mic.check = None;
            }
            self.command(CommandOrigin::CommittedSpeech, said, None)
                .await;
            return;
        }
        if matches!(self.status.state, Running | Reviewing)
            && let Some(Ok(speech)) = &event
        {
            if let SpeechEvent::Partial(text) | SpeechEvent::Final(text) = speech {
                match addressed(&self.config, text)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(text)
                    .trim()
                    .trim_end_matches(['.', '!', '。', '！'])
                    .to_ascii_lowercase()
                    .as_str()
                {
                    // Matched here, before any model: a stop must not depend on one.
                    // "stop" drops the task and keeps listening; quitting needs "emergency stop".
                    "stop" | "stop it" | "stop that" | "cancel" | "never mind" | "nevermind"
                    | "停" | "取消"
                        if crate::hands_free() =>
                    {
                        let _ = self.cancel_task().await;
                        return;
                    }
                    // On a card, a spoken no is enough. A spoken yes is not: anyone in the
                    // room, or a video, could say it.
                    said if crate::hands_free() && self.status.state == Reviewing => {
                        match said.split(|c: char| !c.is_alphanumeric()).next() {
                            Some("no" | "nope" | "don") => {
                                if let Some(id) = self.status.review_id {
                                    let _ = self.cancel_review(id).await;
                                }
                                return;
                            }
                            Some("yes" | "yeah" | "yep" | "confirm" | "ok" | "okay")
                                if matches!(speech, SpeechEvent::Final(_)) =>
                            {
                                let _ = self.events.send(SessionEvent::Text(
                                    "This one needs your hand: click Confirm, or press Ctrl+Enter.\n"
                                        .into(),
                                ));
                            }
                            _ => {}
                        }
                    }
                    "stop" | "emergency stop" | "停止" | "停" => {
                        let _ = self.interrupt(Terminated).await;
                        return;
                    }
                    "cancel" | "取消" => {
                        let _ = self.interrupt(Paused).await;
                        return;
                    }
                    _ => {}
                }
            }
            if self.status.state == Reviewing {
                self.speech.as_mut().unwrap().check = None;
                return;
            }
        }
        let prompt = match event {
            Some(Ok(SpeechEvent::Partial(text))) => {
                let generation = self.status.generation_id;
                let mic = self.speech.as_mut().unwrap();
                if *mic.started_in.get_or_insert(generation) != generation {
                    return;
                }
                let command = addressed(&self.config, &text)
                    .unwrap_or_default()
                    .to_owned();
                self.check_address(&text, command.clone(), false);
                self.partial(command);
                return;
            }
            Some(Ok(SpeechEvent::Final(text))) => {
                self.partial(String::new());
                let mic = self.speech.as_mut().unwrap();
                if mic
                    .started_in
                    .take()
                    .is_some_and(|generation| generation != self.status.generation_id)
                {
                    mic.check = None;
                    return;
                }
                let command = addressed(&self.config, &text)
                    .unwrap_or_default()
                    .to_owned();
                if RememberIntent::parse(&command).is_some() || dictation(&command).is_some() {
                    mic.check = None;
                    self.record_heard_prefix();
                    self.command(CommandOrigin::CommittedSpeech, command, None)
                        .await;
                } else {
                    self.check_address(&text, command, true);
                }
                return;
            }
            Some(Ok(SpeechEvent::SpeechEnded)) => {
                let mic = self.speech.as_mut().unwrap();
                mic.started_in = None;
                mic.check = None;
                self.partial(String::new());
                return;
            }
            Some(Ok(SpeechEvent::Audio(pcm)))
                if self.models.capabilities.brain_audio_input && !self.config.wake_enabled =>
            {
                if self.dialogue.as_ref().is_some_and(|brain| !brain.dormant)
                    && self.spending_limit_reached()
                {
                    self.pause_with_error("Session spending limit reached")
                        .await;
                    return;
                }
                let audio_playing = self.audio.as_ref().is_some_and(|audio| audio.is_playing());
                if self.job.is_none()
                    && self.playback.is_none()
                    && !audio_playing
                    && let Some(brain) = &mut self.dialogue
                    && brain.finished_now()
                {
                    brain.finishing = brain.finishing.max(1);
                    let _ = self.finish_if_idle().await;
                }
                if let Some(brain) = &mut self.dialogue
                    && !brain.dormant
                    && !brain.eof
                    && matches!(
                        self.authority.current_owner(),
                        None | Some(crate::control::GrantOwner::Voice)
                    )
                {
                    brain.send_audio(pcm);
                    return;
                }
                let gate = &mut self.speech.as_mut().unwrap().onset;
                if audio_playing {
                    *gate = SpeechOnset::default();
                    return;
                }
                let Some(onset) = gate.push(pcm) else {
                    return;
                };
                if self.voice_grant.is_none() && self.authority.current_owner().is_some() {
                    return;
                }
                self.partial(String::new());
                if self.job.is_some() || self.dialogue.as_ref().is_some_and(|brain| !brain.dormant)
                {
                    let microphone = self.speech.take();
                    if self.interrupt(Running).await.is_err() {
                        return;
                    }
                    self.speech = microphone;
                }
                if self.acquire_voice_grant().is_err() {
                    return;
                }
                self.begin_turn();
                BrainInput::Audio(onset)
            }
            Some(Ok(SpeechEvent::SpeechStarted)) => {
                self.partial(String::new());
                self.speech.as_mut().unwrap().check = None;
                if self.status.state == Running && !self.config.wake_enabled {
                    self.interrupt_speech().await;
                }
                if let Some(mic) = &mut self.speech {
                    mic.started_in = Some(self.status.generation_id);
                }
                return;
            }
            Some(Err(ModelError::DeadlineExceeded)) => {
                self.partial(String::new());
                self.speech = None;
                self.listen();
                return;
            }
            None | Some(Err(_)) => {
                self.partial(String::new());
                if let Some(Err(error)) = event {
                    tracing::warn!("Voice input stopped. {error}");
                }
                self.speech = None;
                if self.status.state == Listening {
                    self.status.state = Ready;
                    let _ = self.present().await;
                }
                return;
            }
            _ => return,
        };
        self.command_acted = false;
        self.command_origin = None;
        self.status.state = Running;
        self.prepare_brain(prompt, None);
    }
}

/// Measure 10 ms windows across capture packets. Keep 300 ms of pre-roll and
/// the entire candidate, including brief dips between voiced syllables.
struct SpeechOnset {
    recent: VecDeque<i16>,
    voiced: usize,
    active_span: usize,
    gap: usize,
    window: OnsetWindow,
    quiet: usize,
    quiet_energy: u64,
    last_voiced_rms: f64,
    floor: f64,
}

#[derive(Default)]
struct OnsetWindow {
    samples: usize,
    hits: usize,
    energy: u64,
}

impl OnsetWindow {
    fn rms(&self) -> f64 {
        (self.energy as f64 / self.samples as f64).sqrt()
    }

    fn voiced(&self, threshold: f64) -> bool {
        self.hits >= 2 && self.rms() >= threshold
    }
}

impl Default for SpeechOnset {
    fn default() -> Self {
        Self {
            recent: VecDeque::new(),
            voiced: 0,
            active_span: 0,
            gap: 0,
            window: OnsetWindow::default(),
            quiet: 0,
            quiet_energy: 0,
            last_voiced_rms: 0.,
            floor: Self::MIN_FLOOR,
        }
    }
}

impl SpeechOnset {
    const WINDOW: usize = 160;
    const ONSET: usize = 4_800;
    const PREROLL: usize = 4_800;
    const MAX_GAP: usize = 640;
    const MIN_FLOOR: f64 = 100.0;
    const MAX_FLOOR: f64 = 360.0;

    fn threshold(&self) -> f64 {
        2.8 * self.floor
    }

    fn reset_candidate(&mut self) {
        self.voiced = 0;
        self.active_span = 0;
        self.gap = 0;
        self.window = OnsetWindow::default();
        self.quiet = 0;
        self.quiet_energy = 0;
        self.last_voiced_rms = 0.;
    }

    fn background(&mut self, rms: f64) {
        if rms < self.threshold() {
            let alpha = if rms > self.floor { 0.08 } else { 0.12 };
            self.floor =
                (self.floor + alpha * (rms - self.floor)).clamp(Self::MIN_FLOOR, Self::MAX_FLOOR);
        }
        self.reset_candidate();
    }

    fn credit(&mut self, window: OnsetWindow) {
        self.voiced = (self.voiced + window.samples).min(Self::ONSET);
        self.gap = 0;
        if window.samples >= 2 {
            self.last_voiced_rms = window.rms();
        }
    }

    fn finish_window(&mut self, threshold: f64) {
        let window = std::mem::take(&mut self.window);
        if window.voiced(threshold) {
            self.credit(window);
        } else if self.voiced > 0 {
            self.gap += Self::WINDOW;
            if self.gap > Self::MAX_GAP {
                self.reset_candidate();
            }
        } else {
            self.background(window.rms());
        }
    }

    fn measure(&mut self, sample: i16) {
        let threshold = self.threshold();
        let amplitude = sample.unsigned_abs();
        let hit = f64::from(amplitude) >= threshold;
        if self.active_span == 0 && hit {
            self.window = OnsetWindow::default();
            self.active_span = 1;
        } else if self.active_span != 0 {
            self.active_span += 1;
        }
        self.window.samples += 1;
        self.window.hits += usize::from(hit);
        self.window.energy += u64::from(amplitude).pow(2);
        if self.window.samples == Self::WINDOW {
            self.finish_window(threshold);
        } else if self.voiced > 0
            && self.voiced + self.window.samples >= Self::ONSET
            && self.window.voiced(threshold)
        {
            self.voiced = Self::ONSET;
        }
    }

    fn close_tail(&mut self) {
        let window = std::mem::take(&mut self.window);
        let sustained = self.voiced > 0
            && self.gap == 0
            && window.samples == 1
            && window.hits == 1
            && window.rms() <= 4.0 * self.last_voiced_rms;
        // A single hit can continue a syllable, but cannot finish onset.
        if window.voiced(self.threshold()) || (sustained && self.voiced + 1 < Self::ONSET) {
            self.credit(window);
        } else if self.voiced == 0 {
            self.reset_candidate();
        } else {
            self.gap += window.samples;
        }
    }

    fn observe(&mut self, sample: i16) {
        // Hold a trailing valley apart until we know whether it spans 10 ms.
        let threshold = self.threshold();
        if self.active_span != 0 && f64::from(sample.unsigned_abs()) < threshold {
            self.quiet += 1;
            self.quiet_energy += u64::from(sample.unsigned_abs()).pow(2);
            if self.voiced == 0 && self.window.samples + self.quiet == Self::WINDOW {
                let combined_rms =
                    ((self.window.energy + self.quiet_energy) as f64 / Self::WINDOW as f64).sqrt();
                if self.window.hits < 2 || combined_rms < threshold {
                    self.background(combined_rms);
                    return;
                }
            }
            if self.quiet == Self::WINDOW && self.window.samples > 0 {
                self.close_tail();
            }
            if self.quiet >= Self::WINDOW && self.gap + self.quiet > Self::MAX_GAP {
                self.reset_candidate();
            }
            return;
        }
        let quiet = std::mem::take(&mut self.quiet);
        self.quiet_energy = 0;
        if self.voiced > 0 && quiet >= Self::WINDOW {
            self.gap += quiet;
            self.active_span += quiet;
        } else {
            // Short valleys belong in the RMS measurement, including those
            // split across packets. The original samples are in the pre-roll.
            for offset in (1..=quiet).rev() {
                self.measure(self.recent[self.recent.len() - 1 - offset]);
                if self.voiced == Self::ONSET {
                    return;
                }
            }
        }
        self.measure(sample);
    }

    fn push(&mut self, pcm: Vec<i16>) -> Option<Vec<i16>> {
        let mut samples = pcm.into_iter();
        while let Some(sample) = samples.next() {
            self.recent.push_back(sample);
            self.observe(sample);
            // Replaying a short valley can complete onset before the current
            // sample. Return its tail before trimming any more pre-roll.
            if self.voiced == Self::ONSET {
                self.reset_candidate();
                return Some(self.recent.drain(..).chain(samples).collect());
            }
            let keep = Self::PREROLL + self.active_span + self.quiet;
            if self.recent.len() > keep {
                self.recent.drain(..self.recent.len() - keep);
            }
        }
        None
    }
}

/// Whether `text` is shaped like a fast-path command (no lookups).
fn fast_path_phrase(text: &str) -> bool {
    #[cfg(target_os = "linux")]
    {
        super::native::fast_phrase(text).is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = text;
        false
    }
}

/// Open, switch to or go to something named plainly: a native action, no model.
fn fast_path(text: &str) -> Option<Update> {
    #[cfg(target_os = "linux")]
    {
        let (intent, target) = super::native::fast_path(text)?;
        Some(Update::SemanticAction {
            expected_effect: format!("{target} is in front"),
            intent: intent.into(),
            target,
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = text;
        None
    }
}

/// "Chrome" for "google chrome", "the browser" or no browser named.
fn browser_name(browser: &str) -> &'static str {
    match browser {
        "chromium" => "Chromium",
        "brave" => "Brave",
        _ => "Chrome",
    }
}

/// What a tab command asks for: find (ask before opening one), assert (open one
/// when none is found) or a new tab outright.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TabMode {
    Find,
    Assert,
    New,
}

#[derive(Debug, PartialEq, Eq)]
struct TabCommand {
    mode: TabMode,
    /// What to search the tab titles for, lowercase: "backblaze".
    query: String,
    /// The browser named, lowercase; "chrome" when none was.
    browser: String,
    /// "Open gmail" with no tab or browser named: only when nothing else is called that.
    implicit: bool,
}

/// Web apps that "open NAME" means a tab for, and the address of a new one.
const WEB_APPS: &[(&str, &str)] = &[
    ("gmail", "mail.google.com"),
    ("google mail", "mail.google.com"),
    ("google calendar", "calendar.google.com"),
    ("google drive", "drive.google.com"),
    ("google docs", "docs.google.com"),
    ("youtube", "youtube.com"),
];

/// The address of a web app by its spoken name: your own first
/// (`DESKDIVE_PERCEPTION_WEB_APPS`: "freshbooks=my.freshbooks.com,jira=acme.atlassian.net").
fn web_app(name: &str) -> Option<String> {
    let own = std::env::var("DESKDIVE_PERCEPTION_WEB_APPS").unwrap_or_default();
    own.split(',')
        .filter_map(|pair| pair.split_once('='))
        .map(|(n, a)| (n.trim().to_lowercase(), a.trim().to_owned()))
        .find(|(n, a)| n == name && !a.is_empty())
        .map(|(_, a)| a)
        .or_else(|| {
            WEB_APPS
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, a)| a.to_string())
        })
}

impl TabCommand {
    /// What a new tab is opened on: a known web app's address, else the name
    /// typed into the address bar (the browser completes or searches it).
    fn address(&self) -> String {
        web_app(&self.query).unwrap_or_else(|| self.query.clone())
    }
}

/// "Find backblaze in chrome", "find the backblaze tab", "switch to the gmail tab"
/// (find), "assert backblaze tab in chrome", "open gmail" (assert), "open a new
/// backblaze tab in chrome" (new). Chromium-family browsers only: they have a
/// tab search. Plain "find" stays find-on-page.
fn tab_command(text: &str) -> Option<TabCommand> {
    const BROWSERS: &[&str] = &[
        "chrome",
        "google chrome",
        "chromium",
        "brave",
        "browser",
        "web browser",
    ];
    let lower = text.trim().trim_end_matches(['.', '!', '?']).to_lowercase();
    let lower = lower.strip_prefix("please ").unwrap_or(&lower).trim();
    if lower.len() > 60
        || [" and ", " then ", ",", ";"]
            .iter()
            .any(|c| lower.contains(c))
    {
        return None;
    }
    let (rest, browser) = match lower.rsplit_once(" in ") {
        Some((rest, b)) => {
            let b = b.trim_start_matches("the ");
            if !BROWSERS.contains(&b) {
                return None;
            }
            (rest, Some(b))
        }
        None => (lower, None),
    };
    let (mode, name, implicit) = if let Some(q) = rest.strip_prefix("find ") {
        (TabMode::Find, q, false)
    } else if let Some(q) = ["switch to ", "go to "]
        .iter()
        .find_map(|v| rest.strip_prefix(v))
    {
        let q = q.trim_start_matches("the ");
        q.ends_with(" tab").then_some(())?;
        (TabMode::Find, q, false)
    } else if let Some(q) = rest.strip_prefix("assert ") {
        (TabMode::Assert, q, false)
    } else if let Some(q) = ["open a new ", "open new "]
        .iter()
        .find_map(|v| rest.strip_prefix(v))
    {
        q.ends_with(" tab").then_some(())?;
        (TabMode::New, q, false)
    } else {
        let q = rest.strip_prefix("open ")?.trim_start_matches("the ");
        let known = web_app(q).is_some();
        (known || q.ends_with(" tab")).then_some(())?;
        (
            TabMode::Assert,
            q,
            browser.is_none() && !q.ends_with(" tab"),
        )
    };
    let tabbed = name.ends_with(" tab");
    // "find backblaze" alone is not about tabs.
    if mode == TabMode::Find && !tabbed && browser.is_none() {
        return None;
    }
    let query = name
        .trim_start_matches("the ")
        .trim_end_matches(" tab")
        .trim()
        .to_string();
    (!query.is_empty() && query.split_whitespace().count() <= 4).then(|| TabCommand {
        mode,
        query,
        browser: browser.unwrap_or("chrome").to_string(),
        implicit,
    })
}

/// "Type hello world in the terminal": bring that window forward, then type the
/// words. Only when the last words name an open window; "dictate …" stays literal.
fn type_into(text: &str) -> Option<(Update, Update)> {
    let (words, window) = type_into_parts(text)?;
    let focus = fast_path(&format!("focus {window}"))?;
    Some((focus, Update::Ready(Action::Text(words.into()))))
}

/// "In Firefox, go to example.com": that browser forward, then its address bar.
fn browse(text: &str) -> Option<(Update, [Update; 3])> {
    #[cfg(target_os = "linux")]
    {
        let (browser, address) = super::native::browse(text)?;
        let key = |chord: &[&str]| {
            Update::Ready(Action::Key {
                chord: chord.iter().map(|k| k.to_string()).collect(),
            })
        };
        Some((
            fast_path(&format!("focus {browser}"))?,
            [
                key(&["Ctrl", "l"]),
                Update::Ready(Action::Text(address)),
                key(&["Enter"]),
            ],
        ))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = text;
        None
    }
}

fn type_into_parts(text: &str) -> Option<(&str, &str)> {
    let (command, window) = in_window(text)?;
    let (verb, words) = command.split_once(' ')?;
    verb.eq_ignore_ascii_case("type")
        .then_some((words.trim(), window))
}

/// "COMMAND in the WINDOW", with a window name of up to three words.
fn in_window(text: &str) -> Option<(&str, &str)> {
    let text = text.trim().trim_end_matches(['.', '!']);
    let (at, len) = [" in the ", " into the ", " in ", " into "]
        .iter()
        .filter_map(|m| text.rfind(m).map(|i| (i, m.len())))
        .max_by_key(|&(i, len)| (i + len, len))?;
    let (words, window) = (text[..at].trim(), text[at + len..].trim());
    let window = window.strip_suffix(" window").unwrap_or(window);
    (!words.is_empty() && !window.is_empty() && window.split_whitespace().count() <= 3)
        .then_some((words, window))
}

/// Whether a name for a taught list already means a built-in command.
fn taken(name: &str) -> bool {
    instant::parse(name).is_some()
        || instant::deictic(name).is_some()
        || fast_path_phrase(name)
        || tab_command(name).is_some()
        || super::super::undo::is_undo(name)
        || matches!(
            name,
            "stop" | "stop it" | "cancel" | "never mind" | "emergency stop" | "go to sleep"
        )
}

/// A taught "open/switch to/go to X" step: resolved now if it can be, else kept
/// as a native action for X, resolved when it replays (the window may not be
/// open yet while teaching).
fn taught_step(text: &str) -> Option<Update> {
    // "Scroll down" and "next tab" too. The step before may be what opens the browser.
    let plain = text.trim().trim_end_matches(['.', '!']);
    let browser = crate::desktop::WindowInfo {
        id: String::new(),
        title: String::new(),
        app: Some("firefox".into()),
        editable: None,
        bounds: None,
    };
    if let Some(update @ Update::Ready(Action::Scroll { .. } | Action::Key { .. })) =
        super::super::instant::parse(plain)
            .or_else(|| super::super::instant::parse_browser(plain, Some(&browser)))
    {
        return Some(update);
    }
    if let Some(update) = fast_path(text) {
        return Some(update);
    }
    #[cfg(target_os = "linux")]
    {
        let (verb, name) = super::native::fast_phrase(text)?;
        let intent = match verb {
            "go to" => "open_url",
            "open" | "open up" | "launch" | "start" => "launch_app",
            _ => "focus_window",
        };
        Some(Update::SemanticAction {
            expected_effect: format!("{name} is in front"),
            intent: intent.into(),
            target: name,
        })
    }
    #[cfg(not(target_os = "linux"))]
    None
}

#[cfg(test)]
mod speech_onset {
    use super::SpeechOnset;

    #[test]
    fn repeated_utterances_and_their_dips_do_not_raise_the_floor() {
        let mut gate = SpeechOnset::default();
        assert!(gate.push(vec![140; 16_000]).is_none());
        let floor = gate.floor;
        for _ in 0..4 {
            let utterance = [vec![600; 2_400], vec![270; 640], vec![450; 2_400]].concat();
            assert!(gate.push(utterance).is_some());
            assert_eq!(gate.floor, floor);
        }
    }

    #[test]
    fn quiet_syllables_keep_short_dips_without_counting_them_as_voice() {
        let mut gate = SpeechOnset::default();
        assert!(gate.push(vec![47; 5_127]).is_none());
        let utterance = [
            vec![450; 1_600],
            vec![80; 320],
            vec![600; 1_600],
            vec![55; 640],
            vec![500; 1_599],
        ]
        .concat();
        for chunk in utterance.chunks(237) {
            assert!(gate.push(chunk.to_vec()).is_none());
        }
        let tail = vec![500, 17, 25];
        let pcm = gate.push(tail.clone()).expect("300 ms of speech");
        assert_eq!(pcm, [vec![47; 4_800], utterance, tail].concat());
    }

    #[test]
    fn a_valley_at_onset_preserves_the_full_pre_roll_and_packet_tail() {
        let mut gate = SpeechOnset::default();
        let pcm = [vec![7; 4_800], vec![600; 4_799], vec![0, 600, 19]].concat();
        let captured = gate.push(pcm.clone()).unwrap();
        assert_eq!(captured.len(), pcm.len());
        assert_eq!(captured, pcm);
    }

    #[test]
    fn a_fifth_quiet_window_breaks_the_run_and_trims_the_pre_roll() {
        let mut gate = SpeechOnset::default();
        assert!(gate.push(vec![550; 4_640]).is_none());
        assert!(gate.push(vec![20; 800]).is_none());
        assert!(gate.push(vec![450; 4_799]).is_none());
        let pcm = gate.push(vec![450]).expect("a fresh 300 ms run");
        assert_eq!(
            pcm,
            [vec![550; 4_000], vec![20; 800], vec![450; 4_800]].concat()
        );
    }

    #[test]
    fn a_mixed_window_neither_shortens_a_long_gap_nor_erases_a_quiet_syllable() {
        let mut gate = SpeechOnset::default();
        let separated = [vec![600; 4_640], vec![0; 720], vec![600; 80]].concat();
        assert!(gate.push(separated).is_none());

        let mut gate = SpeechOnset::default();
        let speech = [vec![300; 2_320], vec![0; 640], vec![300; 2_640]].concat();
        assert_eq!(gate.push(speech.clone()), Some(speech));
    }

    #[test]
    fn single_peaks_separated_by_a_pause_do_not_complete_onset() {
        for gap in [500, 640] {
            let mut gate = SpeechOnset::default();
            let pcm = [
                vec![600; 4640],
                vec![0; 80],
                vec![600],
                vec![0; gap],
                vec![i16::MIN],
                vec![0; 159],
                vec![600],
            ]
            .concat();
            assert!(gate.push(pcm).is_none(), "{gap}");
        }
    }

    #[test]
    fn loud_partial_tail_is_retained_across_a_forty_ms_pause() {
        for level in [4000, i16::MAX] {
            let mut gate = SpeechOnset::default();
            let pcm = [vec![level; 2241], vec![0; 640], vec![level; 2559]].concat();
            assert!(gate.push(pcm.clone()).as_ref() == Some(&pcm));
        }
    }

    #[test]
    fn quiet_gaps_use_sample_boundaries_even_when_a_syllable_ends_mid_window() {
        for level in [300, 4000] {
            for first in [2_240, 2_241, 2_320, 2_399] {
                for gap in [639, 640, 641, 720] {
                    let mut gate = SpeechOnset::default();
                    let needed = if gap <= 640 { 4_800 - first } else { 4_800 };
                    // With a one-sample remainder the last window needs a second hit.
                    let needed = needed + usize::from(needed % SpeechOnset::WINDOW == 1);
                    let pcm = [vec![level; first], vec![0; gap], vec![level; needed]].concat();
                    for chunk in pcm[..pcm.len() - 1].chunks(137) {
                        assert!(
                            gate.push(chunk.to_vec()).is_none(),
                            "{first} then {gap} quiet"
                        );
                    }
                    assert!(
                        gate.push(vec![level]).as_ref() == Some(&pcm),
                        "{level}: {first} then {gap} quiet"
                    );
                }
            }
        }
    }

    #[test]
    fn a_single_final_hit_cannot_trigger_on_the_following_silence() {
        let mut gate = SpeechOnset::default();
        let pcm = [vec![600; 2_399], vec![0; 640], vec![600; 2_401]].concat();
        assert!(gate.push(pcm).is_none());
        assert_eq!((gate.voiced, gate.window.hits), (4_799, 1));
        assert!(gate.push(vec![0; 160]).is_none());
    }

    #[test]
    fn opening_partial_window_preserves_the_exact_pause_length() {
        let mut gate = SpeechOnset::default();
        assert!(
            gate.push([vec![4000; 80], vec![0; 720], vec![4000; 4640]].concat())
                .is_none()
        );
        let mut gate = SpeechOnset::default();
        let pcm = [vec![4000; 80], vec![0; 640], vec![4000; 4720]].concat();
        assert!(gate.push(pcm.clone()).as_ref() == Some(&pcm));
        let mut gate = SpeechOnset::default();
        assert!(
            gate.push([vec![4000; 80], vec![0; 80], vec![4000]].concat())
                .is_none()
        );
        assert_eq!((gate.voiced, gate.window.samples), (160, 1));
    }

    #[test]
    fn short_voiced_syllable_separates_two_forty_ms_pauses() {
        let pcm = [
            vec![600; 2240],
            vec![0; 640],
            vec![600; 80],
            vec![0; 640],
            vec![600; 2480],
        ]
        .concat();
        assert!(SpeechOnset::default().push(pcm.clone()).as_ref() == Some(&pcm));
    }

    #[test]
    fn isolated_spikes_do_not_extend_the_next_utterance() {
        // Even a full-scale impulse can exceed the RMS threshold on its own.
        for peak in [1_000, i16::MIN] {
            let mut gate = SpeechOnset::default();
            assert!(gate.push(vec![peak]).is_none());
            assert!(gate.push(vec![0; 159]).is_none());
            assert_eq!((gate.voiced, gate.active_span, gate.gap), (0, 0, 0));
            assert!(gate.push(vec![600; 4_799]).is_none());
            assert!(gate.push(vec![600]).is_some());
        }
    }

    #[test]
    fn a_full_scale_impulse_cannot_complete_a_sustained_utterance() {
        let mut gate = SpeechOnset::default();
        for peak in [i16::MAX, i16::MIN] {
            for quiet in [159, 160, 320, 639, 640, 641] {
                let mut candidate = SpeechOnset::default();
                assert!(candidate.push(vec![600; 4_640]).is_none());
                assert!(candidate.push(vec![peak]).is_none());
                assert!(candidate.push(vec![0; quiet]).is_none());
                assert!(
                    candidate.push(vec![600; 159]).is_none(),
                    "{peak} then {quiet}"
                );
            }
        }
        let impulse = [vec![i16::MIN], vec![0; 159]].concat();
        assert!(gate.push(vec![600; 4_640]).is_none());
        assert!(gate.push(impulse.clone()).is_none());
        assert!(gate.push(vec![600; 159]).is_none());
        assert!(gate.push(vec![600]).is_some());

        assert!(gate.push(vec![600; 4_640]).is_none());
        assert!(gate.push(impulse.repeat(32)).is_none());
        assert!(gate.push(vec![600; 4_799]).is_none());
        assert!(gate.push(vec![600]).is_some());
    }

    #[test]
    fn a_zero_crossing_at_a_window_edge_is_still_part_of_the_waveform() {
        let mut gate = SpeechOnset::default();
        let speech: Vec<_> = (0..4_800)
            .map(|i| (600.0 * (std::f64::consts::TAU * f64::from(i) / 128.0).cos()) as i16)
            .collect();
        assert_eq!(gate.push(speech.clone()), Some(speech));
    }

    #[test]
    fn a_single_peak_during_a_dip_neither_counts_as_voice_nor_restarts_the_gap() {
        for offset in [0, 79, 159] {
            let mut gate = SpeechOnset::default();
            assert!(gate.push(vec![600; 4_640]).is_none());
            assert!(gate.push(vec![0; 320]).is_none());
            let mut impulse = vec![0; 160];
            impulse[offset] = i16::MIN;
            assert!(gate.push(impulse).is_none());
            assert!(gate.push(vec![0; 320]).is_none());
            assert!(gate.push(vec![600; 4_799]).is_none());
            assert!(gate.push(vec![600]).is_some());
        }
    }

    #[test]
    fn steady_ambient_noise_and_a_step_up_stay_quiet() {
        let mut gate = SpeechOnset::default();
        // The peaks cross the instantaneous threshold, but each full window
        // measures about 188 RMS before the step and 501 RMS afterwards.
        for peak in [420, 1_120] {
            let noise = [peak, 0, 0, 0, 0, -peak, 0, 0, 0, 0].repeat(1_600);
            assert!(gate.push(noise).is_none());
        }
        assert_eq!(gate.floor, 360.0);
        assert!(gate.push(vec![1_100; 4_800]).is_some());
    }
}

#[cfg(test)]
mod type_into_tests {
    use super::type_into_parts;

    #[test]
    fn typing_into_a_named_window_splits_the_words_from_the_window() {
        for (said, parts) in [
            (
                "Type hello world in the terminal.",
                Some(("hello world", "terminal")),
            ),
            (
                "type see you in June into the text editor",
                Some(("see you in June", "text editor")),
            ),
            ("type hello", None),
            ("dictate hello in the terminal", None),
            ("type in the terminal", None),
        ] {
            assert_eq!(type_into_parts(said), parts, "{said}");
        }
    }
}

#[cfg(test)]
mod tab_tests {
    use super::{TabMode, tab_command};

    #[test]
    fn tab_phrases_name_the_tab_the_browser_and_what_to_do_when_it_is_missing() {
        let got = |t: &str| tab_command(t).map(|c| (c.mode, c.query, c.browser, c.implicit));
        let tab = |m, q: &str, b: &str, i| Some((m, q.to_string(), b.to_string(), i));
        assert_eq!(
            got("Find backblaze in Chrome."),
            tab(TabMode::Find, "backblaze", "chrome", false)
        );
        assert_eq!(
            got("find the backblaze tab"),
            tab(TabMode::Find, "backblaze", "chrome", false)
        );
        assert_eq!(
            got("switch to the gmail tab"),
            tab(TabMode::Find, "gmail", "chrome", false)
        );
        assert_eq!(
            got("assert backblaze tab in chrome"),
            tab(TabMode::Assert, "backblaze", "chrome", false)
        );
        assert_eq!(
            got("Open Gmail"),
            tab(TabMode::Assert, "gmail", "chrome", true)
        );
        assert_eq!(
            got("open gmail in brave"),
            tab(TabMode::Assert, "gmail", "brave", false)
        );
        assert_eq!(
            got("Open a new backblaze tab in Chrome"),
            tab(TabMode::New, "backblaze", "chrome", false)
        );
        // Find on the page, other apps, Firefox (no tab search) and other "open"s are not tab commands.
        for other in [
            "find",
            "find backblaze",
            "open files",
            "open the budget file",
            "find backblaze in firefox",
            "open backblaze",
            "find gmail in chrome and then reply",
        ] {
            assert_eq!(got(other), None, "{other}");
        }
        assert_eq!(
            tab_command("open gmail").unwrap().address(),
            "mail.google.com"
        );
        assert_eq!(
            tab_command("assert backblaze tab").unwrap().address(),
            "backblaze"
        );
    }
}
