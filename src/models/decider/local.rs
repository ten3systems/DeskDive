use crate::{
    control::{Action, ActionBlockStep},
    frame::FrameSignature,
    models::Target,
};

use futures::future::ready;

use super::*;

/// Inert route for existing four-role configurations.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopDecider;

impl Decider for NoopDecider {
    fn addressability(&self, _: Ctx, _: String) -> Decision<AddressabilityVerdict> {
        Box::pin(ready(Ok(AddressabilityVerdict::Uncertain)))
    }

    fn verify_frames(&self, _: Ctx, _: VerifyFramesInput) -> Decision<Verdict> {
        Box::pin(ready(Ok(Verdict::Uncertain {
            reason: "Decider disabled".into(),
        })))
    }

    fn risk_escalation(&self, _: Ctx, _: RiskInput) -> Decision<RiskEscalation> {
        Box::pin(ready(Ok(RiskEscalation::Allow)))
    }

    fn rerank_candidates(&self, _: Ctx, _: RerankInput) -> Decision<RerankVerdict> {
        Box::pin(ready(Ok(RerankVerdict::Uncertain)))
    }
}

/// The command after a wake word, or None if the utterance doesn't call it.
///
/// The wake word may open the utterance ("Dive, click Save") or be called out
/// mid-sentence ("so anyway, computer, open my calendar"): mid-sentence it must
/// follow a comma or sentence break, as ASR writes a vocative, so "the
/// computer is slow" or "Diver in the room" don't wake it. The earliest call wins.
pub fn after_wake_word<'a>(text: &'a str, words: &[String]) -> Option<&'a str> {
    let separator = |c: char| c.is_whitespace() || ",:，：!！".contains(c);
    let breaks = |c: char| ",.;:!?，。；：！？—-".contains(c);
    let lower = text.to_lowercase();
    // Byte offsets in `lower` match `text` only when lowercasing keeps lengths.
    let lower = if lower.len() == text.len() {
        lower
    } else {
        return prefix_only(text, words, separator);
    };
    let mut best: Option<(usize, &'a str)> = None;
    for word in words.iter().map(|w| w.trim()).filter(|w| !w.is_empty()) {
        let w = word.to_lowercase();
        let mut from = 0;
        while let Some(i) = lower[from..].find(&w).map(|i| i + from) {
            from = i + w.len().max(1);
            let before = text[..i].trim_end_matches(char::is_whitespace);
            let starts = before.is_empty() || before.ends_with(breaks);
            let rest = &text[i + w.len()..];
            let ends = !w.is_ascii()
                || rest.is_empty()
                || rest.starts_with(separator)
                || rest.starts_with(breaks);
            if starts && ends && best.is_none_or(|(b, _)| i < b) {
                best = Some((
                    i,
                    rest.trim_start_matches(|c: char| separator(c) || breaks(c)),
                ));
                break;
            }
        }
    }
    best.map(|(_, rest)| rest)
}

fn prefix_only<'a>(
    text: &'a str,
    words: &[String],
    separator: impl Fn(char) -> bool,
) -> Option<&'a str> {
    let text = text.trim_start();
    words
        .iter()
        .map(|w| w.trim())
        .filter(|w| !w.is_empty())
        .filter_map(|word| {
            let prefix = text.get(..word.len())?;
            let rest = &text[word.len()..];
            (prefix.eq_ignore_ascii_case(word)
                && (!word.is_ascii() || rest.starts_with(&separator) || rest.is_empty()))
            .then(|| rest.trim_start_matches(&separator))
        })
        .min_by_key(|s| s.len())
}

#[derive(Clone, Default, Debug)]
pub struct LocalDecider {
    pub wake_words: Vec<String>,
}

fn normalized(text: &str) -> String {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

impl LocalDecider {
    fn classify(&self, transcript: &str, lines: &[String]) -> AddressabilityVerdict {
        use AddressabilityVerdict::*;
        let mut text = normalized(transcript);
        if !self.wake_words.is_empty() {
            let Some(rest) = after_wake_word(transcript, &self.wake_words) else {
                return Ignore;
            };
            text = normalized(rest);
        }
        let mut phrase = text.as_str();
        for prefix in ["could you ", "can you ", "please ", "请", "帮我"] {
            phrase = phrase.strip_prefix(prefix).unwrap_or(phrase).trim_start();
        }
        if chatter(phrase) {
            return Ignore;
        }
        if instruction(phrase)
            || (phrase == "again"
                && lines
                    .last()
                    .is_some_and(|line| instruction(&normalized(line))))
        {
            return Command;
        }
        Uncertain
    }
}

fn chatter(phrase: &str) -> bool {
    matches!(
        phrase,
        "" | "uh"
            | "um"
            | "hmm"
            | "ok"
            | "okay"
            | "thanks"
            | "thank you"
            | "hello"
            | "yeah"
            | "嗯"
            | "好的"
            | "谢谢"
    ) || [
        "i ",
        "we ",
        "he ",
        "she ",
        "they ",
        "did you ",
        "background ",
        "hey guys",
        "how are you",
        "good morning",
        "nice weather",
        "the weather ",
        "我在",
        "他说",
        "她说",
    ]
    .iter()
    .any(|prefix| phrase.starts_with(prefix))
}

fn instruction(phrase: &str) -> bool {
    let verbs = [
        "click", "open", "close", "launch", "scroll", "type", "press", "paste", "copy", "select",
        "switch", "drag", "move", "save", "delete", "stop", "cancel", "minimize", "maximize",
        "focus",
    ];
    phrase
        .split_whitespace()
        .next()
        .is_some_and(|verb| verbs.contains(&verb))
        || [
            "double click ",
            "right click ",
            "点击",
            "打开",
            "关闭",
            "输入",
            "按下",
            "滚动",
            "切换",
            "保存",
            "删除",
            "停止",
            "复制",
            "粘贴",
        ]
        .iter()
        .any(|v| phrase.starts_with(v))
}

impl Decider for LocalDecider {
    fn addressability(&self, ctx: Ctx, transcript: String) -> Decision<AddressabilityVerdict> {
        self.addressability_with_context(ctx, transcript, Vec::new())
    }
    fn addressability_with_context(
        &self,
        ctx: Ctx,
        transcript: String,
        lines: Vec<String>,
    ) -> Decision<AddressabilityVerdict> {
        let local = self.clone();
        Box::pin(async move {
            cancellable(&ctx, async {
                Ok(local.classify(&transcript, &recent(lines)))
            })
            .await
        })
    }
    fn verify_frames(&self, ctx: Ctx, input: VerifyFramesInput) -> Decision<Verdict> {
        Box::pin(async move {
            cancellable(&ctx, async {
                tokio::task::spawn_blocking(move || compare(&input.before, &input.after))
                    .await
                    .map_err(|_| ModelError::Unavailable("Frame comparison stopped".into()))
            })
            .await
        })
    }
    fn risk_escalation(&self, ctx: Ctx, input: RiskInput) -> Decision<RiskEscalation> {
        Box::pin(async move {
            cancellable(&ctx, async {
                ctx.check_budget()?;
                Ok(if risky(&input) {
                    RiskEscalation::Review
                } else {
                    RiskEscalation::Allow
                })
            })
            .await
        })
    }
    fn rerank_candidates(&self, ctx: Ctx, input: RerankInput) -> Decision<RerankVerdict> {
        Box::pin(async move { cancellable(&ctx, async { Ok(rank(&input)) }).await })
    }
}

fn rank(input: &RerankInput) -> RerankVerdict {
    let query = normalized(&input.query);
    let subject = query.strip_prefix("the ").unwrap_or(&query);
    let subject = subject.strip_suffix(" button").unwrap_or(subject);
    let mut best = 0;
    let mut winner = RerankVerdict::Uncertain;
    for (index, label) in input.candidates.iter().enumerate() {
        let label = normalized(label);
        if label.is_empty() {
            continue;
        }
        let score = if label == query {
            2
        } else if label == subject {
            1
        } else {
            continue;
        };
        if score > best {
            best = score;
            winner = RerankVerdict::Selected { index };
        } else if score == best {
            winner = RerankVerdict::Uncertain;
        }
    }
    winner
}

fn compare(before: &RgbaImage, after: &RgbaImage) -> Verdict {
    if before.dimensions() != after.dimensions() || before.is_empty() {
        return Verdict::Uncertain {
            reason: "Incompatible frame geometry".into(),
        };
    }
    let a = FrameSignature::new(before);
    let b = FrameSignature::new(after);
    let delta: u64 = a
        .luma
        .iter()
        .zip(b.luma.iter())
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    let mean = delta as f64 / a.luma.len() as f64;
    let reason = format!("Mean luminance change {mean:.2}");
    // Reserve a positive local verdict for a large transition on the 0..255 scale.
    if mean >= 96.0 {
        Verdict::Confirmed { reason }
    } else if delta == 0 {
        Verdict::Contradicted { reason }
    } else {
        Verdict::Uncertain { reason }
    }
}

fn sensitive(text: &str) -> bool {
    let text = normalized(text);
    let terms = [
        "delete",
        "del",
        "erase",
        "remove",
        "wipe",
        "format",
        "send",
        "submit",
        "transfer",
        "pay",
        "purchase",
        "buy",
        "confirm",
        "password",
        "overwrite",
        "uninstall",
        "shutdown",
        "unknown",
        "rm",
        "payment",
        "checkout",
        "authorize",
        "discard",
        "destroy",
        "publish",
        "trash",
        "reset",
    ];
    text.split_whitespace().any(|word| terms.contains(&word))
        || [
            "删除", "清空", "支付", "转账", "发送", "确认", "提交", "覆盖",
        ]
        .iter()
        .any(|word| text.contains(word))
}

fn risky(input: &RiskInput) -> bool {
    let target_risk = |target: &Target| match target {
        Target::Query(q) => q.trim().is_empty() || sensitive(q),
        Target::Point(p) => !(0.0..=1.0).contains(&p.x) || !(0.0..=1.0).contains(&p.y),
    };
    let blank = || {
        input.frame.as_ref().is_some_and(|frame| {
            let luma = FrameSignature::new(frame).luma;
            luma.iter().all(|v| *v == luma[0])
        })
    };
    match &input.update {
        Update::SemanticAction {
            intent,
            target,
            expected_effect,
        } => {
            target.trim().is_empty()
                || [intent, target, expected_effect]
                    .iter()
                    .any(|s| sensitive(s))
                || blank()
        }
        Update::Ready(Action::Click { target, .. }) => target_risk(target) || blank(),
        Update::Ready(Action::Drag { from, to }) => target_risk(from) || target_risk(to) || blank(),
        Update::Ready(Action::Key { chord }) => chord.iter().any(|key| sensitive(key)),
        Update::Ready(Action::Text(text)) => sensitive(text),
        Update::Block(block) => match block.steps() {
            [ActionBlockStep::Click { target, .. }] => target_risk(target) || blank(),
            [ActionBlockStep::PressKey { chord }] => chord.iter().any(|key| sensitive(key)),
            [ActionBlockStep::TypeText { text }] => sensitive(text),
            [_] => false,
            _ => true,
        },
        _ => false,
    }
}

#[cfg(test)]
mod wake_tests {
    use super::after_wake_word;

    fn w(text: &str) -> Option<&str> {
        after_wake_word(text, &["Computer".to_string(), "Dive".to_string()])
    }

    #[test]
    fn wake_word_at_start_or_called_out_mid_sentence() {
        assert_eq!(w("Dive, click Save"), Some("click Save"));
        assert_eq!(w("computer open my calendar"), Some("open my calendar"));
        assert_eq!(
            w(
                "blah blah, computer, open my calendar and set an appointment Thursday for me and Steven"
            ),
            Some("open my calendar and set an appointment Thursday for me and Steven")
        );
        assert_eq!(w("So anyway. Computer: mute"), Some("mute"));
        assert_eq!(w("Dive"), Some(""));
    }

    #[test]
    fn mentions_are_not_calls() {
        assert_eq!(w("the computer is slow"), None);
        assert_eq!(w("Diver in the room"), None);
        assert_eq!(w("my computers, all of them"), None);
        assert_eq!(w("I said computer then left"), None);
    }

    #[test]
    fn earliest_call_wins() {
        assert_eq!(
            w("Dive, tell the computer, hi"),
            Some("tell the computer, hi")
        );
    }
}
