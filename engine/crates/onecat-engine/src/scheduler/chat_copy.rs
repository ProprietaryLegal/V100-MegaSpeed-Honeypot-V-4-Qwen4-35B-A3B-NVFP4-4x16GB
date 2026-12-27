// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One growing index per request. All text stays in ActiveSequence::all_tokens.
//! A key ends at an exclusive token offset. Zero marks the end of a chain.
use super::ContinuousScheduler;
use crate::request::GenerateRequest;
use onecat_models::CopyDraft;

const KEY: usize = 6;
const FAR_MATCH: usize = 8;
// Qwen4 DFlash2 config_meta[10]. The anchor is at history.len() - 1.
// Its oldest accessible token is history.len() - 2048 (inclusive).
const DRAFT_WINDOW: usize = 2048;
const LONG: usize = 12;
const CANDIDATES: usize = 8;
const CAUTION: usize = 16;
const WINDOW: usize = 8;
const RUN: usize = WINDOW * 8;
const MAX_MATCH: usize = KEY + RUN;

#[derive(Clone, Copy)]
struct Match {
    end: usize,
    len: usize,
}

#[derive(Clone, Copy, Debug)]
struct Continuation {
    at: usize,
    source: usize,
    width: usize,
    from_start: bool,
}

#[derive(Default, Clone, Copy)]
struct Outcome {
    proposed: usize,
    accepted: usize,
}

#[derive(Default)]
struct Recent {
    rows: [Outcome; WINDOW],
    next: usize,
}

impl Recent {
    fn add(&mut self, proposed: usize, accepted: usize) {
        self.rows[self.next] = Outcome { proposed, accepted };
        self.next = (self.next + 1) % WINDOW;
    }

    fn total(&self) -> Outcome {
        self.rows.iter().fold(Outcome::default(), |mut sum, row| {
            sum.proposed += row.proposed;
            sum.accepted += row.accepted;
            sum
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum Pending {
    Neural(usize),
    Copy(Continuation),
}

#[derive(Default)]
struct Trust {
    copies: Recent,
    neural: Recent,
    // Advance the short-edit allowance only along a source followed from the start.
    resume: Option<(usize, usize)>,
    // An unplayed candidate is scored only once the real text is known.
    shadow: Option<Continuation>,
}

impl Trust {
    fn follows_start(&self, at: usize, prompt: usize, m: Match) -> bool {
        at - m.len <= prompt
            || self.resume.is_some_and(|(answer, source)| {
                (answer..=answer + RUN).contains(&at) && (source..=source + RUN).contains(&m.end)
            })
    }

    // Estimate 1 + width * (hits / proposals). The one is the replacement
    // or bonus. One perfect copy prior for a verified span, half the guesses
    // until the first neural observation. Compare the two rates as integers.
    fn worth(&self, k: usize, all_copy: bool) -> bool {
        let c = self.copies.total();
        let n = self.neural.total();
        let (na, np) = if n.proposed == 0 {
            (1, 2)
        } else {
            (n.accepted, n.proposed)
        };
        let cp = c.proposed + k;
        let ca = c.accepted + k;
        // Four edits on P: 4.89–4.99 ms versus 5.44–5.51 ms. In a mixed
        // batch DFlash2 still runs. Credit the saving only when all skip.
        let cost = if all_copy { 9 } else { 10 };
        (cp + k * ca) * np * 10 >= (np + k * na) * cp * cost
    }

    fn score_shadow(&mut self, history: &[i32]) {
        if let Some(c) = self.shadow
            && history.len() >= c.at + c.width
        {
            let hit = history[c.source..c.source + c.width]
                .iter()
                .zip(&history[c.at..c.at + c.width])
                .take_while(|(a, b)| a == b)
                .count();
            self.copies.add(c.width, hit);
            self.shadow = None;
        }
    }

    fn decline(&mut self, c: Continuation) {
        // Keep just the oldest pending probe. A newly useful continuation
        // can recover without spending a speculative round on exploration.
        self.shadow.get_or_insert(c);
    }
}

#[derive(Default, Clone, Copy)]
struct Link {
    // Only the newest occurrence of each distinct key lives on the bucket chain.
    other: u32,
    older: u32,
}

/// Append-only. The caller owns one immutable prefix followed by confirmed tokens.
pub struct ChatCopy {
    heads: Vec<u32>,
    links: Vec<Link>,
    prompt: usize,
    cautious_until: usize,
    pending: Option<Pending>,
    trust: Trust,
    attempts: usize,
    hits: usize,
    resumed: usize,
    pub(super) mixed: usize,
    last_copied: bool,
    // Absolute next (answer, source) offsets, including the target's bonus.
    carried: Option<(usize, usize)>,
}

impl ChatCopy {
    /// Reserve the admitted length bound once so appending never relocates the index.
    pub fn new(history: &[i32], prompt: usize, limit: usize) -> Self {
        let buckets = limit.clamp(64, 65536).next_power_of_two();
        let mut index = Self {
            heads: vec![0; buckets],
            links: Vec::with_capacity(limit.saturating_sub(KEY - 1)),
            prompt,
            cautious_until: 0,
            pending: None,
            trust: Trust::default(),
            attempts: 0,
            hits: 0,
            resumed: 0,
            mixed: 0,
            last_copied: false,
            carried: None,
        };
        index.extend(history);
        index
    }

    fn bucket(&self, key: &[i32]) -> usize {
        let h = key
            .iter()
            .fold(0u32, |h, &v| (h ^ v as u32).wrapping_mul(0x9e37_79b1));
        ((h >> 16) as usize) & (self.heads.len() - 1)
    }

    // Compare actual IDs on every hash hit. Different keys share only the head
    // table. A repeated filler phrase cannot bury another key under all its repeats.
    fn find(&self, history: &[i32], key: &[i32], bucket: usize) -> (usize, usize) {
        let mut previous = 0;
        let mut end = self.heads[bucket] as usize;
        while end != 0 && &history[end - KEY..end] != key {
            previous = end;
            end = self.links[end - KEY].other as usize;
        }
        (previous, end)
    }

    pub(super) fn extend(&mut self, history: &[i32]) {
        for end in self.links.len() + KEY..=history.len() {
            let key = &history[end - KEY..end];
            let bucket = self.bucket(key);
            let (prev, older) = self.find(history, key, bucket);
            let other = if older == 0 {
                0
            } else {
                self.links[older - KEY].other
            };
            self.links.push(Link {
                other,
                older: older as u32,
            });
            if prev == 0 {
                self.heads[bucket] = end as u32;
            } else {
                self.links[prev - KEY].other = end as u32;
            }
        }
    }

    /// Select at most one complete row. A tie goes to the most recent source.
    fn lookup(&mut self, history: &[i32], k: usize) -> Option<Match> {
        self.extend(history);
        let n = history.len();
        let key = history.last_chunk::<KEY>()?;
        let (_, mut end) = self.find(history, key, self.bucket(key));
        // A run of short, local repeats must not exhaust the search
        // before a longer match outside the live attention window.
        let oldest = n.saturating_sub(DRAFT_WINDOW);
        let mut left = [CANDIDATES; 2];
        let mut best = if n < self.cautious_until { LONG } else { KEY };
        let mut row = None;
        while end != 0 {
            let far = end < oldest;
            let remaining = &mut left[usize::from(far)];
            if *remaining == 0 {
                if far || oldest <= KEY {
                    break;
                }
            } else if end + k <= n {
                *remaining -= 1;
                let mut matched = KEY;
                while matched < end.min(MAX_MATCH)
                    && history[n - 1 - matched] == history[end - 1 - matched]
                {
                    matched += 1;
                }
                if matched >= best && (end + k <= self.prompt || matched >= LONG) {
                    row = Some(Match { end, len: matched });
                    if matched == MAX_MATCH {
                        break;
                    }
                    best = matched + 1;
                }
            }
            end = self.links[end - KEY].older as usize;
        }
        row
    }

    /// Expose the ungated lookup for comparison with an independent scan.
    pub fn candidate<'a>(&mut self, history: &'a [i32], k: usize) -> Option<&'a [i32]> {
        let m = self.lookup(history, k)?;
        Some(&history[m.end..m.end + k])
    }

    /// Begin with the all-copy price. The scheduler removes that discount
    /// for everyone if even one live sequence needs the neural draft.
    pub fn propose<'a>(&mut self, history: &'a [i32], k: usize) -> Option<&'a [i32]> {
        self.pending = Some(Pending::Neural(k));
        self.trust.score_shadow(history);
        let m = self.lookup(history, k)?;
        // Compare the next source token, not the beginning of the match
        // or the prompt length. A pause can move an old source out of view.
        let from_start = self.trust.follows_start(history.len(), self.prompt, m);
        let minimum = if from_start {
            KEY
        } else if history.len() - m.end > DRAFT_WINDOW {
            FAR_MATCH
        } else {
            MAX_MATCH
        };
        if m.len < minimum {
            return None;
        }
        let c = Continuation {
            at: history.len(),
            source: m.end,
            width: k,
            from_start,
        };
        if !self.trust.worth(k, true) {
            self.trust.decline(c);
            return None;
        }
        self.pending = Some(Pending::Copy(c));
        Some(&history[m.end..m.end + k])
    }

    /// Price experiment. Apply the normal seven-token rule first. Only
    /// extend that very source after the preceding copy carried in full.
    pub fn propose_carried<'a>(&mut self, history: &'a [i32]) -> Option<&'a [i32]> {
        let short = self.propose(history, 7)?;
        if let Some(Pending::Copy(c)) = &mut self.pending
            && self.carried == Some((c.at, c.source))
            && c.source + 15 <= c.at
            && (c.source + 15 <= self.prompt || c.source >= self.prompt)
        {
            c.width = 15;
            return Some(&history[c.source..c.source + 15]);
        }
        Some(short)
    }

    fn keep_mixed(&mut self) -> bool {
        let Some(Pending::Copy(c)) = self.pending else {
            return false;
        };
        if self.trust.worth(c.width, false) {
            self.mixed += 1;
            true
        } else {
            self.pending = Some(Pending::Neural(c.width));
            self.trust.decline(c);
            false
        }
    }

    /// Called once after the target chooses the accepted prefix, including a zero hit.
    pub fn observe(&mut self, accepted: usize) {
        self.carried = None;
        match self.pending.take() {
            Some(Pending::Copy(c)) => {
                if accepted == c.width && matches!(accepted, 7 | 15) {
                    self.carried = Some((c.at + accepted + 1, c.source + accepted + 1));
                }
                self.trust.copies.add(c.width, accepted);
                self.attempts += 1;
                self.hits += accepted;
                if accepted * 2 < c.width {
                    self.cautious_until = c.at + accepted + 1 + CAUTION;
                } else if c.from_start {
                    self.trust.resume = Some((c.at + accepted, c.source + accepted));
                }
                self.last_copied = true;
            }
            Some(Pending::Neural(width)) => {
                self.trust.neural.add(width, accepted);
                if self.last_copied {
                    self.resumed += 1;
                    self.last_copied = false;
                }
            }
            None => {}
        }
    }

    pub(super) fn finish(&self, id: u64) {
        tracing::info!(
            "Q4_COPY request={id} rows={} accepted={} resumed={} mixed={}",
            self.attempts,
            self.hits,
            self.resumed,
            self.mixed
        );
    }
}

impl ContinuousScheduler {
    pub(super) fn chat_index(
        &self,
        req: &GenerateRequest,
        generated: usize,
        cached: usize,
    ) -> Option<Box<ChatCopy>> {
        if !self.copy_drafts || !req.vision_images.is_empty() {
            return None;
        }
        let prompt = req.prompt_tokens.len().saturating_sub(generated);
        let limit = self
            .max_context
            .min(prompt.saturating_add(req.sampling.max_tokens));
        // Cold text is indexed as prefill chunks complete. On a cache hit,
        // seed the skipped prefix now, before the first decode round.
        Some(Box::new(ChatCopy::new(
            &req.prompt_tokens[..cached],
            prompt,
            limit,
        )))
    }

    /// Reserve wide geometry only after the actual proposal is known.
    /// No speculative work has launched when a short row is chosen.
    pub(super) fn carried_proposal(&mut self, rows: &[usize], k: usize) -> Option<Vec<CopyDraft>> {
        let &[i] = rows else { return None };
        if !self.copy_wide
            || k != 7
            || self.running.len() != 1
            || self.has_active_lane_jobs()
            || self.free_gdn_slots.len() < 16
        {
            return None;
        }
        let seq = &self.running[i];
        if !seq.req.sampling.is_pure_greedy()
            || seq.req.token_mask.is_some()
            || seq.kv_len.saturating_add(16) > self.max_context
            || seq
                .req
                .sampling
                .max_tokens
                .saturating_sub(seq.generated_tokens.len())
                < 16
            || self.extra_kv_blocks_needed(seq.req.id, seq.kv_len, 16) > self.kv_pool.free_blocks()
        {
            return None;
        }
        let seq = &mut self.running[i];
        let ids = seq.chat_copy.as_mut()?.propose_carried(&seq.all_tokens);
        Some(
            ids.into_iter()
                .map(|ids| CopyDraft {
                    row: 0,
                    ids: ids.to_vec(),
                })
                .collect(),
        )
    }

    pub(super) fn chat_proposals(&mut self, rows: &[usize], k: usize) -> Vec<CopyDraft> {
        let mut copies = Vec::new();
        if self.copy_drafts {
            for (row, &i) in rows.iter().enumerate() {
                let seq = &mut self.running[i];
                if let Some(index) = &mut seq.chat_copy
                    && let Some(ids) = index.propose(&seq.all_tokens, k)
                {
                    copies.push(CopyDraft {
                        row,
                        ids: ids.to_vec(),
                    });
                }
            }
            if copies.len() < rows.len() {
                copies.retain(|copy| {
                    self.running[rows[copy.row]]
                        .chat_copy
                        .as_mut()
                        .is_some_and(|index| index.keep_mixed())
                });
            }
        }
        copies
    }
}

#[cfg(test)]
mod tests {
    use super::ChatCopy;

    #[test]
    fn wide_requires_the_same_continuation_and_a_full_copy() {
        for hits in 0..=7 {
            let mut h: Vec<_> = (1..=96).collect();
            let mut index = ChatCopy::new(&h, h.len(), 256);
            h.extend(1..=6);
            assert_eq!(index.propose_carried(&h), Some(&h[6..13]));
            index.observe(hits);
            h.extend(7..=7 + hits as i32);
            let next = index.propose_carried(&h);
            if hits < 7 {
                assert!(next.is_none_or(|row| row.len() == 7));
            } else {
                assert_eq!(next, Some(&h[14..29]));
                index.observe(15);
                h.extend(15..=30);
                assert_eq!(index.propose_carried(&h), Some(&h[30..45]));
                index.observe(14);
                h.extend(31..=45);
                assert_eq!(index.propose_carried(&h), Some(&h[45..52]));
            }
        }
    }

    #[test]
    fn wide_needs_fifteen_available_and_the_right_bonus() {
        let mut h: Vec<_> = (1..=28).collect();
        let mut index = ChatCopy::new(&h, h.len(), 128);
        h.extend(1..=6);
        assert_eq!(index.propose_carried(&h), Some(&h[6..13]));
        index.observe(7);
        h.extend(7..=14);
        assert_eq!(index.propose_carried(&h), Some(&h[14..21]));
        let mut h: Vec<_> = (1..=96).collect();
        let mut index = ChatCopy::new(&h, h.len(), 256);
        h.extend(1..=6);
        assert!(index.propose_carried(&h).is_some());
        index.observe(7);
        h.extend(7..=13);
        h.push(55);
        assert!(index.propose_carried(&h).is_none());
    }

    #[test]
    fn copy_drafts_require_full_known_row_and_limit_failed_source() {
        let mut h: Vec<_> = (1..=20).collect();
        let mut index = ChatCopy::new(&h, h.len(), 128);
        h.extend(1..=6);
        assert_eq!(index.propose(&h, 7), Some(&[7, 8, 9, 10, 11, 12, 13][..]));
        index.observe(0);
        h.push(33);
        h.extend(2..=7);
        assert_eq!(index.propose(&h, 3), None);
        index.observe(3);
        h.extend(8..=13);
        assert_eq!(index.candidate(&h, 3), Some(&[14, 15, 16][..]));
        assert_eq!(index.propose(&h, 3), None);
        index.observe(3);
        h.extend([20, 21, 22, 23, 24, 25]);
        h.extend(3..=8);
        assert_eq!(index.candidate(&h, 1), Some(&[9][..]));
        assert_eq!(index.propose(&h, 1), None);
        let mut short = (1..=7).collect::<Vec<_>>();
        short.extend(1..=6);
        assert_eq!(
            ChatCopy::new(&short, 13, 32).propose(&short, 7),
            Some(&[7, 1, 2, 3, 4, 5, 6][..])
        );
        short.remove(6);
        assert_eq!(ChatCopy::new(&short, 12, 32).propose(&short, 7), None);
    }

    #[test]
    fn copy_drafts_distinguish_answers_and_choose_longest_then_latest() {
        let mut h: Vec<_> = (1..=19).collect();
        let mut index = ChatCopy::new(&[], 0, 128);
        h.extend(1..=6);
        assert!(index.propose(&h, 7).is_none());
        h.extend(7..=12);
        assert_eq!(
            index.candidate(&h, 7),
            Some(&[13, 14, 15, 16, 17, 18, 19][..])
        );
        let mut ties: Vec<_> = (1..=9).collect();
        ties.extend(2..=7);
        ties.extend([22, 23, 24]);
        let mut index = ChatCopy::new(&ties, ties.len(), 128);
        ties.extend(2..=7);
        assert_eq!(index.candidate(&ties, 1), Some(&[22][..]));
        ties.extend(1..=7);
        assert_eq!(index.candidate(&ties, 1), Some(&[8][..]));
    }

    #[test]
    fn a_late_frame_is_not_the_start_of_a_quote() {
        let mut h: Vec<i32> = (1..=128).collect();
        let mut index = ChatCopy::new(&h, h.len(), 512);
        h.push(500);
        h.extend(1..=64);
        assert_eq!(index.propose(&h, 7), None);
        index.observe(3);
        h.extend(65..=70);
        assert_eq!(
            index.propose(&h, 7),
            Some(&[71, 72, 73, 74, 75, 76, 77][..])
        );
    }

    #[test]
    fn repeated_bad_copies_stop_even_on_long_matches() {
        let mut h: Vec<i32> = (1..=128).collect();
        let mut index = ChatCopy::new(&h, h.len(), 512);
        h.extend(1..=70);
        assert!(index.propose(&h, 7).is_some());
        index.observe(0);
        h.push(500);
        assert!(index.propose(&h, 7).is_none());
        index.observe(6);
        h.extend(1..=70);
        // With one perfect prior and one zero, copies expect 4.5
        // delivered at 90% cost. Neural delivered seven.
        assert_eq!(index.propose(&h, 7), None);
    }

    #[test]
    fn copy_discount_requires_every_row_and_declined_probe_waits_for_confirmed_text() {
        let mut h: Vec<i32> = (1..=128).collect();
        let mut index = ChatCopy::new(&h, h.len(), 512);
        index.trust.neural.add(7, 6);
        index.trust.copies.add(7, 4);
        h.extend(1..=6);
        // 6.5 / 0.9 > 7, but 6.5 / 1 < 7.
        assert!(index.propose(&h, 7).is_some());
        assert!(!index.keep_mixed());
        index.observe(2);
        assert_eq!((index.attempts, index.mixed), (0, 0));
        assert_eq!(index.trust.neural.total().accepted, 8);
        h.extend(7..=12);
        index.trust.score_shadow(&h);
        assert_eq!(index.trust.copies.total().accepted, 4);
        h.push(13);
        index.trust.score_shadow(&h);
        index.trust.score_shadow(&h);
        assert_eq!(index.trust.copies.total().accepted, 11);
        assert_eq!(index.trust.copies.total().proposed, 14);
    }

    #[test]
    fn copy_rate_recovers_and_ages_out_old_widths() {
        let mut t = super::Trust::default();
        t.neural.add(7, 6);
        t.copies.add(7, 0);
        for _ in 0..3 {
            // 4.5, 5.67 and 6.25 all fall below 0.9 * 7.
            assert!(!t.worth(7, true));
            t.copies.add(7, 7);
        }
        assert!(t.worth(7, true)); // 6.6
        assert!(!t.worth(7, false));
        for _ in 0..5 {
            t.copies.add(1, 1);
        }
        assert_eq!(t.copies.total().proposed, 3 * 7 + 5);
        assert_eq!(t.copies.total().accepted, 3 * 7 + 5);
        assert!(t.worth(1, false));
    }

    #[test]
    fn copy_boundary_moves_with_both_ends_and_a_pause() {
        // Prompt positions 0..160 contain the quoted source. At end 12
        // the proposed token 13 is exactly at the oldest visible position.
        let mut h: Vec<i32> = (1..=160).collect();
        h.resize(2_000, 1001);
        let mut index = ChatCopy::new(&h, h.len(), 4096);
        h.extend(501..=548);
        h.extend(1..=12);
        assert_eq!(h.len() - 12, 2048);
        assert!(index.propose(&h, 7).is_none());
        index.observe(6);
        h.extend(13..=19);
        assert_eq!(h.len() - 19, 2048);
        assert!(index.propose(&h, 7).is_none());
        index.observe(0);
        h.push(777);
        h.extend(20..=31);
        assert_eq!(h.len() - 31, 2049);
        assert_eq!(
            index.propose(&h, 7),
            Some(&[32, 33, 34, 35, 36, 37, 38][..])
        );
    }

    #[test]
    fn copy_longer_far_source_beats_near_repeats_but_loses_a_tie() {
        for repeats in [1, 9] {
            let mut h: Vec<i32> = (1..=48).collect();
            h.resize(2400, 1001);
            for _ in 0..repeats {
                h.extend(7..=12);
                h.extend(80..=88);
            }
            let mut index = ChatCopy::new(&h, h.len(), 4096);
            h.push(501);
            h.extend(1..=12);
            assert_eq!(
                index.propose(&h, 7),
                Some(&[13, 14, 15, 16, 17, 18, 19][..])
            );
        }
        let mut h: Vec<i32> = (1..=48).collect();
        h.resize(2400, 1001);
        h.extend(1..=12);
        h.extend(80..=88);
        let mut index = ChatCopy::new(&h, h.len(), 4096);
        h.push(501);
        h.extend(1..=12);
        assert_eq!(
            index.candidate(&h, 7),
            Some(&[80, 81, 82, 83, 84, 85, 86][..])
        );
        assert!(index.propose(&h, 7).is_none());
    }

    #[test]
    fn copy_far_matches_still_respect_recent_failures() {
        let mut h: Vec<i32> = (1..=128).collect();
        h.resize(2400, 1001);
        let mut index = ChatCopy::new(&h, h.len(), 4096);
        index.trust.copies.add(7, 0);
        index.trust.neural.add(7, 6);
        h.push(333);
        h.extend(1..=12);
        assert!(index.propose(&h, 7).is_none());
        assert!(index.trust.shadow.is_some());
    }

    #[test]
    fn copy_remote_eight_is_width_independent() {
        for k in [1, 3, 7] {
            let mut h: Vec<i32> = (1..=128).collect();
            h.resize(2300, 1001);
            let mut index = ChatCopy::new(&h, h.len(), 4096);
            h.push(400);
            h.extend(1..=7);
            assert!(index.propose(&h, k).is_none());
            index.observe(0);
            h.push(8);
            assert_eq!(index.propose(&h, k), Some(&h[8..8 + k]));
        }
    }

    #[test]
    fn copy_near_resume_needs_a_leading_source() {
        for from_start in [true, false] {
            let mut h: Vec<i32> = (1..=200).collect();
            let mut index = ChatCopy::new(&h, h.len(), 1024);
            if !from_start {
                h.push(400);
            }
            h.extend(1..=70);
            assert!(index.propose(&h, 7).is_some());
            index.observe(7);
            h.extend(71..=78);
            h.push(500);
            h.extend(79..=84);
            assert_eq!(index.propose(&h, 7).is_some(), from_start);
        }
    }

    #[test]
    fn copy_leading_passage_keeps_its_six_token_start_even_when_far() {
        let mut h: Vec<i32> = (1..=50).collect();
        h.resize(5000, 1001);
        let mut index = ChatCopy::new(&h, h.len(), 8192);
        h.extend(1..=6);
        assert_eq!(index.propose(&h, 7), Some(&[7, 8, 9, 10, 11, 12, 13][..]));
    }
}
