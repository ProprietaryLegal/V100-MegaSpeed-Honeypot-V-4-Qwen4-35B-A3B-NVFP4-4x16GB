// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Run the stock scheduler's tokenized request on local PP4. Delivery,
//! EOS, stops and masks have a single owner in scheduler::pp4_output.
use super::*;
use crate::engine::sampler::pp4::{Single, StepDraw};
use crate::request::{GenerateRequest, TokenLogprobInfo};
use crate::scheduler::pp4_output::Stream;

enum Sampling {
    Spec(Option<Draw>),
    Standard(StepDraw),
}

impl Sampling {
    fn new(req: &GenerateRequest, context: usize) -> Result<Self> {
        let tokens = &req.prompt_tokens;
        let sp = &req.sampling;
        ensure!(
            !tokens.is_empty()
                && tokens.len() < context
                && tokens.iter().all(|id| (0..248320).contains(id))
                && sp.max_tokens > 0,
            "invalid PP4 prompt or completion limit"
        );
        ensure!(
            req.lora_adapter.is_none(),
            "PP4 does not accept LoRA adapters"
        );
        ensure!(
            req.vision_images.is_empty()
                && req.mrope_positions.is_none()
                && req.mrope_position_delta == 0,
            "PP4 supports text only. Remove images and vision coordinates"
        );
        if req.token_mask.is_some()
            || sp.logprobs
            || sp.top_logprobs > 0
            || sp.has_penalties_or_bias()
            || sp.ignore_eos
            || fit(tokens.len(), sp.max_tokens, context).is_err()
        {
            return Ok(Self::Standard(StepDraw::new(
                sp,
                tokens,
                req.token_mask.clone(),
            )?));
        }
        let mut params = sp.clone();
        params.stop_strings.clear();
        params.stop_token_ids.clear();
        params.n = 1;
        let draw = Draw::new(&params, tokens.len())?;
        Ok(Self::Spec((!draw.greedy()).then_some(draw)))
    }
}

impl LocalEngine {
    pub(crate) fn slot(&self) -> usize {
        self.region.slot
    }
    pub(crate) fn capacity(&self) -> usize {
        self.region.context
    }
    pub(crate) fn keeps_nothing(&self) -> bool {
        self.catalog.is_empty()
    }
    pub(crate) fn hit_len(&self, ids: &[i32]) -> usize {
        let common = self.catalog.common(ids);
        self.catalog
            .match_len(common, ids.len())
            .map_or(0, |s| s.rows)
    }
    pub(crate) fn open_group(
        root: &Path,
        model: &ModelConfig,
        plan: &SM70ExecutionPlan,
        tokenizer: &OnecatTokenizer,
    ) -> Result<Vec<Self>> {
        validate_model(model)?;
        for stage in 0..4 {
            WeightArena::validate_pack(&stage_dir(root, stage), 1, 4, stage)?;
        }
        let regions = regions::regions(plan)?;
        let pipes = Pipeline::group(root, model, plan)?;
        ensure!(pipes.len() == regions.len(), "wrong number of PP4 drivers");
        Ok(regions
            .into_iter()
            .zip(pipes)
            .map(|(region, pipe)| Self {
                pipe: Some(pipe),
                region,
                context: region.context,
                eos: model.eos_token_ids.clone(),
                tokenizer: tokenizer.clone(),
                generation: 0,
                catalog: prefix::Catalog::default(),
            })
            .collect())
    }

    pub(crate) fn serve_request(
        &mut self,
        req: &GenerateRequest,
        out: &mut Stream<'_>,
        on_chunk: &dyn Fn(usize),
    ) -> Result<()> {
        let mut sampling =
            Sampling::new(req, self.context).map_err(|e| InvalidRequest(e.to_string()))?;
        let prompt: Vec<_> = req.prompt_tokens.iter().map(|&id| id as u32).collect();
        let cancel = req.cancel.raw_flag();
        let pipe = self.pipe.as_ref().context("PP4 engine retired")?;
        self.generation = self
            .generation
            .checked_add(1)
            .context("PP4 generation exhausted")?;
        let key = Key {
            slot: self.slot(),
            generation: self.generation,
        };
        let hit = self.catalog.hit(&prompt);
        let cached = hit.map_or(0, |p| p.rows);
        let chat = Chat {
            on_chunk: Some(on_chunk),
            pipe,
            cached,
            key,
            eos: &self.eos,
            cancel: &cancel,
        };
        chat.active()?;
        let (draw, initial) = match &sampling {
            Sampling::Spec(d) => (d.clone(), None),
            Sampling::Standard(s) => (None, Some(s.step(out.prefix()))),
        };
        tracing::info!(
            request = req.id,
            slot = key.slot,
            cached,
            evaluated = prompt.len() - cached,
            total = prompt.len(),
            standard = initial.is_some(),
            "PP4 prompt rows"
        );
        self.catalog.clear();
        pipe.all(key, || Job::Start {
            first_page: self.region.first_page,
            hit,
            draw: draw.clone(),
            initial: initial.clone(),
        })?;
        let result = chat.run_http(&prompt, req.sampling.max_tokens, &mut sampling, out);
        match &result {
            Ok(ids) => {
                self.catalog.seal(pipe, key, &prompt, ids)?;
                // The GPU committed the accepted batch before decoding text.
                // A stop may have hidden its tail. Never offer that tail to a new user.
                self.catalog.restrict(prompt.len() + out.counts().1 - 1);
            }
            Err(e) if e.is::<Cancelled>() => {}
            Err(_) => return result.map(drop),
        }
        pipe.all(key, || Job::Release)
            .context("PP4 failed to release chat")?;
        result.map(drop)
    }
}

impl Chat<'_> {
    fn standard(&self, anchor: i32, sample: Single) -> Result<(i32, Option<TokenLogprobInfo>)> {
        let mut packet = None;
        for (stage, port) in self.pipe.ports.iter().enumerate() {
            self.active()?;
            match port.call(
                self.key,
                Job::Decode {
                    anchor,
                    sample: sample.clone(),
                    packet: packet.take(),
                },
            )? {
                Reply::Relay(p) if stage < 3 => packet = Some(p),
                Reply::Sample(id, lp) if stage == 3 => return Ok((id, lp)),
                _ => bail!("wrong PP4 decode reply from stage {stage}"),
            }
        }
        bail!("missing PP4 decode sample")
    }

    fn run_http(
        &self,
        prompt: &[u32],
        limit: usize,
        sampling: &mut Sampling,
        out: &mut Stream<'_>,
    ) -> Result<Vec<u32>> {
        let mut anchor = if self.pipe.chunks.is_some() {
            self.pipeline(prompt, &mut Observations::Ordinary)?
        } else {
            self.prompt(prompt)?
        };
        let mut lp = None;
        if !matches!(sampling, Sampling::Spec(None)) {
            let head = self.pipe.ports.last().context("PP4 missing head")?;
            let Reply::Sample(token, info) = head.call(self.key, Job::First)? else {
                bail!("missing PP4 initial sample")
            };
            anchor = token;
            lp = info;
        }
        let mut ids = vec![anchor as u32];
        if out.push(anchor, self.cached, lp, None)? {
            return Ok(ids);
        }
        if let Sampling::Standard(state) = sampling {
            state.commit(anchor)?;
            loop {
                let (id, info) = self.standard(anchor, state.step(out.prefix()))?;
                ids.push(id as u32);
                if out.push(id, self.cached, info, None)? {
                    return Ok(ids);
                }
                state.commit(id)?;
                anchor = id;
            }
        }
        let key = self.key;
        let sampled = matches!(sampling, Sampling::Spec(Some(_)));
        let mut page = Cursor {
            base: prompt.len(),
            logical: key.history()[0],
        };
        let mut prior = None;
        while ids.len() < limit {
            self.active()?;
            let left = limit - ids.len();
            if sampled && left == 1 {
                let id = self.last_sample(anchor, prior)?;
                ids.push(id as u32);
                ensure!(
                    out.push(id, self.cached, None, None)?,
                    "missing PP4 length stop"
                );
                return Ok(ids);
            }
            let cp = Checkpoint { key, page, anchor };
            self.pipe.all(key, || Job::Save(cp))?;
            let round = self.verify(left)?;
            self.active()?;
            let n = round.emitted;
            page = cp.advance(n)?;
            self.pipe.all(key, || Job::Commit { n, expected: page })?;
            prior = Some(n);
            anchor = round.verify[n - 1];
            ids.extend(round.verify[..n].iter().map(|&id| id as u32));
            for (i, &id) in round.verify[..n].iter().enumerate() {
                if out.push(id, self.cached, None, (i == 0).then_some(round.accepted))? {
                    return Ok(ids);
                }
            }
        }
        bail!("PP4 output missing length stop")
    }
}
