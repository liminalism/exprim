//! Bounded counterfactual stream encodes for the explicit maximum-compression
//! exact preset. Discovery is heuristic; acceptance uses serialized bytes of
//! complete candidate streams, never a differing-pixel count as the final cost.
use super::super::{Jbig2Encoder, PageData, SymbolCostTrial, SymbolOptimizationMetrics};
use super::dictionary::{
    EncodedDictionarySegments, canonicalize_for_config, encode_symbol_dictionary_segments_staged,
};
use super::planning::{
    GlobalDictBucket, GlobalDictPlan, plan_page_iaex_subset, planned_local_dict_segment_count,
};
use super::residual::MAX_RESIDUAL_REGIONS;
use super::types::{PlannedDocument, PlannedPageLayout, RefinementPlan, SymbolDictLayout};
use crate::jbig2classify::{
    FamilyBucketKey, compute_symbol_signature, family_bucket_key_for_symbol,
    family_bucket_neighbors,
};
use crate::jbig2comparator::Comparator;
use crate::jbig2structs::{FileHeader, PdfDictionaryPolicy, Segment, SegmentType};
use anyhow::Result;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeSet;
use std::io::{self, Write};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Choice {
    Dictionary,
    Refinement { reference: usize, dx: i32, dy: i32 },
    Generic,
    Substitution { reference: usize },
}

struct Trial {
    document: PlannedDocument,
    bytes: usize,
    feasible: bool,
    global_symbols: usize,
    local_symbols: usize,
    exact_instances: usize,
    refined_instances: usize,
    generic_instances: usize,
    substituted_instances: usize,
}

/// Online correction of shortlist estimates using *earlier* complete-stream
/// observations. Keep family/single and refinement/substitution policies apart:
/// fixed signaling and allocation overheads differ. This model only schedules
/// trials; measured bytes and resource feasibility remain authoritative.
#[derive(Default)]
struct CostCalibration {
    errors: std::collections::BTreeMap<(&'static str, u8), Vec<i64>>,
    samples: usize,
}

impl CostCalibration {
    fn key(kind: &'static str, policy: PdfDictionaryPolicy) -> (&'static str, u8) {
        (
            kind,
            match policy {
                PdfDictionaryPolicy::AllGlobal => 0,
                PdfDictionaryPolicy::SharedGlobal => 1,
                PdfDictionaryPolicy::SharedGlobalWithLocal => 2,
            },
        )
    }

    fn predict(&self, kind: &'static str, policy: PdfDictionaryPolicy, raw: i64) -> i64 {
        let Some(errors) = self.errors.get(&Self::key(kind, policy)) else {
            return raw;
        };
        raw.saturating_sub(errors[errors.len() / 2])
    }

    fn observe(
        &mut self,
        kind: &'static str,
        policy: PdfDictionaryPolicy,
        raw: i64,
        measured: i64,
    ) {
        let errors = self.errors.entry(Self::key(kind, policy)).or_default();
        let error = raw.saturating_sub(measured);
        let position = errors
            .binary_search(&error)
            .unwrap_or_else(|position| position);
        errors.insert(position, error);
        self.samples += 1;
    }
}

fn family_kind(substitution: bool) -> &'static str {
    if substitution {
        "family + direct substitution"
    } else {
        "family + refinement"
    }
}

fn choice_kind(choice: Choice) -> &'static str {
    match choice {
        Choice::Generic => "generic residual",
        Choice::Substitution { .. } => "direct substitution",
        _ => "reference + refinement",
    }
}

fn referenced_symbols(choices: &[Choice]) -> FxHashSet<usize> {
    choices
        .iter()
        .filter_map(|choice| match *choice {
            Choice::Refinement { reference, .. } | Choice::Substitution { reference } => {
                Some(reference)
            }
            _ => None,
        })
        .collect()
}

#[derive(Default)]
struct ByteCount(usize);
impl Write for ByteCount {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len())
            .ok_or_else(|| io::Error::other("encoded size overflow"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Trial {
    fn preferable_to(&self, best: &Self) -> bool {
        (self.feasible && !best.feasible)
            || (self.feasible == best.feasible && self.bytes < best.bytes)
    }
}

impl Choice {
    fn reference(self, symbol: usize) -> Option<usize> {
        match self {
            Self::Dictionary => Some(symbol),
            Self::Refinement { reference, .. } | Self::Substitution { reference } => {
                Some(reference)
            }
            Self::Generic => None,
        }
    }
}

/// The dictionary policies every proposal is measured under, in order.
const TRIAL_POLICIES: [PdfDictionaryPolicy; 3] = [
    PdfDictionaryPolicy::AllGlobal,
    PdfDictionaryPolicy::SharedGlobal,
    PdfDictionaryPolicy::SharedGlobalWithLocal,
];

/// A family's shared `(reference, substitution)`.
type FamilyKey = (usize, bool);

/// A family's members: each target with its score and choice.
type FamilyMembers = Vec<(usize, u32, Choice)>;

/// Symbols that share a reference and representation.
type CandidateFamily = (FamilyKey, FamilyMembers);

/// Groups the near candidates by reference and representation, keeping
/// the groups of two or more members.
fn candidate_families(near_candidates: &[Vec<(u32, Choice)>]) -> Vec<CandidateFamily> {
    let mut families: std::collections::BTreeMap<FamilyKey, FamilyMembers> = Default::default();
    for (target, candidates) in near_candidates.iter().enumerate() {
        for &(score, choice) in candidates {
            let Some(reference) = choice.reference(target) else {
                continue;
            };
            families
                .entry((reference, matches!(choice, Choice::Substitution { .. })))
                .or_default()
                .push((target, score, choice));
        }
    }
    families
        .into_iter()
        .filter(|(_, members)| members.len() >= 2)
        .collect()
}

/// The state of the measured search: the current choice per symbol, the
/// best complete trial so far, the report and the cost calibration.
struct TrialSearch {
    choices: Vec<Choice>,
    best: Trial,
    report: SymbolOptimizationMetrics,
    calibration: CostCalibration,
}

/// A coordinated change of a family's members to one reference.
struct FamilyProposal {
    reference: usize,
    kind: &'static str,
    choices: Vec<Choice>,
    estimate: i64,
}

/// A change of one target's representation, with its rough gain estimate.
struct TargetProposal {
    target: usize,
    choice: Choice,
    estimate: Option<i64>,
}

impl<'a> Jbig2Encoder<'a> {
    fn encode_exact_trial(
        &mut self,
        choices: &[Choice],
        policy: PdfDictionaryPolicy,
        include_header: bool,
    ) -> Result<Trial> {
        let mut spans = vec![0usize; self.global_symbols.len()];
        let mut raw_spans = vec![0usize; self.global_symbols.len()];
        let page_references: Vec<BTreeSet<usize>> = self
            .pages
            .iter()
            .map(|page| {
                let mut seen_raw = BTreeSet::new();
                let mut references = BTreeSet::new();
                for instance in &page.symbol_instances {
                    seen_raw.insert(instance.symbol_index);
                    if let Some(r) = choices[instance.symbol_index].reference(instance.symbol_index)
                    {
                        references.insert(r);
                    }
                }
                for &symbol in &references {
                    spans[symbol] += 1;
                }
                for &symbol in &seen_raw {
                    raw_spans[symbol] += 1;
                }
                references
            })
            .collect();
        let base_globals: Vec<_> = spans
            .iter()
            .enumerate()
            .filter(|&(_, &span)| {
                span > 0 && (policy == PdfDictionaryPolicy::AllGlobal || span > 1)
            })
            .map(|(index, _)| index)
            .collect();
        let base_global_set: FxHashSet<usize> = base_globals.iter().copied().collect();
        let refined_globals: Vec<usize> = if self.config.uses_v064_symbol_optimizations() {
            choices
                .iter()
                .enumerate()
                .filter_map(|(sym, choice)| match *choice {
                    Choice::Refinement { reference, .. }
                        if base_global_set.contains(&reference)
                            && (policy == PdfDictionaryPolicy::AllGlobal
                                || raw_spans[sym] > 1) =>
                    {
                        Some(sym)
                    }
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut refinements: Vec<_> = choices
            .iter()
            .map(|choice| match *choice {
                Choice::Refinement { reference, dx, dy } => Some(RefinementPlan {
                    prototype_input_index: reference,
                    refinement_dx: dx,
                    refinement_dy: dy,
                }),
                _ => None,
            })
            .collect();

        let mut global_segments = Vec::new();
        let mut next = self.next_segment_number;
        let global_plan = self.encode_trial_global_plan(
            &base_globals,
            &refined_globals,
            choices,
            &mut refinements,
            &mut next,
            &mut global_segments,
        )?;
        self.global_dict_segment_numbers = global_segments.iter().map(|s| s.number).collect();

        let mut pages = Vec::with_capacity(self.pages.len());
        let page_start = next;
        let mut local_count = 0;
        let (
            mut exact_instances,
            mut refined_instances,
            mut generic_instances,
            mut substituted_instances,
        ) = (0, 0, 0, 0);
        for (page_index, references) in page_references.iter().enumerate() {
            if self.state.pdf_mode {
                next = page_start;
            }
            let page_number = if self.state.pdf_mode {
                1
            } else {
                page_index as u32 + 1
            };
            let base_locals: Vec<_> = if policy == PdfDictionaryPolicy::SharedGlobalWithLocal {
                references
                    .iter()
                    .copied()
                    .filter(|&index| global_plan.combined_sym_to_pos[index] == u32::MAX)
                    .collect()
            } else {
                Vec::new()
            };
            let (locals, local_dict_layout) = self.build_trial_local_dict_layout(
                &self.pages[page_index],
                &base_locals,
                choices,
                &global_plan.combined_sym_to_pos,
                &mut refinements,
            )?;

            let only_locals = references
                .iter()
                .all(|&index| global_plan.combined_sym_to_pos[index] == u32::MAX);
            let use_generic_region = references.is_empty()
                || (policy == PdfDictionaryPolicy::SharedGlobal && only_locals)
                || (only_locals
                    && locals.len() <= 2
                    && self.pages[page_index].symbol_instances.len() <= 2
                    && locals
                        .iter()
                        .map(|&index| {
                            self.estimate_local_symbol_gain(&self.pages[page_index], index)
                        })
                        .sum::<i64>()
                        <= 0);
            let mut residual = BTreeSet::new();
            let mut substitution_remaps = FxHashMap::default();
            for instance in &self.pages[page_index].symbol_instances {
                let reference = choices[instance.symbol_index].reference(instance.symbol_index);
                let generic = use_generic_region
                    || reference.is_none()
                    || (policy == PdfDictionaryPolicy::SharedGlobal
                        && reference.is_some_and(|index| {
                            global_plan.combined_sym_to_pos[index] == u32::MAX
                        }));
                if generic {
                    residual.insert(instance.symbol_index);
                    generic_instances += 1;
                } else if let Choice::Substitution { reference } = choices[instance.symbol_index] {
                    substitution_remaps.insert(instance.symbol_index, reference);
                    substituted_instances += 1;
                } else if matches!(choices[instance.symbol_index], Choice::Refinement { .. }) {
                    refined_instances += 1;
                } else {
                    exact_instances += 1;
                }
            }
            let residual_vec: Vec<usize> = residual.into_iter().collect();
            let page_info_segment_number = next;
            next += 1;
            let iaex_subset = if use_generic_region {
                None
            } else {
                plan_page_iaex_subset(
                    &self.pages[page_index],
                    &residual_vec,
                    &substitution_remaps,
                    local_dict_layout.as_ref(),
                    &global_plan,
                    &self.config,
                    self.pages.len(),
                )
            };
            let local_seg_count = planned_local_dict_segment_count(
                local_dict_layout.as_ref(),
                iaex_subset.is_some(),
                &self.config,
            );
            let mut local_dict_segment_numbers = Vec::with_capacity(local_seg_count);
            for _ in 0..local_seg_count {
                local_dict_segment_numbers.push(next);
                next += 1;
            }
            if !use_generic_region {
                local_count += locals.len();
            }
            let region_segment_number = next;
            next += 1;
            let residual_region_segment_number = if residual_vec.is_empty() || use_generic_region {
                None
            } else {
                let number = next;
                next += if self.config.pack_residuals {
                    MAX_RESIDUAL_REGIONS as u32
                } else {
                    1
                };
                Some(number)
            };
            let end_of_page_segment_number = next;
            next += 1;
            let layout = PlannedPageLayout {
                page_index,
                page_number,
                page_info_segment_number,
                local_dict_segment_numbers,
                local_dict_layout,
                region_segment_number,
                residual_region_segment_number,
                end_of_page_segment_number,
                local_symbols: locals,
                residual_symbols: residual_vec,
                residual_anchor_remaps: substitution_remaps,
                use_generic_region,
            };
            pages.push(
                self.build_planned_page_with_plan(&layout, &global_plan, &refinements)?
                    .page,
            );
        }
        let (global_bitmap_bytes, global_dictionary_pixels) =
            super::super::resources::dictionary_storage(
                &self.global_symbols,
                &global_plan.combined_sym_to_pos,
            );
        let document = PlannedDocument {
            file_header: include_header.then_some(FileHeader {
                organisation_type: false,
                unknown_n_pages: false,
                n_pages: pages.len() as u32,
            }),
            global_segments,
            pages,
            eof_segment: Some(Segment {
                number: next,
                seg_type: SegmentType::EndOfFile,
                deferred_non_retain: false,
                retain_flags: 0,
                page_association_type: 2,
                referred_to: vec![],
                page: None,
                payload: vec![],
            }),
            next_segment_number: next + 1,
            global_bitmap_bytes,
            global_dictionary_pixels,
        };
        let mut count = ByteCount::default();
        if let Some(header) = &document.file_header {
            count.write_all(&header.to_bytes())?;
        }
        for segment in document
            .global_segments
            .iter()
            .chain(document.pages.iter().flat_map(|page| &page.segments))
        {
            segment.write_into(&mut count)?;
        }
        if !self.state.pdf_mode
            && let Some(eof) = &document.eof_segment
        {
            eof.write_into(&mut count)?;
        }
        let resources = super::super::DocumentResourceMetrics::from_plan(&document)?;
        let feasible = self
            .config
            .decoder_resource_limits
            .check(&resources)
            .is_ok();
        Ok(Trial {
            document,
            feasible,
            bytes: count.0,
            global_symbols: base_globals.len() + refined_globals.len(),
            local_symbols: local_count,
            exact_instances,
            refined_instances,
            generic_instances,
            substituted_instances,
        })
    }

    fn encode_trial_global_plan(
        &self,
        base_globals: &[usize],
        refined_globals: &[usize],
        choices: &[Choice],
        refinements: &mut [Option<RefinementPlan>],
        next: &mut u32,
        global_segments: &mut Vec<Segment>,
    ) -> Result<GlobalDictPlan> {
        if base_globals.is_empty() {
            let empty_map = vec![u32::MAX; self.global_symbols.len()];
            return Ok(GlobalDictPlan::from_single(None, &empty_map, 0));
        }
        let total_globals = base_globals.len() + refined_globals.len();
        let (hot_bases, cold_bases) =
            if self.config.uses_v064_symbol_optimizations() && total_globals > 64 {
                let k_hot = if total_globals <= 128 { 32 } else { 64 };
                let mut ranked = base_globals.to_vec();
                ranked.sort_by_key(|&idx| {
                    (
                        std::cmp::Reverse(self.symbol_usage[idx]),
                        std::cmp::Reverse(self.symbol_page_count[idx]),
                        idx,
                    )
                });
                let split = k_hot.min(ranked.len());
                (ranked[..split].to_vec(), ranked[split..].to_vec())
            } else {
                (base_globals.to_vec(), Vec::new())
            };

        let hot_set: FxHashSet<usize> = hot_bases.iter().copied().collect();
        let mut hot_refs = Vec::new();
        let mut cold_refs = Vec::new();
        for &sym in refined_globals {
            if let Choice::Refinement { reference, .. } = choices[sym] {
                if hot_set.contains(&reference) {
                    hot_refs.push(sym);
                } else {
                    cold_refs.push(sym);
                }
            }
        }

        let hot_bucket = self.encode_trial_global_bucket(
            &hot_bases,
            &hot_refs,
            choices,
            refinements,
            next,
            global_segments,
        )?;
        let cold_bucket = if cold_bases.is_empty() && cold_refs.is_empty() {
            None
        } else {
            Some(self.encode_trial_global_bucket(
                &cold_bases,
                &cold_refs,
                choices,
                refinements,
                next,
                global_segments,
            )?)
        };

        let mut combined_sym_to_pos = vec![u32::MAX; self.global_symbols.len()];
        for (idx, &pos) in hot_bucket.sym_to_pos.iter().enumerate() {
            if pos != u32::MAX {
                combined_sym_to_pos[idx] = pos;
            }
        }
        let mut combined_exported_count = hot_bucket.exported_count;
        if let Some(cold) = &cold_bucket {
            for (idx, &pos) in cold.sym_to_pos.iter().enumerate() {
                if pos != u32::MAX {
                    combined_sym_to_pos[idx] = combined_exported_count + pos;
                }
            }
            combined_exported_count += cold.exported_count;
        }
        Ok(GlobalDictPlan {
            hot: Some(hot_bucket),
            cold: cold_bucket,
            combined_sym_to_pos,
            combined_exported_count,
        })
    }

    fn encode_trial_global_bucket(
        &self,
        bases: &[usize],
        refs_in_bucket: &[usize],
        choices: &[Choice],
        refinements: &mut [Option<RefinementPlan>],
        next: &mut u32,
        global_segments: &mut Vec<Segment>,
    ) -> Result<GlobalDictBucket> {
        let mut bucket_indices = Vec::with_capacity(bases.len() + refs_in_bucket.len());
        bucket_indices.extend_from_slice(bases);
        bucket_indices.extend_from_slice(refs_in_bucket);
        let symbols: Vec<_> = bucket_indices
            .iter()
            .map(|&index| &self.global_symbols[index])
            .collect();

        let staged = if refs_in_bucket.is_empty() {
            let layout = SymbolDictLayout {
                export_input_indices: canonicalize_for_config(&symbols, &self.config),
                refinements: vec![None; symbols.len()],
                ..Default::default()
            };
            let encoded = self.symbol_dictionary_for(&bucket_indices, &layout)?;
            EncodedDictionarySegments {
                payloads: vec![encoded.payload],
                input_to_exported_pos: encoded.input_to_exported_pos,
                exported_symbol_count: encoded.exported_symbol_count,
            }
        } else {
            let layout =
                build_trial_staged_layout(&bucket_indices, bases.len(), choices, &symbols, &self.config);
            for &sym in refs_in_bucket {
                refinements[sym] = None;
            }
            encode_symbol_dictionary_segments_staged(&symbols, &self.config, &layout)?
        };

        let mut sym_to_pos = vec![u32::MAX; self.global_symbols.len()];
        for (input, &position) in staged.input_to_exported_pos.iter().enumerate() {
            if position != u32::MAX {
                sym_to_pos[bucket_indices[input]] = position;
            }
        }
        let mut prev_seg: Option<u32> = None;
        for payload in staged.payloads {
            let seg_num = *next;
            *next += 1;
            let referred_to = prev_seg.map_or_else(Vec::new, |p| vec![p]);
            global_segments.push(Segment {
                number: seg_num,
                seg_type: SegmentType::SymbolDictionary,
                deferred_non_retain: false,
                retain_flags: 0,
                page_association_type: 2,
                referred_to,
                page: None,
                payload,
            });
            prev_seg = Some(seg_num);
        }
        let text_ref_segment = prev_seg.unwrap_or(0);
        Ok(GlobalDictBucket {
            sym_to_pos,
            exported_count: staged.exported_symbol_count,
            text_ref_segment,
        })
    }

    fn build_trial_local_dict_layout(
        &self,
        page: &PageData,
        base_locals: &[usize],
        choices: &[Choice],
        global_positions: &[u32],
        refinements: &mut [Option<RefinementPlan>],
    ) -> Result<(Vec<usize>, Option<SymbolDictLayout>)> {
        if base_locals.is_empty() {
            return Ok((Vec::new(), None));
        }
        let base_set: FxHashSet<usize> = base_locals.iter().copied().collect();
        let mut refined_set = BTreeSet::new();
        if self.config.uses_v064_symbol_optimizations() {
            for inst in &page.symbol_instances {
                let s = inst.symbol_index;
                if global_positions[s] == u32::MAX
                    && let Choice::Refinement { reference, .. } = choices[s]
                    && base_set.contains(&reference)
                {
                    refined_set.insert(s);
                }
            }
        }
        let mut all_locals = base_locals.to_vec();
        all_locals.extend(refined_set.iter().copied());
        let symbols: Vec<_> = all_locals
            .iter()
            .map(|&index| &self.global_symbols[index])
            .collect();
        if refined_set.is_empty() {
            let layout = SymbolDictLayout {
                export_input_indices: canonicalize_for_config(&symbols, &self.config),
                refinements: vec![None; symbols.len()],
                ..Default::default()
            };
            return Ok((all_locals, Some(layout)));
        }
        for &sym in &refined_set {
            refinements[sym] = None;
        }
        let layout =
            build_trial_staged_layout(&all_locals, base_locals.len(), choices, &symbols, &self.config);
        Ok((all_locals, Some(layout)))
    }

    pub(crate) fn plan_optimized_exact_document(
        &mut self,
        include_header: bool,
    ) -> Result<PlannedDocument> {
        self.begin_trial_memo();
        let planned = self.plan_measured_trials(include_header);
        self.end_trial_memo();
        planned
    }

    fn plan_measured_trials(&mut self, include_header: bool) -> Result<PlannedDocument> {
        self.config
            .validate_exact_symbol_mode()
            .map_err(anyhow::Error::msg)?;
        let started = Instant::now();
        let mut report = SymbolOptimizationMetrics::default();
        let choices = vec![Choice::Dictionary; self.global_symbols.len()];
        let best = self.run_dictionary_controls(&choices, include_header, &mut report)?;
        report.baseline_bytes = report
            .trials
            .iter()
            .map(|trial| trial.encoded_bytes)
            .min()
            .unwrap_or(best.bytes);

        let (buckets, keys) = self.candidate_family_buckets();
        let mut targets: Vec<_> = (0..self.global_symbols.len()).collect();
        targets.sort_by_key(|&index| {
            (
                self.symbol_usage[index] > 2,
                std::cmp::Reverse(
                    self.global_symbols[index].width * self.global_symbols[index].height,
                ),
                index,
            )
        });
        let mut comparator = Comparator::default();
        let limit = self.config.symbol_trial_limit;
        let mut near_candidates = vec![Vec::new(); choices.len()];
        for &target in &targets {
            if limit == 4 {
                break;
            }
            let mut candidates = match keys[target] {
                Some(key) => self.refinement_candidates(
                    target,
                    key,
                    &buckets,
                    &choices,
                    &mut comparator,
                    &mut report,
                ),
                None => Vec::new(),
            };
            candidates.sort_by_key(|candidate| candidate.0);
            candidates.truncate(2);
            if self.config.optimize_lossy_symbols {
                let substitutions = self.lossless_substitutions(target, &candidates);
                candidates.extend(substitutions);
            }
            near_candidates[target] = candidates;
        }

        let mut search = TrialSearch {
            choices,
            best,
            report,
            calibration: CostCalibration::default(),
        };
        self.run_family_trials(&mut search, &near_candidates, limit, include_header)?;
        self.run_cliff_eviction_trials(&mut search, limit, include_header)?;
        self.run_target_trials(
            &mut search,
            targets,
            &near_candidates,
            limit,
            include_header,
        )?;
        let TrialSearch {
            choices,
            mut best,
            mut report,
            calibration,
        } = search;

        let generic = self.encode_exact_trial(
            &vec![Choice::Generic; choices.len()],
            PdfDictionaryPolicy::AllGlobal,
            include_header,
        )?;
        report.generic_bytes = generic.bytes;
        report.trials.push(SymbolCostTrial {
            symbol: None,
            representation: "whole-page generic control",
            policy: PdfDictionaryPolicy::AllGlobal,
            estimated_gain_bytes: None,
            raw_estimated_gain_bytes: None,
            measured_gain_bytes: Some(best.bytes as i64 - generic.bytes as i64),
            encoded_bytes: generic.bytes,
            meets_resource_limits: generic.feasible,
        });
        if generic.preferable_to(&best) {
            best = generic;
        }
        report.selected_bytes = best.bytes;
        report.exact_instances = best.exact_instances;
        report.refined_instances = best.refined_instances;
        report.generic_instances = best.generic_instances;
        report.substituted_instances = best.substituted_instances;
        report.calibration_samples = calibration.samples;
        self.global_dict_segment_numbers = best
            .document
            .global_segments
            .iter()
            .map(|segment| segment.number)
            .collect();
        self.metrics.symbol_stats.global_symbol_count = best.global_symbols;
        self.metrics.symbol_stats.local_symbol_count = best.local_symbols;
        self.metrics.symbol_stats.symbols_exported = best.global_symbols + best.local_symbols;
        self.metrics.symbol_mode.planning += started.elapsed();
        self.metrics.optimization = report;
        Ok(best.document)
    }

    /// Measures the all-dictionary choice under every policy and returns the
    /// preferable trial.
    fn run_dictionary_controls(
        &mut self,
        choices: &[Choice],
        include_header: bool,
        report: &mut SymbolOptimizationMetrics,
    ) -> Result<Trial> {
        let mut best: Option<Trial> = None;
        for policy in TRIAL_POLICIES {
            let trial = self.encode_exact_trial(choices, policy, include_header)?;
            report.trials.push(SymbolCostTrial {
                symbol: None,
                representation: "dictionary control",
                policy,
                estimated_gain_bytes: None,
                raw_estimated_gain_bytes: None,
                measured_gain_bytes: None,
                encoded_bytes: trial.bytes,
                meets_resource_limits: trial.feasible,
            });
            if best.as_ref().is_none_or(|best| trial.preferable_to(best)) {
                best = Some(trial);
            }
        }
        best.ok_or_else(|| anyhow::anyhow!("three dictionary control trials produced no result"))
    }

    /// Buckets the symbols eligible for fuzzy comparison by family key, and
    /// returns the key of each symbol.
    fn candidate_family_buckets(
        &self,
    ) -> (
        FxHashMap<FamilyBucketKey, Vec<usize>>,
        Vec<Option<FamilyBucketKey>>,
    ) {
        // Bucket indices in usage order so candidate budgets are spent on the
        // most reusable anchors first. Large components remain eligible for
        // generic coding but do not trigger expensive fuzzy comparisons.
        let mut by_usage: Vec<_> = (0..self.global_symbols.len()).collect();
        by_usage.sort_by_key(|&index| (std::cmp::Reverse(self.symbol_usage[index]), index));
        let mut buckets: FxHashMap<FamilyBucketKey, Vec<usize>> = FxHashMap::default();
        let mut keys = vec![None; self.global_symbols.len()];
        for &index in &by_usage {
            let symbol = &self.global_symbols[index];
            if symbol.width > 256 || symbol.height > 256 || self.symbol_pixel_counts[index] <= 1 {
                continue;
            }
            let signature = compute_symbol_signature(symbol);
            let key = family_bucket_key_for_symbol(symbol, &signature);
            keys[index] = Some(key);
            buckets.entry(key).or_default().push(index);
        }
        (buckets, keys)
    }

    /// Compares the target with the more-used dictionary symbols near its
    /// family bucket, within the candidate budget, and returns each match as
    /// a scored refinement proposal.
    fn refinement_candidates(
        &self,
        target: usize,
        key: FamilyBucketKey,
        buckets: &FxHashMap<FamilyBucketKey, Vec<usize>>,
        choices: &[Choice],
        comparator: &mut Comparator,
        report: &mut SymbolOptimizationMetrics,
    ) -> Vec<(u32, Choice)> {
        let mut candidates = Vec::new();
        let mut visited = FxHashSet::default();
        for neighbor in family_bucket_neighbors(key) {
            let Some(bucket) = buckets.get(&neighbor) else {
                continue;
            };
            for &reference in bucket {
                if reference == target || !visited.insert(reference) {
                    continue;
                }
                if visited.len() > self.config.symbol_candidate_limit {
                    return candidates;
                }
                if choices[reference] != Choice::Dictionary
                    || (self.symbol_usage[reference], std::cmp::Reverse(reference))
                        < (self.symbol_usage[target], std::cmp::Reverse(target))
                {
                    continue;
                }
                let symbol = &self.global_symbols[target];
                let max_error = (symbol.width * symbol.height
                    / self.config.match_tolerance.max(1) as usize)
                    .max(2) as u32;
                report.candidate_comparisons += 1;
                let Some(result) = comparator.compare_for_refine_family(
                    symbol,
                    &self.global_symbols[reference],
                    max_error,
                    2,
                    1,
                ) else {
                    continue;
                };
                candidates.push((
                    result.total_err + (result.dx.unsigned_abs() + result.dy.unsigned_abs()) * 3,
                    Choice::Refinement {
                        reference,
                        dx: result.dx,
                        dy: result.dy,
                    },
                ));
            }
        }
        candidates
    }

    /// The unshifted refinement candidates that may instead substitute the
    /// reference outright: same size, within the error limit and preserving
    /// topology.
    fn lossless_substitutions(
        &self,
        target: usize,
        candidates: &[(u32, Choice)],
    ) -> Vec<(u32, Choice)> {
        candidates
            .iter()
            .filter_map(|&(score, choice)| {
                let Choice::Refinement {
                    reference,
                    dx: 0,
                    dy: 0,
                } = choice
                else {
                    return None;
                };
                let source = &self.global_symbols[target];
                let prototype = &self.global_symbols[reference];
                if (source.width, source.height) != (prototype.width, prototype.height) {
                    return None;
                }
                let errors: u32 = source
                    .packed_words()
                    .iter()
                    .zip(prototype.packed_words())
                    .map(|(left, right)| (left ^ right).count_ones())
                    .sum();
                (errors <= self.config.symbol_substitution_error_limit
                    && super::topology::substitution_preserves_topology(source, prototype))
                .then_some((score, Choice::Substitution { reference }))
            })
            .collect()
    }

    /// Measures coordinated family proposals: a family can win jointly even
    /// when moving any one member alone loses.
    fn run_family_trials(
        &mut self,
        search: &mut TrialSearch,
        near_candidates: &[Vec<(u32, Choice)>],
        limit: usize,
        include_header: bool,
    ) -> Result<()> {
        // Refinement has a fixed text-region signaling cost. A family can win
        // jointly even when moving any one member alone loses. Measure these
        // coordinated proposals before greedy per-symbol changes.
        let mut families = candidate_families(near_candidates);
        let family_budget = search.report.trials.len() + ((limit - 4) / 2).min(18);
        while !families.is_empty() && search.report.trials.len() < family_budget {
            let referenced = referenced_symbols(&search.choices);
            families.retain(|((reference, _), members)| {
                search.choices[*reference] == Choice::Dictionary
                    && members
                        .iter()
                        .filter(|&&(target, _, choice)| {
                            search.choices[target] != choice && !referenced.contains(&target)
                        })
                        .take(2)
                        .count()
                        == 2
            });
            if families.is_empty() {
                break;
            }
            let selected = self.most_promising_family(&families, &search.calibration);
            let ((reference, substitution), members) = families.swap_remove(selected);
            if search.choices[reference] != Choice::Dictionary {
                continue;
            }
            let mut proposal = search.choices.clone();
            let mut estimate = 0;
            let mut changed = 0;
            for (target, score, choice) in members {
                if search.choices[target] == choice || referenced.contains(&target) {
                    continue;
                }
                proposal[target] = choice;
                estimate += self.global_symbols[target]
                    .width
                    .saturating_mul(self.global_symbols[target].height)
                    .div_ceil(8) as i64
                    - score as i64;
                changed += 1;
            }
            if changed < 2 {
                continue;
            }
            let family = FamilyProposal {
                reference,
                kind: family_kind(substitution),
                choices: proposal,
                estimate,
            };
            self.measure_family_proposal(search, &family, family_budget, include_header)?;
        }
        Ok(())
    }

    /// The index of the family with the highest calibrated gain over all
    /// policies, ties broken towards the lower reference and refinement.
    fn most_promising_family(
        &self,
        families: &[CandidateFamily],
        calibration: &CostCalibration,
    ) -> usize {
        families
            .iter()
            .enumerate()
            .max_by_key(|(_, ((reference, substitution), members))| {
                let raw = members
                    .iter()
                    .map(|&(target, score, _)| {
                        self.global_symbols[target]
                            .width
                            .saturating_mul(self.global_symbols[target].height)
                            .div_ceil(8) as i64
                            - score as i64
                    })
                    .sum::<i64>();
                let predicted = TRIAL_POLICIES
                    .iter()
                    .map(|&policy| calibration.predict(family_kind(*substitution), policy, raw))
                    .max()
                    .unwrap();
                (
                    predicted,
                    std::cmp::Reverse(*reference),
                    std::cmp::Reverse(*substitution),
                )
            })
            .unwrap()
            .0
    }

    /// Encodes a family proposal under each policy while the family budget
    /// lasts, adopting it whenever it beats the best trial.
    fn measure_family_proposal(
        &mut self,
        search: &mut TrialSearch,
        family: &FamilyProposal,
        family_budget: usize,
        include_header: bool,
    ) -> Result<()> {
        for policy in TRIAL_POLICIES {
            if search.report.trials.len() >= family_budget {
                break;
            }
            let kind = family.kind;
            let prediction = search.calibration.predict(kind, policy, family.estimate);
            let trial = self.encode_exact_trial(&family.choices, policy, include_header)?;
            let measured = search.best.bytes as i64 - trial.bytes as i64;
            search
                .calibration
                .observe(kind, policy, family.estimate, measured);
            search.report.trials.push(SymbolCostTrial {
                symbol: Some(family.reference),
                representation: kind,
                policy,
                estimated_gain_bytes: Some(prediction),
                raw_estimated_gain_bytes: Some(family.estimate),
                measured_gain_bytes: Some(measured),
                encoded_bytes: trial.bytes,
                meets_resource_limits: trial.feasible,
            });
            if trial.preferable_to(&search.best) {
                search.best = trial;
                search.choices = family.choices.clone();
            }
        }
        Ok(())
    }

    /// Batch `k=1` singleton eviction across `2^b -> 2^b` `IAID` cliff crossings
    /// and tiny low-value singletons (S7).
    fn run_cliff_eviction_trials(
        &mut self,
        search: &mut TrialSearch,
        limit: usize,
        include_header: bool,
    ) -> Result<()> {
        if search.report.trials.len() >= limit.saturating_sub(1) {
            return Ok(());
        }
        let referenced = referenced_symbols(&search.choices);
        let dict_count = if self.config.uses_v064_symbol_optimizations() {
            search
                .choices
                .iter()
                .filter(|c| matches!(c, Choice::Dictionary | Choice::Refinement { .. }))
                .count()
        } else {
            search
                .choices
                .iter()
                .filter(|&&c| c == Choice::Dictionary)
                .count()
        };
        if dict_count <= 4 {
            return Ok(());
        }

        let mut singletons: Vec<(usize, usize)> = search
            .choices
            .iter()
            .enumerate()
            .filter(|&(idx, &c)| {
                c == Choice::Dictionary && !referenced.contains(&idx) && self.symbol_usage[idx] <= 1
            })
            .map(|(idx, _)| {
                let area = self.global_symbols[idx]
                    .width
                    .saturating_mul(self.global_symbols[idx].height);
                (area, idx)
            })
            .collect();
        singletons.sort_unstable();

        let prev_pow2 = 1usize << (usize::BITS - 1 - (dict_count - 1).leading_zeros());
        let overshoot = dict_count.saturating_sub(prev_pow2);
        if overshoot > 0 && overshoot <= 16 && singletons.len() >= overshoot {
            let mut proposal = search.choices.clone();
            for &(_, idx) in singletons.iter().take(overshoot) {
                proposal[idx] = Choice::Generic;
            }
            self.measure_batch_eviction(
                search,
                &proposal,
                "IAID 2^b cliff eviction",
                limit,
                include_header,
            )?;
        }

        let tiny_singletons: Vec<usize> = singletons
            .into_iter()
            .filter(|&(area, _)| area <= 64)
            .map(|(_, idx)| idx)
            .collect();
        if tiny_singletons.len() >= 2 && search.report.trials.len() < limit.saturating_sub(1) {
            let mut proposal = search.choices.clone();
            for idx in tiny_singletons {
                proposal[idx] = Choice::Generic;
            }
            self.measure_batch_eviction(
                search,
                &proposal,
                "batch k=1 singleton eviction",
                limit,
                include_header,
            )?;
        }
        Ok(())
    }

    fn measure_batch_eviction(
        &mut self,
        search: &mut TrialSearch,
        proposal: &[Choice],
        label: &'static str,
        limit: usize,
        include_header: bool,
    ) -> Result<()> {
        for policy in TRIAL_POLICIES {
            if search.report.trials.len() >= limit.saturating_sub(1) {
                break;
            }
            let trial = self.encode_exact_trial(proposal, policy, include_header)?;
            let measured = search.best.bytes as i64 - trial.bytes as i64;
            search.report.trials.push(SymbolCostTrial {
                symbol: None,
                representation: label,
                policy,
                estimated_gain_bytes: None,
                raw_estimated_gain_bytes: None,
                measured_gain_bytes: Some(measured),
                encoded_bytes: trial.bytes,
                meets_resource_limits: trial.feasible,
            });
            if trial.preferable_to(&search.best) {
                search.best = trial;
                search.choices = proposal.to_vec();
            }
        }
        Ok(())
    }

    /// Tries each target's own proposals, best calibrated estimate first,
    /// keeping a change only when the measured stream improves.
    fn run_target_trials(
        &mut self,
        search: &mut TrialSearch,
        targets: Vec<usize>,
        near_candidates: &[Vec<(u32, Choice)>],
        limit: usize,
        include_header: bool,
    ) -> Result<()> {
        for target in targets {
            if search.report.trials.len() >= limit - 1 {
                break;
            }
            // A chosen reference remains stored; changing it underneath already
            // accepted refinements would invalidate their dictionary mapping.
            if referenced_symbols(&search.choices).contains(&target) {
                continue;
            }
            let proposals = self.target_proposals(search, target, &near_candidates[target]);
            for (proposal, estimate) in proposals {
                if search.choices[target] == proposal {
                    continue;
                }
                let change = TargetProposal {
                    target,
                    choice: proposal,
                    estimate,
                };
                self.measure_target_proposal(search, &change, limit, include_header)?;
            }
        }
        Ok(())
    }

    /// The target's proposals whose reference is still a dictionary symbol,
    /// plus generic coding, ordered by best calibrated gain first.
    fn target_proposals(
        &self,
        search: &TrialSearch,
        target: usize,
        near_candidates: &[(u32, Choice)],
    ) -> Vec<(Choice, Option<i64>)> {
        let choices = &search.choices;
        // A deliberately rough shortlist estimate. Every accepted change is
        // measured with dictionaries, placements, residuals and headers in
        // the contexts in which they will actually be emitted.
        let bitmap_bytes = self.global_symbols[target]
            .width
            .saturating_mul(self.global_symbols[target].height)
            .div_ceil(8) as i64;
        let dict_count = choices
            .iter()
            .filter(|&&c| c == Choice::Dictionary)
            .count();
        let crosses_pow2 = dict_count > 2 && (dict_count - 1).is_power_of_two();
        let total_instances: usize = self.pages.iter().map(|p| p.symbol_instances.len()).sum();
        let generic_estimate = if crosses_pow2 {
            let cliff_bonus = (total_instances / 8) as i64;
            Some(cliff_bonus - (bitmap_bytes + 6))
        } else {
            None
        };
        let proposals = near_candidates.iter().copied().filter(|&(_, choice)| {
            matches!(choice, Choice::Refinement { reference, .. } | Choice::Substitution { reference } if choices[reference] == Choice::Dictionary)
        }).map(|(score, choice)| (choice, Some(bitmap_bytes - score as i64))).collect::<Vec<_>>();
        let mut proposals: Vec<_> = proposals
            .into_iter()
            .chain(std::iter::once((Choice::Generic, generic_estimate)))
            .collect();
        proposals.sort_by_key(|&(choice, raw)| {
            std::cmp::Reverse(
                raw.map(|raw| {
                    TRIAL_POLICIES
                        .iter()
                        .map(|&policy| search.calibration.predict(choice_kind(choice), policy, raw))
                        .max()
                        .unwrap_or(raw)
                })
                .unwrap_or(0),
            )
        });
        proposals
    }

    /// Encodes one target change under each policy while the trial budget
    /// lasts, keeping it only when it beats the best trial.
    fn measure_target_proposal(
        &mut self,
        search: &mut TrialSearch,
        change: &TargetProposal,
        limit: usize,
        include_header: bool,
    ) -> Result<()> {
        let target = change.target;
        for policy in TRIAL_POLICIES {
            if search.report.trials.len() >= limit - 1 {
                break;
            }
            let previous = search.choices[target];
            search.choices[target] = change.choice;
            let trial = self.encode_exact_trial(&search.choices, policy, include_header)?;
            let representation = choice_kind(change.choice);
            let prediction = change
                .estimate
                .map(|raw| search.calibration.predict(representation, policy, raw));
            let measured = search.best.bytes as i64 - trial.bytes as i64;
            if let Some(raw) = change.estimate {
                search
                    .calibration
                    .observe(representation, policy, raw, measured);
            }
            search.report.trials.push(SymbolCostTrial {
                symbol: Some(target),
                representation,
                policy,
                estimated_gain_bytes: prediction,
                raw_estimated_gain_bytes: change.estimate,
                measured_gain_bytes: Some(measured),
                encoded_bytes: trial.bytes,
                meets_resource_limits: trial.feasible,
            });
            if trial.preferable_to(&search.best) {
                search.best = trial;
            } else {
                search.choices[target] = previous;
            }
        }
        Ok(())
    }
}

fn build_trial_staged_layout(
    bucket_indices: &[usize],
    base_count: usize,
    choices: &[Choice],
    symbols: &[&crate::jbig2sym::BitImage],
    config: &crate::jbig2structs::Jbig2Config,
) -> SymbolDictLayout {
    let mut pos_in_bucket: FxHashMap<usize, usize> = FxHashMap::default();
    for (pos, &sym_idx) in bucket_indices.iter().enumerate() {
        pos_in_bucket.insert(sym_idx, pos);
    }
    let base_syms: Vec<&crate::jbig2sym::BitImage> = symbols[..base_count].to_vec();
    let export_input_indices = canonicalize_for_config(&base_syms, config);
    let mut refinements = vec![None; bucket_indices.len()];
    for (pos, &sym_idx) in bucket_indices.iter().enumerate().skip(base_count) {
        if let Choice::Refinement { reference, dx, dy } = choices[sym_idx]
            && let Some(&proto_pos) = pos_in_bucket.get(&reference)
        {
            refinements[pos] = Some(RefinementPlan {
                prototype_input_index: proto_pos,
                refinement_dx: dx,
                refinement_dy: dy,
            });
        }
    }
    SymbolDictLayout {
        export_input_indices,
        refinements,
        ..Default::default()
    }
}
