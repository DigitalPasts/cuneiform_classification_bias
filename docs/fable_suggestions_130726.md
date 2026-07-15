Question:

I want to submit a paper to this conference: https://2027.eacl.org/calls/papers/. The deadline is in 3 weeks.
I have one paper that's relatively close to being ready. It's based on a paper a submitted to a NLP class at Yale three years ago, I attached it as a pdf.
I recently finished updating the code I've prepared to process ORACC texts into a python package, available here: https://github.com/shaharspencer/oracc-parser
I want to paper to introduce the package, but primarily use the package as a case-study for studying bias based on the preprocessing parameters and on the tokenizer of the model used (like in my original paper). However, I think I should update the paper to the latest models available.
Also, at first I wanted to run Babylemmatizer to lemmatize the documents that are lacking it on the oracc corpus, to add the bias of an additional model (though a high accuracy one), but I'm not sure I'll have the time.
Do you think this is doable in three weeks? what would you suggest?

Answer:

Yes, I think it's doable — but only with disciplined scope-cutting, and the BabyLemmatizer step is the first thing to cut. Let me lay out the constraints from the CfP first, because a couple of them affect your plan directly.

**The real deadline and logistics.** Papers must be submitted through ARR by the August 2026 cycle deadline, Aug 3, 2026 — so you have exactly three weeks. Two things to note beyond the deadline itself: all authors must complete the reviewer registration form by Aug 5, and are expected to sign up to review, so budget for that obligation in September. And reviewing is double-blind, which matters for you specifically: a paper introducing `oracc-parser` linked to your personal GitHub deanonymizes you. You'll need an anonymized mirror (anonymous.4open.science is the standard route) and to cite the package/Zenodo record in a way that doesn't identify you. Also confirm the class paper was never posted anywhere that counts as publication (a course website is fine; arXiv would need declaring as a resubmission-adjacent issue — it doesn't sound like this applies).

**On feasibility.** The experimental core of your original paper is actually cheap: ~9,300 short texts, classification fine-tuning of base-size encoders. Each run is well under an hour on a Colab A100. Even a full grid of 5–6 models × 4 word levels × 3 tasks is a few days of compute you can run in the background while writing. The expensive parts are dataset regeneration, analysis, and writing — and you already have a complete draft structure, dataset documentation, and the discussion framing. So three weeks is tight but realistic *if* the scope is: rebuild dataset with oracc-parser, rerun with an updated model set, write. Not realistic if you add a new lemmatization pipeline.

**Why to cut BabyLemmatizer.** It doesn't add a comparison model — it changes your dataset, which means new QC, new provenance tracking, and a confound (model-generated vs. scholar-generated lemmatization) that deserves its own careful paper rather than a rushed subsection. And from your earlier pipeline work, you know inference on your hardware is slow. Better move: keep the "annotated-only" corpus, and add one paragraph plus a small pilot (if time allows) noting that model-generated lemmatization introduces a *second-order* bias layer — that's a genuinely nice framing for future work and reviewers will like that you identified it.

**What "updating the models" should mean.** I'd suggest:

1. Keep mBERT and CAMeLBERT for direct continuity with your earlier results (this is a strength — you can show your findings replicate on a regenerated dataset).
2. Add one or two modern multilingual encoders — mDeBERTa-v3 is the obvious choice, and XLM-R if you want a second. These are the models reviewers will expect.
3. Optionally add a single LLM baseline (few-shot prompting of an open-weight model on the test split only). This is the cheapest way to preempt the inevitable "why no LLMs in 2026?" review, and tokenizer behavior on cuneiform Unicode vs. normalization in modern LLM tokenizers is directly on-theme for your bias question. But treat this as the first thing to drop if week 2 slips.

**Framing.** I'd resist making this a "package paper with a case study attached" — thinly-scoped resource papers are exactly what the CfP's new integrity language is nervous about, and EACL explicitly welcomes papers that announce a new resource but reviewers still want one clear contribution. Flip it: the paper is about *how layers of scholarly interpretation (transliteration → lemmatization → normalization) inject modern bias into computational results on ancient corpora*, with oracc-parser as the open infrastructure that makes the study reproducible and extensible. That framing also fits the special theme remarkably well — the theme invites work on annotation frameworks and human interpretation in NLP, including how human annotation decisions shape model behavior. Your "levels of interpretation" argument is literally about human scholarly judgment embedded in training data. Consider submitting to the theme track or to Resources and Evaluation / Interpretability.

**Rough calendar:**

- *Week 1 (July 13–19):* Regenerate the dataset with oracc-parser end-to-end (this doubles as validation of the package), update class merging, freeze the corpus. Set up and smoke-test training scripts on one model.
- *Week 2 (July 20–26):* Run the full grid. While jobs run, rewrite intro/related work (VarDial, the 2023–2026 literature has moved — worth a fresh lit pass), and update methods.
- *Week 3 (July 27–Aug 2):* Results, discussion, mandatory Limitations section, responsible NLP checklist, anonymized repo, and a full read-through with at least one day of buffer. ARR desk-rejects for format violations, so leave time for the template check.

One decision worth making now: long paper (8 pages) or short (4)? Long is the right home for this given the grid of results and the bias discussion, but if week 2 goes badly, a short paper with a reduced model set is a legitimate fallback — ARR treats them as equally "real" submissions. Which were you envisioning?

Question:

I'm envisioning a long paper. I agree with you, I think I'll skip babylemmatizer for now, and do it for a second publication in a data journal like the journal of open humanities data. About the model choices - I attached another pdf of another article I'm currently working on with a group of people. It's a survey paper on machine translation for Old Assyrian. One of the results of the survey is that all the top models used ByT5 models. Given this, do you think I should keep using the same models and their tokenizers, or add more byte-level tokenizers to the mix?
Another thing I want to add is a paragraph that uses pure statistics to quantify bias between the potential word layers. Do you think that's possible/appropriate?

Answer: 

Both good instincts. Let me take them in turn.

**On models: yes, add byte-level, but design it as a contrast, not a pile-up.** Your survey paper actually hands you the motivation on a plate: ByT5 dominated the Deep Past competition precisely because byte-level encoding sidesteps subword tokenizer vocabulary, and your EACL paper is *about* the interaction between tokenizer and input representation. A byte-level model is the natural control condition — it's the model with no pretrained vocabulary bias at all. If the pretrained-language effects you found in 2023 (Arabic BERT vs. Japanese BERT vs. multilingual) shrink or vanish under byte-level encoding, that's a clean, publishable finding; if they persist, that's equally interesting because it means the effect lives in the pretraining *language* representations, not the tokenizer. Either outcome pays off.

Concretely I'd structure the model set as a small factorial rather than a longer list:

- **Subword, multilingual:** mBERT (continuity with your 2023 results) + mDeBERTa-v3 (the modern one reviewers expect)
- **Subword, language-specific:** CAMeLBERT (continuity, and your Semitic-language hypothesis)
- **Byte/character-level:** one or at most two. For classification, CANINE is the easiest fit — it's an encoder-only character-level model built for exactly this, drop-in with a classification head. ByT5 can also do classification via its encoder, and citing it directly ties your paper to the competition findings, but it's an encoder-decoder and slightly more awkward to adapt. If you only take one, I'd take ByT5-small/base encoder *because* of the survey connection, and mention CANINE in related work; if compute is comfortable, run both.

That's five or six models, same as your original paper, but now the model dimension has a hypothesis attached to it instead of being a convenience sample. Drop Japanese BERT unless you want it for continuity — you already showed the "similar script" hypothesis fails, and byte-level models make that question moot.

One practical warning: unsegmented Unicode cuneiform is brutal for byte-level models. Each cuneiform codepoint is 4 UTF-8 bytes, so a 500-sign text is ~2,000 bytes before you start, and your longer texts will blow past any reasonable max length. Truncation policy becomes a confound (are you classifying the text or its opening formula?). Decide it once, apply it uniformly across all models, and report it — reviewers in this space will look. CANINE works on Unicode codepoints rather than bytes, which softens this considerably, and is honestly a point in its favor.

**On the statistics paragraph: not only possible, it might be the best section in the paper — but "bias" needs to be operationalized or reviewers will eat it.** The risk with "quantifying bias between word levels" is conflating two different things: (a) genuine linguistic information that scholarly interpretation adds (lemmatization resolving ambiguity really does add signal — that's not bias, that's philology working), and (b) editorial fingerprints — the fact that normalization conventions differ by ORACC project, and projects correlate with period/genre/provenience, so the model may be reading *which team edited this text* rather than the text. Your paper's contribution is distinguishing these, and there are cheap, rigorous ways to do it:

1. **Mutual information between label and vocabulary, per word level.** Compute MI (or normalized MI) between class labels and token distributions at each word level. If normalization has higher MI with provenience than unsegmented Unicode does, you've quantified exactly how much "interpretive signal" the scholarly layer injects, in bits. This is your "pure statistics" paragraph and it's completely standard.
2. **The project-leakage test.** Train a trivial classifier to predict *ORACC project* from each word level. If project is much more predictable from normalization than from Unicode, that's direct evidence the interpretive layers carry editorial fingerprints. Then report MI between project and your target labels to show the confound path. This is the statistic that makes the bias claim concrete rather than gestural.
3. **The experiment that clinches it: cross-project evaluation.** Hold out entire projects (like Rank 160's held-out-publication trick in your own survey — you can even cite the parallel). If normalization's accuracy advantage over Unicode shrinks under cross-project splits, the advantage was partly editorial artifact; if it holds, it's genuine linguistic signal. This reuses your existing pipeline, costs one more grid of runs, and turns a descriptive paper into one with a causal-flavored claim.

If you want a more modern framing for (1), V-usable information (Ethayarajh et al., ICML 2022, "Understanding Dataset Difficulty with V-Usable Information") is exactly designed for "how much usable information does representation X provide model family V about label Y" — it subsumes the MI idea, is very citable at *ACL venues, and per-instance PVI scores would let you identify *which texts* are classified via editorial signal. It's a bit more work than plain MI; treat it as the upgrade if week 2 goes smoothly.

So: one statistics subsection (MI + project-leakage numbers, a table), plus cross-project splits as an evaluation condition. That combination directly answers "is it bias or is it information?" — which is the question a skeptical reviewer will ask anyway, so you may as well answer it in the paper.

Given the byte-length issue and the extra evaluation condition, it's worth freezing the design this week: which models, which truncation length, standard vs. cross-project splits. Do you want help sketching the exact experimental grid (runs × conditions) so you can sanity-check the compute budget before you commit?

Question:

thank you! I want to rerun everything from scratch, including preparing the dataset - I'm going to have more documents now, possibly a few thousands more. Since I'm creating a new dataset, I don't mind about continuity. In that case, which models + tokenizers would you recommend testing?
Also, please sketch for me the full paper outline with the statistics paragraph you suggested. I think I'll do simple MI, and cross-project splits if I have time. Add optional to section that I might not have time to get to. Then sketch a work outline - in which order I should do what (also parallel work while the models are running). I would also appreciate a sanity-check for the compute budget

Answer:

Great — a clean break makes the design simpler. Here's the full picture.

## Model + tokenizer lineup

The grid should read as *tokenizer granularity × pretraining language*, with each model earning its slot:

**Fine-tuned models (5):**

1. **mDeBERTa-v3-base** — the modern multilingual subword model; this is your headline "current model." SentencePiece, 250k vocab.
2. **XLM-R-base** — the standard multilingual subword baseline everyone knows; gives you a second point in the "multilingual subword" cell so a weird mDeBERTa result isn't unanchored. *(Optional — first to cut if compute gets tight.)*
3. **CAMeLBERT-mix** — language-specific subword; carries your Semitic-transfer hypothesis. Even without continuity as a goal, this is the interesting language-specific choice.
4. **CANINE-c** — character-level encoder, operates on Unicode *codepoints*. This matters: cuneiform signs are single codepoints to CANINE, so it handles your Unicode levels natively and elegantly.
5. **ByT5-base (encoder only + classification head)** — byte-level; directly connects to your survey's finding that byte-level models dominated Deep Past, letting you test whether that advantage extends from generation to classification.

**Baselines (keep both):** Naive Bayes and Logistic Regression. They were embarrassingly strong in 2023 and that's part of your story — plus they're free to run.

**One design decision to make before anything else: tokenizer handling for cuneiform input.** mDeBERTa, XLM-R, and CAMeLBERT almost certainly have zero cuneiform codepoints in their vocabularies — untouched, they'll map your Unicode levels to a sea of UNKs and the comparison degenerates. You have two defensible options: (a) extend each subword vocab with trained tokens per word level, as you did in 2023 (embeddings randomly initialized) — documented, consistent, keeps the full grid; or (b) leave tokenizers native and let the failure *be* the result. I'd do (a), because (b) gives you one boring finding instead of a real comparison, and CANINE/ByT5 already demonstrate the "no vocabulary needed" contrast. Either way, add a **tokenizer diagnostics table**: per model × word level, report fertility (tokens per word), UNK rate, and sequence-length distribution. It's cheap, it's descriptive glue between the tokenizer story and the results, and reviewers love it.

**Sequence-length policy:** fix max length per architecture family (e.g., 512 subword tokens / 2048 CANINE codepoints / 2048 ByT5 bytes), truncate uniformly, state it once. Since your corpus caps at 2000 words, some truncation is unavoidable at every level; the key is that it's uniform and reported.

## Paper outline (ARR long, 8pp)

1. **Introduction** — layers of scholarly interpretation in ancient-language corpora; each layer (transliteration → lemmatization → normalization) is a human annotation choice invisible to downstream NLP; research questions: (RQ1) how much label-relevant signal does each layer add, (RQ2) is that signal linguistic or editorial, (RQ3) how does tokenizer granularity interact with representation level.
2. **Background: representing cuneiform digitally** — condensed version of your 2023 §1, updated; Figure: same text at four word levels (reuse/redo your Fig. 2).
3. **Related work** — classification in cuneiform (VarDial, your own prior line), representation/tokenizer choice for ancient languages (Smidt et al., byte-level literature from your survey: Edman et al., ByT5), bias/artifact detection in NLP datasets. Fresh lit pass 2024–2026 needed.
4. **The oracc-parser package and dataset** — package design in ~half a page, dataset construction pipeline, filtering, class merging, final statistics. Zenodo + anonymized repo. This is the "resource" half of the contribution, deliberately subordinate.
5. **Quantifying interpretive signal (the statistics section)** —
   - 5.1 MI between token distributions and class labels, per word level × task. One table/heatmap. Interpretation: how many bits each interpretive layer adds toward each label.
   - 5.2 Project-leakage probe: MI between word level and *ORACC project*, plus a trivial classifier predicting project from each level; then MI(project; label) to expose the confound path.
   - *(Optional upgrade: V-usable information instead of / alongside raw MI.)*
6. **Classification experiments** — models, tokenizer handling, hyperparameters, splits. Standard stratified split; *(optional: cross-project splits as a second evaluation condition — held-out projects test whether normalization's advantage survives when editorial fingerprints can't transfer).*
7. **Results and discussion** — main grid (5 models × 4 levels × 3 tasks); tokenizer diagnostics table; per-class analysis (your Literary and West classes were the interesting failures — check whether they persist); synthesis: does byte-level encoding erase the pretrained-language effect? does normalization's advantage survive the leakage analysis?
8. **Conclusion**
9. **Limitations** (mandatory for ARR) — single language family, broad classes, truncation, vocab-extension embeddings untrained, *and whatever optional items you cut* (cross-project splits move here gracefully if undone: "we identify but do not fully control for project-level confounds").
10. **Appendices** — dataset schema, class definitions, hyperparameters, full result tables, reproducibility checklist.

Note how the optional items degrade gracefully: MI + leakage stats alone already substantiate the bias claim; cross-project splits strengthen it; V-information gilds it.

## Work plan

**Week 1 (Jul 13–19) — data and design freeze.** Regenerate the corpus with oracc-parser end-to-end (doubles as package validation — log any bugs you fix, they're package-paper material). Re-do class merging in OpenRefine for the new projects; **freeze the dataset by ~Thursday** and don't reopen it. Immediately after freeze: run the MI and project-leakage statistics — these are CPU-only, run on your laptop, and give you Section 5 before a single GPU hour is spent. In parallel: tokenizer coverage audit (an afternoon), decide vocab-extension policy, write training scripts, smoke-test one model × one level × one task end-to-end on a small GPU. Writing in parallel: Sections 2 and 4 (you know them cold), skeleton the LaTeX in the ARR template from day one.

**Week 2 (Jul 20–26) — the grid.** Launch runs batched by model (one vocab/tokenizer setup at a time; subword models first since they're fastest and validate the pipeline). While jobs run: fresh literature pass and Related Work; Introduction; Methods (§6); tokenizer diagnostics table (computable without training); results-table scaffolding so numbers drop into place. **Friday checkpoint:** if the grid finished cleanly and Section 5's stats show a leakage signal worth chasing, greenlight cross-project splits for the weekend — but restrict them (e.g., provenience + period only, or 2–3 models) rather than the full grid. If the week slipped, cut them and pre-write the Limitations paragraph instead.

**Week 3 (Jul 27–Aug 2) — analysis and writing.** Mon–Tue: results analysis, figures, per-class breakdowns. Wed–Thu: Results/Discussion prose, Conclusion, Limitations, responsible-NLP checklist. Fri: anonymized repo (anonymous.4open.science mirror; scrub name from paper, package metadata, Zenodo citation phrasing), template/format compliance check, full read-through. **Submit Aug 1–2**, keeping Aug 3 AoE as buffer, and calendar the reviewer-registration form (due Aug 5) now so it doesn't get lost post-submission.

## Compute sanity check

Corpus of roughly 10–13k short texts. Per fine-tuning run (10 epochs, batch 8–16, with eval):

- Subword models (mDeBERTa, XLM-R, CAMeLBERT), seq 512: **~20–40 min/run** on an A100
- CANINE-c, seq 2048: **~45–75 min/run**
- ByT5-base encoder, seq 2048: **~60–120 min/run** (byte sequences + larger model make this your heavy hitter)

Main grid: 3 subword × 12 runs ≈ 12–18 h; CANINE × 12 ≈ 9–15 h; ByT5 × 12 ≈ 12–24 h. **Total ≈ 35–55 A100-hours**, plus ~20% for smoke tests, reruns, and mistakes → budget **~50–65 A100-hours**. Optional cross-project splits, restricted as above, add ~10–15 h.

Practical framing: Colab Pro+ gives ~500 compute units/month and an A100 burns roughly 10–15 units/hour, so a full grid likely exceeds one subscription's allotment — plan on topping up with pay-as-you-go units, or rent an A100 on RunPod/Lambda at roughly $1.20–2.00/hr, putting the whole experiment at **~$75–130**. Two cost levers if needed: drop XLM-R (–25% of subword time) and use ByT5-small instead of base (halves your most expensive block, still makes the byte-level point). Also consider 5 epochs + early stopping instead of a fixed 10 — your 2023 curves almost certainly show convergence well before epoch 10, and it roughly halves everything.

The one thing I'd genuinely front-load is the tokenizer coverage audit and the smoke test — every unpleasant surprise in this plan (UNK collapse, OOM on byte sequences, truncation weirdness) lives there, and you want to meet it on July 15th, not July 24th.
