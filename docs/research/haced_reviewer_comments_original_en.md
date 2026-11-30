# HACED: Original Reviewer Comments

This file preserves the English review text provided in the conversation. The text for reviewers U8ak and the AI reviewer is reproduced from the supplied attachments. Some mathematical expressions were already missing from those attachments; the gaps are retained rather than reconstructed.

## Official Review: Program Committee f3wn

### Insufficient clinical grounding and validation of the core methodological contribution

Official Review by Program Committee f3wn, 13 Oct 2026, 11:02 (modified: 24 Oct 2026, 19:24)

**Paper Summary:**

HACED predicts cumulative risks of stroke, acute myocardial infarction, and acute kidney injury over five horizons from 7 to 365 days. It combines structured EHR data and clinical notes, constructs acute and chronic representations, and mixes them through patient- and horizon-conditioned gating. Training adds observation masking and several auxiliary objectives. Experiments on MIMIC-IV and MIMIC-IV-Note report improvements over the compared baselines, most clearly for stroke.

**Strengths:**

1. The paper addresses a relevant problem: adapting longitudinal clinical evidence to different prediction horizons.
2. Patient-level splits and explicit information-availability checks improve the rigor of the retrospective evaluation.
3. The evaluation covers multiple diseases and horizons, with promising reported improvements on stroke.

**Weaknesses:**

1. The clinical meaning of the 30- and 365-day stroke outputs remains insufficiently established. The evaluation uses ICD-defined outcomes, while event timing and follow-up ascertainment are not sufficiently specified in the main text. Without reported calibration or external validation, the results support forecasting recorded outcomes in this cohort more directly than reliable absolute stroke risk estimates.
2. The architecture combines standard attention, recurrent, gating, and prediction modules. Its potential contribution lies in acute-chronic decomposition and horizon-dependent composition, but the paper does not convincingly establish their added value over a simpler multi-horizon predictor using the same inputs and training objectives.
3. The acute-chronic interpretation lacks direct validation. A learned residual and a recurrent representation do not by themselves establish clinically meaningful separation. The gate behavior is partly encouraged by an imposed prior, while the prediction head directly receives both stream summaries and can operate without relying on their gated mixture. The claimed evidence decomposition therefore needs stronger support.
4. The experiments do not adequately isolate or establish the stability of the core contribution. Missing controls include residual versus ordinary recent representations, fixed versus horizon-conditioned gating, and prediction with versus without direct stream inputs. Single-run results without uncertainty estimates further limit conclusions, particularly for the small AMI and AKI improvements.

**Justification of Recommendation:**

The clinical motivation and stroke results are encouraging, but the current evidence does not sufficiently establish either the clinical meaning of the prediction task or the independent value of the proposed decomposition and routing mechanisms.

**Specific Points of Feedback for Rebuttal:**

1. What are the exact prediction timestamp, event timestamp, and follow-up rules? How are new events distinguished from pre-existing disease or repeated diagnosis coding?
2. What existing evidence supports the acute-chronic interpretation beyond the architecture and gate prior? Is the temporal encoder causally masked so that the reference state represents preceding visits?
3. Which existing comparisons isolate residualization and horizon-dependent routing under matched inputs, capacity, and auxiliary objectives?

**Rating:** 4: Ok but not good enough - rejection

**Confidence:** 4: The reviewer is confident but not absolutely certain that the evaluation is correct

## Official Review: Program Committee Fj8D

### The claimed acute–chronic decomposition is not adequately established

Official Review by Program Committee Fj8D, 12 Oct 2026, 17:05 (modified: 24 Oct 2026, 19:24)

**Paper Summary:**

HACED predicts stroke, acute myocardial infarction (AMI), and acute kidney injury (AKI) over five future horizons using structured EHR histories and clinical notes. It constructs a recurrent “chronic” stream, defines an “acute” stream as a residual relative to the preceding chronic state, and combines them through a horizon-conditioned gate. The model also uses observation masking and auxiliary losses for cumulative-risk consistency and hard-negative ranking. On a MIMIC-IV cohort, it reports the best aggregate results among the evaluated baselines, with its clearest improvement on stroke.

**Strengths:**

1. The cohort is large: 321,509 samples from 100,163 patients. The paper describes patient-level splits and a careful availability-time check for notes and other historical inputs.
2. Modeling incomplete follow-up explicitly is appropriate for cumulative prediction. The stroke improvement is meaningful in magnitude: macro-AUPRC rises from 0.1367 for the strongest baseline to 0.1595, and Recall@FPR10 rises from 0.3580 to 0.3936.
3. The paper includes several relevant baselines and component ablations, and it explicitly acknowledges that its gate coefficients are not complete causal attributions.

**Weaknesses:**

1. The central acute–chronic interpretation is not established. The chronic state is learned solely through prediction, and the acute state is the difference between a visit representation and a learned projection of the preceding state. That difference need not correspond to an acute clinical change: both networks can encode whichever features help the loss. These design choices leave a gap between the paper’s stated decomposition and what the model is shown to identify.
2. The horizon trend is partly prescribed. The gate prior explicitly favors acute weight at short horizons and chronic weight at long horizons. The matching trend in Figure 3 therefore cannot, on its own, be presented as evidence that the model discovered this clinical pattern.
3. The ablations do not isolate the proposed innovation, and several gains are uncertain. In particular, there is no direct comparison showing that residualizing against the preceding chronic state is better than a simpler recent-visit or unconstrained two-stream representation. Against the chronic-only variant, the full model’s macro-AUPRC gains are 0.0051 for stroke, 0.0038 for AMI, and 0.0026 for AKI. AMI and AKI improvements over the strongest baselines are also small, while every configuration is reported from one run without uncertainty estimates. The larger stroke gain is encouraging, but it does not resolve which design choice produced it.
4. Generalization remains untested. The tasks use one MIMIC data source and ICD-coded outcomes. No external cohort is used to assess whether the learned patterns transfer.

**Justification of Recommendation:**

The cohort construction and stroke result are strengths. Nevertheless, the paper’s main methodological claim is an acute–chronic separation that the present architecture and evidence do not verify. The missing isolation controls, single-run reporting, and limited support for gains on AMI and AKI make the case insufficient at this stage. Evidence that the proposed residual has distinct value, together with uncertainty estimates for the reported improvements, would materially affect this assessment.

**Specific Points of Feedback for Rebuttal:**

1. What evidence in the current study shows that the learned streams represent clinically acute change and persistent burden, rather than two unconstrained predictive feature sets?
2. How should Figure 3 be interpreted given that its acute-to-chronic trend is encouraged by the gate prior?
3. Are uncertainty estimates available for the AMI and AKI gains? If not, state that these differences remain unconfirmed.

**Rating:** 2: Strong rejection

**Confidence:** 5: The reviewer is absolutely certain that the evaluation is correct and very familiar with the relevant literature

## Official Review: Program Committee 7znS

### Review

Official Review by Program Committee 7znS, 31 Aug 2026, 20:10 (modified: 24 Oct 2026, 19:24)

**Paper Summary:**

The paper introduces a horizon-aware framework for multi-horizon clinical risk prediction that separates chronic evidence from acute evidence. Evaluated on a leakage-audited MIMIC-IV/MIMIC-IV-Note cohort for stroke, AMI, and AKI against eight baselines, HACED reports the best metrics on all three tasks, with the largest margin on stroke.

**Strengths:**

- Leakage-audit methodology is unusually careful: explicit admission/discharge time filtering, storetime-based note availability instead of charttime.
- Acute-stream definition as residual innovation relative to a projected chronic state, not simply "recent = acute," has clear clinical motivation.
- Hard-negative construction targets a real failure mode; reported hard-negative shares show it isn't a minor edge case.
- Horizon-level breakdown and gate-behavior analysis go beyond macro-averaged numbers and show the claimed acute-to-chronic transition directly in the routing coefficients.
- Ablations isolate each auxiliary loss and honestly report the chronic-only variant remains competitive on AKI rather than overselling every component.

**Weaknesses:**

- Absolute performance remains low for stroke and AMI, with no discussion of clinical actionability at these levels.
- Gains over the strongest baseline are large for stroke but small for AMI and AKI; the abstract and intro lead with the stroke numbers, risking an inflated impression of typical effect size.
- No significance testing anywhere, despite the paper stating "small numerical differences should not be interpreted as statistically significant", yet the results narrative rests on differences of exactly that size.

**Justification of Recommendation:**

The leakage-audit protocol and acute/chronic decomposition are conceptually sound and better justified than typical incremental EHR architecture papers, and horizon-level/gate-behavior analyses support the core claim beyond aggregate metrics. However, gains are small and untested for significance on two of three tasks, evaluation is single-cohort. These issues keep this at a borderline recommendation rather than a clear accept.

**Specific Points of Feedback for Rebuttal:**

- Can you provide bootstrap confidence intervals or multi-seed variance for Table 1, especially for AMI and AKI where margins over TFT-BCE are small?
- Do you have an ablation isolating the contribution of notes vs. structured data alone, independent of the acute/chronic decomposition?

**Rating:** 6: Marginally above acceptance threshold

**Confidence:** 3: The reviewer is fairly confident that the evaluation is correct

## Official Review: Program Committee U8ak

Official Reviewby Program Committee U8ak29 Aug 2026, 09:28 (modified: 24 Oct 2026, 19:24)Program Chairs, Area Chairs, Senior Program Committee, Program Committee U8ak, Authors, Program Committee Submitted[Revisions](https://openreview.net/revisions?id=id1i98otEh)
Paper Summary:
The paper studies multi-horizon clinical risk prediction from longitudinal electronic health records, where the evidence relevant to an event in the next few days may differ from the evidence relevant to risk over the next year. The authors argue that standard shared patient representations entangle two clinically distinct timescales: persistent chronic burden accumulated over the patient trajectory and acute change relative to the patient’s established state. The task also involves incomplete follow-up, cumulative labels that should be non-decreasing across horizons, and clinically confusable negatives that contain target-related historical evidence without a future event.
HACED first constructs a multimodal visit representation. Structured diagnosis, laboratory, missingness, timing, and demographic features are encoded per visit; the structured visit state then queries token-level embeddings from a frozen Clinical-Longformer using cross-attention, with an exact structured-only path when no eligible note is present. The fused longitudinal trajectory is processed by two pathways. A recurrent chronic stream uses a GRU and time-aware attention to aggregate persistent burden. An acute stream defines visit-level innovation as the residual between the current fused state and a projection of the preceding chronic state, followed by a learned recency penalty and attention pooling. A patient- and horizon-conditioned gate combines the two summaries separately for 7-, 30-, 90-, 180-, and 365-day prediction. The prediction head additionally receives the gated state, both original stream summaries, a horizon embedding, and a disease query.
The training objective combines observation-masked, class-weighted binary cross-entropy; an adjacent-horizon monotonicity penalty; a margin ranking loss between true positives and clinically enriched hard negatives; and a weak KL prior that favors more acute mass at short horizons and more chronic mass at long horizons. The model is evaluated on leakage-audited cohorts derived from MIMIC-IV and MIMIC-IV-Note for stroke, acute myocardial infarction (AMI), and acute kidney injury (AKI), comprising 321,509 samples from 100,163 patients. HACED reports the best macro-AUROC, macro-AUPRC, and Recall@FPR10 in all three tasks. The largest gain is on stroke; the gains on AMI and AKI are smaller. The authors conclude that explicit evidence-timescale modeling is a useful inductive bias for cumulative clinical risk prediction.
Strengths:
1. The clinical motivation is clear and well aligned with the architecture. The distinction between accumulated chronic burden and patient-relative acute innovation is more meaningful than simply equating “acute” with “recent.” In particular, using the preceding chronic state for residualization in Equations (10)–(13) is a reasonable way to define change relative to a patient-specific baseline.
2. The multimodal fusion design is thoughtful. In Section “Structured Visit Encoding and Query-Guided Note Fusion,” the structured visit state queries token-level note representations through cross-attention. Keeping structured variables as the residual anchor and retaining a strict structured-only path when a note is unavailable are sensible choices for irregular clinical data.
3. The cohort construction makes a serious effort to prevent temporal leakage. The main paper and supplementary Figure 1 explicitly require completed historical admissions, laboratories charted before both source discharge and the prediction index, and notes available before the index using storetime when present. The reported audit excludes 7,491 post-index notes and finds zero violations under the stated checks. This is an important strength for EHR prediction work.
4. The learning objective addresses real task-specific failure modes. Observation masking avoids treating insufficient follow-up as a negative label; the monotonic regularizer reflects cumulative outcomes; and the hard-negative ranking term directly targets clinically confusable histories rather than relying only on class weighting. Supplementary Table 6 and Figure 2 provide behavior-specific evaluations of the latter two components.
5. The empirical study is reasonably broad within the chosen dataset. The paper evaluates three disease targets over five horizons on a large patient-level split and compares against recurrent, graph, Transformer, multimodal, and multi-horizon baselines. Table 1 shows especially meaningful improvements for stroke, including a macro-AUPRC increase from 0.1367 to 0.1595 over TFT-BCE.
6. The paper is unusually candid about several limitations. The Discussion explicitly states that gate coefficients are regularized routing behavior rather than causal attribution, that external validation is needed, that runtime and memory were not formally evaluated, and that small differences from a single validation-selected run should not be interpreted as statistically significant. This transparency improves the credibility of the presentation even though the limitations still affect the recommendation.
Weaknesses:
1. The central acute–chronic decomposition is not empirically identified. This is the main, claim-level weakness. The architecture and objective show that two streams can improve prediction, but the experiments do not establish that the streams have actually learned the intended semantics. The ablations remove auxiliary losses or use a chronic-only representation, but there is no tightly matched control with the same multimodal encoder, parameter budget, and prediction objective that uses one shared temporal representation, nor a two-stream control whose streams are not defined as chronic and residual-acute. Consequently, the reported gain could come from additional capacity, dual pathways, the fusion design, or the auxiliary losses rather than from the claimed evidence-timescale decomposition. A stronger version should include matched controls such as a shared-backbone model, a generic two-stream model, and a recency-only acute definition, and should test stream behavior at the patient/visit level using clinically interpretable cases.
2. The gate behavior is substantially prescribed and can be bypassed by the prediction head. This directly weakens the interpretation of Figure 3. The supplement applies fixed priors throughout training, with acute mass decreasing from 0.7778 at 7 days to 0.2353 at 365 days. Figure 3 then displays a very similar acute-to-chronic transition. The main text appropriately calls this “prior-aligned,” but the result is therefore not evidence that the transition was discovered from data. More importantly, Equation (17) feeds  and  directly to the prediction head in addition to the gated mixture , so the predictor can ignore or circumvent the gate. This makes the gate coefficients neither a bottleneck nor a faithful explanation of which evidence drives the prediction. This is fixable with controls such as fixed-to-prior gates, reversed or flat priors, a gate-only prediction path, and sensitivity analyses; absent such evidence, the paper should narrow its behavioral claims.
3. Baseline and modality matching are insufficiently documented, and this could be outcome-determinative. The paper states that all methods share the cohort, temporal filtering, splits, and metric implementation, but it does not clearly state which baselines receive clinical notes, whether they use the same frozen Clinical-Longformer, whether they use the same structured-note fusion block, whether they are trained jointly across diseases/horizons, or how parameter counts and tuning budgets compare. Several listed baselines were designed for structured EHRs, while HACED uses a purpose-built multimodal fusion module and multiple auxiliary losses. Without a clear input/modality/parameter/tuning parity table or a matched backbone baseline, it is difficult to attribute the improvement to HACED’s decomposition rather than to unequal information or capacity. This is potentially fixable through clarification if the implementations were already matched; otherwise it requires additional experiments.
4. The time-to-event/censoring formulation omits important survival-analysis baselines and discussion. The task predicts cumulative incidence at ordered horizons under incomplete follow-up, which is naturally related to discrete-time hazard or survival modeling. Such models can incorporate censoring through the likelihood and guarantee monotone cumulative risk by construction rather than via a soft penalty. Relevant comparisons include DeepHit (Lee et al., AAAI 2018), Dynamic-DeepHit for longitudinal covariates (Lee et al., IEEE Transactions on Biomedical Engineering 2020), Nnet-survival/logistic-hazard modeling (Gensheimer and Narasimhan, PeerJ 2019), and neural Cox extensions such as Cox-Time (Kvamme, Borgan, and Scheel, JMLR 2019). Their absence makes it unclear whether the gains are specific to acute–chronic decomposition or partly reflect comparison against an ad hoc independent-BCE formulation. This requires either stronger positioning and justification or new baseline experiments.
5. The hard-negative construction is not reproducible enough, and the candidate pool is so broad that its meaning is unclear. The supplement gives ICD families and examples of target-like signals, but not the complete coded/procedure lists, narrative matching rules, negation handling, evidence aggregation, or pair-sampling procedure used during training. Moreover, 60.5%–84.6% of observed negatives are labeled hard-negative candidates, which is much broader than the term “hard negative” usually implies. Because both the ranking loss and the dedicated evaluation are defined by this heuristic pool, the paper should establish that the pool is genuinely enriched for clinically confusable cases and not simply a broad target-related subset. This is primarily a reproducibility and construct-validity issue and is fixable with full rule disclosure plus descriptive validation.
6. The clinical evaluation is incomplete for a risk model. The paper reports discrimination-oriented metrics only. Class-weighted BCE and pairwise ranking can change probability calibration, yet there are no Brier scores, calibration curves, calibration intercept/slope, or decision-analytic measures. External validation is also absent, and all data come from MIMIC-IV/MIMIC-IV-Note. These omissions do not invalidate the algorithmic contribution, but they limit the strength of claims about clinical risk prediction and deployment. Calibration on the current test set is fixable; external validation is a larger follow-up study.
7. Efficiency and reproducibility remain only partially characterized. The supplement provides training hyperparameters, which is helpful, but the paper does not report trainable parameter counts, training/inference time, memory use, seed policy, or implementation availability. This is a secondary weakness, but it matters because HACED adds a frozen long-note encoder, cross-attention, two temporal streams, and horizon-specific routing relative to simpler baselines.
Justification of Recommendation:
The paper has a strong clinical motivation, a thoughtful leakage-aware multimodal pipeline, a large evaluation cohort, and consistently favorable headline numbers. The stroke results in particular are promising, and the paper is clearly written and transparent about limitations.
The paper’s central claim is not merely that a larger multimodal model improves prediction, but that explicit acute–chronic evidence decomposition is the useful inductive bias. The present experiments do not isolate that mechanism: the transition shown by the gate is directly encouraged by fixed priors, the prediction head can bypass the gate, and there is no close matched-backbone control. At the same time, baseline modality parity is unclear and the smaller AMI/AKI gains are not accompanied by uncertainty estimates. These issues make the mechanistic interpretation and the general superiority claim less conclusive than the polished presentation suggests.
I would rate the paper higher if the authors could demonstrate that input modalities, model capacity, optimization, and tuning were matched across the decisive baselines; provide patient-clustered uncertainty for the reported improvements; explain and stress-test the fixed gate priors and the direct stream bypass; and either add or convincingly justify the absence of survival/hazard baselines. Even without all new experiments, a narrower claim centered on predictive utility rather than learned evidence semantics would be more defensible.
Specific Points of Feedback for Rebuttal:
1. Baseline parity. Please provide a compact table stating, for every baseline: the structured inputs used, whether clinical notes are used, the note encoder and whether it is frozen, the fusion mechanism, whether training is joint across horizons and/or diseases, trainable parameter count, and tuning budget. Clarifying that the strongest baselines had genuinely matched information and tuning could materially improve my assessment.
2. Gate priors and gate bypass. How were the exact priors in the supplement derived? Were they fixed before looking at validation/test behavior, and were they tuned separately or globally? Since Equation (17) supplies both streams directly to the prediction head, what evidence shows that predictions actually depend on the gated mixture? Please report any already available fixed-gate, flat-prior, reversed-prior, no-prior, or gate-only-path controls; if none exist, please explain how Figure 3 should be interpreted beyond confirmation that the model follows the imposed prior.
3. Joint versus task-specific training. The disease query  suggests a joint model, but the experimental description can also be read as separate disease-specific models. Please clarify exactly how many models are trained, how samples from the three diseases are batched, whether weights are shared across disease tasks, and whether each baseline follows the same joint/separate protocol.
4. Hard-negative construction. Please specify the complete rule pipeline: coded features and procedure lists, narrative extraction method, negation and rule-out handling, whether note-derived signals were produced by deterministic rules or a learned model, how positive–negative pairs are sampled in each minibatch, and whether manual/quantitative validation confirms that this very large candidate pool is more confusable than ordinary negatives.
5. Censoring/survival rationale. Please explain why masked cumulative BCE plus a monotonic penalty was chosen instead of a discrete-time hazard/survival likelihood, and what information from censoring/follow-up the current objective may discard. A clear conceptual distinction from Dynamic-DeepHit, Nnet-survival, or related models would help establish the paper’s positioning even if new experiments cannot be included in the rebuttal.
Rating: 6: Marginally above acceptance threshold
Confidence: 3: The reviewer is fairly confident that the evaluation is correct


## AI Review

AI Review
AI Reviewby AI Reviewer ()27 Jul 2026, 18:59 (modified: 24 Oct 2026, 19:24)Program Chairs, AI Reviewer, Area Chairs, Senior Program Committee, Authors, Program Committee SubmittedRevisions
Review:
Title: HACED: Horizon-Aware Acute-Chronic Evidence Decomposition for Multi-Horizon Clinical Risk Prediction

Synopsis of the paper
The paper presents HACED, a multimodal model for predicting cumulative clinical events across multiple forecast horizons. It separates longitudinal evidence into accumulated chronic burden and patient-relative acute change, then recombines these streams using a patient- and horizon-conditioned gate. The framework also incorporates incomplete-follow-up masking, monotonicity regularization, hard-negative ranking, and temporally filtered clinical notes. Evaluation covers stroke, myocardial infarction, and kidney injury using MIMIC records.

Summary of Review
HACED addresses the relevant problem that near-term deterioration and longer-term risk may depend on different evidence timescales, with residual acute modeling as its central architectural contribution. The leakage controls and horizon-specific reporting strengthen the empirical presentation. However, Table 2 shows that the chronic-only variant already captures most of the headline stroke improvement, while the objective does not ensure that the residual stream represents clinical innovation or that the gate controls predictions. Horizon-specific class weighting and incompletely specified follow-up further complicate interpretation of the outputs as cumulative risks. The stroke result is substantive, but the smaller AMI and AKI margins lack uncertainty estimates.

Strengths

Patient-relative acuity is operationalized rather than equated with recency. Equations (10)–(13) residualize each fused visit against the preceding chronic state before applying a learned recency penalty. This directly encodes the premise that a recent measurement can be routine for one patient but anomalous for another.

The temporal leakage controls address a consequential failure mode of note-based EHR prediction. The cohort construction filters completed visits, laboratories, and notes using pre-index availability, including storetime for delayed documentation, and reports excluding 7,491 post-index notes. These controls increase confidence that the multimodal representation does not use retrospectively completed documentation.

The evaluation exposes horizon-specific behavior rather than relying only on macro averages. Figure 2 shows that HACED’s AMI Recall@FPR10 advantage does not hold at the two longest horizons. This qualification is important for a method whose central motivation is horizon adaptation.

The interpretation of the routing analysis is appropriately bounded. The discussion of Figure 3 states that the transition is prior-aligned and that Equation (17) provides both streams directly to the prediction head. The paper therefore avoids presenting routing coefficients as causal attribution.

Weaknesses

Most of the headline stroke improvement is already obtained without the acute stream. Relative to Table 1’s strongest stroke baselines, Table 2’s chronic-only variant captures 78% of the full AUPRC gain (0.1544 versus 0.1367 and 0.1595), 89% of the AUC gain (0.7536 versus 0.7377 and 0.7556), and 64% of the Recall@FPR10 gain. Thus, the tables support the full framework and especially its chronic pathway more strongly than the abstract’s conclusion that explicit evidence-timescale decomposition drives the improvement.

The objective does not identify the residual as acute innovation. Equation (11) defines 
, but no prediction or reconstruction constraint makes 
 an expected next state, and no separation constraint prevents the streams from exchanging information. Equation (17) further permits the prediction head to bypass the gate, so predictive gains and gate trajectories do not establish the proposed mechanistic interpretation.

Horizon-specific weighted BCE is misaligned with the stated probability interpretation. For Equation (19), the population-optimal weighted-BCE score is 
 rather than the event probability 
. When the horizon-specific weights differ, Equation (20) compares scores on different transformed scales; the undisclosed weight values and absence of calibration therefore prevent interpreting the outputs directly as coherent cumulative probabilities.

The follow-up formulation leaves the outcome estimand insufficiently established. Equation (2) assumes that 
 makes the absence of a coded event observable, but the data section does not define how 
 is constructed or how death is handled. Masking therefore removes labels deemed unobserved without establishing complete outcome ascertainment or noninformative censoring, particularly at 365 days; censoring-aware time-to-event modeling is a relevant alternative (Steinberg et al., 2024).

The novelty discussion omits direct precedents for multi-timescale and multi-horizon clinical modeling. AdaCare explicitly captures short- and long-term clinical variations, while DeepAlerts models dependencies among multiple clinical alert horizons; neither appears in the manuscript (Ma et al., 2020; Li et al., 2020). These works do not anticipate HACED’s residual formulation, but they narrow the contribution from broad timescale-aware prediction to patient-relative residualization and horizon-specific recomposition.

The evidence for consistent superiority beyond stroke is limited by small margins and absent uncertainty. Table 1 reports AMI gains of 0.0019 AUC and 0.0069 Recall@FPR10, and AKI gains of 0.0044 AUC and 0.0040 AUPRC, from one validation-selected run without confidence intervals. At validation-selected operating points targeting 10% FPR, absolute recall is 0.3936, 0.4404, and 0.4652, so the results establish the highest observed values but not robustness or operational utility.

Suggestions for Improvement

A clinically targeted error analysis would connect the architecture to its stated failure modes. Stratifying false positives and false negatives by hard-negative status, prior target disease, note availability, history length, and forecast horizon would reveal where the decomposition changes behavior rather than only aggregate discrimination.

The contribution hierarchy could be sharpened throughout the paper. Presenting patient-relative residualization as the central contribution and observation masking, monotonicity, ranking, and gate regularization as supporting task machinery would make the relationship among hypothesis, architecture, and evidence easier to follow.

A compact task-definition schematic should precede the architecture. It could jointly define the prediction index, completed history, follow-up duration, cumulative labels, disease conditioning, and whether training is joint across diseases, reducing information readers currently reconstruct from several sections.

Additional Details and Minor Issues

Figure 3(b) does not define how “normalized note contribution” is computed, so its interpretation is not reproducible from the main text.
Figure 3(a) cannot be compared with the regularizing prior because the values of 
 are not shown; a one-line specification would make the behavioral analysis interpretable.
msmax in Equations (9) and (13) should be explicitly defined as masked softmax.
The units and normalization of 
 in Equation (12) should be distinguished from the elapsed-time features 
 in Equation (3).
Equation (21) does not specify the minibatch positive–hard-negative pair-sampling distribution.
The tolerance used for the “tolerance-aware adjacent-pair violation rate” reported with Table 2 should be stated where the statistic is introduced.
References

Li, D., Lyons, P. G., Lu, C., & Kollef, M. (2020). DeepAlerts: Deep learning based multi-horizon alerts for clinical deterioration on oncology hospital wards. Proceedings of the AAAI Conference on Artificial Intelligence, 34(1), 743–750. https://doi.org/10.1609/aaai.v34i01.5417 (ojs.aaai.org)

Ma, L., Gao, J., Wang, Y., Zhang, C., Wang, J., Ruan, W., Tang, W., Gao, X., & Ma, X. (2020). AdaCare: Explainable clinical health status representation learning via scale-adaptive feature extraction and recalibration. Proceedings of the AAAI Conference on Artificial Intelligence, 34(1), 825–832. https://doi.org/10.1609/aaai.v34i01.5427 (ojs.aaai.org)

Steinberg, E., Fries, J. A., Xu, Y., & Shah, N. H. (2024). MOTOR: A time-to-event foundation model for structured medical records. The Twelfth International Conference on Learning Representations. (proceedings.iclr.cc)

