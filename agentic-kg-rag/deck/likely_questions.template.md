# Likely questions and answers

Every number below is filled in from the thesis result macros by `make questions`
(placeholders of the form kind:key in double braces, in `likely_questions.template.md`). Section numbers refer
to the final thesis. Answers do not go beyond what the thesis states.

## Method slides

**Slide 6 (three systems)**

- *Why make the router a fixed rule rather than an LLM?* So that every system makes exactly one
  model call per question; a model-based router would add a call per step and the comparison would
  partly measure routing overhead (Section 5.8).
- *Are the systems really comparable?* Same model snapshot, temperature, prompt, encoder,
  normalisation and harness; B and C have the same step budget, so a B–C difference can only come
  from traversal and its starting frontier (Sections 4.2, 6.6).

**Slide 7 (graph settings)**

- *Why is the training-split graph primary?* It contains no validation-split chain, which is the
  standard setting of a graph built without the evaluation data. The unmasked graph contains every
  evaluation question's chain by construction and is an upper bound; the masked graph also removes
  true facts (Sections 4.4, 5.2.2). It is also sparser: seed coverage {{p0:derived.kg.train.present_share}}
  against {{p0:derived.kg.devtrain.present_share}} (Section 9.1).
- *Why pool triples at all?* With only each question's own chain, the walk would usually have one
  outgoing edge, its correct next hop: choosing it would be reading the answer key (Section 5.2.1).

**Slide 8 (second-hop failure)**

- *How do you know the threshold is the cause?* Offline, from the gold bridge entity, the correct
  second edge ranked first in {{p:derived.hop2.s.q.genuine_share}} of genuine-choice questions, yet
  {{i:offline.hop2.s.q.dead_ends_below_0.45}} of {{i:offline.hop2.s.q.with_any_outgoing_edge}} second hops
  scored below 0.45, and in {{i:offline.hop2.s.q.dead_ends_correct_ranked_first}} of those the chosen edge
  would have been correct (Section 5.5.1).
- *Is that offline test realistic?* It conditions on the gold first edge, so it measures the
  mechanism after a correct first hop; live walks were not logged hop by hop (Sections 5.5.3, 9.1).

**Slide 9 (path conditioning)**

- *What about prior work that scores the path so far?* The subgraph retriever of Zhang et al.
  conditions each step on the relations expanded so far and stops at a learned END relation; MDR
  conditions on the previous passage. Both are trained. The thesis contribution is narrower: the
  measured threshold failure of a training-free walker, the training-free repair, and an evaluation
  separating the repair from the graph's contents; no report of that threshold interaction was found,
  a statement about the search only (Sections 3.3, 9.5).
- *Does conditioning on a wrong first hop hurt?* It can; failure case (b) is of that kind
  (Section 8.2).

**Slide 10 (setup)**

- *Why do some tables use original runs and others repeat runs?* Headline results (Tables 7.1–7.3 and
  the graph settings) use the original runs. Sweeps, the linker comparison and further configurations
  were produced with later code, so they are compared with the repeat runs of A, B, C and PC-C from the
  same group, as each caption states. Two identical runs differ by up to {{d:nondet.max_em_diff}} EM, so
  differences under two points are not interpreted (Section 6.5).

## Results slides

**Slide 11 (main comparison)**

- *Why does C have lower F1 than B on 2WikiMultiHopQA?* C answers that the information is unavailable
  for {{p0:2w.s.C.abstain}} of questions against {{p0:2w.s.B.abstain}} for B; those score zero on both
  metrics. B's answers, written from more passages, more often contain the right words in a longer
  string, earning F1 without EM (Section 7.1).
- *Why is the unavailable-answer rate about {{p0:2w.s.C.abstain}} for C?* When the walk dead-ends or the
  graph lacks the needed edge, the short templated context often does not contain the answer, and the
  prompt asks to answer only from the context. The rate is a phrase-match proxy not checked by hand
  (Sections 6.3, 9.2).

**Slide 12 (path conditioning end to end)**

- *Does the gain hold out of sample?* Yes: {{dci:cmp.2w.h.PCC-C.all.em}} on the held-out set (unmasked)
  and {{dci:cmp.2w.h.PCCtrain-Ctrain.all.em}} with the training-split graph (Sections 7.2, 7.3).
- *Why is θ = 0.45, and was it tuned?* It was chosen as an operating point on the evaluation sample
  before path conditioning existed. The later sweep shows it is not optimal for either system; the
  thesis does not retune it, since that would be tuning on the evaluation sample, and the held-out
  result is not subject to that selection (Sections 5.4.4, 7.2.1).

**Slide 13 (graph settings)**

- *How much of the lead is the graph containing the answer path?* PC-C − B is
  {{dci:cmp.2w.s.PCC-B.all.em}} unmasked against {{dci:cmp.2w.s.PCCtrain-B.all.em}} with the training-split
  graph: roughly half or more depends on the evaluation chains (Section 8.3).
- *So does the graph beat iterative retrieval?* Not unconditionally. In the primary setting PC-C leads
  B in EM at about {{p0:derived.tokratio.s.PCCtrain}} of B's tokens but trails in F1
  ({{dci:cmp.2w.s.PCCtrain-B.all.f1}}), and plain C has no reliable lead (Sections 7.3, 8.1).

**Slide 14 (question types)**

- *Is the comparison-type lead explained?* No. It is consistent with System C starting from both
  compared entities through gold seeds, and with System B's weakness on bridge-comparison questions
  (B − A = {{dci:cmp.2w.s.B-A.bridge_comparison.em}}); neither was isolated (Section 8.4).
- *What would settle it?* PC-C with the learned linker on the training-split graph, and Systems A and B
  given the gold seed names in their query (Section 10.2).

**Slide 15 (chain coverage)**

- *Why does PC-C beat B even where the chain is absent from the graph?* Where no gold triple is in the
  training-split graph, PC-C − B = {{dci:misc.cov.s.vsB.PCCtrain.none}}; {{p0:misc.cov.s.none_cmptype_share}}
  of that group are comparison-type questions. Why is not explained; the two candidate explanations
  are those of the comparison-type lead. The split is observational (Sections 7.5, 8.1).

**Slide 16 (accuracy against cost)**

- *Is PC-C cheaper?* It uses fewer tokens per call; end-to-end time is about the same for all systems
  (medians {{d2:2w.l.A.wall_median}}–{{d2:2w.l.B.wall_median}} s), since a call of a few hundred tokens is
  dominated by fixed overhead (Section 7.11.1). The thesis does not call it cost-efficient: in the
  primary setting it trails B in F1.

**Slide 17 (HotpotQA)**

- *What is the HotpotQA result?* C answers {{mag:cmp.hq.s.C-B.all.em}} fewer questions exactly than B,
  and path conditioning makes no measurable difference ({{dci:cmp.hq.s.PCC-C.all.em}}). Connectivity alone
  does not explain the deficit, which is about the same on linked and unlinked bridge questions
  (Section 8.5).

**Slide 18 (graph cost)**

- *What does the graph cost and when does it repay itself?* Extraction cost \${{d2:costs.extract.usd}}.
  Against B, C's token saving repays it after about {{i:costs.amort.C-B.q_tokens}} queries, but at
  {{d:costs.amort.C-B.em_gap}} lower EM: a cheaper but less accurate system, with no break-even at equal
  accuracy (Section 7.11.3). Updating gives the identical graph, with {{i:costs.update_calls.incremental}}
  extraction calls against {{i:costs.update_calls.rebuild_each}} for rebuilding after each batch
  (Section 7.11.2).

## Scope and next steps

- *Why were MuSiQue and open-collection retrieval not done?* The zeroth-review plan named MuSiQue and an
  open collection. MuSiQue ships no graph, and only one extracted graph (HotpotQA) was built and checked
  in the project; all experiments use the distractor setting, so results do not describe an open
  collection (Section 1.5).
- *What would you run next?* PC-C with the learned linker on the training-split graph; A and B given the
  gold seed names; choosing θ on held-out data or per hop; logging live walks; better extracted graphs;
  MuSiQue, open-collection retrieval and other models; stronger stopping signals (Section 10.2).
- *Does model-free stopping help?* Not here: Youden's J was {{d2:misc.adaptive_thr.2wikimultihopqa.j}}
  and adaptive C walks reached the cap in {{p0:misc.adapt.2w.Cadapt.at_cap}} of cases (Section 7.10).
