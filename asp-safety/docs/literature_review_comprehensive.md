# Comprehensive Literature Review — ASP Safety Layer

> **Purpose.** This is the expanded systematic literature review (SLR) supporting the
> ASP Safety Layer repository. It supersedes the scope of `paper/literature.md`
> (the original 12-paper scaffold, which is preserved unchanged) without
> repeating its content verbatim. Every entry below was checked against the
> publisher / arXiv / proceedings record before inclusion; no citation in this
> file is inferred or invented.
>
> **Anchor.** Every "contrast" cell stands only on measured repository
> artifacts: `experiments/*.json`, `docs/implementation_plan_p23.md`,
> `docs/carla_harness.md`, `docs/test_coverage.md`, and the `session.md`
> ledger. Where this repository has not measured something, the cell says so.
>
> **Corpus.** 33 verified references: the 12 from `paper/literature.md`
> (E1–E12) plus 21 additions (N1–N21).
>
> **Date.** 2026-11.

---

## 1. Corpus inventory and pillar map

Pillars: **A** E2E neural planners / temporal & command conditioning ·
**B** formal traffic-rule codification (STL/MTL/LTL/RSS/rulebooks) ·
**C** ASP / non-monotonic symbolic reasoning · **D** runtime assurance,
shielding, CBFs, constrained QP/MPC repair · **E** open- vs closed-loop AV
benchmarks.

### 1.1 Existing scaffold (E1–E12, preserved from `paper/literature.md`)

| ID | Citation | Pillar |
|---|---|---|
| E1 | Sun et al. *SparseDriveV2*. ECCV 2026, arXiv:2603.29163 | A |
| E2 | Song et al. *MomAD*. CVPR 2025, pp. 22432–22441 | A |
| E3 | Dauner et al. *NAVSIM*. NeurIPS 2024 (D&B), pp. 28706–28719 | E |
| E4 | Jia et al. *Bench2Drive*. NeurIPS 2024 (D&B) | E |
| E5 | Caesar et al. *nuScenes*. CVPR 2020, pp. 11621–11631 | E |
| E6 | Althoff et al. *No More Traffic Tickets* (tutorial). Proc. IEEE 2025 | B |
| E7 | Lin et al. *Trajectory repair via SMT + reachability*. arXiv:2412.15837, 2025 | B/D |
| E8 | Huang et al. *Predictive traffic-rule compliance via RL*. arXiv:2503.22925, 2025 | B |
| E9 | Wei & AbdAlmageed. *Neuro-symbolic inductive+deductive planning*. arXiv:2603.12421, 2026 | C |
| E10 | Waite et al. *State-dependent conformal perception bounds*. PMLR 288 (NeuS 2025), pp. 127–143 | D |
| E11 | Leung et al. *Road2Code*. PMLR 288 (NeuS 2025) | C/B |
| E12 | Gebser, Kaminski, Kaufmann, Schaub. *Multi-shot ASP with clingo*. TPLP 19(1):27–82, 2019 | C |

### 1.2 Added references (N1–N21)

| ID | Citation | Pillar |
|---|---|---|
| N1 | Sun, Lin, Shi, Zhang, Wu, Zheng. *SparseDrive*. ICRA 2025, arXiv:2405.19620 | A |
| N2 | Hu et al. *Planning-oriented Autonomous Driving (UniAD)*. CVPR 2023, pp. 17853–17862, arXiv:2212.10156 | A |
| N3 | Jiang et al. *VAD: Vectorized Scene Representation*. ICCV 2023, pp. 8340–8350, DOI 10.1109/ICCV51070.2023.00766 | A |
| N4 | Chitta, Prakash, Jaeger, Yu, Renz, Geiger. *TransFuser*. IEEE TPAMI 2023, DOI 10.1109/TPAMI.2022.3200245 | A |
| N5 | Li et al. *Hydra-MDP*. 2024, arXiv:2406.06978 | A |
| N6 | Caesar et al. *nuPlan*. 2021, arXiv:2106.11810 | E |
| N7 | Dosovitskiy, Ros, Codevilla, López, Koltun. *CARLA*. CoRL 2017 | E |
| N8 | Shalev-Shwartz, Shammah, Shashua. *On a Formal Model of Safe and Scalable Self-driving Cars (RSS)*. 2017, arXiv:1708.06374 | B |
| N9 | Maler & Nickovic. *Monitoring Temporal Properties of Continuous Signals*. FORMATS/FTRTFT 2004, LNCS 3253, DOI 10.1007/978-3-540-30206-3_12 | B |
| N10 | Donzé & Maler. *Robust Satisfaction of Temporal Logic over Real-Valued Signals*. FORMATS 2010 | B |
| N11 | Maierhofer, Moosbrugger, Althoff. *Formalization of Intersection Traffic Rules in Temporal Logic*. IEEE IV 2022, DOI 10.1109/IV51971.2022.9827153 | B |
| N12 | Riedmaier, Ponn, Ludwig, Schick, Diermeyer. *Survey on Scenario-Based Safety Assessment of Automated Vehicles*. IEEE Access 2020, DOI 10.1109/ACCESS.2020.2993730 | B/E |
| N13 | Censi et al. *Liability, Ethics, and Culture-Aware Behavior Specification using Rulebooks*. ICRA 2019, arXiv:1902.09355 | B |
| N14 | Erdem, Gelfond, Leone. *Applications of Answer Set Programming*. AI Magazine 37(3):53–68, 2016, DOI 10.1609/aimag.v37i3.2678 | C |
| N15 | Alshiekh, Bloem, Ehlers, Könighofer, Niekum, Topcu. *Safe Reinforcement Learning via Shielding*. AAAI 2018, arXiv:1708.08611 | D |
| N16 | Ames, Xu, Grizzle, Tabuada. *Control Barrier Function Based Quadratic Programs for Safety Critical Systems*. IEEE TAC 2017, DOI 10.1109/TAC.2016.2638961 | D |
| N17 | Ames, Coogan, Egerstedt, Notomista, Sreenath, Tabuada. *Control Barrier Functions: Theory and Applications*. ECC 2019, DOI 10.23919/ECC.2019.8796030 | D |
| N18 | Bastani. *Safe Reinforcement Learning with Nonlinear Dynamics via Model Predictive Shielding*. ACC 2021, DOI 10.23919/ACC50511.2021.9483182 | D |
| N19 | Giacobbe, Hasanbeig, Kroening, Wijk. *Shielding Atari Games with Bounded Prescience*. AAMAS 2021, arXiv:2101.08153 | D |
| N20 | Kochdumper, Krasowski, Wang, Bak, Althoff. *Provably Safe RL via Action Projection Using Reachability Analysis and Polynomial Zonotopes*. IEEE Open J. Control Systems 2:79–92, 2023, DOI 10.1109/OJCSYS.2023.3256305 | D |
| N21 | Corso, Moss, Koren, Lee, Kochenderfer. *A Survey of Algorithms for Black-Box Safety Validation of Cyber-Physical Systems*. JAIR 72, 2021, DOI 10.1613/jair.1.12716 | E |

---

## 2. Synthesis matrix

Each row records: methodology/formulation; reported quantitative results and
runtime; key limitations as stated or as evident; and the direct contrast with
this repository. Numbers are the papers' own reported figures unless a cell is
explicitly about our artifacts.

### 2.1 Pillar A — End-to-end neural planners / temporal conditioning

| ID | Methodology | Reported results / latency | Key limitations | Contrast with `asp-safety` |
|---|---|---|---|---|
| N1 SparseDrive | Sparse perception (det+track+mapping) + parallel motion planner; hierarchical planning selection with collision-aware rescore | nuScenes L2 avg 0.61 m, collision 0.08 % (S variant); ~9 FPS | No formal rule guarantee; safety is a learned rescore, not a specification | Exactly the wrapped proposer (`src/neural_planner.py`); our shield adds the missing specification layer and the 63-rule veto |
| E1 SparseDriveV2 | Scoring over factorized path × velocity vocabulary | 92.0 PDMS (NAVSIM), 89.15 DS (Bench2Drive) | Scoring improves ranking, still no named rule guarantees | Motifs unchanged: we treat the proposer as a black box and never retrain it |
| E2 MomAD | Momentum-aware planning + TPC metric | −26 % collision vs SparseDrive on Turning-nuScenes | Statistical, not formal | Our warm N-2 walk (11.54→10.18 m) is the temporal analogue; we add explicit rule checks the metric cannot |
| N2 UniAD | Query-based unified perception/prediction/planning | 0.31 % avg collision, 0.71 m minADE; 1.8 FPS | End-to-end, no declarative spec | We consume its trajectory-type output and impose rules externally |
| N3 VAD | Fully vectorized scene representation; three instance-level planning constraints | L2 0.72 m, collision 0.22 %; 2.5× faster than UniAD | Constraints are soft learned penalties, not legal predicates | Different layer: our constraints are ASP-emitted continuous bounds with symbolic re-validation |
| N4 TransFuser | Transformer image+LiDAR fusion, imitation | −48 % collisions/km vs geometry fusion on CARLA | Imitation, no rule model | Orthogonal proposer; our CARLA harness uses the lane-plan engine, not a retrained TransFuser |
| N5 Hydra-MDP | Multi-teacher distillation (human + rule-based), multi-head decoder | Won CVPR-2024 E2E challenge; ~91 PDMS class | Rule knowledge distilled, not verifiable | Our rules stay inspectable `.lp` predicates rather than distilled weights |

### 2.2 Pillar B — Formal traffic-rule codification

| ID | Methodology | Reported results / latency | Key limitations | Contrast with `asp-safety` |
|---|---|---|---|---|
| E6 Althoff tutorial | Rule formalization + fail-safe planning + trajectory repair + runtime verification | Tutorial framing; no single benchmark | Formalism-agnostic, no ASP encoding | We instantiate the "rules + repair + runtime monitoring" template in integer ASP at 63-rule scale |
| E7 Lin et al. SMT repair | SMT + set-based reachability repair of violating trajectories | Demonstrated in sim + real vehicle | SMT cost; dense-urban real-time unproven | We replace SMT with Clingo for discrete rule logic + a NumPy projected-gradient repair, re-validated symbolically (A4: 1-shot false-fix 1.00) |
| N8 RSS | Responsibility-sensitive safety, formal safe-distance model | White-box, interpretable safety model | No national-law basis; limited rule set (distance/reaction) | Our catalog covers 15 law families including signals/VRU/turning, beyond RSS geometry |
| N9 Maler & Nickovic | STL for continuous signals + monitors | Introduces STL monitoring | Monitoring, not a rule catalog at legal granularity | We use ASP discrete predicates over a 6-step grid rather than dense-time STL |
| N10 Donzé & Maler | Quantitative STL robustness (space+time) | Robustness degree computation | Same; not a driving rule corpus | Our integer-cm squared-distance comparisons are the discrete analogue of robustness margins |
| N11 Maierhofer et al. | MTL formalization of German intersection rules; HOL predicates | Evaluated on 2000+ recorded/simulated participants | Intersection subset; needs a ground-truth map | 63 rules across 15 families; defeasible priority via `override_active/2` instead of purely temporal formulas |
| N12 Riedmaier et al. | Survey: scenario-based + formal verification for AV safety assessment | Taxonomy of scenario selection/verification | Survey, not a method | Motivates our dual evidence path (D1 tracked replay + D3 CARLA) and honest open-loop limits |
| N13 Censi et al. Rulebooks | Pre-ordered rule sets; priority resolves conflicts | Deployed on nuTonomy cars | Specification formalism, not a solver | Our priority arbitration is operand-level (`override_active/2`, threat levels), encoded and solved in Clingo |

### 2.3 Pillar C — ASP / non-monotonic symbolic reasoning

| ID | Methodology | Reported results / latency | Key limitations | Contrast with `asp-safety` |
|---|---|---|---|---|
| E12 Gebser et al. | clingo: grounding + solving, multi-shot, Python `Control` | Solver foundation | General ASP system, no driving encoding | Exactly the machinery in `checker.py` (fresh `Control`, one-shot `add`, `#show` scan); integer-cm encoding is ours |
| E9 Wei & AbdAlmageed | LLM rule extraction + ASP arbitration + KBM decoder | L2 0.57 m, collision 0.075 % (nuScenes) | LLM rule-extraction soundness unverified; preprint | We avoid LLM-extracted rules: a fixed, tested 63-rule catalog with a 73/73 firing registry |
| E11 Road2Code | LLM → Scenic program synthesis for CARLA | Real→sim scene translation | Synthesis fidelity needs validation | Our testing path is the deterministic CARLA S1–S5 + 45-run matrix, not synthesized Scenic |
| N14 Erdem et al. | Survey of ASP applications incl. robotics, planning, industrial | Breadth of ASP application evidence | Survey | Grounds the claim that ASP is a mature representation for rule-heavy planning, which we apply to AV traffic law |

### 2.4 Pillar D — Runtime assurance, shielding, CBF/QP repair

| ID | Methodology | Reported results / latency | Key limitations | Contrast with `asp-safety` |
|---|---|---|---|---|
| N15 Alshiekh et al. | Synthesized temporal-logic shield; pre- or post-agent | Safety with minimum interference | Abstract dynamics; discrete actions | We are the post-agent "correct the unsafe action" variant in continuous trajectory space |
| N16 Ames et al. CBF-QP | CBF + CLF unified in a real-time QP | Demonstrated on ACC + lane keeping | Continuous control; discrete legal exceptions awkward | Our QP consumes ASP-emitted half-spaces, then Clingo re-validates; CBFs cannot natively encode RTOR stop gates / school-guard overrides |
| N17 Ames et al. ECC | CBF theory + applications survey | — | Survey | Positions our QP as a constrained-projection relative of CBF-QP but with a symbolic bound generator |
| N18 Bastani MPS | Model-predictive shielding: learned vs backup policy | Guaranteed safety on cart-pole | Known nonlinear dynamics; backup policy needed | Our `on_failure='brake'` is the backup/emergency-hold analogue, justified by the P-23 maneuver-boundary proof |
| N19 Giacobbe et al. | Bounded-prescience explicit-state shielding for Atari | 42–43 safety properties across 30–31 games | Discrete game states | Confirms the shield pattern generalizes; our domain is continuous trajectories with a legal catalog |
| N20 Kochdumper et al. | Action projection via reachability + polynomial zonotopes, MILP | Provable safety, handles dynamic obstacles | Reachability conservatism; discrete actions | Our projection is a fast NumPy PGD onto ASP bounds; we trade the reachability guarantee for a 0.5–2 Hz trajectory-supervisor budget and re-validate symbolically |
| E10 Waite et al. | State-dependent conformal perception bounds | Tighter end-to-end guarantees | Mountain-car scale | Frames our guarantees as statistical, not absolute (we state this explicitly) |

### 2.5 Pillar E — Open-loop vs closed-loop benchmarks

| ID | Methodology | Reported results / latency | Key limitations | Contrast with `asp-safety` |
|---|---|---|---|---|
| E5 nuScenes | 1000-scene multimodal dataset | Standard L2/collision open-loop | Log-replay, no reactivity | Our D1/D2 protocols; mini split only (10 scenes) |
| E3 NAVSIM | Non-reactive closed-loop-style PDMS suite | PDMS with safety sub-metrics | Non-reactive agents | Informs our metric discussion; we do not claim PDMS scores |
| E4 Bench2Drive | Multi-ability closed-loop CARLA benchmark | 220 routes / 44 scenarios | Sim-only | Our CARLA matrix is a scripted 5-scenario pilot, not Bench2Drive-scale |
| N6 nuPlan | 1500 h, closed-loop planning benchmark | Closed-loop + reactive agents | Sim-only | Our closed-loop evidence is CARLA, scripted and seed-limited |
| N7 CARLA | Open urban driving simulator | Platform | Sim-to-real gap | The D3 harness base (0.9.15, Town10HD_Opt) |
| N21 Corso et al. | Survey of black-box safety validation | Falsification / importance sampling taxonomy | Survey | Our validity boundary: 45-run scripted matrix is behavioral evidence, not a falsification-complete claim |

---

## 3. Critical thematic analysis

### 3.1 Why ASP + projected-gradient QP versus STL/MILP or CBF-QP?

The temporal-logic line (N9, N10, N11) makes traffic law precise and monitorable,
but a fixed STL/MTL formula set must encode every rule as a timed predicate and
then be solved or monitored. Mixed-integer encodings of many rules scale poorly
in the number of rule conjunctions, and continuous-time STL monitoring is a
different computational object from "decide whether this 6-point plan violates
any of 63 named rules." CBF-QP (N16, N17) gives strong continuous guarantees but
is a control-layer construction: it is natural for keep-safe-set-invariant
constraints (lane keeping, ACC) and awkward for discrete legal exceptions such as
right-turn-on-red requiring a prior full stop (R7.1) or a school-guard override
(R9.2). Answer Set Programming (E12, N14) is a declarative, non-monotonic
language with default negation, aggregates, and priority — exactly the structure
of defeasible traffic law. Our catalog uses `override_active/2` to suppress
comfort rules (R12.1) during safety-critical braking, which a monotone STL
conjunction cannot express without hand-encoding the exception into the formula.

The measured cost of the ASP route is explicit: ~37 ms for a synthetic 20-agent
check, 83–141 ms on real map tiles, 148 ms cited in the report for the heavier map
case. Those are trajectory-supervisor numbers, not 20 Hz control numbers; we state
this rather than compare them to CBF-QP microsecond-scale control loops.

### 3.2 Why dual-head constraint emission + symbolic re-validation vs veto-only or 1-shot QP?

Veto-only shielding (N15, N19) rejects or blocks unsafe proposals; it cannot
repair a plan unless a backup policy exists (N18). A 1-shot convex QP layer over
learned or hand-tuned constraints (in the spirit of N16/N20) produces a
candidate, but there is no guarantee the candidate satisfies the discrete legal
rules, because the QP only sees the (possibly incomplete) continuous relaxation.
Our design closes that gap with three properties:

1. **The solver emits the bounds.** Each emittable rule mirrors its violation
   body minus the comparison and asserts one of eight bound heads
   (`v_max`, `v_min`, `a_max`, `x_bounds`, `y_bounds`, `x_bounds_range`,
   `y_bounds_range`, `lane_center`). The QP optimizes over the *emitted* polytope,
   not a hand-written one.
2. **Bounds are signed and one-sided.** The D2 audit found centered threat boxes
   are attractors for a closest-point optimizer (the QP pulled ego *toward* the
   lead vehicle). Converting to signed one-sided half-spaces fixed the direction.
3. **Every repair is re-validated symbolically.** The A4 ablation is the empirical
   anchor: with re-validation disabled, the raw solve returned a candidate on 8/8
   unsafe scenes and 0/8 were actually safe (false-fix rate 1.00,
   `qp_ablation_a4.json`). Re-validation is load-bearing, not ceremonial.

This is the concrete difference from a 1-shot QP repair: the loop is
ASP → QP → ASP, and the second ASP stage is the safety certificate.

### 3.3 Why open-loop parity (0.60 = 0.60) diverges into closed-loop QP superiority (0.0 % vs 13.3 %)

On the open-loop protocols the two engines are at parity: frozen dump
0.375 = 0.375, warm calibration 0.50 = 0.50, warm tracked replay 0.60 = 0.60.
This is expected given the open-loop setting: the agent context is replayed or
CV-projected and the metric is a per-scene fix/no-fix flag, which hides *how* the
trajectory was repaired. The heuristic uses fixed lateral shifts (e.g. −2.0 m in
the CARLA bridge for left-lane cut-ins) and tail-rigid drops; the QP finds a
geometrically consistent corridor. In open-loop L2/fix terms these often land on
the same fix set.

In closed loop the geometric difference becomes causal. The 45-run CARLA matrix
(S1–S5 × off/heuristic/qp × seeds 1–3) gives collision rates 40.0 % (off, 6/15),
13.3 % (heuristic, 2/15, both static-environment events) and **0.0 % (QP, 0/15)**,
with 33.3 % route completion and 437 ms mean replan wall. This mirrors the
open- vs closed-loop argument in N6 (nuPlan) and E3/E4 (NAVSIM/ Bench2Drive):
open-loop displacement metrics are not suitable for fairly evaluating long-horizon
planning because they ignore agent reaction and compounding effects. Our result is
consistent with that literature *and* honestly scoped: three seeds, kinematic
actors, lane-plan engine, and wall-cap holds, so it is behavioral evidence that the
QP shield survived the scripted hazards, not a benchmark score.

### 3.4 Honest latency and scope positioning

Our measured envelope:

| Stage | Measured | Source |
|---|---|---|
| Synthetic 20-agent check | ~37 ms | `test_performance` |
| Real map-tile check | 83–148 ms | calibration / report |
| CARLA replan wall (planner+checker+corrector) | 437 ms mean | `carla_metrics_multiseed.json` |
| Warm multi-agent corrector fallback | 2.4–3.6 s | `replay_warm_*_s29.json` |
| Pure-lane QP repair | 236 ms vs 2839 ms heuristic | `qp_ablation.json` |

This places the system as an **offline / replan-gapped trajectory supervisor**
(roughly 0.5–2 Hz with a 2 s CARLA replan cadence), not a 10–20 Hz low-level
controller. CBF-QP (N16) and reachability-based action projection (N20) live in
the control-rate regime but require a continuous model and do not encode a
63-rule legal catalog. Reaching 10–20 Hz would require: (i) incremental /
multi-shot Clingo grounding (E12) to avoid rebuilding facts each iteration,
(ii) a warm-started QP with tighter iteration caps, and (iii) a smaller bound
set at control rate with the full catalog reserved for the replan layer. We do
not claim these are done.

### 3.5 Where the closed-loop ceiling actually is (P-23, stated against N18/N20)

N18 (model predictive shielding) and N20 (action projection) both rely on a
backup/feasible set. Our P-23 proof identifies the exact analogue for trajectory
nudging: when a threat is < 5 m ahead and the lateral corridor is closed, any
hold-back bound forces reverse motion (re-firing `wrong_way` /
`discontinuous_path`), a forward stop still violates the 5 m rule, and lateral
escape is infeasible. The measured 0.375 frozen-dump ceiling is therefore a
maneuver boundary, and `on_failure='brake'` is the correct backup semantics — the
same role the recovery policy plays in N18. This is a sharper, measured version of
the general shielding caveat raised by N15 and N19.

---

## 4. Novelty positioning (bounded by evidence)

Relative to the corpus, the repository's defensible contributions are:

1. **Scale + integer discipline.** A 63-rule, 15-family catalog in 32-bit
   integer-centimeter ASP with a 73/73 firing registry (`test_rule_registry`),
   larger and more law-granular than the rule subsets in N8, N11, E7.
2. **Dual role of the symbolic layer.** ASP acts as both veto and continuous
   constraint compiler (8 bound heads), which is not the pattern in N15/N19
   (veto/action masks) or N16/N20 (constraint source is the control model).
3. **Bidirectional loop with measured necessity.** ASP → QP → ASP with the A4
   ablation quantifying why re-validation is mandatory (false-fix 1.00).
4. **Defeasible priority arbitration.** `override_active/2` encodes non-monotonic
   priority resolution in the same language as the rules (contrast N13's external
   rulebook pre-order and N11's temporal formulas).
5. **A measured open- vs closed-loop divergence.** Open-loop parity that becomes
   a closed-loop QP advantage (0/15 vs 6/15 collisions), reported with its
   limitations rather than generalized.

What we do **not** claim: real-time control-rate operation, superiority of QP
over heuristic on open-loop fix rate, statistical safety guarantees, or
generalization beyond nuScenes-mini and the scripted CARLA matrix.

---

## 5. BibTeX entries (added references)

```bibtex
@inproceedings{sparsedrive2025,
  title={SparseDrive: End-to-End Autonomous Driving via Sparse Scene Representation},
  author={Sun, Wenchao and Lin, Xuewu and Shi, Yining and Zhang, Chuang and Wu, Haoran and Zheng, Sifa},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2025},
  note={arXiv:2405.19620}
}

@inproceedings{uniad2023,
  title={Planning-oriented Autonomous Driving},
  author={Hu, Yihan and Yang, Jiazhi and Chen, Li and Li, Keyu and Sima, Chonghao and Zhu, Xizhou and Chai, Siqi and Du, Senyao and Lin, Tianwei and Wang, Wenhai and Lu, Lewei and Jia, Xiaosong and Liu, Qiang and Dai, Jifeng and Qiao, Yu and Li, Hongyang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={17853--17862},
  year={2023}
}

@inproceedings{vad2023,
  title={VAD: Vectorized Scene Representation for Efficient Autonomous Driving},
  author={Jiang, Bo and Chen, Shaoyu and Xu, Qing and Liao, Bencheng and Chen, Jiajie and Zhou, Helong and Zhang, Qian and Liu, Wenyu and Huang, Chang and Wang, Xinggang},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={8340--8350},
  year={2023},
  doi={10.1109/ICCV51070.2023.00766}
}

@article{transfuser2023,
  title={TransFuser: Imitation With Transformer-Based Sensor Fusion for Autonomous Driving},
  author={Chitta, Kashyap and Prakash, Aditya and Jaeger, Bernhard and Yu, Zehao and Renz, Katrin and Geiger, Andreas},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)},
  year={2023},
  doi={10.1109/TPAMI.2022.3200245}
}

@article{hydramdp2024,
  title={Hydra-MDP: End-to-end Multimodal Planning with Multi-target Hydra-Distillation},
  author={Li, Zhenxin and Li, Kailin and Wang, Shihao and Lan, Shiyi and Yu, Zhiding and Ji, Yishen and Li, Zhiqi and Zhu, Ziyue and Kautz, Jan and Wu, Zuxuan and Jiang, Yu-Gang and Alvarez, Jose M.},
  year={2024},
  note={arXiv:2406.06978}
}

@article{nuplan2021,
  title={nuPlan: A closed-loop ML-based planning benchmark for autonomous vehicles},
  author={Caesar, Holger and Kabzan, Juraj and Tan, Kok Seang and Fong, Whye Kit and Wolff, Eric and Lang, Alex and Fletcher, Luke and Beijbom, Oscar and Omari, Sammy},
  year={2021},
  note={arXiv:2106.11810}
}

@inproceedings{carla2017,
  title={CARLA: An Open Urban Driving Simulator},
  author={Dosovitskiy, Alexey and Ros, German and Codevilla, Felipe and L{\'o}pez, Antonio and Koltun, Vladlen},
  booktitle={Conference on Robot Learning (CoRL)},
  year={2017}
}

@article{rss2017,
  title={On a Formal Model of Safe and Scalable Self-driving Cars},
  author={Shalev-Shwartz, Shai and Shammah, Shaked and Shashua, Amnon},
  year={2017},
  note={arXiv:1708.06374}
}

@inproceedings{maler2004stl,
  title={Monitoring Temporal Properties of Continuous Signals},
  author={Maler, Oded and Nickovic, Dejan},
  booktitle={Formal Techniques, Modelling and Analysis of Timed and Fault-Tolerant Systems (FORMATS/FTRTFT)},
  series={Lecture Notes in Computer Science},
  volume={3253},
  year={2004},
  doi={10.1007/978-3-540-30206-3_12}
}

@inproceedings{donze2010robust,
  title={Robust Satisfaction of Temporal Logic over Real-Valued Signals},
  author={Donz{\'e}, Alexandre and Maler, Oded},
  booktitle={International Conference on Formal Modeling and Analysis of Timed Systems (FORMATS)},
  year={2010}
}

@inproceedings{maierhofer2022intersection,
  title={Formalization of Intersection Traffic Rules in Temporal Logic},
  author={Maierhofer, Sebastian and Moosbrugger, Paul and Althoff, Matthias},
  booktitle={IEEE Intelligent Vehicles Symposium (IV)},
  pages={1135--1144},
  year={2022},
  doi={10.1109/IV51971.2022.9827153}
}

@article{riedmaier2020survey,
  title={Survey on Scenario-Based Safety Assessment of Automated Vehicles},
  author={Riedmaier, Stefan and Ponn, Thomas and Ludwig, Dieter and Schick, Bernhard and Diermeyer, Frank},
  journal={IEEE Access},
  volume={8},
  year={2020},
  doi={10.1109/ACCESS.2020.2993730}
}

@inproceedings{censi2019rulebooks,
  title={Liability, Ethics, and Culture-Aware Behavior Specification using Rulebooks},
  author={Censi, Andrea and Slutsky, Konstantin and Wongpiromsarn, Tichakorn and Yershov, Dmitry and Pendleton, Scott and Fu, James and Frazzoli, Emilio},
  booktitle={International Conference on Robotics and Automation (ICRA)},
  year={2019},
  note={arXiv:1902.09355}
}

@article{erdem2016asp,
  title={Applications of Answer Set Programming},
  author={Erdem, Esra and Gelfond, Michael and Leone, Nicola},
  journal={AI Magazine},
  volume={37},
  number={3},
  pages={53--68},
  year={2016},
  doi={10.1609/aimag.v37i3.2678}
}

@inproceedings{alshiekh2018shield,
  title={Safe Reinforcement Learning via Shielding},
  author={Alshiekh, Mohammed and Bloem, Roderick and Ehlers, R{\"u}diger and K{\"o}nighofer, Bettina and Niekum, Scott and Topcu, Ufuk},
  booktitle={AAAI Conference on Artificial Intelligence},
  year={2018},
  note={arXiv:1708.08611}
}

@article{ames2017cbfqp,
  title={Control Barrier Function Based Quadratic Programs for Safety Critical Systems},
  author={Ames, Aaron D. and Xu, Xiangru and Grizzle, Jessy W. and Tabuada, Paulo},
  journal={IEEE Transactions on Automatic Control},
  year={2017},
  doi={10.1109/TAC.2016.2638961}
}

@inproceedings{ames2019cbfsurvey,
  title={Control Barrier Functions: Theory and Applications},
  author={Ames, Aaron D. and Coogan, Samuel and Egerstedt, Magnus and Notomista, Gennaro and Sreenath, Koushil and Tabuada, Paulo},
  booktitle={European Control Conference (ECC)},
  year={2019},
  doi={10.23919/ECC.2019.8796030}
}

@inproceedings{bastani2021mps,
  title={Safe Reinforcement Learning with Nonlinear Dynamics via Model Predictive Shielding},
  author={Bastani, Osbert},
  booktitle={American Control Conference (ACC)},
  year={2021},
  doi={10.23919/ACC50511.2021.9483182}
}

@inproceedings{giacobbe2021atari,
  title={Shielding Atari Games with Bounded Prescience},
  author={Giacobbe, Mirco and Hasanbeig, Mohammadhosein and Kroening, Daniel and Wijk, Hjalmar},
  booktitle={International Conference on Autonomous Agents and Multiagent Systems (AAMAS)},
  year={2021},
  note={arXiv:2101.08153}
}

@article{kochdumper2023projection,
  title={Provably Safe Reinforcement Learning via Action Projection Using Reachability Analysis and Polynomial Zonotopes},
  author={Kochdumper, Niklas and Krasowski, Hanna and Wang, Xiao and Bak, Stanley and Althoff, Matthias},
  journal={IEEE Open Journal of Control Systems},
  volume={2},
  pages={79--92},
  year={2023},
  doi={10.1109/OJCSYS.2023.3256305}
}

@article{corso2021survey,
  title={A Survey of Algorithms for Black-Box Safety Validation of Cyber-Physical Systems},
  author={Corso, Anthony and Moss, Robert J. and Koren, Mark and Lee, Ritchie and Kochenderfer, Mykel J.},
  journal={Journal of Artificial Intelligence Research},
  volume={72},
  year={2021},
  doi={10.1613/jair.1.12716}
}
```
