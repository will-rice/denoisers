# Speech enhancement now favours hybrids and data

*Literature to 24 Dec 2026, read against `docs/generative_denoiser_proposal.md`. "Listing only" marks papers seen as a search abstract, not read.*

The strongest current evidence favours **hybrid systems**: a predictive model does most of the work and a generative or adversarial stage restores detail. The bridge flow matching used by `FlowUNet1D` remains a sound choice, but recent work shows that data-prediction bridges behave much like predictive models, so more sampling steps may add little. Data quality, target alignment and evaluation now look at least as important as the choice of generative path. **This repo has a concrete alignment problem:** its simulated reverb delays the noisy input by about 1–3 ms relative to the clean target, and nothing compensates. Fix that first, then improve the data and evaluation, then post-train or refine the model. Most of the bridge evidence is from 16 kHz spectrogram models; I found no verified result for a raw-waveform bridge at 48 kHz.

## Hybrids lead, and bridges are closer to regression than they look

In the ICASSP 2026 URGENT challenge, covering seven distortions at 8–48 kHz, the leading systems were mostly **generative-discriminative hybrids** that beat standalone baselines of either kind ([URGENT 2026](https://arxiv.org/abs/2601.13531)). NVIDIA's RE-USE follows the same pattern. Adding a residual GAN stage to a frozen regression model raised NISQA from 3.82 to 4.12 with PESQ flat at 2.70–2.71 ([RE-USE](https://arxiv.org/abs/2603.02641)).

An AAAI 2026 analysis explains why few steps suffice: one-step sampling from a data-prediction bridge is **nearly equivalent to a predictive model**. On one DNS3 test set at 16 kHz, its one-step model scored PESQ 3.185, against 3.187 for a predictive model with the same type of backbone. Five steps reached only 3.213 ([Rethinking bridges](https://arxiv.org/abs/2602.18355)).

A same-backbone comparison found GAN training matched or beat diffusion and flow on most metrics. The generative models also hallucinated more below −7 dB SNR ([Generative vs discriminative](https://arxiv.org/abs/2606.02913)).

## Three routes improve few-step sampling

| Route                                         | Evidence (within one paper)                                                                                                                      | Caveat                                                                                                                                                                 |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Post-train on the model's own rollouts        | 4,000 extra steps; VoiceBank+DEMAND, 4 sampling steps: PESQ 3.07→3.21, SI-SDR 18.9→19.4 ([Corrective Forcing](https://arxiv.org/abs/2609.24651)) | 16 kHz spectrogram model; reference-free gains modest and inconsistent                                                                                                 |
| Change the bridge path to SB-VE               | One step: PESQ 3.39 vs 3.28 for a Brownian bridge ([SB-RF](https://arxiv.org/abs/2606.05575))                                                    | Velocity prediction. With data prediction the paths were close: PESQ 3.068 vs 3.102, SI-SNR 16.65 vs 16.18 dB ([Rethinking bridges](https://arxiv.org/abs/2602.18355)) |
| Drifting (one-step, trained in feature space) | EARS-WHAM: WER 14.33%; PESQ 2.46 vs 2.81 for ROSE-CD, but SCOREQ 3.85 vs 3.50 ([DriftSE](https://arxiv.org/abs/2609.12252))                      | Acoustic features alone gave 24.34% WER; needs frozen speech encoders                                                                                                  |

## Data and target alignment set the ceiling

RE-USE tested three dereverberation targets. **Clean speech shifted to match the direct path** beat early-reflection targets (PESQ 2.40→2.70), and the unshifted clean target was worst ([RE-USE](https://arxiv.org/abs/2603.02641)).

*Update: `AudioDataset` now removes this delay, and the simulator's 1/distance gain, with `AlignedRoomSimulator`. This section describes the behaviour before that fix.*

`AudioDataset` uses that worst case. It applies `RoomSimulator` with probability 0.8 and returns the original audio as the target. I passed an impulse through 40 random default rooms at each rate. The strongest peak arrived **2.1–2.7 ms late at 24 kHz and 1.2–1.9 ms late at 48 kHz**, or roughly 50–90 samples. That penalises a waveform L1 loss and sample-aligned metrics such as SI-SDR. The effect on this repo's trained models is unmeasured.

Curation has limits. RE-USE's light quality filter (2,506 of 2,518 hours kept) beat no filter, while a strict one (629 hours) led early and then fell behind ([RE-USE](https://arxiv.org/abs/2603.02641)). URGENT's baseline keeps 700 of 2,500 hours, and top teams stressed data quality ([URGENT 2026](https://arxiv.org/abs/2601.13531)). This repo's noise is entirely synthetic (coloured plus Gaussian), so recorded noise is the obvious gap.

## Popular metrics mislead when optimised

- **PESQ:** twelve expert listeners preferred models trained without a PESQ loss, by 83.9% against the strongest PESQ weighting ([PESQ loss study](https://arxiv.org/abs/2609.35054)).
- **MOS predictors:** optimising a signal for DNSMOS, NISQA, UTMOS and SCOREQ raised those scores, while unseen Distill-MOS moved by at most 0.03. An 11-person listening test found no improvement ([MOS optimisation](https://arxiv.org/abs/2609.39028)).
- **WER:** the choice of recogniser changes the answer. Parakeet and Whisper track human transcription best, but their noise robustness and language modelling can hide acoustic damage ([ASR for SE evaluation](https://arxiv.org/abs/2605.12107)). The PESQ study recommends simpler CTC recognisers for that reason. Reporting one of each is a reasonable compromise.

## Efficient, real-time and codec models

**Full band:** TF-Refiner uses one 0.47M-parameter model for 16–48 kHz, with PESQ 3.47 at 48 kHz for 4.35 GMAC/s. It uses 80 ms latency and trains with a small PESQ loss, so its PESQ needs caution ([TF-Refiner](https://arxiv.org/abs/2609.29463)).

**Low latency:** LaCo-SENet trades delay for quality through asymmetric padding, from PESQ 3.35 at 12.5 ms to 3.43 at 75 ms. It is 16 kHz and also trains with a PESQ-based GAN term. Real-time CPU use needed chunks of at least 7–12 frames ([LaCo-SENet](https://arxiv.org/abs/2606.19688)). Mamba variants such as [RT-SEMamba](https://arxiv.org/abs/2608.12099) are active (listing only).

**Codec tokens:** parallel prediction matched autoregressive models on DNSMOS at far lower cost, but three predictors with near-identical DNSMOS had differential WER from 0.12 to 0.44 ([Token-based SE](https://arxiv.org/abs/2612.08104)). AnyEnhance2, a 500M flow model, raised listener scores from 2.55 to 4.12 across speech, singing and music. Yet its speech WER remained above the noisy input's: 0.224 vs 0.211 ([AnyEnhance2](https://arxiv.org/abs/2612.37562)).

## Ranked recommendations for denoisers

These are my inferences from the evidence above; none has been tested in this repo.

1. **Align the reverb target.** Shift the clean target by the impulse response's direct-path delay, then retrain a small baseline. Cheap, and it affects every model here.
1. **Use real noise and better speech.** Add audiomentations' `AddBackgroundNoise` and `ApplyImpulseResponse` (the latter needs the same delay correction), add 48 kHz sources, and filter lightly. Check licences first: EARS is non-commercial.
1. **Fix evaluation before judging the flow model.** Compare `FlowUNet1D` at 1, 2, 4 and 8 steps with `UNet1D` on equal data and compute. Add ESTOI, two recognisers, a held-out MOS predictor and a mismatched set such as EARS-WHAM. DNSMOS should not be the sole primary metric, as the proposal suggests.
1. **Move the hybrid forward.** Freeze `unet1d-vctk-48khz` and train a residual GAN refiner. This merges proposal phases 2 and 3 and should precede phase 4 distillation.
1. **Post-train `FlowUNet1D` on its own rollouts**, but only if item 3 shows quality falling as steps increase.
1. **Run two small ablations:** SI-SNR plus compressed-spectrum losses, and SB-VE against the current Brownian path. Do not add PESQ or DNSMOS losses.
1. **Later, try a compact time-frequency backbone** that handles several sample rates. It is also the more proven route to streaming. Skip codec and language-model approaches for now.

## Code, weights and licences

| Resource                                                                                                                                                                                                                                                                                                                                                                        | Status                                                        | Licence                                                                                                                                                      |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [RE-USE](https://huggingface.co/nvidia/RE-USE)                                                                                                                                                                                                                                                                                                                                  | Weights, 8–48 kHz, 9.6M parameters                            | Non-commercial; the card points to a separate "commercially friendly" [version](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE), terms not checked |
| [DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet)                                                                                                                                                                                                                                                                                                                               | Streaming full-band ONNX/TFLite; useful 48 kHz baseline       | Apache-2.0                                                                                                                                                   |
| [MossFormer2 48K](https://huggingface.co/alibabasglab/MossFormer2_SE_48K)                                                                                                                                                                                                                                                                                                       | 48 kHz weights                                                | Apache-2.0                                                                                                                                                   |
| [SGMSE+](https://huggingface.co/sp-uhh/speech-enhancement-sgmse)                                                                                                                                                                                                                                                                                                                | Training code and checkpoints; 48 kHz ones reported by search | MIT (model card); EARS training data is non-commercial                                                                                                       |
| [NVIDIA 16 kHz bridge](https://huggingface.co/nvidia/se_den_sb_16k_small)                                                                                                                                                                                                                                                                                                       | Weights                                                       | CC BY-NC-SA 4.0                                                                                                                                              |
| [EARS](https://arxiv.org/abs/2406.06185)                                                                                                                                                                                                                                                                                                                                        | 48 kHz anechoic speech                                        | CC BY-NC 4.0 (from search summary)                                                                                                                           |
| [Rethinking bridges](https://github.com/Dahan-Wang/Rethinking-Flow-and-Diffusion-Bridge-Models-for-Speech-Enhancement), [Corrective Forcing](https://yorch233.github.io/CoF), [DriftSE](https://github.com/LiangXu123/DriftSE), [LaCo-SENet](https://github.com/yskim3271/LaCo-SENet), [URGENT 2026 baselines](https://github.com/urgent-challenge/urgent2026_challenge_track1) | Linked from the papers; repositories not opened               | Not verified                                                                                                                                                 |

## What remains uncertain

- I did not open the final URGENT 2026 ranking page, so no team placements are given.
- I did not research DNS Challenge activity after 2023.
- Many of these papers are preprints, and scores from different papers should not be ranked against each other.
- The delay test covers default room settings and 40 rooms per rate. It proves the offset exists, not how much quality it costs.
