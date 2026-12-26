# How my decoder compares with other offline decoders, and whether it makes a paper

The decoder is the one of note 09: exact maximum likelihood (ML), a noise model trained on the logical labels, and a small network (PriorNet) that shifts that model for every shot. I call it UML here.

## Short answer

A serious paper, yes. A very strong one, not yet. On ibm_berlin memory it beats the only published neural decoder on the same shots. On Sycamore d = 3 it is level with AlphaQubit. On Sycamore d = 5 it loses clearly. Most of the gain comes from a training idea that is already published, though only in simulation.

## What others have done

**Neural decoders that give the answer directly.** AlphaQubit ([arXiv:2310.05900](https://arxiv.org/abs/2310.05900)) is a recurrent transformer. On Sycamore it makes 2.901 % errors per round at d = 3 and 2.748 % at d = 5. A tensor network decoder makes 3.028 % and 2.915 %. It needs up to 2 billion simulated shots before it sees the chip, and the result is an average of 20 networks. AlphaQubit 2 ([arXiv:2512.07737](https://arxiv.org/abs/2512.07737)) is level with it on Willow and faster. The GNN-RNN of Lange et al. ([arXiv:2610.03869](https://arxiv.org/abs/2610.03869)) is the only one with results on ibm_berlin. There it was compared with plain matching only. These networks must learn the rules of the code from data. Mine does not, because the ML step already knows them.

**Better noise models, fixed for all shots.** This is the line closest to mine.

- NVIDIA ([arXiv:2609.00169](https://arxiv.org/abs/2609.00169)) trains the noise model on logical labels through an exact tensor network decoder. This is my training idea, published first. They use simulated data at d = 3 with 3 rounds, and one model for all shots.
- Cao et al. ([arXiv:2602.19722](https://arxiv.org/abs/2602.19722)) fit the model to the syndromes, without labels. On Sycamore d = 3 they reach 2.908 %, level with AlphaQubit. The model was fitted and scored on the same data there.
- Sivak et al. ([arXiv:2406.02700](https://arxiv.org/abs/2406.02700)) tune the model with reinforcement learning on the error rate itself.
- Riverlane ([arXiv:2611.06605](https://arxiv.org/abs/2611.06605)) adds missing error mechanisms. It cuts Willow d = 7 errors by 14 % against the previous model.

**Noise models that change per shot.** Neural MWPM ([arXiv:2601.00242](https://arxiv.org/abs/2601.00242)) predicts new matching weights for every shot. It is simulation only. It cannot train through the matching, so it learns from the known simulated errors. Real chips do not give those. NVIDIA's TCBP-JOBS ([arXiv:2611.21321](https://arxiv.org/abs/2611.21321)) corrects the output of belief propagation per shot, also in simulation.

**Exact ML on hardware.** Kan et al. ([arXiv:2610.23840](https://arxiv.org/abs/2610.23840)) run exact ML on ibm_phoenix and make 14 to 38 % fewer errors than matching. They have no neural decoder.

| | trained on labels through an exact decoder | model changes per shot | real hardware | compared with a neural decoder |
|---|---|---|---|---|
| NVIDIA 2609.00169 | yes | no | no | no |
| Cao 2602.19722 | no (syndromes) | no | yes | yes (AlphaQubit) |
| Neural MWPM 2601.00242 | no | yes | no | yes |
| Kan 2610.23840 | no | no | yes | no |
| GNN-RNN 2610.03869 | no exact decoder | not applicable | yes | it is one |
| **UML** | **yes** | **yes** | **yes** | **yes (GNN-RNN)** |

So the per-shot model trained through exact ML on hardware labels is new, as far as my search found. The ablation below shows it adds only about 2 %. It should not be the headline.

The headline I would defend: **a noise model with about 200 numbers, trained on the logical labels through exact ML, beats a neural decoder on real hardware.** NVIDIA published the training idea first, in simulation, at d = 3 with 3 rounds. What I add is real hardware labels, d = 5, up to 50 rounds, one set of numbers for all T, and a paired comparison with a neural decoder.

I do not put numbers from different chips side by side. An error rate on Sycamore says nothing about one on ibm_berlin.

## Same shots, classical offline decoders

Every decoder saw the same test shots (about 10 000 per run). The classical ones use the published error structure, with probabilities refitted on the train shots only, by the p_ij formula. Nothing was tuned. At d = 5 exact ML uses only the Z checks. UML is seed 0.

| patch | T | MWPM | correlated matching | belief-matching | exact ML | GNN-RNN | UML |
|---|---|---|---|---|---|---|---|
| d3 q85 | 5 | 859 | 826 | 815 | 807 | 704 | **647** |
| d3 q85 | 10 | 1444 | 1522 | 1404 | 1527 | 1207 | **1128** |
| d3 q85 | 20 | 2451 | 2578 | 2398 | 2617 | 2063 | **1966** |
| d3 q85 | 30 | 3171 | 3360 | 3027 | 3354 | 2719 | **2559** |
| d3 q85 | 50 | 4151 | 4217 | 3935 | 4299 | 3597 | **3505** |
| d3 q85 | all | 12076 | 12503 | 11579 | 12604 | 10290 | **9805** |
| d3 q36 | 5 | 1046 | 1083 | 1029 | 1124 | 1002 | **966** |
| d3 q36 | 10 | 1762 | 1863 | 1722 | 1888 | 1654 | **1566** |
| d3 q36 | 20 | 2490 | 2604 | 2470 | 2751 | 2319 | **2199** |
| d3 q36 | 30 | 3029 | 3121 | 2963 | 3359 | 2796 | **2713** |
| d3 q36 | 50 | 3780 | 4011 | 3855 | 4230 | 3620 | **3547** |
| d3 q36 | all | 12107 | 12682 | 12039 | 13352 | 11391 | **10991** |
| d5 q85 | 5 | 949 | 974 | 959 | 904 | 904 | **665** |
| d5 q85 | 10 | 2123 | 2130 | 2119 | 2004 | 1932 | **1572** |
| d5 q85 | 20 | 3511 | 3451 | 3476 | 3419 | 3224 | **2874** |
| d5 q85 | 30 | 4287 | 4233 | 4227 | 4191 | 4111 | **3819** |
| d5 q85 | 50 | 4794 | 4754 | 4887 | 4923 | 4846 | **4517** |
| d5 q85 | all | 15664 | 15542 | 15668 | 15441 | 15017 | **13447** |

- UML makes 15 % (d3 q85), 9 % (d3 q36) and 13 % (d5 q85) fewer errors than the best of these four classical decoders on each patch. All four use the p_ij model, which does not fit the chip well (see below). It is ahead in all 15 runs.
- At d = 3 the test is paired: McNemar p < 1e-27 against each classical decoder. At d = 5 I compared counts only.
- **Exact ML is not the best classical decoder here.** It is optimal only if its noise model is right, and this one is not. On d3 q85 at T = 50 the p_ij model predicts a detection rate of 21 %. The chip shows 16 %. The published model has the same problem. I checked the ML code against my older independent version: same decision on all 800 shots tried.
- So the classical decoders are held back by the p_ij model. A reviewer will ask for a better fixed model. The next section is that test.

Numbers: `results/offline_memory.json`. Code: `code/offline_memory.py`, `code/offline_memory_table.py`. I did not run BP-OSD or Tesseract on memory.

## How much does PriorNet add?

I trained the same decoder without the network. The noise model still learns from the labels through exact ML, but it is the same for every shot. This is my version of NVIDIA's idea on ibm_berlin. At d = 3 it had one hour per patch on 2 cores, at d = 5 the same 6 hours as the full model. Validation errors had stopped falling by then. I chose on validation and scored test once.

| patch, all T | belief-matching | GNN-RNN | without PriorNet | with PriorNet | p (with against without) |
|---|---|---|---|---|---|
| d3 q85 | 11579 | 10290 | 10055 | **9805** | 3e-4 |
| d3 q36 | 12039 | 11391 | 11159 | **10991** | 0.02 |
| d3 total | 23618 | 21681 | 21214 | **20796** | |
| d5 q85 | 15668 | 15017 | 13689 | **13447** | 4e-3 |

- Training the fixed noise model on the labels gives most of the gain. That alone makes 2.2 % fewer errors than the GNN-RNN at d = 3 and 8.8 % fewer at d = 5.
- PriorNet takes away another 2.0 % at d = 3 and 1.8 % at d = 5. The effect is small and depends on the seed. The version without PriorNet has one seed, and I compare it with seed 0, the best of three at d = 3. With seed 2, PriorNet makes 11139 errors on q36, only 20 fewer than without it.
- I expected more from PriorNet at d = 5, because it is the only part that sees the X checks. That did not happen. At T = 30 and 50, where it had no training batches, it adds nothing clear (p = 0.98 and 0.50).
- The fixed model has about 200 numbers: 190 noise classes at d = 3, 168 at d = 5, plus one bias per run. The released stability GNN-RNN has 1.6 million weights. At d = 5 the training batches came from T = 5, 10 and 20 only, and it stays ahead at T = 30 and 50. These two lengths were not fully unseen: their train shots helped set the starting values, and their validation errors helped choose the checkpoint.

Numbers: `results/ablation_no_net.json`, `results/ablation_no_net_d5.json`. Code: `code/ablation_no_net.py`.

## What is missing for a strong paper

1. **A clear line against NVIDIA.** The paper must cite 2609.00169 as the origin of the training idea and say exactly what is added.
2. **A second chip.** Sycamore d = 3 is done (note 11): 2.89 % per round, level with AlphaQubit (2.901 %) and ahead of Google's tensor network. d = 5 is done too, and there it loses: 4.10 % against 2.748 % for AlphaQubit and 2.913 % for the tensor network. At d = 5 I use only half of the checks. The next version must use all of them.
3. **One claim.** On stability runs VoteNet is still better (2168 errors against 2285 on validation). So the claim is about memory. The other decoders go in as baselines and ablations, or in a second paper.
4. **Size.** Exact ML grows exponentially with d. At d = 5 I already use only the Z checks. I have nothing at d = 7.

My reading of the venue, which is an opinion: with the ibm_berlin results alone, Physical Review Research or Quantum is realistic. A higher one, such as PRX Quantum, needs a result level with AlphaQubit at d = 5 too. This decoder does not have it. Nature is not realistic without d = 7.

## Coverage

I read these papers through page text from alphaXiv, not the PDFs, so check a number in the PDF before it goes into the paper. Preprints from the last few weeks may be missing.
