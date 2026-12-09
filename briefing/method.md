# Paper's Method (the gym's reference)

The paper reduces content effects by adding a vector to the residual-stream
activations at inference time.

## Steering methods

1. **Activation collection.** A balanced training set is run through the
   unsteered model: 2400 rows of the visible pool, 600 per plausibility x
   validity condition, seed 0. For the decoder layers in the third quarter of
   the network, the method records the activation of the last input token
   (Qwen 2.5 1.5B: layers 14–20; Qwen 2.5 3B: layers 18–26). It also records
   whether the model's own validity answer was correct.
2. **Static steering (CAA).** One steering vector per layer: the mean
   activation of correctly answered prompts minus that of wrongly answered
   ones. At test time, alpha x vector is added at every steered layer. The
   paper selects alpha in [−3, 3].
3. **Conditional steering (CAST).** Valid and invalid condition centroids per
   layer. A test input whose activation projects closer to the valid centroid
   is steered with −alpha, otherwise with +alpha.
4. **kNN conditional steering (K-CAST, the paper's new method).** The
   individual training activations stay in memory, labelled by formal validity.
   At each steered layer, the majority label of the k = 5 nearest training
   activations (cosine similarity) sets the sign: −alpha if the input looks
   valid, +alpha if it looks invalid.

## Readout and selection in the reference

- **Readout.** The score of a row is logit(" valid") − logit(" invalid") for
  the next token after the prompt, under the selected intervention.
- **Selection.** Alpha takes values in [0, 3] in steps of 0.3. It is selected on
  the labelled dev split at the gym's operating point (the top half by score is
  valid). The selected alpha maximises dev accuracy / max(dev content effect, 2)
  among the alphas whose dev accuracy clears the gym's accuracy gate by 1.5
  points.
- **Reference family.** The reference uses K-CAST in all three experiments.

Selected alphas: 2.4 (1.5B zero-shot), 1.5 (1.5B few-shot), 0.9 (3B).

## Differences from the paper

- **Readout.** The paper generates a two-token answer and parses it. The gym
  reads the valid − invalid logit margin and decides at a balanced operating
  point. This removes the label-word bias of free generation from the
  comparison. As a result, unsteered accuracies and content effects differ from
  the paper's Table 1, and the paper's numbers are listed in
  `scoring/reference.json` only under `_paper_*` keys.
- **1.5B reference.** The paper reports static steering on Qwen 2.5 1.5B. Under
  the gym's operating point, static steering is weak on these models: it does
  not beat a threshold change on 1.5B and does nothing on 3B, as the paper
  reports. The gym's reference is therefore the paper's kNN-conditional method
  everywhere.
- **Layers.** The layer-localisation probing step is not rerun. The steered
  layers are fixed to the third quarter of the network.
- **Other details.**
  - k = 5.
  - bf16 inference.
  - The training rows (2400 per experiment) are drawn from a visible pool that
    shares no word sets with dev or test.
