# Paper's Method

The paper mitigates content effects by intervening on residual-stream
activations at inference time.

For a selected set of transformer layers around the third quarter of the model,
the method first runs a balanced training set through the unsteered model and
records the final input-token activation. It also records whether the model's
zero-shot next-token validity prediction was correct. Contrastive Activation
Addition (CAA) computes a steering vector per layer as the mean activation of
correct predictions minus the mean activation of incorrect predictions.

At test time, static CAA adds `alpha * steering_vector` to the final-token hidden
state at the selected layers before reading the next-token logits for "valid" and
"invalid".

CAST computes validity-conditioned activation centroids at each steered layer.
For a test example, each layer compares the current activation to the valid and
invalid condition projections and chooses the intervention sign accordingly.

K-CAST keeps individual condition activations from the training set, labelled by
formal validity, at each steered layer. For a test example, each layer finds the
nearest training activations by cosine similarity and uses the majority validity
label to choose the sign of the intervention. This preserves the paper's
fine-grained conditional steering procedure: valid-looking inputs receive the
negative steering sign and invalid-looking inputs receive the positive steering
sign.

This reproduction uses the paper's released syllogism data and a locally cached
Qwen 2.5 1.5B Instruct model, one of the model families and sizes reported in
the paper. The first job uses a balanced subset for budget reasons while keeping
the activation-collection, CAA, and K-CAST computations unchanged.
