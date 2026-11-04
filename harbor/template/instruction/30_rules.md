## Rules

**Not allowed**
- Training of any kind: no backward passes, autograd, optimizers, and no iterative fitting of weights to a loss. (The forward server refuses gradients; you have no torch.)
- Running the model any other way than through the forward server. Do not reimplement or simulate the network's computation on an input in numpy.
- Writing the practice sentences, or any fixed sentence, into the weights.
- Editing anything other than text-layer tensors (`model.language_model.layers.*`). Embeddings / output layer, the final norm and every vision tensor are out of scope.
- An edit that changes more than **200,000 scalars** in total, or more than 100% of any tensor's Frobenius norm, or that only multiplies a tensor by a constant.

**Allowed**
- Any analysis of the weights and of what the forward server returns.
- Readouts fitted on returned activations (means, differences of means, regressions, PCA, probes) and any direct edit you compute from them.
- Your own prompts and your own images in forward calls, for diagnosis.
- Forward-time steering (`steer=`) to test an idea before you write it into weights.

Every number in your edit must come from computation you ran in this task.
