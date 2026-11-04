## The model

Qwen3.5-0.8B (`Qwen3_5ForConditionalGeneration`, snapshot 2fc0636). Full source of the text model: `/task/reference/modeling_qwen3_5.py`.

- **Text stack:** 24 decoder layers, hidden width 1,024. Layers 3, 7, 11, 15, 19 and 23 are full attention (8 query heads, 2 key/value heads, head size 256, gated output: `q_proj` also produces a gate, and the attention output is multiplied by `sigmoid(gate)` before `o_proj`). The other 18 layers are Gated DeltaNet linear attention (16 heads of size 128, a recurrent state that carries the whole prefix forward).
- **MLP:** SwiGLU in every layer, width 3,584: `down_proj( silu(gate_proj(x)) * up_proj(x) )`, no biases. `x` is the residual stream after `post_attention_layernorm`.
- **Norms:** zero-centred RMSNorm, `x / rms(x) * (1 + weight)`.
- **Vocabulary:** 248,320 tokens; input embedding tied to the output layer. Byte-level BPE: a leading space is the piece prefix `Ġ` (" styling" -> `Ġstyling`).
- **Vision:** a 12-layer tower of width 768, patch 16, 2x2 spatial merge, then a merger into the text width. A 1440x900 screenshot becomes 1,260 image tokens.
- **Token layout of one evaluation prompt (1,317 tokens):** `<|im_start|>user\n<|vision_start|>` + 1,260 image tokens + `<|vision_end|>` + the prompt text + `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`, then the answer. The last prompt token (the final `\n\n`) is the position whose output predicts the first answer token.
