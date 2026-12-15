Matrix: Llama-2-7B layer 0 self_attn.q_proj (NousResearch/Llama-2-7b-hf, fp16 -> fp32), 4096x4096; x: 5 synthetic vectors (median, range). Max err = max |y - y_ref| / rms(y_ref).

| format | bytes/weight | weight-only rel L2 | weight-only max err | full path rel L2 | full path max err |
|---|---|---|---|---|---|
| fp32 | 4 | 0 (reference) | 0 | 0 (fp32 x) | 0 |
| int16 | 2 | 1.06e-04 (9.2e-05 to 1.3e-04) | 7.56e-04 (7.0e-04 to 9.2e-04) | 3.66e-02 (1.8e-02 to 4.9e-02) | 3.18e-01 (1.2e-01 to 3.5e-01) |
| int8 | 1 | 2.78e-02 (2.4e-02 to 3.4e-02) | 1.81e-01 (1.6e-01 to 2.3e-01) | 4.70e-02 (3.0e-02 to 5.7e-02) | 3.39e-01 (2.2e-01 to 4.9e-01) |
| int4 | 0.508 | 2.19e-01 (1.9e-01 to 2.7e-01) | 1.55e+00 (1.2e+00 to 2.1e+00) | 2.21e-01 (1.9e-01 to 2.7e-01) | 1.53e+00 (1.2e+00 to 2.0e+00) |

int8 activations alone (fp32 W, int8 x): rel L2 3.66e-02; this is the floor shared by every integer format's full path.
int4 weight-only error is 7.9x the int8 weight-only error; int8 is 263x int16.
Caveat: x is synthetic (Gaussian, a few x8 outlier channels), not a real hidden state, and this is one matrix; the weight-only columns do not depend on x's distribution beyond its scale.
