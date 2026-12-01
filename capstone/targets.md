# Hardware targets
Every chit names one target. The numbers in angle brackets ⟨…⟩ are set on your **chit card**. This file explains what each target means and how you prove a design fits.

**Emulated targets.** Nobody in this course has an MCU or a Raspberry Pi on the desk, so MCU and EDGE-CPU are *specifications* you design against:
you count, and measure on your laptop with a stated correction. That's how a lot of real embedded work starts. Say it clearly in your talk.

---

## FPGA-L1: a Level-1 trigger FPGA
- **Spec:** a new input every 25 ns (II × clock period ≤ 25 ns), latency ≤ ⟨N⟩ ns, ≤ ⟨D⟩ DSPs, ≤ ⟨L⟩ LUTs (C-synthesis estimates).
  The LUT limit on your card is 1.5 × the baseline's synthesized LUTs. All synthesis numbers (the baselines' and yours) are Vitis HLS 2023.1 C-synthesis estimates
  for the part `xcu250-figd2104-2L-e`. **Clock:** choose `clock_period` = 4.5, 5 (the baselines) or 5.5 ns in `make_submission`. Times in ns = cycles × your clock period,
  and a design meets timing only if the *estimated clock* in your feedback is at most your clock period (no other periods: we don't chase timing closure).
- **Any architecture** that hls4ml can convert: PyTorch (plain or Brevitas) or Keras (Keras 3, QKeras, HGQ). Dense, convolution, pooling, batch norm and the common
  activations all convert; if a layer doesn't, hls4ml tells you when you try.
- **What the design computes:** the model's output is what the FPGA would output: **one score** per input (Chit 1: a score you threshold; Chit 2: the anomaly score
  itself, computed inside the model). Input preprocessing (e.g. scaling) happens *before* the FPGA, outside the model.
- **How you evaluate:** in your notebook, with hls4ml's emulation (`compile()` then `predict()`, Lab 3): the metric of your chit, and how close the emulation is to your model.
- **How you get resources and latency:** `make_submission(model, team, name, example_input, reuse_factor=..., io_type=...)` from `common/submit.py`. It exports your
  model (ONNX/QONNX or `.keras`), checks that hls4ml converts and compiles it, and writes `submissions/<team>__<name>.zip`. Send the zip to the instructor, who runs
  **C-synthesis** (2 rounds, ≤ 2 designs each) and sends back the numbers: latency, II, DSP, LUT, FF, BRAM, estimated clock. Nothing else is evaluated for you.
  Step by step: **Sending an FPGA design for synthesis**, below.
- **Typical levers:** bit width (DSP → LUT below ~10 bits), pruning, reuse factor (II ↔ resources), and width/depth.

## FPGA-ns: a qubit-control FPGA (RFSoC-class)
- **Spec:** latency ≤ ⟨50 ns⟩ (cycles × clock period; ≈ 10 cycles at 5 ns), II = 1, ≤ ⟨L⟩ LUTs, ≤ ⟨D⟩ DSPs. Same clock rule as FPGA-L1.
- **How you evaluate:** exactly as FPGA-L1. The tight latency means fully unrolled, shallow, low-precision designs.

## Sending an FPGA design for synthesis (chits 1 and 2)
**1. Package the design**, in your notebook, after training and evaluating it:
```python
from common.submit import make_submission
zip_path = make_submission(model, team="qubit_A", name="cnn_rf2", example_input=X_test[:1], reuse_factor=2, clock_period=5.0)
```
- `model`: your trained model, as it is in your notebook (PyTorch, Brevitas or Keras; on the CPU or the GPU does not matter).
- `team`, `name`: your team and a short name for this design. Letters, digits and `_` only, starting with a letter. They become the file name `<team>__<name>.zip`.
- `example_input`: one input **exactly as your model receives it** (already preprocessed), with the batch dimension, e.g. `X_test[:1]`.
- `reuse_factor`: 1 = fully parallel; larger = fewer multipliers, but a new input only every `reuse_factor` cycles (II).
- `clock_period`: 4.5, 5.0 (default, the baselines) or 5.5 ns. No other values.
- Optional: `io_type` (`"io_parallel"` default, or `"io_stream"`), `strategy` (`"Latency"` default, or `"Resource"`), `default_precision` (`"fixed<16,6>"` default),
  and `hls_config` (your edits of hls4ml's config dict, e.g. per-layer precision).

It exports the model to a file with no code in it (QONNX for PyTorch, `.keras` for Keras), converts it with hls4ml and compiles hls4ml's emulation of it.
If it prints `converted and compiled OK`, the design is ready. If it raises an error instead, the message says what to fix: fix it before sending.

**2. Download the zip.** In Colab it is written inside the Colab machine, in a `submissions/` folder (`zip_path` is its full path). Get it onto your laptop with
```python
from google.colab import files; files.download(zip_path)
```
or with the file panel on the left (right-click the file → Download).

**3. Send it to the instructor**, one zip per design, at most 2 designs per round. **Don't rename the zip**: the name must match the team and design name inside it.
To compare two settings (e.g. reuse factor 1 vs. 4), make two zips with different `name`s.

**4. What comes back:** for each design, latency (cycles and ns), II (cycles and ns), DSP, LUT, FF, BRAM, the estimated clock, and whether it meets your clock period
("timing met"). Compare these with your card. Your chit's metric is yours to measure, in your notebook, with hls4ml's emulation (e.g. `to_hls` and
`check_bit_exact` from `common/hls.py`, as in the baselines): nothing is evaluated for you.

## MCU: a microcontroller (Cortex-M4/M7-class, emulated)
- **Spec:** int8 weights ≤ ⟨W⟩ bytes (flash), peak activations ≤ ⟨A⟩ bytes (SRAM), latency ≤ ⟨T⟩ at an assumed ⟨R⟩ MAC/s.
  Energy (if your chit asks): use this table (Horowitz, 45 nm; int8 everywhere):

  | Operation | Energy |
  |---|---|
  | int8 multiply | 0.2 pJ |
  | int8 add | 0.03 pJ |
  | read 1 byte from on-chip SRAM (activations) | 1.25 pJ |
  | read 1 byte from flash (weights; the DRAM figure, 640 pJ per 32 bits) | 160 pJ |

  E ≈ MACs × (0.2 + 0.03) pJ + weight bytes × 160 pJ + activation bytes × 1.25 pJ, where *activation bytes* = the sum over layers of (input + output) bytes
  (the `act_bytes` column of `profile(...)["layers"]`). Count every weight as read once per inference, and include feature extraction in the MACs. State any other assumption you make.
- **How you evaluate:** `common/budget.py`: `profile(model, input_shape)` then `fits(p, target)`. Accuracy **must** be measured with int8 weights *and* activations
  (Lab 2 QAT, or ONNX Runtime static int8 from Lab 4). Count any preprocessing (e.g. MFCCs) in the MACs using `extra_macs`.
- **Why latency is counted, not measured.** A microcontroller has one simple core, no operating system and no caches to speak of, and its int8 kernels run the MACs
  one after another at an essentially fixed rate. So its latency is, to a good approximation, **MACs ÷ MAC rate**: that is the *emulation expectation*, and it's what your budget is checked against.
- **Sanity check (required): measure as well.** Run each candidate with ONNX Runtime, int8, on **1 thread** of Colab's CPU, timed with `common/timing.py` (Lab 4 shows how).
  The absolute numbers will be far *faster* than the MCU spec (a server core is not a microcontroller); what matters is whether your candidates **rank** the same way as their MAC counts.
  If a model with fewer MACs runs slower, find out why (many small layers? an operation that isn't a MAC, like the MFCC or pooling?) and say so: that's exactly where "count the MACs" stops being the whole story.
- **Typical levers:** depthwise-separable convs, input resolution, early downsampling (peak activations!), and width.

## EDGE-CPU: a Raspberry-Pi-class CPU (emulated)
- **Spec:** p99 latency ≤ ⟨T⟩ ms on **1 thread**, model file ≤ ⟨M⟩ MB.
- **How you evaluate:** ONNX Runtime with `intra_op_num_threads=1` (Lab 4), timed with the Lab 4 helper at batch 1, measured on your laptop, then multiplied by a slow-down factor of ⟨k⟩ (on your card).
  Report the laptop number *and* the scaled one.
- **Typical levers:** ONNX Runtime + int8, input size, architecture, and width.

## GPU-RT: a real-time GPU
- **Spec:** one sample at a time (**batch 1**, no batching), p99 latency ≤ ⟨T⟩ ms per sample on Colab's T4, **including** the copy of the input to the GPU and of the result back;
  GPU memory ≤ ⟨M⟩ GB.
- **How you evaluate:** use the Lab 4 timing helper (it handles warm-up and repetition for you) and report the median and the p99.
- **Typical levers:** architecture (depth, width, early downsampling), input size, fp16, `torch.compile` and CUDA graphs, ONNX Runtime,
  and *structured* pruning (fewer channels). All from Lab 4.
