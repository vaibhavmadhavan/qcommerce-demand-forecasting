# Risk register

What could go wrong, how to spot it early, and what to do about it. Reviewed at the end of each milestone.

Likelihood and impact: **H** high, **M** medium, **L** low.

| # | Risk | L | I | Early warning | Mitigation | Fallback |
|---|---|---|---|---|---|---|
| 1 | Deep models don't beat LightGBM | H | M | First validation fold of the deep model is within 1-2% of LightGBM | Equal tuning budgets; strong features shared by all models | Report it honestly; show segment results; serve LightGBM (D14) |
| 2 | Latent demand recovery can't be verified | M | H | Masking check (D7) gives very different errors from the downstream cost test | Two independent checks; reference recovery fixed in advance | Report recovery as "helps under assumptions", with both views |
| 3 | Scoring is biased by stockouts in the evaluation period | H | H | In-stock and all-days views disagree | Score in both views; claims need both (D6) | Report inconclusive results as such |
| 4 | Cost assumptions drive the conclusions | M | M | Ranking of models changes between cost scenarios | Three cost scenarios always reported (D4) | Present results per scenario rather than one winner |
| 5 | Feature leakage inflates results | M | H | Validation much better than the test week; suspiciously low error | Leakage tests for features as well as splits | Rebuild features; rerun affected results |
| 6 | Too few weeks for stable validation (97 days) | H | M | Large fold-to-fold differences | Bootstrap intervals over series; 6 weeks for the final comparison (D9); report spread | Weaken claims to "no clear difference" |
| 7 | PyTorch on the Mac GPU (MPS) is slow or fails | M | M | Unsupported-operation errors or very slow epochs on a subsample | Develop on a subsample; keep models MPS-friendly | Train on Colab Pro |
| 8 | TensorFlow doesn't install or run well on the Mac or Python 3.12 | M | L | Install errors; Mac GPU plugin crashes | Run Keras on CPU; small model | Colab Pro for the Keras port |
| 9 | Chosen deep model can't export to ONNX cleanly | M | M | Export errors or output mismatch in an early test | Try export as soon as the first model trains; prefer simple layers (N-HiTS is mostly linear layers) | Export a simpler model; benchmark LightGBM via ONNX instead |
| 10 | Azure costs exceed the free credit | L | M | Spending alert; anything running continuously | Use scale-to-zero jobs; budget alert from day one; create the account only at Milestone 4 | Run the batch job locally in Docker and document the Azure setup |
| 11 | Upstream dataset changes or disappears | L | H | Download script fails or file sizes change | Version pinned; keep a local copy (allowed under CC BY 4.0) | Restore from the local copy |
| 12 | Results don't transfer to other markets | H | L | n/a; known limitation | State it plainly in the README and brief | n/a |
| 13 | Time spread across three projects slows progress | M | M | A milestone stalls for weeks | Small milestones; each leaves the repo in a working, documented state | Cut stretch items (multi-day shelf life, daily re-forecasting) first |
| 14 | Planned segment turns out empty or tiny | Happened | L | "Sparse SKUs" are 0.1% of series | Segments redefined from the data (D10) | n/a |
