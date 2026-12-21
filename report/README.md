# Tables and figures

`make_tables.py` and `make_figures.py` turn the result files in `results/` into the report's tables and figures.
No GPU is needed. Run them from the repository root, with `$PY` set as in the main README.

```bash
$PY report/make_tables.py      # results/ -> report/numbers.json and report/tables/*.tex
$PY report/make_figures.py     # -> figures/paper/*.pdf (Figures 2 to 5)
```

`make_tables.py` writes every table of the report as a LaTeX fragment, and every number its text names as a macro
(`report/tables/*macros.tex`). Rebuilding overwrites the committed tables and figures.
A rebuilt figure carries a new creation date and may use another font (see the top of `make_figures.py`), so the file differs even
when the picture is the same.

The tables and figures carry the report's numbering:

| In the report | File |
|---|---|
| Table 1, serving cost | `report/tables/serving.tex` |
| Table 2, SFT control | `report/tables/rlsft_loss.tex` |
| Table 3, learning-rate pilots | `report/tables/lr_pilots.tex` |
| Table 4, AI2's RLVR update written into 4 bits | `report/tables/nt_s_update.tex` |
| Table 5, update size by experiment | `report/tables/nt_update_by_exp.tex` |
| Table 6, update size by training length | `report/tables/nt_s_size_by_step.tex` |
| Table 7, INT4 LoRA written into a checkpoint | `report/tables/nt_int4lora_routes.tex` |
| Table 8, held-out accuracy of the eight experiments | `report/tables/nt_main.tex` |
| Table 9, gains and costs behind the accuracy difference | `report/tables/nt_s_terms06.tex` |
| Table 10, Gemma 3 1B at its two learning rates | `report/tables/nt_s_gemma_lr.tex` |
| Figure 2, update size and rounding | `figures/paper/fig13_subbin_t06.pdf` |
| Figure 3, cost of quantizing by quantizer and by model size | `figures/paper/fig14_rule_t06.pdf` |
| Figure 4, accuracy difference | `figures/paper/fig16_difference_t06.pdf` |
| Figure 5, training reward on Gemma 3 1B | `figures/paper/fig17_gemma_reward.pdf` |
