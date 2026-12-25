# Reproducing the results

```
python -m venv .venv
.venv\Scripts\activate                      # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements-lock.txt
pip install --no-deps -e .
python reproduce.py
```

The PDF also needs LaTeX with `latexmk`. Without it, tables and figures are still written.

| Command | Does | Time on two cores |
| --- | --- | --- |
| `python reproduce.py` | everything except three long runs | about 45 minutes |
| `python reproduce.py --all` | really everything | two and a half hours |
| `python reproduce.py --report` | tables, figures and PDF from stored results | under 2 minutes |
| `python reproduce.py --check` | compares `results/` with the shipped values | seconds |
| `python -m pytest` | tests, including the code on these pages | about a minute |

The first call copies the shipped results to `build/shipped`. The comparison is written to `build/reproduction.md`: every stored value,
times left out, with a tolerance of 1e-6 relative.

What to expect: in our rebuild with another Python and NumPy all verdicts repeated, and all but 45 of 374,504 values. The exceptions
were bounds of searches stopped by a time limit, a curve with differences of 1e-5, and three iteration counts. The full list is in
`results/phase7/rebuild.md`. Times always differ.

On another type of processor more values move, because the last bits of matrix products differ. We repeated Phases 1 and 2 and
experiment N3 on one: about 5 % of the stored values of Phases 1 and 2 changed, mostly evaluation counts, and no verdict did.

Single experiments: `python experiments/phase3/run.py t1`. The names are listed at the end of each `run.py`.

## Predictions

`PREDICTIONS.md` and `PREDICTIONS_PHASE2.md` to `PREDICTIONS_PHASE7.md` were written before the code of their phase and not changed
afterwards. SHA-256, first eight digits:

| File | Hash |
| --- | --- |
| `PREDICTIONS.md` | `956f0312` |
| `PREDICTIONS_PHASE2.md` | `51714421` |
| `PREDICTIONS_PHASE3.md` | `62c59c19` |
| `PREDICTIONS_PHASE4.md` | `613a71a9` |
| `PREDICTIONS_PHASE5.md` | `d1253cc8` |
| `PREDICTIONS_PHASE6.md` | `80bbe4f3` |
| `PREDICTIONS_PHASE7.md` | `aaf2ab33` |
