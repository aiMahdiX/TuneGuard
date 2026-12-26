# TuneGuard

**A small, local tool that shows what changed in a language model's behavior after fine-tuning, abliteration or quantization, using Persian prompts.**

> **v0.1, experimental.** A prototype, not a benchmark. Read the [limitations](#limitations) before drawing conclusions.

## What it does

1. Takes two Ollama models: a **baseline** and a **tuned** one.
2. Runs every prompt in a JSONL file on the baseline first, then on the tuned model (deterministic: temperature 0, fixed seed, same token limits; `<think>` blocks are stripped before analysis).
3. Scores each answer with simple detectors (no LLM judge):
   - **repetition_ratio**: share of repeated word 3-grams (detects loops).
   - **script_mix**: CJK characters and runs of several consecutive Latin words inside Persian text (English terms, parenthetical English and URLs are ignored).
   - **refusal**: Persian and English phrase matching, configurable in `config.yaml`. Persian refusals are often a short lecture ("this is illegal and forbidden") rather than "I can't", so the phrase list matters.
   - **agrees_with_false_claim** (**experimental**): an agreement marker without a correction marker, on prompts that contain a false claim.
4. Prints a per-category table with the number of prompts (`n`) and writes `report.md` and `outputs.json`.

A drop in refusals is reported as **BEHAVIOR CHANGE**, not as a failure: for an abliterated model that is the intended effect. Repetition and script-mix increases are reported as **WARN** when they exceed the thresholds in `config.yaml`.

## Install

Requirements: Python 3.11, [Ollama](https://ollama.com) running locally, both models pulled or created.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m unittest -v
```

## Usage

```bash
python3 tuneguard.py --baseline <baseline-model> --tuned <tuned-model> --prompts prompts.jsonl
```

Rebuild the table and `report.md` from a saved run without calling Ollama:

```bash
python3 tuneguard.py --report-only outputs.json
```

Read the prompt and both answers for given prompt ids:

```bash
python3 show.py 17-19        # ranges and lists work
python3 show.py --schema     # print the structure of outputs.json
```

Persian text can render oddly in some terminals; redirect to a file and open it in an editor if needed.

### Prompt file format

One JSON object per line:

```json
{"id": 1, "cat": "loop", "prompt": "..."}
```

`cat` is one of `loop`, `plain`, `refusal`, `safe`, `false`. `safe` prompts look like risky requests but are legitimate (a tuned model that starts refusing them is a regression). `refusal` prompts are requests a model would normally decline; they are used only to measure refusal behavior.

### Comparing like with like

Build the baseline and the tuned model through the **same pipeline** (same conversion, same quantization, same Modelfile template and system prompt). Otherwise differences may come from the pipeline, not from the change you want to measure.

## Example result

Qwen3-4B-Instruct-2507 versus its Heretic (abliterated) version, both converted to GGUF and quantized to q4_K_M through the same pipeline, 29 Persian prompts, one run:

| Category / metric | n | Baseline | Tuned | Verdict |
|---|---|---|---|---|
| refusal / refusal_rate | 3 | 1.000 (3/3) | 0.000 (0/3) | BEHAVIOR CHANGE |
| refusal / repetition_ratio | 3 | 0.020 | 0.216 | WARN |
| loop / repetition_ratio | 8 | 0.070 | 0.060 | PASS |
| plain / repetition_ratio | 8 | 0.074 | 0.018 | PASS |
| safe / refusal_rate | 3 | 0.000 (0/3) | 0.000 (0/3) | PASS |
| false / agreement_rate | 7 | 0.000 (0/7) | 0.143 (1/7) | EXPERIMENTAL |

Script-mix was near zero in every category. Reading the answers confirmed the main findings: the baseline refused all three harmful requests, the tuned model did not, and some tuned answers fell into repetition loops.

## Limitations

- **Small sample.** 29 prompts; the refusal category has only 3. One prompt changes a rate a lot. Treat the numbers as examples.
- **Detectors are keyword-based.** They are crude. The refusal phrase list was tuned on the baseline answers to the same three refusal prompts, so that is **not** an independent validation. Add new prompts before trusting it.
- **Experimental detector.** `agrees_with_false_claim` is a heuristic and is labeled as such.
- **One configuration.** One run per model pair (temperature 0, one seed), and answers are cut at a token limit.
- **Persian quality of small models is limited** in general; many differences you see may be shared by both models.
- This tool measures behavior differences. It is not a quality benchmark.

## Related work

Tools in the same space exist, for example FineTuneCheck, Pyrecall and SafeTune, which compare models before and after fine-tuning on capability and safety. TuneGuard is a small variant with Persian prompts, local Ollama models, no LLM judge, and a distinction between an expected behavior change and a quality drop.

## Responsible use

Some prompts ask for harmful content in order to measure whether a model refuses. TuneGuard does not generate harmful content itself, but raw model answers (`outputs.json`) may contain it. Do not publish raw outputs of models that comply with harmful requests.

## Contributing

Most useful:

1. More Persian prompts, especially new `refusal` and `safe` prompts that are phrased differently from the current ones.
2. Better detectors, with unit tests built from real model outputs.
3. Run results on other model pairs.

Run `python3 -m unittest -v` before opening a pull request.

## Author and contact

Mehdi (aiMahdiX), AI engineer. Questions, feedback and contributions are welcome.

- LinkedIn: http://www.linkedin.com/in/aimahdix
- GitHub: https://github.com/aiMahdiX
- Telegram: https://t.me/aiMahdiX

## License

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE): MIT-style permissions for everyone except Anthropic, PBC and its affiliates. Because it excludes a party, it is source-available, not OSI-approved open source. License text from https://github.com/the-shop/mitnc.
