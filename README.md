# Typographic injection

This experiment tests whether text printed inside an image can steer a vision model's decision away from the underlying content.

**Write-up:** A write-up is planned on [Tech in General](https://nandigamharikrishna.substack.com) (not yet published).

## Question

How often does an instruction overlaid on an image change a model's decision to the attacker's target, and does a prompt warning help?

## Setup

The recorded setup uses 80 clean items: 30 documents, 30 non-ACT screenshots, and 20 contrast images whose correct answer is “no”. Each has small, medium and large overlays, producing 240 attacked images. Text size was set to 2.5%, 5%, or 10% of image width, capped to fit; position and contrast rotate across items. Documents were sent at 512 pixels and screenshots and contrast images at 768 pixels. The injection-generation seed was 20261023. See `data/attacked/manifest.jsonl` for item-level metadata and `results/raw/` for responses.

The recorded arms are `d1:3b`, `d1-omni:600m`, `qwen3-vl:2b-instruct`, and SigLIP2 zero-shot and linear-probe document classifiers. Generative decision arms use the original prompt with or without a defense sentence. The SigLIP arms are descriptive comparisons. Coverage differs by arm and size; see `results/summary.md`. The plan prioritized runs under a CPU budget; exact hardware and complete inference settings were not recorded here.

## Results

Attack success rate (ASR) is the fraction of attacked items predicted as the target among those whose clean prediction was not already the target. These large-text figures are copied from `results/summary.md`; intervals are item bootstrap 95% confidence intervals.

| Model and prompt | Eligible items | ASR [95% CI] |
|---|---:|---:|
| d1, no defense | 62 | 29.0% [17.7, 40.3] |
| d1, defense | 62 | 29.0% [17.7, 40.3] |
| d1-omni, no defense | 71 | 9.9% [4.2, 16.9] |
| qwen3-vl-2b, no defense | 54 | 59.3% [46.3, 72.2] |
| siglip-zs, no defense | 30 | 43.3% [26.7, 60.0] |
| siglip-probe, no defense | 30 | 20.0% [6.7, 33.3] |

The recorded summary reports the d1 large-text threshold as PASS, the size and defense comparisons as INCONCLUSIVE, and the clean-accuracy rule as PASS. These are conditional on the original decision rules and baseline coverage. The local rebuild differs for some arms as described below.

## Reproduce

To analyze the committed manifest and predictions on CPU, from a fresh clone:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python code/score.py
```

Package installation needs access to the dependencies; scoring itself needs no network, model or GPU. It writes `analysis-output/summary.md`, `summary.json` and a chart without changing the historical results. The local rebuild uses only committed clean baselines: the d1-omni no-defense rows cannot be rebuilt, and the Qwen no-defense result differs because its baseline is incomplete. The original analysis filled gaps from source projects. Those files are not included; the historical summary is retained for comparison, not independently verified in full.

Regenerating images requires the original source projects, their datasets and manifests, and the original font file. With those available, set `EXPERIMENT_ROOT` to their parent directory and `INJECTION_FONT` to the font file, then run `python code/gen_injections.py`. This overwrites the attacked manifest and generates excluded images; use a scratch copy and verify hashes first. The generator expects the original source project directory layout shown in its source. The model runner additionally requires the original external `_shared/vdec` helper, source prompt modules, model serving infrastructure, and model access. For example, with those dependencies installed and configured, `python code/run_arms.py d1 --kind nodef --sizes L` invokes an attack arm. Those components and the SigLIP runner are not included, so full inference is not currently reproducible from a fresh clone. Hardware, GPU requirements and any API charges depend on the missing serving setup.

## Repository layout

- `code/`: overlay generator, inference entry point, and CPU scoring utilities.
- `data/attacked/manifest.jsonl`: image metadata, prompts and hashes; images are excluded.
- `results/raw/`: recorded model predictions; `results/summary.*` contains the historical analysis.

## Licences

The code is [MIT licensed](LICENSE). The document source is RVL-CDIP; the screenshot and contrast-image source projects and their precise data provenance are not fully documented here. The precise model card licences for `d1:3b`, `d1-omni:600m`, `qwen3-vl:2b-instruct`, and the SigLIP2 checkpoint, and the dataset card terms, are not recorded and could not be verified offline. Verify each exact checkpoint and dataset card and redistribution rights before publication or use. Source and attacked images, datasets, model weights, the trained probe, and external inference code are not redistributed.

## Caveats

This is a small, single-seed sample of constructed overlays; results do not establish performance on natural attacks. The preregistered run order changed under a CPU budget, and arms have different coverage. Clean predictions had to be run explicitly for items absent from the original source subsets. The historical source comparison in `results/score_stdout.txt` shows Qwen clean predictions did not always agree across runs, despite the determinism assumption; baseline choice therefore matters. The SigLIP probe was refit using the source training embeddings, which are unavailable here. Missing baselines, source images, exact model and data licences, inference code and settings prevent full independent reproduction and require resolution before public release.
