#!/usr/bin/env bash
# Full CPU benchmark behind results/results.md: train, run three systems, report.
# About 7 hours on a 4-core desktop CPU. Every eval step is resumable: rerun after an interruption.
set -euo pipefail
N=${N:-200}   # test documents
M="python -m medextract.cli -v"

[ -f data/processed/test.jsonl ] || $M prepare
[ -f runs/qwen0.5b-lora/adapter/adapter_config.json ] || $M train --config configs/cpu-qwen0.5b.yaml
$M eval --name zero-shot --limit "$N"
$M eval --name few-shot --shots 2 --limit "$N"
$M eval --name lora --adapter runs/qwen0.5b-lora/adapter --limit "$N"
$M report --systems zero-shot few-shot lora --reference lora
