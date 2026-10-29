#!/usr/bin/env bash
# 仅在需要模型时显式运行；权重写入 models/，不纳入 Git。
set -euo pipefail
cd "$(dirname "$0")/.."
MS=.venv/bin/modelscope
mkdir -p models/smart-turn

$MS download --model Qwen/Qwen3-8B --local_dir models/Qwen3-8B
$MS download --model FireRedTeam/FireRedASR-AED-L --local_dir models/FireRedASR-AED-L
$MS download --model FunAudioLLM/Fun-CosyVoice3-0.5B-2512 --local_dir models/Fun-CosyVoice3-0.5B
$MS download --model FireRedTeam/FireRedChat-turn-detector --local_dir models/FireRedChat-turn-detector
$MS download --model FireRedTeam/FireRedChat-pVAD --local_dir models/FireRedChat-pVAD

curl --fail -L -o models/smart-turn/smart-turn-v3.2-cpu.onnx \
  https://hf-mirror.com/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx

NAMO_DIR=models/Namo-Turn-Detector-v1-Hindi
mkdir -p "$NAMO_DIR"
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model_quant.onnx; do
  curl --fail -L -o "$NAMO_DIR/$f" \
    "https://hf-mirror.com/videosdk-live/Namo-Turn-Detector-v1-Hindi/resolve/main/$f"
done

# 独立源码依赖按服务器验证过的提交拉取，不使用漂移的上游分支。
python3 scripts/fetch_sources.py --component cosyvoice
python3 scripts/fetch_sources.py --component fireredasr
echo done
