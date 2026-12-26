#!/bin/bash
# Full training on one GPU, one model at a time (total hours per stage).
# Safe to rerun: each stage resumes.

cd "$(dirname "$0")/../../../.."
[ -f env.sh ] && . ./env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p ckpt logs
rm -f logs/done

train() {
    python3 -m modules.tts.training.train "$@"
}

# second stage of each model: mostly the user's voice, gentler learning rate
VOICE_STAGE="--voice-frac .6 --lr 1e-4"

train tts --hours ${TTS_H:-2.3} --out ckpt/base.pt >> logs/tts.log 2>&1 &&
train voc --hours ${VOC_H:-1.55} --out ckpt/voc.pt >> logs/voc.log 2>&1 &&
train tts --hours ${FT_H:-.35} --init ckpt/base.pt $VOICE_STAGE --out ckpt/ft.pt >> logs/tts_ft.log 2>&1 &&
train voc --hours ${FT_H:-.35} --init ckpt/voc.pt $VOICE_STAGE --out ckpt/voc_ft.pt >> logs/voc_ft.log 2>&1 &&
python3 -m modules.tts.synth ckpt/ft.pt ckpt/voc_ft.pt artifacts/tts/voice.pt &&
echo ALL_DONE > logs/done || echo FAILED > logs/done
