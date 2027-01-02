"""GPU check for Phase 2 (items 6-8), for a Kaggle cell with a GPU.

It uses the same code the real narration uses: the pinned Kokoro and faster-whisper files from pipeline/model_fetch.py,
the GPU pool (one heavy model per device, unloaded after use) and the VRAM log. It makes one English take with
Kokoro, unloads it, checks the take with faster-whisper large-v3-turbo, and prints a JSON summary. Exit 0 only when
the check hears the words of the line (within the same error allowance the pipeline uses).

    python tools/gpu_smoke.py [--models-dir DIR]

The result is not a claim until its log is read: run it on the Kaggle GPU and paste the output.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEXT = "Every night, a light turns on the water."
LANGUAGE = "en"
KAGGLE_OUT = Path("/kaggle/working")          # the notebook's output folder on Kaggle


def default_wav_path() -> Path:
    """Where the Kokoro take is saved: /kaggle/working on Kaggle; .cache/gpu_smoke in the repository otherwise."""
    base = KAGGLE_OUT if KAGGLE_OUT.is_dir() else ROOT / ".cache" / "gpu_smoke"
    return base / "gpu_smoke_kokoro.wav"


def run(models_dir, out=print, *, pool=None, tts_load=None, asr_load=None, unload_tts=None, unload_asr=None,
        wav_out=None):
    """Make one take with Kokoro, save it as a 48 kHz WAV, check it with Whisper, and return a summary dict."""
    import json
    import soundfile as sf
    import yaml
    from pipeline import asr, gpu, qa, resources, tts

    tts_load = tts_load or tts.load_kokoro
    asr_load = asr_load or asr.load_whisper
    unload_tts = unload_tts or tts.unload_engine
    unload_asr = unload_asr or asr.unload_whisper
    pool = pool or gpu.GpuPool(gpu.devices_for(resources.detect_gpus()), log=out, vram=resources.vram_line)
    models_dir = Path(models_dir)

    t0 = time.time()
    with pool.use("kokoro", load=lambda dev: tts_load(models_dir, dev, out), unload=unload_tts) as (dev, eng):
        wav = eng.synth(TEXT, speed=1.0)
    tts_seconds = round(time.time() - t0, 2)

    t1 = time.time()
    with pool.use("whisper", load=lambda dev: asr_load(models_dir, LANGUAGE, log=out, device=dev),
                  unload=unload_asr) as (dev2, rec):
        heard = asr.transcribe_words(rec, wav, LANGUAGE)
    asr_seconds = round(time.time() - t1, 2)

    wav_path = Path(wav_out) if wav_out else default_wav_path()
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav_path, wav, tts.SR, format="WAV", subtype="FLOAT")

    ref = qa.words_for_compare(TEXT, LANGUAGE)
    hyp = [tok for w in heard for tok in qa.words_for_compare(w, LANGUAGE)]
    errors = qa.word_errors(ref, hyp)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    allowed = qa.allowed_errors(len(ref), cfg["tts"]["max_wer"])      # the same allowance the pipeline uses
    result = {"device": dev, "kokoro_seconds": tts_seconds, "whisper_seconds": asr_seconds,
              "asr": rec.label, "warnings": list(rec.warnings), "heard": " ".join(heard),
              "word_errors": errors, "allowed_errors": allowed, "match": errors <= allowed, "whisper_device": dev2,
              "wav": str(wav_path), "wav_seconds": round(len(wav) / tts.SR, 3)}
    (wav_path.parent / "gpu_smoke_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                          encoding="utf-8")
    return result


def main(argv=None) -> int:
    from pipeline import model_fetch
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", default=str(model_fetch.default_models_dir()))
    parser.add_argument("--wav-out", default=None, help="where to save the Kokoro take (default: /kaggle/working)")
    args = parser.parse_args(argv)
    from pipeline.asr import AsrError
    from pipeline.gpu import GpuError
    from pipeline.model_fetch import FetchError
    from pipeline.tts import EngineError
    try:
        result = run(args.models_dir, wav_out=args.wav_out)
    except (EngineError, AsrError, FetchError, GpuError) as e:
        print(f"GPU-SMOKE-NOT-RUN {type(e).__name__}: {e}")
        return 2
    print("GPU-SMOKE-RESULT " + json.dumps(result, ensure_ascii=False))
    return 0 if result["match"] else 1


if __name__ == "__main__":
    sys.exit(main())
