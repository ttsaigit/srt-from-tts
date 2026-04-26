# srt-from-tts

Generate synced **SRT / WebVTT subtitles** for any audio file. Lightweight wrapper around [faster-whisper](https://github.com/SYSTRAN/faster-whisper) tuned for clean TTS output — though it works on any speech audio.

```python
from srt_from_tts import generate_subtitles

result = generate_subtitles('output.wav', fmt='srt')
open('output.srt', 'w').write(result['content'])
```

```srt
1
00:00:00,050 --> 00:00:06,410
Hello, this is a test of subtitle generation. Today is April 26, 2026.
```

## Why a separate package

Most subtitle libraries assume noisy user uploads — slow models, beam search, fancy VAD. TTS output is **clean** by construction. This library defaults to `large-v3-turbo` (smaller, ~3× faster) because the accuracy bar is lower. You can still pass `model="large-v3"` for noisy sources.

Built and battle-tested in production at [TTS.ai](https://tts.ai) where every TTS job can be re-aligned into an SRT or VTT on demand via `/v1/speech/subtitles/`.

## Install

```bash
pip install srt-from-tts                  # builders + format helpers only
pip install srt-from-tts[whisper]         # adds faster-whisper for inference
```

The pure-formatting helpers (`build_srt`, `build_vtt`, `format_srt_timestamp`, `format_vtt_timestamp`) work without any dependencies — useful if you bring your own segment timing.

## API

```python
generate_subtitles(
    audio_path: str,
    fmt: str = 'srt',                # 'srt' or 'vtt'
    language: str | None = None,     # auto-detect if None
    model: str = 'deepdml/faster-whisper-large-v3-turbo-ct2',
    device: str = 'cuda',            # 'cpu' for CPU-only
    compute_type: str = 'int8_float32',
    beam_size: int = 5,
    vad_filter: bool = True,
    min_silence_duration_ms: int = 500,
) -> dict
```

Returns `{format, content, segment_count, language, duration}`.

```python
build_srt(segments) -> str
build_vtt(segments) -> str
format_srt_timestamp(seconds) -> str   # '00:01:23,456'
format_vtt_timestamp(seconds) -> str   # '00:01:23.456'
```

`segments` is an iterable of `{start, end, text}` dicts (start/end in seconds). Compatible with faster-whisper's segment objects via `dict(start=s.start, end=s.end, text=s.text)`.

## Examples

### Bring your own segments

```python
from srt_from_tts import build_srt

segs = [
    {'start': 0.0, 'end': 2.5, 'text': 'Welcome.'},
    {'start': 2.7, 'end': 5.0, 'text': 'This is a test.'},
]
print(build_srt(segs))
```

### CPU-only inference (slow but no GPU)

```python
result = generate_subtitles('voice.wav', fmt='vtt', device='cpu', compute_type='int8')
```

### Reuse model across calls (avoid re-loading per file)

```python
from faster_whisper import WhisperModel
from srt_from_tts import build_srt

model = WhisperModel('deepdml/faster-whisper-large-v3-turbo-ct2', device='cuda', compute_type='int8_float32')

for path in ['a.wav', 'b.wav', 'c.wav']:
    segs_gen, _ = model.transcribe(path, beam_size=5, vad_filter=True)
    segs = [{'start': s.start, 'end': s.end, 'text': s.text} for s in segs_gen]
    open(path.replace('.wav', '.srt'), 'w').write(build_srt(segs))
```

## License

Apache-2.0. See `LICENSE`.

## Origin

Extracted from [TTS.ai](https://tts.ai) where the same builders + alignment helper power `/v1/speech/subtitles/`. Bug fixes round-trip with the internal copy at `gpu-server/converter/whisper_utils.py` in the TTS.ai codebase.
