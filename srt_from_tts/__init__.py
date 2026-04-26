"""srt-from-tts — generate synced SRT/VTT subtitles for any audio file.

Lightweight wrapper around faster-whisper that runs alignment over a finished
audio file (TTS output, dubbed clip, or any speech recording) and returns
clean SRT or WebVTT text. Designed to be cheap to call repeatedly on the
same input — caller decides when/where to cache.

    from srt_from_tts import generate_subtitles

    srt = generate_subtitles('output.wav', fmt='srt')
    open('output.srt', 'w').write(srt['content'])

    vtt = generate_subtitles('output.wav', fmt='vtt', model='large-v3-turbo')

`generate_subtitles(audio_path, fmt='srt', language=None, model='large-v3-turbo',
device='cuda', compute_type='int8_float32') -> dict`

Returns: `{format, content, segment_count, language, duration}`.

The default model is `deepdml/faster-whisper-large-v3-turbo-ct2` because we're
aligning known-good clean audio (TTS output) — accuracy is fine, latency
matters more. Override `model` for noisy / multilingual user uploads.

Apache-2.0. Extracted from TTS.ai's production subtitle endpoint.
"""
from __future__ import annotations

import os
from typing import Optional


__all__ = [
    'generate_subtitles',
    'build_srt',
    'build_vtt',
    'format_srt_timestamp',
    'format_vtt_timestamp',
]


def format_srt_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:
        ms = 0
        s += 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_vtt_timestamp(seconds: float) -> str:
    return format_srt_timestamp(seconds).replace(',', '.')


def build_srt(segments) -> str:
    """Build SRT from an iterable of {start, end, text} dicts."""
    lines = []
    for i, seg in enumerate(segments, 1):
        lines.append(str(i))
        lines.append(
            f"{format_srt_timestamp(seg['start'])} --> "
            f"{format_srt_timestamp(seg['end'])}"
        )
        lines.append(str(seg.get('text', '')).strip())
        lines.append('')
    return '\n'.join(lines).strip() + '\n'


def build_vtt(segments) -> str:
    """Build WebVTT from an iterable of {start, end, text} dicts."""
    lines = ['WEBVTT', '']
    for seg in segments:
        lines.append(
            f"{format_vtt_timestamp(seg['start'])} --> "
            f"{format_vtt_timestamp(seg['end'])}"
        )
        lines.append(str(seg.get('text', '')).strip())
        lines.append('')
    return '\n'.join(lines).strip() + '\n'


def generate_subtitles(
    audio_path: str,
    fmt: str = 'srt',
    language: Optional[str] = None,
    model: str = 'deepdml/faster-whisper-large-v3-turbo-ct2',
    device: str = 'cuda',
    compute_type: str = 'int8_float32',
    beam_size: int = 5,
    vad_filter: bool = True,
    min_silence_duration_ms: int = 500,
) -> dict:
    """Run Whisper alignment over an audio file and return SRT/VTT text.

    Returns dict with keys: format, content, segment_count, language, duration.

    Requires `faster-whisper` (install via `pip install srt-from-tts[whisper]`
    or directly). The model is loaded into memory each call; if you're calling
    this in a loop, manage the model lifecycle yourself and pass segments
    through `build_srt` / `build_vtt` directly.
    """
    fmt = (fmt or 'srt').lower()
    if fmt not in ('srt', 'vtt'):
        raise ValueError(f"Unsupported subtitle format: {fmt!r}")
    if not os.path.exists(audio_path):
        raise FileNotFoundError(audio_path)

    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise ImportError(
            "faster-whisper is required. Install with `pip install srt-from-tts[whisper]` "
            "or `pip install faster-whisper`."
        ) from e

    whisper = WhisperModel(model, device=device, compute_type=compute_type)
    segments_gen, info = whisper.transcribe(
        audio_path,
        language=language or None,
        beam_size=beam_size,
        word_timestamps=False,
        vad_filter=vad_filter,
        vad_parameters=dict(min_silence_duration_ms=min_silence_duration_ms) if vad_filter else None,
    )

    segments = [
        {'start': float(s.start), 'end': float(s.end), 'text': s.text}
        for s in segments_gen
    ]

    content = build_vtt(segments) if fmt == 'vtt' else build_srt(segments)

    return {
        'format': fmt,
        'content': content,
        'segment_count': len(segments),
        'language': getattr(info, 'language', language or 'unknown'),
        'duration': round(getattr(info, 'duration', 0.0), 2),
    }
