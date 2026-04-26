"""Tests for srt-from-tts builders + timestamp formatting.

Doesn't exercise the actual Whisper inference (that needs CUDA and a 200MB
model download). Run those manually against a real .wav. Here we just lock
the pure-formatting helpers — they're what most users will reach for if
they bring their own segment timing.
"""
import unittest

from srt_from_tts import (
    build_srt, build_vtt,
    format_srt_timestamp, format_vtt_timestamp,
)


class TestSRTTimestamps(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(format_srt_timestamp(0), '00:00:00,000')

    def test_seconds_only(self):
        self.assertEqual(format_srt_timestamp(7.5), '00:00:07,500')

    def test_minutes(self):
        self.assertEqual(format_srt_timestamp(125.123), '00:02:05,123')

    def test_hours(self):
        self.assertEqual(format_srt_timestamp(3661.001), '01:01:01,001')

    def test_ms_rounding_carries(self):
        # 5.9999 rounds to 6.000 — not 5.1000
        self.assertEqual(format_srt_timestamp(5.9999), '00:00:06,000')


class TestVTTTimestamps(unittest.TestCase):
    def test_uses_dot_separator(self):
        self.assertEqual(format_vtt_timestamp(7.5), '00:00:07.500')

    def test_zero(self):
        self.assertEqual(format_vtt_timestamp(0), '00:00:00.000')


class TestBuildSRT(unittest.TestCase):
    def test_single_segment(self):
        segs = [{'start': 0.5, 'end': 3.2, 'text': 'Hello world.'}]
        out = build_srt(segs)
        self.assertIn('1\n', out)
        self.assertIn('00:00:00,500 --> 00:00:03,200', out)
        self.assertIn('Hello world.', out)

    def test_multiple_segments(self):
        segs = [
            {'start': 0.0, 'end': 2.0, 'text': 'First.'},
            {'start': 2.5, 'end': 5.0, 'text': 'Second.'},
            {'start': 5.5, 'end': 9.5, 'text': 'Third.'},
        ]
        out = build_srt(segs)
        self.assertIn('1\n00:00:00,000 --> 00:00:02,000', out)
        self.assertIn('2\n00:00:02,500 --> 00:00:05,000', out)
        self.assertIn('3\n00:00:05,500 --> 00:00:09,500', out)

    def test_empty_segments(self):
        self.assertEqual(build_srt([]).strip(), '')

    def test_strips_segment_text(self):
        segs = [{'start': 0, 'end': 1, 'text': '  whitespace  '}]
        self.assertIn('whitespace\n', build_srt(segs))


class TestBuildVTT(unittest.TestCase):
    def test_has_webvtt_header(self):
        segs = [{'start': 0, 'end': 1, 'text': 'Hi.'}]
        self.assertTrue(build_vtt(segs).startswith('WEBVTT\n'))

    def test_uses_dot_timestamp(self):
        segs = [{'start': 0.5, 'end': 1.5, 'text': 'Hi.'}]
        out = build_vtt(segs)
        self.assertIn('00:00:00.500 --> 00:00:01.500', out)
        self.assertNotIn(',', out.split('\n')[2])  # timestamp line has no comma

    def test_no_segment_index(self):
        # WebVTT doesn't use 1, 2, 3 numbering like SRT does
        segs = [{'start': 0, 'end': 1, 'text': 'A.'}, {'start': 1, 'end': 2, 'text': 'B.'}]
        out = build_vtt(segs)
        self.assertEqual(out.count('\n00:00:'), 2)


class TestEdgeCases(unittest.TestCase):
    def test_missing_text_field(self):
        segs = [{'start': 0, 'end': 1}]
        out = build_srt(segs)
        self.assertIn('00:00:00,000 --> 00:00:01,000', out)


if __name__ == '__main__':
    unittest.main()
