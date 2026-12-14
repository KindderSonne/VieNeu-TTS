from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np

from apps.srt_speech import srt_files_to_speech, srt_to_speech


class FakeTTS:
    sample_rate = 1000
    _default_voice = "Voice"

    def get_preset_voice(self, voice_id):
        assert voice_id == "Voice"
        return {"voice_id": voice_id}

    def infer_batch(self, texts, voice):
        assert voice == {"voice_id": "Voice"}
        return [np.zeros(1000, dtype=np.float32) for _ in texts]


class FakeXPUTTS(FakeTTS):
    def __init__(self):
        self.backbone = SimpleNamespace(device=SimpleNamespace(type="xpu"))
        self.batch_calls = []

    def infer_batch(self, texts, voice):
        self.batch_calls.append(texts)
        return super().infer_batch(texts, voice)


def _write_srt(path, text="Xin chào."):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"1\n00:00:00,000 --> 00:00:01,000\n{text}\n",
        encoding="utf-8",
    )
    return str(path)


def test_srt_files_to_speech_zips_separate_audio_and_avoids_name_collisions(tmp_path):
    srt_paths = [
        _write_srt(tmp_path / "first" / "scene.srt"),
        _write_srt(tmp_path / "second" / "scene.srt"),
    ]

    results = list(
        srt_files_to_speech(
            FakeTTS(), srt_paths, "Voice", True, "wav", lambda: False
        )
    )

    archive_path, status = results[-1]
    assert archive_path is not None
    try:
        assert "Đã tạo 2/2" in status
        with zipfile.ZipFile(archive_path) as archive:
            assert archive.namelist() == ["scene.wav", "scene_2.wav"]
            assert all(archive.getinfo(name).file_size > 0 for name in archive.namelist())
    finally:
        Path(archive_path).unlink(missing_ok=True)


def test_srt_files_to_speech_keeps_successes_when_an_srt_is_invalid(tmp_path):
    valid_srt = _write_srt(tmp_path / "valid.srt")
    invalid_srt = _write_srt(tmp_path / "invalid.srt", text="")

    results = list(
        srt_files_to_speech(
            FakeTTS(), [invalid_srt, valid_srt], "Voice", True, "wav", lambda: False
        )
    )

    archive_path, status = results[-1]
    assert archive_path is not None
    try:
        assert "Đã tạo 1/2" in status
        assert "invalid.srt" in status
        with zipfile.ZipFile(archive_path) as archive:
            assert archive.namelist() == ["valid.wav"]
    finally:
        Path(archive_path).unlink(missing_ok=True)


def test_srt_to_speech_uses_the_srt_basename_for_audio(tmp_path):
    srt_path = _write_srt(tmp_path / "subtitles.vi.srt")
    results = list(srt_to_speech(FakeTTS(), srt_path, "Voice", True, "wav", lambda: False))

    audio_path, status = results[-1]
    assert audio_path is not None
    try:
        assert Path(audio_path).name == "subtitles.vi.wav"
        assert "✅ Xong" in status
    finally:
        Path(audio_path).unlink(missing_ok=True)
        Path(audio_path).parent.rmdir()


def test_srt_to_speech_batches_cues_on_xpu(tmp_path):
    srt_path = tmp_path / "two-cues.srt"
    srt_path.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nXin chào.\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nTạm biệt.\n",
        encoding="utf-8",
    )
    tts = FakeXPUTTS()
    results = list(srt_to_speech(tts, str(srt_path), "Voice", True, "wav", lambda: False, 2))

    audio_path, status = results[-1]
    assert audio_path is not None
    try:
        assert tts.batch_calls == [["Xin chào.", "Tạm biệt."]]
        assert "GPU/XPU, gộp 2 câu/lượt" in results[0][1]
        assert "✅ Xong 2 câu" in status
    finally:
        Path(audio_path).unlink(missing_ok=True)
        Path(audio_path).parent.rmdir()
