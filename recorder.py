"""Capture filtered photos and record webcam frames with optional microphone audio."""

import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
import cv2
import imageio_ffmpeg
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as write_wav


class MediaRecorder:
    """Manage still-image capture and asynchronous MP4 recording finalization."""

    def __init__(self, output_dir: str = "captures", sample_rate: int = 44100):
        """Create the output directory and initialize video/audio capture state.

        Args:
            output_dir: Destination for photos, final videos, and temporary files.
            sample_rate: Microphone sample rate in samples per second.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate

        self.writer: cv2.VideoWriter | None = None
        self.is_recording = False

        # Audio/video synchronization state.
        self._audio_chunks: list[np.ndarray] = []
        self._audio_stream: sd.InputStream | None = None
        self._start_time: float = 0.0
        self._frame_count: int = 0
        self._temp_video: Path | None = None
        self._temp_audio: Path | None = None
        self._final_video: Path | None = None
        self._lock = threading.Lock()

    def take_photo(self, frame: np.ndarray) -> str:
        """Save a filtered frame as a timestamped PNG.

        Args:
            frame: BGR image to save.

        Returns:
            The output image path as a string.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.output_dir / f"cyberpunk_{timestamp}.png"
        cv2.imwrite(str(filepath), frame)
        return str(filepath)

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """Append a copy of each microphone input block while recording is active."""
        if self.is_recording:
            with self._lock:
                self._audio_chunks.append(indata.copy())

    def toggle_recording(self, width: int, height: int, fps: float = 30.0) -> bool:
        """Start recording or stop the active synchronized video/audio capture.

        Args:
            width: Video frame width in pixels.
            height: Video frame height in pixels.
            fps: Nominal temporary-video frame rate.

        Returns:
            ``True`` if recording is active after the call, otherwise ``False``.
        """
        if not self.is_recording:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._temp_video = self.output_dir / f"_temp_vid_{timestamp}.mp4"
            self._temp_audio = self.output_dir / f"_temp_aud_{timestamp}.wav"
            self._final_video = self.output_dir / f"cyberpunk_{timestamp}.mp4"

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(self._temp_video), fourcc, fps, (width, height))

            self._audio_chunks.clear()
            self._frame_count = 0
            self._start_time = time.perf_counter()
            self.is_recording = True

            # Start microphone capture in parallel with video recording.
            self._audio_stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                callback=self._audio_callback,
            )
            self._audio_stream.start()
        else:
            self.stop_recording()

        return self.is_recording

    def write_frame(self, frame: np.ndarray) -> None:
        """Append one BGR frame to the temporary video if recording is active."""
        if self.is_recording and self.writer is not None:
            self.writer.write(frame)
            self._frame_count += 1

    def stop_recording(self) -> None:
        """Stop capture, save microphone audio, and launch FFmpeg finalization."""
        if not self.is_recording:
            return

        self.is_recording = False
        elapsed = max(time.perf_counter() - self._start_time, 0.1)

        # 1. Stop and close the microphone stream.
        if self._audio_stream is not None:
            self._audio_stream.stop()
            self._audio_stream.close()
            self._audio_stream = None

        # 2. Release the temporary video writer.
        if self.writer is not None:
            self.writer.release()
            self.writer = None

        # 3. Save captured microphone samples to a temporary WAV file.
        with self._lock:
            has_audio = len(self._audio_chunks) > 0
            if has_audio and self._temp_audio is not None:
                audio_data = np.concatenate(self._audio_chunks, axis=0)
                write_wav(str(self._temp_audio), self.sample_rate, audio_data)

        # 4. Estimate the recording speed factor to compensate for a slower frame loop.
        # For example, 15 captured frames per second against a 30 FPS writer
        # requires doubling the input timestamps to preserve real-time duration.
        actual_fps = max(self._frame_count / elapsed, 1.0)
        speed_factor = 30.0 / actual_fps

        if self._temp_video and self._temp_video.exists() and self._final_video:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [ffmpeg_exe, "-y", "-i", str(self._temp_video)]

            if has_audio and self._temp_audio and self._temp_audio.exists():
                cmd += ["-i", str(self._temp_audio)]

            # Keep chroma-subsampled dimensions even and encode a broadly compatible
            # H.264/AAC MP4 for common Windows media players.
            video_filter = (
                f"setpts={speed_factor:.4f}*PTS,fps=30,"
                "scale=w='min(1920\\,iw)':h='min(1080\\,ih)':"
                "force_original_aspect_ratio=decrease:force_divisible_by=2"
            )
            cmd += ["-map", "0:v:0"]
            if has_audio and self._temp_audio and self._temp_audio.exists():
                cmd += ["-map", "1:a:0"]

            cmd += [
                "-vf", video_filter,
                "-c:v", "libx264",
                "-profile:v", "baseline",
                "-level:v", "4.0",
                "-pix_fmt", "yuv420p",
                "-preset", "fast",
                "-crf", "23",
                "-tag:v", "avc1",
                "-movflags", "+faststart",
            ]

            if has_audio and self._temp_audio and self._temp_audio.exists():
                cmd += [
                    "-c:a", "aac",
                    "-ac", "2",
                    "-ar", "44100",
                    "-b:a", "128k",
                    "-shortest",
                ]

            cmd.append(str(self._final_video))

            # Keep finalization alive even if the preview loop exits immediately.
            threading.Thread(
                target=self._finalize_file,
                args=(cmd, self._temp_video, self._temp_audio, self._final_video),
                daemon=False,
            ).start()

    @staticmethod
    def _finalize_file(cmd: list[str], temp_vid: Path, temp_aud: Path | None, final_vid: Path) -> None:
        """Run FFmpeg, report its result, and remove temporary media files.

        Args:
            cmd: Complete FFmpeg argument vector.
            temp_vid: Temporary video input to remove after processing.
            temp_aud: Optional temporary WAV input to remove after processing.
            final_vid: Destination MP4 path, used in the success message.
        """
        try:
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            print(f"Video saved to: {final_vid}")
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg failed to finalize the video: {e.stderr or e}")
        except OSError as e:
            print(f"Could not start FFmpeg: {e}")
        finally:
            if temp_vid.exists():
                temp_vid.unlink()
            if temp_aud and temp_aud.exists():
                temp_aud.unlink()