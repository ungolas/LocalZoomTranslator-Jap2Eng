import os
import wave
import math
from pathlib import Path
from datetime import datetime
import threading
import queue

import numpy as np
from scipy.signal import resample_poly
import torch
import pyaudiowpatch as pyaudio
from silero_vad import load_silero_vad

from faster_whisper import WhisperModel

#from transformers import MarianMTModel, MarianTokenizer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# =========================
# Konfiguration
# =========================
TARGET_SR = 16000                 # Silero-VAD-kompatibel
INPUT_FORMAT = pyaudio.paInt16
VAD_FRAME_SAMPLES = 512           # 512 Samples @ 16kHz = 32 ms
VAD_THRESHOLD = 0.50              # Startwert, später feinjustieren
START_TRIGGER_FRAMES = 3          # ~96 ms Sprache bis Segmentstart
END_SILENCE_FRAMES = 20           # ~800 ms Stille bis Segmentende
MIN_SEGMENT_FRAMES = 10           # ~320 ms Mindestlänge
MAX_SEGMENT_SECONDS = 30          # Sicherheitsgrenze

SEGMENTS_DIR = Path("segments")
SEGMENTS_DIR.mkdir(exist_ok=True)

# Fuer gleichzeitiges aufnehmen und transkribieren
# transcribe_queue = queue.Queue(maxsize=20)


# =========================
# Hilfsfunktionen
# =========================
def rms_level(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def save_wav(path: Path, audio_float32: np.ndarray, sr: int = TARGET_SR):
    audio_clipped = np.clip(audio_float32, -1.0, 1.0)
    audio_int16 = (audio_clipped * 32767.0).astype(np.int16)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(sr)
        wf.writeframes(audio_int16.tobytes())


def get_default_loopback_device(p: pyaudio.PyAudio):
    wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_output = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

    if default_output["isLoopbackDevice"]:
        return default_output

    # Offizielle PyAudioWPatch-Idee: passendes Loopback-Gerät anhand des Namens suchen
    for loopback in p.get_loopback_device_info_generator():
        if default_output["name"] in loopback["name"]:
            return loopback

    raise RuntimeError("Kein passendes WASAPI-Loopback-Gerät gefunden.")


def transcription_worker(transcribe_queue, ready_event, startup_error_queue):
    try:
        print("Lade faster-whisper im Worker ...")
        whisper_model = WhisperModel(
            "medium",
            device="cuda",
            compute_type="float16",
        )

        print("Lade NLLB-Übersetzungsmodell im Worker ...")
        translator_tokenizer = AutoTokenizer.from_pretrained(
            "facebook/nllb-200-distilled-600M",
            src_lang="jpn_Jpan",
            tgt_lang="eng_Latn",
        )
        translator_model = AutoModelForSeq2SeqLM.from_pretrained(
            "facebook/nllb-200-distilled-600M"
        ).to("cuda")
        translator_model.eval()

        print("Modelle geladen. Worker bereit.")
        ready_event.set()

    except Exception as e:
        startup_error_queue.put(e)
        ready_event.set()
        return

    while True:
        item = transcribe_queue.get()
        if item is None:
            break

        out_path = item

        try:
            segments_fw, info = whisper_model.transcribe(
                str(out_path),
                language="ja",
                task="transcribe",
                beam_size=5,
                condition_on_previous_text=False,
            )

            segments_fw = list(segments_fw)
            ja_text = "".join(seg.text for seg in segments_fw).strip()

            print()
            #print(f"[TRANSCRIBED] {out_path.name}")

            if ja_text:
                print(f"[JA] {ja_text}")

                try:
                    inputs = translator_tokenizer(
                        ja_text,
                        return_tensors="pt",
                        truncation=True,
                    ).to("cuda")

                    with torch.inference_mode():
                        generated = translator_model.generate(
                            **inputs,
                            forced_bos_token_id=translator_tokenizer.convert_tokens_to_ids("eng_Latn"),
                            num_beams=4,
                        )

                    en_text = translator_tokenizer.batch_decode(
                        generated,
                        skip_special_tokens=True,
                    )[0].strip()

                    print(f"[EN] {en_text if en_text else '<leer>'}")

                except Exception as e:
                    print(f"[EN-FEHLER] {e}")
            else:
                print("[JA] <leer>")

        except Exception as e:
            print()
            print(f"[FEHLER Transkription] {out_path.name}: {e}")

        finally:
            try:
                if out_path.exists():
                    out_path.unlink()
                    #print(f"[DELETE] {out_path.name} gelöscht")
            except Exception as e:
                print(f"[DELETE-FEHLER] {out_path.name}: {e}")

            transcribe_queue.task_done()
# =========================
# Hauptlogik
# =========================
def main():
    print("Lade Silero VAD ...")
    model = load_silero_vad()

    transcribe_queue = queue.Queue(maxsize=20)
    ready_event = threading.Event()
    startup_error_queue = queue.Queue(maxsize=1)

    worker = threading.Thread(
        target=transcription_worker,
        args=(transcribe_queue, ready_event, startup_error_queue),
        daemon=True,
    )
    worker.start()

    print("Warte, bis Whisper und Übersetzung vollständig geladen sind ...")
    ready_event.wait()

    if not startup_error_queue.empty():
        raise RuntimeError(f"Fehler beim Laden der Modelle: {startup_error_queue.get()}") 

    # Für VAD reicht CPU vollkommen aus; Whisper kommt später auf die GPU.
    torch.set_num_threads(1)

    segment_counter = 0

    with pyaudio.PyAudio() as p:
        device = get_default_loopback_device(p)

        input_sr = int(device["defaultSampleRate"])
        channels = int(device["maxInputChannels"])

        # ca. 100 ms Input-Blöcke vom Ausgabegerät
        input_chunk = max(1024, int(input_sr * 0.1))

        print(f"Aufnahmegerät: {device['name']}")
        print(f"Eingangsrate: {input_sr} Hz | Kanäle: {channels}")
        print("Starte VAD-Segmentierung. Beenden mit Ctrl+C.\n")

        stream = p.open(
            format=INPUT_FORMAT,
            channels=channels,
            rate=input_sr,
            input=True,
            frames_per_buffer=input_chunk,
            input_device_index=device["index"],
        )

        # Resampling-/Frame-Buffer
        vad_buffer = np.array([], dtype=np.float32)

        # Segment-Status
        in_segment = False
        current_segment = []
        speech_run = 0
        silence_run = 0
        total_segment_frames = 0

        try:
            while True:
                raw = stream.read(input_chunk, exception_on_overflow=False)

                # int16 -> float32 [-1, 1]
                audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

                # interleaved stereo/etc. -> mono
                if channels > 1:
                    audio = audio.reshape(-1, channels).mean(axis=1)

                # Resample auf 16kHz, falls nötig
                if input_sr != TARGET_SR:
                    audio = resample_poly(audio, TARGET_SR, input_sr).astype(np.float32)

                # einfacher Live-Status
                level = rms_level(audio)
                bars = "#" * min(30, int(level * 200))
                #print(f"\rLevel: {bars:<30} {level:.4f}", end="", flush=True)

                # Audio in den VAD-Framebuffer legen
                vad_buffer = np.concatenate([vad_buffer, audio])

                while len(vad_buffer) >= VAD_FRAME_SAMPLES:
                    frame = vad_buffer[:VAD_FRAME_SAMPLES]
                    vad_buffer = vad_buffer[VAD_FRAME_SAMPLES:]

                    frame_tensor = torch.from_numpy(frame)
                    speech_prob = float(model(frame_tensor, TARGET_SR).item())
                    is_speech = speech_prob >= VAD_THRESHOLD

                    if is_speech:
                        speech_run += 1
                        silence_run = 0
                    else:
                        silence_run += 1
                        speech_run = 0

                    # Segmentstart
                    if not in_segment and is_speech and speech_run >= START_TRIGGER_FRAMES:
                        in_segment = True
                        current_segment = []
                        total_segment_frames = 0
                        #print("\n[SEGMENT START]")

                    # Während Segment aktiv: immer mitsammeln
                    if in_segment:
                        current_segment.append(frame.copy())
                        total_segment_frames += 1

                        # Sicherheitsgrenze
                        segment_duration = total_segment_frames * VAD_FRAME_SAMPLES / TARGET_SR
                        if segment_duration >= MAX_SEGMENT_SECONDS:
                            silence_run = END_SILENCE_FRAMES

                        # Segmentende
                        if silence_run >= END_SILENCE_FRAMES:
                            if total_segment_frames >= MIN_SEGMENT_FRAMES:
                                segment_audio = np.concatenate(current_segment)
                                segment_counter += 1

                                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                                out_path = SEGMENTS_DIR / f"segment_{segment_counter:04d}_{ts}.wav"
                                save_wav(out_path, segment_audio, TARGET_SR)

                                dur = len(segment_audio) / TARGET_SR
                                #print(f"[SEGMENT END] {dur:.2f}s -> {out_path}")

                                try:
                                    transcribe_queue.put_nowait(out_path)
                                    #print(f"[QUEUE] {out_path.name} zur Transkription eingereiht")
                                except queue.Full:
                                    print(f"[WARNUNG] Transkriptions-Queue voll, Segment übersprungen: {out_path.name}")

                            else:
                                print("\n[SEGMENT VERWORFEN] zu kurz")

                            in_segment = False
                            current_segment = []
                            speech_run = 0
                            silence_run = 0
                            total_segment_frames = 0

        except KeyboardInterrupt:
            print("\n\nBeendet.")
        finally:
            stream.stop_stream()
            stream.close()
            transcribe_queue.put(None)
            worker.join(timeout=2)


if __name__ == "__main__":
    main()