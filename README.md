# Local Audio Translator (JA → EN)

A local Python tool for capturing Zoom audio from a Windows computer, segmenting Japanese speech, transcribing it locally, translating it into English, and displaying the results in the terminal.

## Overview

This project was built to make small Zoom meetings easier to follow when Japanese is spoken.  
The tool captures the meeting audio directly from the local machine, splits it into speech segments, transcribes each segment in Japanese, translates it into English, and prints the output live in the terminal.

The entire processing pipeline runs **locally on the user's computer** after the required models have been downloaded once.

## Features

- captures Zoom/system audio locally via **WASAPI loopback**
- detects incoming audio in real time
- segments speech automatically based on pauses
- transcribes **Japanese speech to Japanese text**
- translates each segment from **Japanese to English**
- displays output live in the terminal
- deletes temporary audio segments after processing
- works well for **small meetings with up to 2 speakers**
- prioritizes **accuracy over perfect real-time speed**

## Privacy

This tool is designed for **local processing**.

- no audio is sent to cloud speech services
- no transcription is sent to external speech APIs
- no translation is sent to external translation APIs
- temporary segment files are processed locally and deleted afterwards

### Important note

The models are loaded from Hugging Face / model repositories **once during setup or first use**, unless they are already cached locally.  
After the required models have been downloaded, the tool can be used **without an active internet connection**.

## Current platform

This version was developed and tested for:

- **Windows**
- **NVIDIA GPU**
- terminal-based usage

## Tech stack

- **Python**
- **PyAudioWPatch** for WASAPI loopback audio capture
- **Silero VAD** for speech activity detection / segmentation
- **faster-whisper** for local Japanese speech recognition
- **Transformers** for local Japanese → English translation
- **PyTorch** for GPU inference

## How it works

The processing pipeline looks like this:

```text
Zoom / system audio
    -> WASAPI loopback capture
    -> VAD-based speech segmentation
    -> local Japanese transcription
    -> local English translation
    -> terminal output
