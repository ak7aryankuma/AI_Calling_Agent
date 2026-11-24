# Real-World Speech-to-Text (STT) Audio Dataset & Benchmark Protocol

This directory provides recording guidelines, manifest specifications, and benchmark procedures for evaluating Faster-Whisper on real human voice utterances in EstateVoice AI.

## Integrity Rules
- **REAL HUMAN AUDIO ONLY**: Synthetic TTS audio (such as Piper, ElevenLabs, Google TTS, OpenAI TTS) must **NEVER** be substituted for STT evaluation. Synthetic audio produces artificially low Word Error Rates (WER) that do not reflect human speech acoustics, accents, breath patterns, or microphone noise.
- **Microphone & Sources**: Audio must be recorded using standard consumer microphones (built-in laptop mics, mobile phone voice memos, or wired headsets) in real environments.
- **Consent**: All recordings from family, friends, or colleagues must be acquired with explicit verbal or written consent for benchmarking.

## Recording Guidelines
1. **Audio Format**: 16 kHz or 44.1 kHz, 16-bit mono or stereo WAV.
2. **Categories**:
   - **Phone Numbers**: Spoken digit sequences, spaced digits, grouped forms ("zero five zero, one two three"), and spoken words ("double five", "triple seven").
   - **Customer Names**: Expatriate and regional names (e.g., "Aryan Kumar", "Layla Hassan", "Mohammed Al-Hashimi", "Dr. Sarah Al-Mansoori").
   - **Property Inquiries**: Conversational, informal, and ungrammatical queries ("uh two bed place near marina maybe under one fifty k").
   - **Accented & Noisy**: Clear, accented, and ambient background noise (coffee shop, air conditioning, office murmur).

## Manifest Template (`manifest_template.json`)
```json
[
  {
    "sample_id": "stt-real-001",
    "file_path": "stt_samples/recordings/sample_001.wav",
    "reference_transcript": "I am looking for a two bedroom apartment in Dubai Marina",
    "speaker_id": "spk-01",
    "accent": "South Asian",
    "environment": "quiet_room",
    "expected_entities": {
      "bedrooms": 2,
      "property_type": "apartment",
      "location": "Dubai Marina"
    }
  },
  {
    "sample_id": "stt-real-002",
    "file_path": "stt_samples/recordings/sample_002.wav",
    "reference_transcript": "call me on zero five zero one two three four five six seven",
    "speaker_id": "spk-02",
    "accent": "Emirati/Arabic",
    "environment": "office_ambient",
    "expected_entities": {
      "phone": "+971501234567"
    }
  }
]
```

## Current Repository Inventory Status
- As of Phase 14.3 baseline freeze, zero raw uncompressed audio files (.wav, .mp3) are committed in the repository (to prevent repository bloat).
- The evaluation report honestly documents the real human sample count (0 committed binary samples), reports that Faster-Whisper latency and speech transcription are benchmarked locally, and lists multilingual accent support as a current deployment limitation pending a dedicated human voice corpus.
