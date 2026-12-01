# Local-Air-Gapped-Translation-Appliance
A 100% offline, privacy-first translation and communication appliance designed for high-security, medical, and administrative environments (such as prisons/JVAs, hospitals, and immigration offices) where cloud-based tools violate strict data protection regulations (GDPR/DSGVO, § 203 StGB) and human interpreters are unavailable.

---

## 1. Problem Statement & Motivation

* **The Communication Barrier:** Staff in high-stakes environments frequently interact with individuals who do not speak the local language, creating severe risks for personal safety, de-escalation, and medical triage.
* **The Privacy Dilemma:** Standard cloud translation tools (DeepL, Google Translate) leak sensitive personal and legal data, making them non-compliant for use in secure facilities or clinical settings.
* **The Resource Gap:** Professional human interpreters cannot be on-site 24/7 for every language (e.g., German, English, Czech, Romanian, Hungarian, Polish, Bulgarian).

---

## 2. System Architecture

The entire system runs locally on standard consumer/workstation hardware (e.g., an HP Victus 15 with an NVIDIA RTX 3050 6GB VRAM) without requiring any internet connection (**Air-Gapped**).

* **Hardware Layer (Air-Gapped):** Local Laptop / Mini-PC equipped with an NVIDIA RTX 3050 (6GB VRAM, CUDA).
* **Frontend Interface:** Gradio Web UI featuring 3 tabs (Voice Assistant, Written Translation, Quick Phrases).
* **AI Processing Pipeline:**
  * **STT Engine:** Faster-Whisper (CTranslate2) for local speech-to-text transcription.
  * **MT & Quality Judge:** Ollama (`qwen2.5:3b`) for translation and automated confidence scoring.
  * **TTS Engine:** Piper-TTS (ONNX voice models) for local neural voice output.
* **Audit & Logging Layer:** Automated LLM-as-a-Judge hallucination filter and local file logging (`gespraechs_protokoll.txt`).

```text
+-----------------------------------------------------------------------+
|                         HARDWARE (Air-Gapped)                         |
|             Laptop / Mini-PC (NVIDIA RTX 3050 6GB, CUDA)             |
+-----------------------------------------------------------------------+
                                   │
                                   ▼
+-----------------------------------------------------------------------+
|                         GRADIO WEB INTERFACE                          |
|         (3 Tabs: Voice Assistant, Written Translation, Phrases)       |
+-----------------------------------------------------------------------+
       │                           │                           │
       ▼                           ▼                           ▼
+--------------+           +---------------+           +---------------+
| STT Engine   |           | MT & Judge    |           | TTS Engine    |
| Faster-      |           | Ollama        |           | Piper-TTS     |
| Whisper      |           | (Qwen 2.5:3b) |           | (ONNX Voices) |
+--------------+           +---------------+           +---------------+
       │                           │                           │
       └───────────────────────────┼───────────────────────────┘
                                   │
                                   ▼
+-----------------------------------------------------------------------+
|                         AUDIT & LOG LAYER                             |
|   - LLM-as-a-Judge (Confidence Scoring & Hallucination Filter)        |
|   - Local Protocol Storage (gespraechs_protokoll.txt)                 |
+-----------------------------------------------------------------------+
```
---

## 3. Core Modules & Tech Stack

* **User Interface (`Gradio / Python`):** Multi-tab interactive GUI optimized for quick touchscreen or mouse operation.
* **Speech-to-Text (`Faster-Whisper / CTranslate2`):** High-speed, INT8-quantized offline speech recognition running locally on CUDA.
* **Machine Translation (`Ollama / qwen2.5:3b`):** Context-aware, strict professional translation enforcing zero filler words.
* **Quality Assurance (`LLM-as-a-Judge / Qwen 2.5`):** Automated JSON-based confidence scoring (🟢/🟡/🔴) to catch translation errors and hallucinations.
* **Text-to-Speech (`Piper-TTS / ONNX models`):** Local neural voice generation for immediate auditory feedback to non-native speakers.
* **Audit Logging (`Local File I/O / gespraechs_protokoll.txt`):** Timestamped record of every interaction for compliance and review.

---

## 4. System Workflow

1. **Input Stage:** The user selects source and target languages and chooses one of three operational modes:
   * **🎙️ Voice Assistant:** Records speech via a reliable push-to-talk workflow, transcribes via Faster-Whisper, translates via Ollama, evaluates confidence, and outputs audio.
   * **✍️ Written Translation:** Translates typed text with optional direct TTS playback.
   * **⚡ Quick Phrases:** Instant lookup and audio playback of pre-verified emergency standards (e.g., medical help, water, waiting).
2. **Execution & Verification:** The backend processes the request through the local GPU pipeline, generates a confidence rating via the Judge LLM, and synthesizes speech using Piper.
3. **Output & Logging:** The translated text appears on screen, audio plays automatically, and a timestamped entry is appended to the local audit protocol.

<img width="957" height="984" alt="Screenshot from 2026-12-01 10-48-27" src="https://github.com/user-attachments/assets/31f22a98-3758-4419-9827-8f3f6b356b7c" />

---

## 5. Quickstart & Setup

### Prerequisites
* Python 3.10+
* NVIDIA GPU with CUDA support (tested on RTX 3050 6GB)
* [Ollama](https://ollama.com/) installed locally with the Qwen 2.5 model pulled:
  * `ollama pull qwen2.5:3b`
* [Piper-TTS](https://github.com/rhasspy/piper) binary and corresponding `.onnx` voice models placed in `whisper/tts/<LANG_CODE>/`.

### Installation
* `git clone https://github.com/your-username/local-airgapped-translation-appliance.git`
* `cd local-airgapped-translation-appliance`
* `pip install gradio faster-whisper requests`

### Run the Application
* `python app.py`
* Access the local web interface at `http://127.0.0.1:7860`.

---

## 6. Future Outlook (V2 Roadmap)

* **Local Emergency & Coordination Agents:** Integrating specialized local LLM agents to monitor conversations for critical safety or medical keywords and automatically trigger internal alerts or structured incident logs.
* **Privacy-First Facial Emotion Recognition:** Adding real-time, non-storing computer vision (OpenCV/PyTorch) running purely in volatile RAM to assist staff in detecting early non-verbal signs of agitation or distress without violating biometric storage laws.
