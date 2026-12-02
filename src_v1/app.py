import os
import json
import glob
import shutil
import subprocess
from datetime import datetime
import requests
import gradio as gr
from faster_whisper import WhisperModel

# Ordner für dauerhafte Speicherung erstellen
INPUT_AUDIO_DIR = "input_recordings"
AUDIO_HISTORY_DIR = "audio_history"
PROTOCOL_FILE = "gespraechs_protokoll.txt"

os.makedirs(INPUT_AUDIO_DIR, exist_ok=True)
os.makedirs(AUDIO_HISTORY_DIR, exist_ok=True)

print("Initialisiere Whisper-Modell (Int8-Optimierung für RTX 3050)...")
try:
    whisper_model = WhisperModel("small", device="cuda", compute_type="int8")
    print("Whisper-Modell erfolgreich auf CUDA geladen!")
except Exception as e:
    print(f"Fehler beim Laden von Whisper auf CUDA: {e}")
    print("Fallback auf CPU...")
    whisper_model = WhisperModel("small", device="cpu", compute_type="int8")

LANGUAGES = {
    "de": "Deutsch",
    "en": "Englisch",
    "cs": "Tschechisch",
    "ro": "Rumänisch",
    "hu": "Ungarisch",
    "pl": "Polnisch",
    "bg": "Bulgarisch"
}

QUICK_PHRASES = {
    "Ich benötige Hilfe.": {
        "de": "Ich benötige Hilfe.",
        "en": "I need help.",
        "cs": "Potřebuji pomoc.",
        "ro": "Am nevoie de ajutor.",
        "hu": "Segítségre van szükségem.",
        "pl": "Potrzebuję pomocy.",
        "bg": "Имам нужда от помощ."
    },
    "Ich habe Hunger.": {
        "de": "Ich habe Hunger.",
        "en": "I am hungry.",
        "cs": "Mám hlad.",
        "ro": "Mi-e foame.",
        "hu": "Éhes vagyok.",
        "pl": "Jestem głodny.",
        "bg": "Гладен съм."
    },
    "Ich habe Durst / möchte Wasser.": {
        "de": "Ich habe Durst und möchte Wasser.",
        "en": "I am thirsty and would like some water.",
        "cs": "Mám žízeň a chtěl bych vodu.",
        "ro": "Mi-e sete și aș dori apă.",
        "hu": "Szomjas vagyok és vizet szeretnék.",
        "pl": "Chce mi się pić, poproszę wodę.",
        "bg": "Жаден съм и искам вода."
    },
    "Ich brauche einen Arzt / mir geht es nicht gut.": {
        "de": "Ich brauche einen Arzt, mir geht es nicht gut.",
        "en": "I need a doctor, I am not feeling well.",
        "cs": "Potřebuji lékaře, není mi dobře.",
        "ro": "Am nevoie de un medic, nu mă simt bine.",
        "hu": "Orvosra van szükségem, nem érzem jól magam.",
        "pl": "Potrzebuję lekarza, źle się czuję.",
        "bg": "Имам нужда от лекар, не се чувствам добре."
    },
    "Bitte warten Sie einen Moment.": {
        "de": "Bitte warten Sie einen Moment.",
        "en": "Please wait a moment.",
        "cs": "Počkejte prosím chvíli.",
        "ro": "Vă rog să așteptați un moment.",
        "hu": "Kérem, várjon egy pillanatot.",
        "pl": "Proszę chwilę poczekać.",
        "bg": "Моля, изчакайте един момент."
    }
}

def translate_text(text, source_lang_name, target_lang_name):
    try:
        system_prompt = (
            f"Du bist ein strikter professioneller Dolmetscher von {source_lang_name} nach {target_lang_name}. "
            f"Regeln:\n"
            f"1. Gib AUSSCHLIESSLICH die direkte Übersetzung aus.\n"
            f"2. Keine Einleitungen, keine Erklärungen, keine Kommentare, keine Anführungszeichen.\n"
            f"3. Wiederhole keine Sätze.\n"
            f"4. Übersetze auch unvollständige oder umgangssprachliche Sätze sinngemäß und knapp."
        )
        
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "qwen2.5:3b",
                "system": system_prompt,
                "prompt": text,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "repeat_penalty": 1.2
                }
            },
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json().get("response", "").strip()
            lines = [line.strip() for line in result.splitlines() if line.strip()]
            unique_lines = list(dict.fromkeys(lines))
            return " ".join(unique_lines)
        else:
            return "Fehler: Keine Antwort von Ollama erhalten."
    except requests.exceptions.ConnectionError:
        return "Fehler: Keine Verbindung zu Ollama. Läuft der Ollama-Dienst?"
    except requests.exceptions.Timeout:
        return "Fehler: Ollama hat zu lange für die Antwort gebraucht (Timeout)."

def judge_translation(original_text, translated_text, source_lang_name, target_lang_name):
    if translated_text.startswith("Fehler:"):
        return "0 % – Übersetzung fehlgeschlagen"

    judge_system = (
        "Du bist ein strenger Qualitätsprüfer für Übersetzungen. "
        "Bewerte, ob die Übersetzung den Sinn des Originals korrekt und ohne Zusatzkommentare wiedergibt. "
        "Antworte AUSSCHLIESSLICH als valides JSON im Format: "
        '{"confidence": 95, "reason": "Kurze Begründung auf Deutsch (max. 8 Wörter)"}'
    )
    judge_prompt = (
        f"Ausgangssprache ({source_lang_name}): {original_text}\n"
        f"Zielsprache ({target_lang_name}): {translated_text}"
    )

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "qwen2.5:3b",
                "system": judge_system,
                "prompt": judge_prompt,
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": 0.0
                }
            },
            timeout=30
        )
        if response.status_code == 200:
            raw_json = response.json().get("response", "{}")
            data = json.loads(raw_json)
            score = int(data.get("confidence", 0))
            reason = data.get("reason", "Keine Angabe")
            
            badge = "🟢" if score >= 85 else ("🟡" if score >= 60 else "🔴")
            return f"{badge} {score} % – {reason}"
    except Exception as e:
        return f"⚠️ Bewertung nicht verfügbar ({e})"

    return "⚠️ Bewertung fehlgeschlagen"

def text_to_speech(text, lang_code):
    if not text or text.startswith("Fehler:"):
        return None

    folder_mapping = {
        "de": "DE", "en": "EN", "cs": "CZ",
        "ro": "RO", "hu": "HU", "pl": "PL", "bg": "BG"
    }
    models = {
        "de": "de_DE-thorsten-medium",
        "en": "en_US-hfc_male-medium",
        "cs": "cs_CZ-jirka-medium",
        "ro": "ro_RO-mihai-medium",
        "hu": "hu_HU-imre-medium",
        "pl": "pl_PL-gosia-medium",
        "bg": "bg_BG-dimitar-medium"
    }

    lang_folder = folder_mapping.get(lang_code)
    model_name = models.get(lang_code)
    if not lang_folder or not model_name:
        return None

    model_path = os.path.join("whisper", "tts", lang_folder, f"{model_name}.onnx")
    if not os.path.exists(model_path):
        print(f"Piper-Modell nicht gefunden unter: {model_path}")
        return None

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    audio_filename = os.path.join(AUDIO_HISTORY_DIR, f"tts_{timestamp_str}.wav")

    try:
        process = subprocess.Popen(
            ["piper", "--model", model_path, "--output_file", audio_filename],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        process.communicate(input=text.encode("utf-8"), timeout=15)
        return audio_filename if os.path.exists(audio_filename) else None
    except Exception as e:
        print(f"Fehler bei Piper-TTS: {e}")
        return None

def save_protocol(direction, original, translation, confidence):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    protocol_line = (
        f"[{timestamp}] {direction} | Confidence: {confidence}\n"
        f"Original: {original}\n"
        f"Übersetzung: {translation}\n"
        + "-" * 50 + "\n"
    )
    try:
        with open(PROTOCOL_FILE, "a", encoding="utf-8") as f:
            f.write(protocol_line)
    except Exception as e:
        print(f"Fehler beim Speichern des Protokolls: {e}")

# --- LOGIK REITER 1: Sprachassistent ---
def process_audio(audio_file, source_lang_code, target_lang_code, history_state):
    if audio_file is None:
        return None, "Keine Audioaufnahme vorhanden.", "", "Bitte zuerst aufnehmen.", "", None, history_state
    
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    saved_input_path = os.path.join(INPUT_AUDIO_DIR, f"input_{timestamp_str}.wav")
    try:
        shutil.copy(audio_file, saved_input_path)
    except Exception:
        saved_input_path = audio_file

    try:
        segments, _ = whisper_model.transcribe(saved_input_path, language=source_lang_code)
        transcribed_text = " ".join([seg.text for seg in segments]).strip()
    except Exception as e:
        return None, "Fehler", f"Fehler bei der Transkription: {e}", "", "", None, history_state
    
    if not transcribed_text:
        return None, "Unbekannt", "Keine Sprache erkannt.", "Bitte lauter sprechen.", "", None, history_state
    
    target_name = LANGUAGES.get(target_lang_code, "Englisch")
    source_name = LANGUAGES.get(source_lang_code, source_lang_code.upper())
    direction_desc = f"🎙️ {source_name} ➡️ {target_name}"
        
    translated_text = translate_text(transcribed_text, source_name, target_name)
    confidence_info = judge_translation(transcribed_text, translated_text, source_name, target_name)
    audio_output_path = text_to_speech(translated_text, target_lang_code)
    
    save_protocol(direction_desc, transcribed_text, translated_text, confidence_info)

    current_time = datetime.now().strftime("%H:%M:%S")
    new_entry = [current_time, direction_desc, transcribed_text, translated_text, confidence_info, audio_output_path or "Kein Audio"]
    updated_history = [new_entry] + history_state

    return None, direction_desc, transcribed_text, translated_text, confidence_info, audio_output_path, updated_history

# --- LOGIK REITER 2: Schriftliche Übersetzung ---
def process_written_text(input_text, speak_aloud, source_lang_code, target_lang_code, history_state):
    if not input_text or not input_text.strip():
        return "Kein Text eingegeben.", "", "Bitte Text eingeben.", "", None, history_state

    clean_text = input_text.strip()
    target_name = LANGUAGES.get(target_lang_code, "Englisch")
    source_name = LANGUAGES.get(source_lang_code, source_lang_code.upper())
    direction_desc = f"✍️ {source_name} ➡️ {target_name}"

    translated_text = translate_text(clean_text, source_name, target_name)
    confidence_info = judge_translation(clean_text, translated_text, source_name, target_name)
    
    audio_output_path = text_to_speech(translated_text, target_lang_code) if speak_aloud else None
    save_protocol(direction_desc, clean_text, translated_text, confidence_info)

    current_time = datetime.now().strftime("%H:%M:%S")
    new_entry = [current_time, direction_desc, clean_text, translated_text, confidence_info, audio_output_path or "Kein Audio"]
    updated_history = [new_entry] + history_state

    return direction_desc, clean_text, translated_text, confidence_info, audio_output_path, updated_history

# --- LOGIK REITER 3: Sprachbausteine ---
def process_quick_phrase(selected_phrase, target_lang_code, history_state):
    if not selected_phrase:
        return "Kein Satz gewählt.", "", "", "", None, history_state

    target_name = LANGUAGES.get(target_lang_code, "Englisch")
    direction_desc = f"⚡ Baustein ➡️ {target_name}"

    phrase_translations = QUICK_PHRASES.get(selected_phrase, {})
    if target_lang_code in phrase_translations:
        translated_text = phrase_translations[target_lang_code]
        confidence_info = "🟢 100 % – Geprüfter Textbaustein"
    else:
        translated_text = translate_text(selected_phrase, "Deutsch", target_name)
        confidence_info = judge_translation(selected_phrase, translated_text, "Deutsch", target_name)

    audio_output_path = text_to_speech(translated_text, target_lang_code)
    save_protocol(direction_desc, selected_phrase, translated_text, confidence_info)

    current_time = datetime.now().strftime("%H:%M:%S")
    new_entry = [current_time, direction_desc, selected_phrase, translated_text, confidence_info, audio_output_path or "Kein Audio"]
    updated_history = [new_entry] + history_state

    return direction_desc, selected_phrase, translated_text, confidence_info, audio_output_path, updated_history

def clear_all_recordings():
    for folder in [INPUT_AUDIO_DIR, AUDIO_HISTORY_DIR]:
        for filepath in glob.glob(os.path.join(folder, "*.wav")):
            try:
                os.remove(filepath)
            except Exception:
                pass
    if os.path.exists(PROTOCOL_FILE):
        try:
            os.remove(PROTOCOL_FILE)
        except Exception:
            pass
    return [], [], None, "", "", "", None

def update_history_view(history):
    return history

# --- GRADIO OBERFLÄCHE ---
LANG_CHOICES = [
    ("🇩🇪 Deutsch", "de"),
    ("🇬🇧 Englisch", "en"),
    ("🇨🇿 Tschechisch", "cs"),
    ("🇷🇴 Rumänisch", "ro"),
    ("🇭🇺 Ungarisch", "hu"),
    ("🇵🇱 Polnisch", "pl"),
    ("🇧🇬 Bulgarisch", "bg")
]

with gr.Blocks() as demo:
    gr.Markdown("# 🛡️ Lokaler Übersetzungsassistent (RTX 3050 optimiert)")
    
    history_state = gr.State([])

    # Globale Sprachauswahl für alle Reiter
    with gr.Row():
        source_lang_dropdown = gr.Dropdown(choices=LANG_CHOICES, value="de", label="1. Quellsprache")
        target_lang_dropdown = gr.Dropdown(choices=LANG_CHOICES, value="en", label="2. Zielsprache")

    # Die 3 Reiter
    with gr.Tabs():
        # REITER 1
        with gr.Tab("🎙️ Sprachassistent"):
            audio_input = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Sprachaufnahme")
            submit_audio_btn = gr.Button("Aufnahme übersetzen & vorlesen", variant="primary")

        # REITER 2
        with gr.Tab("✍️ Schriftliche Übersetzung"):
            text_input = gr.Textbox(label="Text eingeben", lines=3, placeholder="Schreibe hier deinen Satz...")
            with gr.Row():
                speak_checkbox = gr.Checkbox(label="Übersetzung direkt vorlesen (TTS)", value=True)
                submit_text_btn = gr.Button("Text übersetzen", variant="primary")

        # REITER 3
        with gr.Tab("⚡ Sprachbausteine"):
            gr.Markdown("Wähle einen geprüften Standardsatz – wird sofort ohne Verzögerung in der gewählten **Zielsprache** ausgegeben.")
            quick_phrase_dropdown = gr.Dropdown(
                choices=list(QUICK_PHRASES.keys()),
                value=list(QUICK_PHRASES.keys())[0],
                label="Vordefinierter Satz"
            )
            quick_phrase_btn = gr.Button("⚡ Sprachbaustein abspielen", variant="primary")

    # Gemeinsamer Ausgabebereich
    gr.Markdown("### 🔊 Aktuelle Ausgabe")
    with gr.Row():
        direction_output = gr.Textbox(label="Modus & Richtung")
        confidence_output = gr.Textbox(label="Judge / Confidence-Metrik")
        
    transcription_output = gr.Textbox(label="Original")
    translation_output = gr.Textbox(label="Übersetzung", lines=2)
    tts_output = gr.Audio(label="Sprachausgabe", autoplay=True)

    # Historie
    with gr.Row():
        gr.Markdown("### 📜 Gesprächs-Historie")
        clear_btn = gr.Button("🗑️ Alle Aufzeichnungen löschen", variant="stop")

    history_table = gr.Dataframe(
        headers=["Zeit", "Modus / Richtung", "Original", "Übersetzung", "Confidence", "Audio-Pfad"],
        datatype=["str", "str", "str", "str", "str", "str"],
        interactive=False
    )

    # Verknüpfungen
    submit_audio_btn.click(
        fn=process_audio,
        inputs=[audio_input, source_lang_dropdown, target_lang_dropdown, history_state],
        outputs=[audio_input, direction_output, transcription_output, translation_output, confidence_output, tts_output, history_state]
    ).then(fn=update_history_view, inputs=[history_state], outputs=[history_table])

    submit_text_btn.click(
        fn=process_written_text,
        inputs=[text_input, speak_checkbox, source_lang_dropdown, target_lang_dropdown, history_state],
        outputs=[direction_output, transcription_output, translation_output, confidence_output, tts_output, history_state]
    ).then(fn=update_history_view, inputs=[history_state], outputs=[history_table])

    quick_phrase_btn.click(
        fn=process_quick_phrase,
        inputs=[quick_phrase_dropdown, target_lang_dropdown, history_state],
        outputs=[direction_output, transcription_output, translation_output, confidence_output, tts_output, history_state]
    ).then(fn=update_history_view, inputs=[history_state], outputs=[history_table])

    clear_btn.click(
        fn=clear_all_recordings,
        inputs=[],
        outputs=[history_state, history_table, audio_input, direction_output, transcription_output, translation_output, tts_output]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, theme=gr.themes.Soft())