# Desafio 7 (DIO) — Assistente Virtual com PLN (STT + TTS + Comandos)

Assistente virtual **100% gratuito** (sem API keys pagas) integrando reconhecimento de voz, síntese de fala, automações web e os módulos de visão computacional do **Aegis AI**.

## Arquitetura do Módulo
- **`tts_module.py` (Text-to-Speech):** usa `pyttsx3` (100% offline, voz em Português) com fallback para `gTTS` (gratuito) e saída textual no terminal caso não haja dispositivo de áudio.
- **`stt_module.py` (Speech-to-Text):** usa `SpeechRecognition` (Google Web Speech gratuito, `pt-BR`) com tratamento de ruído/microfone ausente e **fallback automático para entrada por texto no terminal** (essencial no WSL2).
- **`commands.py` (Roteador de Comandos):**
  - `"pesquisar na wikipedia <assunto>"` → abre busca direta na Wikipedia (`webbrowser.open`).
  - `"abrir youtube <opcional: busca>"` → abre o YouTube ou a busca de vídeos (`webbrowser.open`).
  - `"farmácia mais próxima"` → abre busca direta no Google Maps sem API key paga (`webbrowser.open`).
  - `"binarizar imagem"` → aciona o Módulo 1 (`preprocessing`).
  - `"detectar objetos"` → aciona o Módulo 4 (`object_detection`).
  - `"reconhecer rostos"` → aciona o Módulo 5 (`face_recognition`).
  - `"recomendar imagem"` → aciona o Módulo 6 (`visual_recommender`).
  - `"calcular métricas"` → aciona o Módulo 3 (`metrics`).
  - `"ajuda"` / `"sair"`.

## Como Executar

```bash
# Modo voz completo (requer microfone + PyAudio)
python -m modules.voice_assistant.commands

# Modo texto no terminal (recomendado no WSL2 sem microfone)
python -m modules.voice_assistant.commands --text

# Comando único não interativo (útil para testes rápidos)
python main.py assistant --command "calcular metricas" --tts text
python main.py assistant --command "farmacia mais proxima" --tts text --no-browser
```
