> [!IMPORTANT]
> ## Xbox One X version
> This is an unofficial, experimental fork of [xAI Studio](https://github.com/ChristopheCONIGLIO/xAIstudio) for the **Xbox One X in Developer Mode**. Language models run on the console's GPU.
>
> **[Download the Xbox One X build (1.0.0.17200)](https://github.com/DUKEfreeman685/xAIstudio-one-x/releases/tag/v1.0.0.17200)** · install steps, measured speeds and limitations are on that page.
>
> **Status:** working on the test console. A stress test of several hours is running; results pending.
>
> Tested on one Xbox One X. Everything below is the original project's README: its download links and "Tested on Series X" refer to the original app, not to this build.

<div align="center">

<img src="uwp/studio/favicon.svg" alt="" width="90">

# xAI Studio

**Run AI locally on your Xbox.**

Chat, generate images, build workflows and discover Hugging Face models from your browser.

[![Release](https://img.shields.io/github/v/release/ChristopheCONIGLIO/xAIstudio?label=release&color=107c10)](https://github.com/ChristopheCONIGLIO/xAIstudio/releases/tag/v1.0.0) [![Downloads](https://img.shields.io/github/downloads/ChristopheCONIGLIO/xAIstudio/total?color=107c10)](https://github.com/ChristopheCONIGLIO/xAIstudio/releases/download/v1.0.0/xAI-Studio-Xbox.zip) [![License](https://img.shields.io/badge/license-MIT-107c10)](LICENSE)

**[Download v1.0.0 (26.5 MB)](https://github.com/ChristopheCONIGLIO/xAIstudio/releases/download/v1.0.0/xAI-Studio-Xbox.zip)** · [Official website](https://christopheconiglio.github.io/xAIstudio/) · [Installation](docs/install-release.md) · [Release notes](https://github.com/ChristopheCONIGLIO/xAIstudio/releases/tag/v1.0.0) · [User guide](docs/using-the-app.md)

Xbox Developer Mode · UWP Type: Game · Tested on Series X

<img src="docs/screenshots/09-xbox-setup.webp" alt="xAI Studio running on an Xbox Series X" width="720">

</div>

---

## How it works

Start xAI Studio on your Xbox. Open its local address from your PC, Mac or phone. The console runs the AI, hosts the interface and stores your work. Your browser is simply the control panel.

```mermaid
flowchart LR
    B["PC / Mac / Phone"] <-->|"Local network"| X["Xbox · xAI Studio"]
    X --> M["Local AI models"]
    X --> W["Autonomous workflows"]
    X --> D["Local storage"]
```

**No PC-side server. No cloud AI subscription.** Workflows are designed to run independently of the browser while the Xbox app stays active; unattended execution is not yet fully validated. Internet access is needed for model downloads and optional online connectors.

## Features

| | Workspace | What you can do |
| :---: | --- | --- |
| 💬 | **Chat** | Chat with local language models, keep history, copy syntax-highlighted code and choose Off, Limited or Auto thinking on supported models. |
| 🖼️ | **Image** | Generate images locally and inspect them in an interactive zoomable viewer. |
| ⚡ | **Automate** | Connect AI blocks, run visual workflows autonomously and inspect results. |
| 📚 | **Model Library** | Search Hugging Face, download compatible GGUF models directly to Xbox and manage installed models. |

Additional tools include WAV transcription and text-to-speech. Model speed and context depend on available console memory. Jobs run sequentially.

## xAI Studio in action

<table>
<tr>
<td width="50%"><b>Local chat</b><br><a href="docs/screenshots/02-chat-answer.webp"><img src="docs/screenshots/02-chat-answer.webp" alt="Qwen3.5 answering a question about black holes" width="100%"></a></td>
<td width="50%"><b>Image generation</b><br><a href="docs/screenshots/04-image-generation.webp"><img src="docs/screenshots/04-image-generation.webp" alt="Xbox controller generated with SD-Turbo" width="100%"></a></td>
</tr>
<tr>
<td width="50%"><b>Visual workflows</b><br><a href="docs/screenshots/05-workflow-editor.webp"><img src="docs/screenshots/05-workflow-editor.webp" alt="Visual workflow editor with AI and GitHub nodes" width="100%"></a></td>
<td width="50%"><b>Model Library (Hugging Face)</b><br><a href="docs/screenshots/08-model-library.webp"><img src="docs/screenshots/08-model-library.webp" alt="Model library showing installed AI models on Xbox" width="100%"></a></td>
</tr>
</table>

See the [illustrated user guide](docs/using-the-app.md) for all screenshots, including thinking controls, code generation, live workflow execution and the model library.

## Installation

**Requirements:** Xbox in Developer Mode, a device on the same trusted local network, and enough storage for the models.

1. Enable [Xbox Developer Mode](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/devkit-activation).
2. [Download xAI-Studio-Xbox.zip](https://github.com/ChristopheCONIGLIO/xAIstudio/releases/download/v1.0.0/xAI-Studio-Xbox.zip) and extract it. See [release notes and SHA-256 checksum](https://github.com/ChristopheCONIGLIO/xAIstudio/releases/tag/v1.0.0).
3. Enable Xbox Device Portal in Dev Home and install the MSIX with the supplied dependency and signing certificate as required.
4. **Required: set UWP Type to Game** in Dev Home: highlight xAI Studio, open View details with the controller's View button, and change App to Game. App mode does not provide enough memory for the starter models.
5. Launch xAI Studio and allow initial model setup to complete.
6. Open the address displayed on the television in your browser, for example `http://192.168.1.21:11434`.

[Detailed installation guide](docs/install-release.md) · [User guide](docs/using-the-app.md)

Version 1.0.0 was tested successfully on the maintainer's Xbox Series X on 7 December 2026. Earlier screenshots show GPU chat, image generation, workflow execution and model management. The full acceptance checklist is still open, and Series S compatibility has not been verified. See the [console validation checklist](docs/release-readiness.md).

> The local HTTP server does not authenticate clients. Only use it on a trusted private network. Never expose the port to the internet.

## Frequently asked questions

[Read the FAQ](docs/faq.md) for console compatibility, Developer Mode, model downloads, privacy, memory limits and pricing.

## Contact & feedback

Questions, suggestions or bug reports? Contact [christophe.coniglio@gmail.com](mailto:christophe.coniglio@gmail.com). For suspected security vulnerabilities, please use email rather than posting details publicly.

## Credits & license

xAI Studio is maintained by [ChristopheCONIGLIO](https://github.com/ChristopheCONIGLIO), powered by the [xllama](https://github.com/gianlucamazza/xllama) inference engine created by Gianluca Mazza and its contributors. Original copyright and third-party notices are retained.

[MIT license](LICENSE) · [Third-party notices](LICENSES/NOTICE) · [Privacy](docs/privacy.md) · [Security](docs/SECURITY.md)

Independent project. Not affiliated with or endorsed by Microsoft, Xbox, or xAI.