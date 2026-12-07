### Ollama-gui


![Screenshot](ollama-gui.png)


A single-file chat client based on **GTK 4** for the local **Ollama** and the cloud APIs

**OpenAI**, **Anthropic (Claude)** and **Google Gemini**. The entire codebase consists of a single file,

`ollama_gui.c`, with no frameworks or external resources: it can be built with a single command.

![GTK4](https://img.shields.io/badge/GTK-4.10%2B-3584e4) ![C](https://img.shields.io/badge/C-single--file-555555)

## Features


- **Four providers in a single window**: Ollama (local), OpenAI and compatible

  servers (LM Studio, llama.cpp, OpenRouter…), Anthropic, Google Gemini.

  The conversation format is canonical — Ollama (role/content/images) — and is

  translated on the fly for each provider.

- **Chat tabs**: `Ctrl+T` — a new tab with its own provider, model and

  parameters; keys and server addresses are shared across all tabs.

- **Streaming** of responses in the background (working thread; GTK is not called outside the main

  thread), the Stop button takes effect within 50 ms, the status bar shows

  the time to the first token and tokens per second.

- **Resilience to disconnections**: if the connection is lost, the response resumes from where

  it left off or the request is resent (up to 2 times), with diagnostics from

  the Ollama (systemd) log.
- **Attachments**: images (base64), text files (inserted into the message

  as `<file name="…">…</file>`), documents — PDFs (poppler, with OCR via

  Tesseract for scans), DOCX/PPTX/XLSX/ODT/ODS/ODP/EPUB are read by built-in

  parsers, `.doc`/`.rtf`/`.ppt`/ `.xls` — via antiword/catdoc or LibreOffice.

- **LaTeX in replies**: equations (`$…$`, `$$…$$`, `\(…\)`, `\[…\]`, amsmath)

  are typeset using pdflatex and displayed as images in the theme colour; copying

  the selection returns the source LaTeX.

- **Markdown in replies**: headings, highlighting, code and code blocks, lists and

  task lists, quotes, links, tables. The markup is hidden behind an invisible tag rather than

  being removed — copying the text yields the original Markdown.

- **Web search**: ticking this box enables searching via each vendor’s mechanism

  (Gemini `google_search`, Anthropic `web_search`, OpenAI `web_search_options`),

  whilst for Ollama, the client itself executes the `web_search`/`web_fetch` tool calls

  via ollama.com (up to 4 rounds per turn).
- **Auto-adaptation**: if the API returns an HTTP 400/422 response containing a parameter name, that parameter

  is flagged as unsupported for this model and the request is sent without it;

  if the output token limit is exceeded, the limit is ‘learned’ and applied.

- **Auto-resumption**: a response truncated due to the token limit is resumed

  automatically (up to 8 times) and merged into a single bubble and a single history entry.

- **Ollama automatic context** (`num_ctx`): increases in increments of 8192 up to

  the length at which the model was trained (`/api/show`), so that Ollama does not

  silently truncate the beginning of a long prompt.

- **Saving**: ‘Save chat…’ (Markdown or JSON history with images,

  the name becomes the filename and window title) and ‘Save code…’ (code blocks from

  the latest response, with editable file names).

- **Request preview**: the ‘Preview request’ button displays the URL, headers

  (keys are masked) and the JSON that will be sent to the provider.

## Configuration


`~/.config/ollama-gui/config.ini` (permissions `600`). Stores: the provider and the latest

model for each one, server addresses, generation parameters, learnt

parameter constraints and token limits, recent save folders, and the

settings tab. ** API keys are written in plain text only if the

‘Remember keys on disk’ tickbox is selected **, otherwise, they are not included in the file.
