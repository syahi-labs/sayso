# Third-party notices

Syahi Sayso is open source under the Apache License 2.0, Copyright 2026 Syahi Technologies LLP (see `LICENSE` and `NOTICE`). It uses the open source components and models below, each under its own licence. Those licences are not changed by the Sayso licence.

Versions are the ones in `uv.lock`. This file lists runtime components only. Test tools (pytest, pytest-timeout and their dependencies) are used for development and are not part of what runs.

## Licence texts

Standard texts are in the `licenses/` folder of this repository: `LGPL-3.0.txt`, `GPL-3.0.txt`, `MIT.txt`, `Apache-2.0.txt`, `MPL-2.0.txt`, `Python-3.11.txt` and `Python-3.11-included-software.rst`. BSD licences are short and are carried by each package; the app carries the packages' own files (`<package>.dist-info`).

For most Python packages the licence text also ships inside the installed package, in `<package>.dist-info/licenses/`. The exceptions are:

- ctranslate2 (MIT), flatbuffers (Apache-2.0), tokenizers (Apache-2.0), pyobjc-core (MIT) and pyobjc-framework-applicationservices, -avfoundation, -coreaudio and -coremedia (MIT) ship no licence text at all; use `licenses/MIT.txt` and `licenses/Apache-2.0.txt`.
- pywhispercpp's wheel carries only pywhispercpp's own MIT text. The whisper.cpp and ggml libraries inside it (see the next section) have no licence file in the wheel, so the notice for them is in this file and `licenses/MIT.txt` has the text.
- llama-cpp-python's wheel carries only llama-cpp-python's own MIT text. The llama.cpp and ggml libraries inside it (see the section after whisper.cpp) have no licence file in the wheel, so the notice for them is in this file and `licenses/MIT.txt` has the text.
- onnxruntime ships `onnxruntime/LICENSE` and `onnxruntime/ThirdPartyNotices.txt` in the package folder (not in `dist-info`). The second file lists the licences of the third-party code inside onnxruntime.
- certifi and tqdm carry only the short MPL-2.0 "Exhibit A" notice (plus, for tqdm, its MIT text); the full MPL-2.0 is in `licenses/MPL-2.0.txt`.

## Components that need special handling

### pynput 1.8.2: LGPL-3.0-or-later

Copyright (C) 2015-2024 Moses Palmér. Licensed under the GNU Lesser General Public License version 3 or later. The package itself ships only the LGPL text (`COPYING.LGPL`); because LGPL-3.0 section 4 also calls for the GPL text it builds on, both verbatim FSF texts are in `licenses/LGPL-3.0.txt` and `licenses/GPL-3.0.txt`. Project page: https://github.com/moses-palmer/pynput.

Syahi Sayso uses pynput unmodified, as a Python library that is imported dynamically. You may replace it with a modified or newer interface-compatible version. The source of Sayso is at https://github.com/syahi-labs/sayso, and https://github.com/syahi-labs/sayso/blob/main/packaging/README.md#your-own-version-of-pynput shows the commands, for Sayso from source and for `Sayso.app`, where pynput is packed inside the app. Reverse engineering for the purpose of debugging such a replacement is permitted. Together with the notice above and the licence texts in `licenses/`, this is intended to meet LGPL-3.0 section 4.

### PyAV (av) 18.1.0 and the libraries bundled in its wheel

PyAV itself is BSD-3-Clause, with copyright retained by its original committers (see the package's `AUTHORS.rst`). It is imported by faster-whisper; Sayso passes decoded audio, so PyAV's decoder is not called.

The Sayso app bundle (the `.dmg`) will not ship PyAV. A small stand-in module takes its place inside the bundle, so none of the FFmpeg, x264 or x265 libraries described below are distributed in the app. The notes below apply when you install Sayso from source with `uv`, because that installs the PyAV wheel from PyPI.

The macOS binary wheel bundles FFmpeg 8.x shared libraries (libavcodec, libavformat, libavfilter, libavdevice, libswscale, libswresample, libavutil), built by the pyav-ffmpeg project (https://github.com/PyAV-Org/pyav-ffmpeg), together with the codec libraries in the table below. In this wheel, libavcodec links libx264 and libx265 (its configure line includes `--enable-libx264 --enable-libx265 --enable-version3`; `otool -L` shows both libraries loaded). FFmpeg's legal page (https://ffmpeg.org/legal.html) says that when such GPL libraries are used, the GPL applies to all of FFmpeg. So when this build is distributed it must be treated as licensed under the GPL, version 2 or later at minimum, whatever licence string the library reports about itself (it reports "LGPL version 3 or later"). The build also sets `--enable-version3`, which raises FFmpeg's own parts to version 3. FFmpeg is a trademark of Fabrice Bellard, originator of the FFmpeg project. FFmpeg source: https://ffmpeg.org/download.html.

Each bundled library, with its licence taken from the project's own licence file:

| Library (file in wheel) | Licence | Copyright | Licence file checked |
|---|---|---|---|
| FFmpeg (libav* and libsw*, 7 libraries) | LGPL-2.1-or-later as source; GPL as built here (see above) | the FFmpeg developers | https://ffmpeg.org/legal.html |
| libx264 (libx264.165) | GPL-2.0-or-later; a commercial licence is also offered by the project | Copyright (C) 2003-2024 x264 project | https://github.com/mirror/x264 `COPYING` and source headers; https://www.videolan.org/developers/x264.html |
| libx265 (libx265.216) | GPL-2.0-or-later; a commercial licence is also offered by the project | Copyright (C) 2013-2020 MulticoreWare, Inc | https://github.com/videolan/x265 `COPYING` |
| libmp3lame (libmp3lame.0, LAME 3.x) | LGPL-2.0 ("GNU Library General Public License", version 2). LAME's mpglib decoder is GPL; the FFmpeg wheel uses the encoder library | LAME Project (Mike Cheng, Mark Taylor and others) | LAME `COPYING` and `README` at https://sourceforge.net/p/lame/svn/HEAD/tree/trunk/lame/ ; https://lame.sourceforge.io/license.txt |
| libopus (libopus.0) | BSD-3-Clause (modified; royalty-free patent licences stated in the file) | Xiph.Org, Skype Limited, Octasic, Jean-Marc Valin, Timothy B. Terriberry, CSIRO, Gregory Maxwell, Mark Borgerding, Erik de Castro Lopo, Mozilla, Amazon | https://github.com/xiph/opus `COPYING` |
| libvpx (libvpx.12) | BSD-3-Clause, plus a separate patent grant (`PATENTS`) | The WebM Project authors | https://github.com/webmproject/libvpx `LICENSE` |
| libwebp, libwebpmux and libsharpyuv (libwebp.7, libwebpmux.3, libsharpyuv.0) | BSD-3-Clause, plus a separate patent grant (`PATENTS`); sharpyuv is part of the libwebp source tree | Google Inc. | https://github.com/webmproject/libwebp `COPYING` |
| dav1d (libdav1d.7) | BSD-2-Clause | Copyright (c) 2018-2025 VideoLAN and dav1d authors | https://github.com/videolan/dav1d `COPYING` |
| SVT-AV1 (libSvtAv1Enc.4) | BSD-3-Clause-Clear, plus the Alliance for Open Media patent licence (`PATENTS.md`) | Copyright (c) 2021 Alliance for Open Media | https://github.com/AOMediaCodec/SVT-AV1 `LICENSE.md` |
| opencore-amr (libopencore-amrnb.0, libopencore-amrwb.0) | Apache-2.0 | OpenCORE framework authors (Google Android project) | https://github.com/BelledonneCommunications/opencore-amr `LICENSE` and `README` |

The wheel also uses macOS system frameworks (AudioToolbox, VideoToolbox, CoreMedia and similar), zlib, bzip2 and libiconv from the operating system. They are not bundled. The GPL-2.0 text for x264 and x265 is at https://www.gnu.org/licenses/old-licenses/gpl-2.0.txt; `licenses/GPL-3.0.txt` covers the version 3 case.

### whisper.cpp and ggml, in the pywhispercpp 1.5.1 wheel (in the app; optional extra `whispercpp` from source)

The whisper.cpp backend (the default on Apple Silicon, `stt.backend = "auto"` or `"whispercpp"`; from source it comes with the extra `whispercpp`) uses pywhispercpp, which is MIT, Copyright (c) 2023 Abdeladim Sadiki. Its macOS wheel bundles shared libraries built from whisper.cpp (`libwhisper`, 1.8.5) and ggml (`libggml*`, 0.13.1, including the Metal backend `libggml-metal` that runs the model on the Mac GPU and the CPU and Accelerate (BLAS) backends). Both projects are MIT, Copyright (c) 2023-2026 The ggml authors (https://github.com/ggml-org/whisper.cpp, https://github.com/ggml-org/ggml). The full MIT text is in `licenses/MIT.txt`; it applies to these libraries and its notice must travel with them. The Metal library is compiled into the wheel; the Accelerate framework is part of macOS and is not bundled. Unmodified. The Sayso app (`Sayso.dmg` and `Sayso-offline.dmg`) ships these libraries and the compiled pywhispercpp module, so this notice and `licenses/MIT.txt` travel with it. The offline installer also carries one speech model file, `ggml-large-v3-turbo-q5_0.bin`: OpenAI Whisper large-v3-turbo (MIT, Copyright (c) 2022 OpenAI) converted and quantised to 5 bits by the whisper.cpp project (MIT, as above), fetched from the official repository at a pinned commit and checked against a pinned SHA256 at build time. The model is not modified by Sayso.

### llama.cpp and ggml, in the llama-cpp-python 0.3.38 wheel (in the app; optional extra `smart` from source)

The Polished clean-up (`refine.backend = "smart"`; from source it comes with the extra `smart`, Apple Silicon only) runs a small language model with llama-cpp-python, which is MIT, Copyright (c) 2023 Andrei Betlen. Its macOS wheel bundles shared libraries built from llama.cpp (`libllama`, `libmtmd`) and its own copy of ggml (`libggml*`, including the Metal backend `libggml-metal` and the CPU and Accelerate (BLAS) backends), version 1 in their file names. Both projects are MIT, Copyright (c) 2023-2026 The ggml authors (https://github.com/ggml-org/llama.cpp, https://github.com/ggml-org/ggml). The full MIT text is in `licenses/MIT.txt`; it applies to these libraries and its notice must travel with them. They sit in `llama_cpp/lib` inside the app, apart from the whisper.cpp copy of ggml (version 0.13.1 in its file names), so the two never share a file. The wheel comes from the llama-cpp-python project's own wheel index (https://abetlen.github.io/llama-cpp-python/whl/metal), and `uv.lock` pins its SHA256. Unmodified. It needs three small packages that are in the table below: diskcache, jinja2 and markupsafe.

### Code inside other compiled packages (in the app)

tokenizers, hf-xet, ctranslate2, pywhispercpp, llama-cpp-python and pyyaml bring compiled files, and code by other people is inside them: almost 300 libraries written in Rust, and C and C++ code such as Oniguruma, AWS-LC, spdlog, ruy, pybind11 and LibYAML. `licenses/compiled-parts.md` names what we found in them, with licences and copyright lines. `licenses/compiled-parts-notices.txt` has the licence texts that have no file of their own in that folder.

### Python 3.11 and the libraries that come with it (in the app)

The Sayso app carries its own Python (CPython 3.11), Copyright (c) 2001-2023 Python Software Foundation; All Rights Reserved. Its licence is PSF-2.0, together with the older licences of the same code; the full text is in `licenses/Python-3.11.txt`. It is used unmodified. Python itself contains code by other people, such as expat, libmpdec and SipHash; their notices are in Python's own list, `licenses/Python-3.11-included-software.rst`.

The releases are built with the Python for macOS from https://www.python.org. These libraries come with it:

| Library | Licence | Copyright |
|---|---|---|
| OpenSSL 3.0 (`libcrypto`, `libssl`) | Apache-2.0 (`licenses/Apache-2.0.txt`) | The OpenSSL Project Authors |
| SQLite 3 (inside Python's `sqlite3` module) | public domain | none claimed |
| XZ Utils 5.2, the library liblzma (inside Python's `lzma` module) | public domain | none claimed (written by Lasse Collin and others) |

Python uses the bzip2, zlib and libffi of macOS, so the releases carry no copy of them for Python. An app that you build with another Python can carry that Python's copies: bzip2 (bzip2 licence, Julian Seward), zlib (Zlib, Jean-loup Gailly and Mark Adler) and libffi (MIT, Anthony Green, Red Hat, Inc and others). GNU readline never goes into the app.

onnxruntime holds a zlib of its own. Its notice, with those of everything else inside onnxruntime, is in `onnxruntime/ThirdPartyNotices.txt`, which the app carries.

### PyInstaller 6.22.3 (in the app)

The program file of the app, `Contents/MacOS/Sayso`, is PyInstaller's start program: Copyright (c) 2010-2023, PyInstaller Development Team; Copyright (c) 2005-2009, Giovanni Bajo; based on previous work under copyright (c) 2002 McMillan Enterprises, Inc. It is GPL-2.0-or-later with an exception that lets anybody ship it inside a packed app without any restriction. PyInstaller's run-time hooks in the app are Apache-2.0 (`licenses/Apache-2.0.txt`).

### sounddevice 0.5.6 and PortAudio

sounddevice is MIT, Copyright (c) 2015-2025 Matthias Geier. It records through a library, PortAudio by Ross Bencina and Phil Burk: MIT, Copyright (c) 1999-2006 Ross Bencina and Phil Burk (`licenses/MIT.txt`).

The Sayso app has its own copy of this library, `libportaudio.dylib`. It is built from the source of release 19.7.0 (https://files.portaudio.com/archives/pa_stable_v190700_20210406.tgz) with one change, PortAudio's own cure for a recording that can hang when it ends (https://github.com/PortAudio/portaudio/commit/1ca0eeedb678c3cca80f3306c474d69a7a4b5278). The changed lines are in `packaging/portaudio/stop-hang.patch` in Sayso's repository.

The sounddevice wheel carries PortAudio for macOS without that change. Sayso installed from source uses it, unless another one lies in `~/lib` or `/usr/local/lib`. The same wheel also contains Windows PortAudio DLLs, including `libportaudio32bit-asio.dll`, `libportaudio64bit-asio.dll` and `libportaudioarm64-asio.dll`, which include the Steinberg Audio Stream I/O (ASIO) SDK by Steinberg Media Technologies GmbH. Steinberg offers the ASIO SDK under GPLv3 or a proprietary Steinberg licence (https://heise.de/-10963451). These DLLs are never loaded on macOS or Linux. The Sayso app leaves them out. They are on your disk only when you install Sayso from source, because they are in the package.

### certifi and tqdm: MPL-2.0

Both are used unmodified. certifi: Mozilla Foundation (CA bundle), packaged by Kenneth Reitz. tqdm: see the table. The MPL-2.0 text is in `licenses/MPL-2.0.txt`.

## Python packages (runtime)

"Group" says where a package is installed: `all` on every platform, `macOS` only on macOS, `Linux` only on Linux.

| Package | Version | Group | Licence | Copyright |
|---|---|---|---|---|
| anyio | 4.15.0 | all | MIT | Copyright (c) 2018 Alex Grönholm |
| av | 18.1.0 | all | BSD-3-Clause (bundled libraries: see above) | Copyright retained by original committers |
| certifi | 2026.10.23 | all | MPL-2.0 | Mozilla Foundation (CA bundle); packaged by Kenneth Reitz |
| cffi | 2.1.1 | all | MIT-0 | Armin Rigo, Maciej Fijalkowski |
| charset-normalizer (extra `whispercpp`) | 3.5.3 | all | MIT | Copyright (c) 2025 TAHRI Ahmed R. |
| click | 8.5.0 | all | BSD-3-Clause | Copyright 2014 Pallets |
| ctranslate2 | 4.8.2 | all | MIT | OpenNMT |
| diskcache (extra `smart`) | 5.6.4 | macOS | Apache-2.0 | Copyright 2016-2022 Grant Jenks |
| faster-whisper | 1.2.1 | all | MIT | Copyright (c) 2023 SYSTRAN |
| filelock | 4.3.3 | all | MIT | Copyright (c) 2025 Bernát Gábor and contributors |
| flatbuffers | 25.12.19 | all | Apache-2.0 | Derek Bailey and the FlatBuffers authors (Google) |
| fsspec | 2026.7.0 | all | BSD-3-Clause | Copyright (c) 2018, Martin Durant |
| h11 | 0.16.0 | all | MIT | Copyright (c) 2016 Nathaniel J. Smith and other contributors |
| hf-xet | 1.6.0 | all | Apache-2.0 | Hugging Face, Inc. |
| httpcore | 1.0.9 | all | BSD-3-Clause | Copyright © 2020, Encode OSS Ltd |
| httpx | 0.28.1 | all | BSD-3-Clause | Copyright © 2019, Encode OSS Ltd |
| huggingface-hub | 1.29.0 | all | Apache-2.0 | Hugging Face, Inc. |
| idna | 3.19 | all | BSD-3-Clause | Copyright (c) 2013-2026, Kim Davies and contributors |
| jinja2 (extra `smart`) | 3.1.6 | macOS | BSD-3-Clause | Copyright 2007 Pallets |
| llama-cpp-python (extra `smart`; bundles llama.cpp and ggml, see above) | 0.3.38 | macOS (Apple Silicon) | MIT | Copyright (c) 2023 Andrei Betlen |
| markupsafe (extra `smart`) | 3.0.4 | macOS | BSD-3-Clause | Copyright 2010 Pallets |
| numpy | 2.4.6 (Python 3.11) / 2.5.2 (Python 3.12) | all | BSD-3-Clause, with bundled parts under 0BSD, MIT, Zlib and CC0-1.0 | NumPy Developers |
| onnxruntime | 1.29.0 | all | MIT (third-party code: see `onnxruntime/ThirdPartyNotices.txt`) | Microsoft Corporation |
| packaging | 26.3 | all | Apache-2.0 or BSD-2-Clause | Donald Stufft and individual contributors |
| platformdirs (extra `whispercpp`) | 4.16.0 | all | MIT | Copyright (c) 2010-202x The platformdirs developers |
| protobuf | 7.36.1 | all | BSD-3-Clause | Copyright 2008 Google Inc. |
| psutil | 7.2.2 | all | BSD-3-Clause | Copyright (c) 2009, Jay Loden, Dave Daeschler, Giampaolo Rodola |
| pycparser | 3.0 | all | BSD-3-Clause | Copyright (c) 2008-2022, Eli Bendersky |
| pynput | 1.8.2 | all | LGPL-3.0-or-later (see above) | Copyright (C) 2015-2024 Moses Palmér |
| pyobjc-core, pyobjc-framework-applicationservices, pyobjc-framework-avfoundation, pyobjc-framework-cocoa, pyobjc-framework-coreaudio, pyobjc-framework-coremedia, pyobjc-framework-coretext, pyobjc-framework-quartz, pyobjc-framework-servicemanagement | 12.2.2 | macOS | MIT | Copyright 2002, 2003 Bill Bumgarner, Ronald Oussoren, Steve Majewski, Lele Gaifax et al; 2003-2025 Ronald Oussoren |
| pywhispercpp (extra `whispercpp`; bundles whisper.cpp and ggml, see above) | 1.5.1 | all | MIT | Copyright (c) 2023 Abdeladim Sadiki |
| pyyaml | 6.0.3 | all | MIT | Copyright (c) 2017-2021 Ingy döt Net; (c) 2006-2016 Kirill Simonov |
| requests (extra `whispercpp`) | 2.34.2 | all | Apache-2.0 | Kenneth Reitz and contributors |
| six | 1.17.0 | all | MIT | Copyright (c) 2010-2024 Benjamin Peterson |
| sounddevice | 0.5.6 | all | MIT (bundles PortAudio, MIT; see above) | Copyright (c) 2015-2025 Matthias Geier |
| tokenizers | 0.23.1 | all | Apache-2.0 | Hugging Face, Inc. |
| tqdm | 4.70.0 | all | MPL-2.0 and MIT | MPL-2.0: 2015-2026 (c) Casper da Costa-Luis. MIT: 2016 (c) Google Inc. ; 2013 (c) Noam Yorav-Raphael, original author |
| typing-extensions | 4.16.0 | all | PSF-2.0 | Python Software Foundation |
| urllib3 (extra `whispercpp`) | 2.8.1 | all | MIT | Copyright (c) 2008-2020 Andrey Petrov and contributors |
| evdev | 2.0.0 | Linux | BSD-3-Clause | evdev contributors; see the installed package |
| python-xlib | 0.33 | Linux | LGPL-2.1-or-later | python-xlib contributors; used unmodified as an installed library, with the same replaceability terms as pynput above |

## Models

Model weights are not part of this repository. They are downloaded by the user or operator from their original hosts, except the default speech model and the Polished clean-up model, which Sayso downloads from `models.syahi.sh` (both described below).

| Model | Used for | Licence | Copyright |
|---|---|---|---|
| Whisper medium, as the CTranslate2 conversion Systran/faster-whisper-medium | Speech recognition with the faster-whisper backend (when it is chosen, when whisper.cpp is not installed or does not load, and when a speech server does not answer) | MIT (conversion); original openai/whisper-medium is Apache-2.0 on its Hugging Face card and MIT in the openai/whisper GitHub repository | OpenAI; conversion by SYSTRAN |
| Whisper large-v3, as the CTranslate2 conversion Systran/faster-whisper-large-v3 | Optional speech recognition model, chosen in config | MIT (conversion); original openai/whisper-large-v3 is Apache-2.0 on its Hugging Face card and MIT in the openai/whisper GitHub repository | OpenAI; conversion by SYSTRAN |
| Whisper large-v3-turbo, 5-bit quantised, as ggml-large-v3-turbo-q5_0.bin from ggerganov/whisper.cpp | Speech recognition with the whisper.cpp backend (the default on Apple Silicon; bundled in `Sayso-offline.dmg`) | MIT (the repository card says MIT); original openai/whisper-large-v3-turbo is MIT | OpenAI; ggml conversion by the whisper.cpp project |
| Whisper large-v3-turbo (16-bit, `ggml-large-v3-turbo.bin`) and Whisper medium (5-bit, `ggml-medium-q5_0.bin`), from ggerganov/whisper.cpp | Optional whisper.cpp models, chosen in config | MIT (the repository card says MIT) | OpenAI; ggml conversion by the whisper.cpp project |
| Silero VAD v6 (`silero_vad_v6.onnx`, shipped inside faster-whisper) | Voice activity detection | MIT | Silero Team; see the silero-vad repository |
| Polished clean-up model (a fine-tune of Qwen3-0.6B, q4_k_m GGUF), see below | Text clean-up at the level Polished | Apache-2.0 (base model); training text CC BY 4.0 and MIT, see below | Alibaba Cloud (Qwen Team) for the base model; training text by AI4Bharat |

### The default speech model

`ggml-large-v3-turbo-q5_0.bin` (about 574 MB) is OpenAI's Whisper large-v3-turbo, converted to ggml and quantised to 5 bits by the whisper.cpp project. It is the file of the official whisper.cpp repository (https://huggingface.co/ggerganov/whisper.cpp), passed on unchanged: Syahi serves a copy from `https://models.syahi.sh/ggml-large-v3-turbo-q5_0.bin`, and Sayso checks it against the SHA256 of the official file before using it. It is also the file carried inside `Sayso-offline.dmg`.

Both the model and the conversion are MIT:

- Whisper: Copyright (c) 2022 OpenAI (https://github.com/openai/whisper)
- whisper.cpp: Copyright (c) 2023-2026 The ggml authors (https://github.com/ggml-org/whisper.cpp)

The MIT text, with its permission notice, is in `licenses/MIT.txt`. It applies to this file under both copyright lines, and this notice and that text ship with the app that downloads and runs the model.

<a name="the-smart-clean-up-model"></a>

### The Polished clean-up model

`sayso-smart-v3-q4_k_m.gguf` (about 397 MB) is a modified version of Qwen3-0.6B, Copyright 2024 Alibaba Cloud (Apache-2.0). The modification: a LoRA adapter trained for Sayso was merged into the base weights, and the result was converted to GGUF and quantised to 4 bits (q4_k_m) with llama.cpp (MIT, used as a tool only; nothing of it is in the model). The file is downloaded once from `https://models.syahi.sh/sayso-smart-v3-q4_k_m.gguf` and checked against a pinned SHA256 and size, or carried inside the app.

The Apache-2.0 text of Qwen3-0.6B (its `LICENSE`, whose appendix reads "Copyright 2024 Alibaba Cloud") travels with the weights: this notice and `licenses/Apache-2.0.txt` (the text) ship with the app that downloads and runs them. Upstream Qwen3-0.6B ships no `NOTICE` file, so there is none to carry; this paragraph is the statement of the change.

Text the model was trained on, all public:

- **IndicVoices (Hindi), by AI4Bharat, CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/). Only the transcript text of the Conversation and Extempore parts was used. It was modified: lines were filtered, punctuation was stripped and noise (filler words and repeats) was added to make training inputs. This does not mean AI4Bharat endorses Sayso or the model.
- **IndicCMix (Hindi) by AI4Bharat, MIT License, Copyright (c) AI4Bharat**

  ```
  MIT License

  Copyright (c) AI4Bharat

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.
  ```

  Dataset: https://huggingface.co/datasets/ai4bharat/IndicCMix. Transcript text from the native-script code-mixed, full native-script and English columns was used.
- Short example lines written for this project, which have no licence to pass on.
- Reference answers for training were produced by qwen2.5:7b-instruct (Apache-2.0) with the same word checks Sayso uses.

The Qwen2.5 3B model is under the Qwen Research licence (non-commercial) and the 72B model is under the Qwen licence. Neither is used by Syahi Sayso.
