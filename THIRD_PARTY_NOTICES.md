# Third-Party Notices

This repository (`liry24/voicevox-go`) contains Go source code licensed under the [MIT License](./LICENSE).

Distributed container images (`ghcr.io/liry24/voicevox-go`, OCI license `LicenseRef-VOICEVOX-Composite`) bundle third-party native libraries, dictionaries, and voice models governed by their respective licenses and terms of use listed below.

---

## 1. VOICEVOX CORE (`v0.17.1-liry.5`, fork of `0.17.1`)

- Source: `https://github.com/liry24/voicevox_core` (low-memory fork of `https://github.com/VOICEVOX/voicevox_core`)
- License: **MIT License** (`Copyright (c) 2021 Hiroshiba Kazuyuki`)

---

## 2. VOICEVOX ONNX Runtime (`1.23.2`)

- Source: `https://github.com/VOICEVOX/onnxruntime-builder`
- License / Terms: **VOICEVOX ONNX Runtime 利用規約**
  - Commercial and non-commercial use permitted.
  - Redistribution embedded in applications permitted.
  - When using generated audio, comply with the terms of each voice library and include required VOICEVOX credit attribution.
  - Reverse engineering / decompilation is prohibited.
  - Full text is bundled inside container images at `/usr/share/licenses/voicevox-go/ONNXRUNTIME_TERMS.txt`.

---

## 3. VOICEVOX Voice Models (`voicevox_vvm` `0.17.1`)

- Source: `https://github.com/VOICEVOX/voicevox_vvm`
- License / Terms: **VOICEVOX 音声モデル 利用規約** + individual character voice library terms.
  - VOICEVOX credit attribution is required when using generated audio (e.g., `VOICEVOX:ずんだもん`).
  - Downstream users granted permission to use generated audio must also be obligated to comply with character voice library terms.
  - Full `TERMS.txt` from `VOICEVOX/voicevox_vvm` `0.17.1` is bundled inside container images at `/usr/share/licenses/voicevox-go/TERMS.txt`.
  - **Characters with corporate / commercial prior-approval restrictions** (selectable via `ARG VVM_FILES`):
    - 青山龍星 (`15.vvm`)
    - もち子さん (`15.vvm`)
    - No.7 (`6.vvm`)
    - Voidoll (`17.vvm`)
    - 後鬼 (`7.vvm`, `16.vvm`)
    - ぞん子 (`18.vvm`)
    - ユーレイちゃん (`20.vvm`)

---

## 4. Open JTalk Dictionary (`1.11`, UTF-8)

- Source: `https://github.com/r9y9/open_jtalk` (`open_jtalk_dic_utf_8-1.11.tar.gz`)
- License: **Modified BSD License**
  - Nagoya Institute of Technology (Department of Computer Science / HTS Working Group)
  - Nara Institute of Science and Technology (NAIST)
  - The UniDic Consortium
  - Full `COPYING` text is bundled inside container images at `/usr/share/licenses/voicevox-go/OPEN_JTALK_COPYING`.

---

## 5. libopus (`libopus0`)

- License: **BSD 3-Clause License** (`Copyright 2001-2023 Xiph.Org, Skype Limited, Octasic, Jean-Marc Valin, Timothy B. Terriberry, CSIRO, Gregory Maxwell, Mark Borgerding, Erik de Castro Lopo`)

---

## 6. jemalloc (`libjemalloc2`)

- License: **BSD 2-Clause License** (`Copyright (C) 2002-present Jason Evans, Mozilla Foundation, Facebook, Inc.`)
