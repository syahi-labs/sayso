# Code inside compiled packages

Some packages that Sayso uses bring compiled files, and code by other people is inside them. This page names that code, the licence that it comes with here, and its copyright lines. The packages themselves are in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). All of it is used unmodified, the way the packages bring it, and the Sayso app carries it.

`Apache-2.0.txt`, `MIT.txt` and `MPL-2.0.txt` in this folder have the text of these three licences. All other texts are in `compiled-parts-notices.txt`, word for word, each with its copyright lines.

## tokenizers 0.23.1 and hf-xet 1.6.0: libraries in Rust

Both wheels bring a list of what is compiled into them: `tokenizers-0.23.1.dist-info/sboms/tokenizers-python.cyclonedx.json` and `hf_xet-1.6.0.dist-info/sboms/hf_xet.cyclonedx.json`. The names and versions here are from these lists, without the ones that are marked there as needed for the build only. A test compares them. The source code of each library is at https://crates.io, under its name.

### Apache-2.0

Most of these are offered under the MIT licence as well, or under others.

**In tokenizers:** ahash 0.8.12, anstream 1.0.0, anstyle 1.0.14, anstyle-parse 1.0.0, anstyle-query 1.1.5, base64 0.13.1, bitflags 2.11.1, cfg-if 1.0.4, colorchoice 1.0.5, crossbeam-deque 0.8.6, crossbeam-epoch 0.9.18, crossbeam-utils 0.8.21, daachorse 1.0.1, dary_heap 0.3.9, derive_builder 0.20.2, derive_builder_core 0.20.2, derive_builder_macro 0.20.2, either 1.15.0, env_filter 1.0.1, env_logger 0.11.10, errno 0.3.14, esaxx-rs 0.1.10, fnv 1.0.7, futures-channel 0.3.32, futures-core 0.3.32, futures-macro 0.3.32, futures-task 0.3.32, futures-util 0.3.32, getrandom 0.3.4, heck 0.5.0, ident_case 1.0.1, is_terminal_polyfill 1.70.2, itertools 0.14.0, itoa 1.0.18, libc 0.2.186, log 0.4.29, macro_rules_attribute 0.2.2, macro_rules_attribute-proc_macro 0.2.2, matrixmultiply 0.3.10, minimal-lexical 0.2.1, monostate 0.1.18, monostate-impl 0.1.18, ndarray 0.16.1, ndarray 0.17.2, num-complex 0.4.6, num-integer 0.1.46, num-traits 0.2.19, once_cell 1.21.4, paste 1.0.15, pin-project-lite 0.2.17, portable-atomic 1.13.1, ppv-lite86 0.2.21, proc-macro2 1.0.106, pyo3 0.28.2, pyo3-async-runtimes 0.28.0, pyo3-build-config 0.28.2, pyo3-ffi 0.28.2, pyo3-macros 0.28.2, pyo3-macros-backend 0.28.2, quote 1.0.45, rand 0.9.4, rand_chacha 0.9.0, rand_core 0.9.5, rawpointer 0.2.1, rayon 1.12.0, rayon-cond 0.4.0, rayon-core 1.13.0, regex 1.12.3, regex-automata 0.4.14, regex-syntax 0.8.10, rustc-hash 2.1.2, rustversion 1.0.22, ryu 1.0.23, serde 1.0.228, serde_core 1.0.228, serde_derive 1.0.228, serde_json 1.0.149, signal-hook-registry 1.4.8, smallvec 1.15.1, spm_precompiled 0.1.4, static_assertions 1.1.0, syn 2.0.117, target-lexicon 0.13.5, thiserror 2.0.18, thiserror-impl 2.0.18, tokenizers 0.23.1, unicode-normalization-alignments 0.1.12, unicode-segmentation 1.13.2, unicode-width 0.2.2, unicode_categories 0.1.1, utf8parse 0.2.2, zerocopy 0.8.48.

**In hf-xet:** anyhow 1.0.103, approx 0.5.1, arrayvec 0.7.6, async-trait 0.1.89, atomic-waker 1.1.2, base64 0.22.1, bitflags 2.11.0, blake3 1.8.3, block-buffer 0.12.1, bstr 1.12.1, bytemuck 1.25.0, cfg-if 0.1.10, cfg-if 1.0.4, chacha20 0.10.0, chrono 0.4.44, const-oid 0.10.2, constant_time_eq 0.4.2, core-foundation 0.10.1, core-foundation 0.9.4, core-foundation-sys 0.8.7, cpufeatures 0.3.0, crc32fast 1.5.0, crossbeam-channel 0.5.15, crossbeam-utils 0.8.21, crypto-common 0.2.2, ctor 1.0.3, deranged 0.5.8, digest 0.11.3, dirs 6.0.0, dirs-sys 0.5.0, displaydoc 0.2.5, either 1.15.0, errno 0.3.14, fastrand 2.3.0, form_urlencoded 1.2.2, futures 0.3.32, futures-channel 0.3.32, futures-core 0.3.32, futures-executor 0.3.32, futures-io 0.3.32, futures-macro 0.3.32, futures-sink 0.3.32, futures-task 0.3.32, futures-util 0.3.32, gearhash 0.1.3, getrandom 0.2.17, getrandom 0.3.4, getrandom 0.4.2, heapify 0.2.0, heck 0.5.0, hf-xet 1.6.0, http 1.4.0, httparse 1.10.1, humantime 2.3.0, hybrid-array 0.4.13, hyper-rustls 0.27.7, iana-time-zone 0.1.65, idna 1.1.0, idna_adapter 1.2.1, inventory 0.3.22, ipnet 2.12.0, iri-string 0.7.11, itertools 0.14.0, itoa 1.0.18, lazy_static 1.5.0, libc 0.2.183, link-section 0.15.0, linktime-proc-macro 0.1.0, log 0.4.29, lru-slab 0.1.2, more-asserts 0.3.1, num-conv 0.2.0, num-traits 0.2.19, objc2-core-foundation 0.3.2, objc2-io-kit 0.3.2, objc2-system-configuration 0.3.2, once_cell 1.21.4, oneshot 0.1.13, os_str_bytes 6.6.1, percent-encoding 2.3.2, pin-project 1.1.11, pin-project-internal 1.1.11, pin-project-lite 0.2.17, pin-utils 0.1.0, powerfmt 0.2.0, ppv-lite86 0.2.21, proc-macro2 1.0.106, pyo3 0.29.0, pyo3-ffi 0.29.0, pyo3-macros 0.29.0, pyo3-macros-backend 0.29.0, quinn 0.11.9, quinn-proto 0.11.15, quinn-udp 0.5.14, quote 1.0.45, rand 0.10.1, rand 0.9.4, rand_chacha 0.9.0, rand_core 0.10.1, rand_core 0.9.5, redb 3.1.1, regex 1.12.3, regex-automata 0.4.14, regex-syntax 0.8.10, reqwest 0.13.2, reqwest-middleware 0.5.1, rustc-hash 2.1.1, rustix 1.1.4, rustls 0.23.37, rustls-pki-types 1.14.0, rustls-platform-verifier 0.6.2, security-framework 3.7.0, security-framework-sys 2.17.0, serde 1.0.228, serde_core 1.0.228, serde_derive 1.0.228, serde_json 1.0.149, serde_repr 0.1.20, sha2 0.11.0, shellexpand 3.1.2, signal-hook 0.3.18, signal-hook-registry 1.4.8, smallvec 1.15.1, socket2 0.6.3, stable_deref_trait 1.2.1, static_assertions 1.1.0, syn 2.0.117, sync_wrapper 1.0.2, system-configuration 0.7.0, system-configuration-sys 0.6.0, tempfile 3.27.0, thiserror 2.0.18, thiserror-impl 2.0.18, thread_local 1.1.9, time 0.3.47, time-core 0.1.8, time-macros 0.2.27, tinyvec 1.11.0, tinyvec_macros 0.1.1, tokio-rustls 0.26.4, typenum 1.20.1, url 2.5.8, utf8_iter 1.0.4, uuid 1.22.0, whoami 2.1.1, xet-client 1.6.0, xet-core-structures 1.6.0, xet-data 1.6.0, xet-runtime 1.6.0, zerocopy 0.8.47, zeroize 1.8.2.

### MIT

aho-corasick, jiff and memchr are offered under the Unlicense as well.

| Library | In | Copyright |
|---|---|---|
| aho-corasick 1.1.4, memchr 2.8.0 | both | Copyright (c) 2015 Andrew Gallant |
| bytes 1.11.1 | hf-xet | Copyright (c) 2018 Carl Lerche |
| castaway 0.2.4 | tokenizers | Copyright (c) 2021 Stephen M. Coakley |
| compact_str 0.9.0 | tokenizers | Copyright (c) 2021 Parker Timmerman |
| console 0.16.3, indicatif 0.18.4 | tokenizers | Copyright (c) 2017 Armin Ronacher |
| const-str 1.1.0 | hf-xet | Copyright (c) 2020-2026 Nugine |
| countio 0.3.0 | hf-xet | Copyright (c) 2024 Spire Team |
| darling 0.20.11, darling_core 0.20.11, darling_macro 0.20.11 | tokenizers | Copyright (c) 2017 Ted Driggs |
| http-body 1.0.1 | hf-xet | Copyright (c) 2019-2024 Sean McArthur & Hyper Contributors |
| http-body-util 0.1.3 | hf-xet | Copyright (c) 2019-2025 Sean McArthur & Hyper Contributors |
| hyper 1.8.1 | hf-xet | Copyright (c) 2014-2025 Sean McArthur |
| hyper-util 0.1.20 | hf-xet | Copyright (c) 2023-2025 Sean McArthur |
| jiff 0.2.24 | tokenizers | Copyright (c) 2015 Andrew Gallant |
| lz4_flex 0.13.0 | hf-xet | Copyright (c) 2020 Pascal Seitz |
| matchers 0.2.0, sharded-slab 0.1.7 | hf-xet | Copyright (c) 2019 Eliza Weisman |
| mio 1.1.1 | hf-xet | Copyright (c) 2014 Carl Lerche and other MIO contributors |
| mio 1.2.0 | tokenizers | Copyright (c) 2014 Carl Lerche and other MIO contributors |
| nom 7.1.3 | tokenizers | Copyright (c) 2014-2019 Geoffroy Couprie |
| nu-ansi-term 0.50.3 | hf-xet | Copyright (c) 2014 Benjamin Sago; Copyright (c) 2021-2022 The Nushell Project Developers |
| onig 6.5.3, onig_sys 69.9.3 | tokenizers | Copyright (c) 2015 Will Speak, Ivan Ivashchenko |
| safe-transmute 0.11.3 | hf-xet | Copyright (c) 2016 nabijaczleweli |
| slab 0.4.12 | both | Copyright (c) 2019 Carl Lerche |
| statrs 0.18.0 | hf-xet | Copyright (c) 2016 Michael Ma |
| strsim 0.11.1 | tokenizers | Copyright (c) 2015 Danny Guo; Copyright (c) 2016 Titus Wormer; Copyright (c) 2018 Akash Kurdekar |
| synstructure 0.13.2 | hf-xet | Copyright 2016 Nika Layzell |
| sysinfo 0.38.4 | hf-xet | Copyright (c) 2015 Guillaume Gomez |
| tokio 1.50.0, tokio-util 0.7.18 | hf-xet | Copyright (c) Tokio Contributors |
| tokio 1.52.1 | tokenizers | Copyright (c) Tokio Contributors |
| tokio-macros 2.6.1 | hf-xet | Copyright (c) 2019 Yoshua Wuyts; Copyright (c) Tokio Contributors |
| tokio-macros 2.7.0 | tokenizers | Copyright (c) 2019 Yoshua Wuyts; Copyright (c) Tokio Contributors |
| tokio-retry 0.3.1 | hf-xet | Copyright (c) 2017 Sam Rijs |
| tower 0.5.3, tower-layer 0.3.3, tower-service 0.3.3 | hf-xet | Copyright (c) 2019 Tower Contributors |
| tower-http 0.6.8 | hf-xet | Copyright (c) 2019-2021 Tower Contributors |
| tracing 0.1.44, tracing-appender 0.2.4, tracing-attributes 0.1.31, tracing-core 0.1.36, tracing-log 0.2.0, tracing-serde 0.2.0, tracing-subscriber 0.3.23 | hf-xet | Copyright (c) 2019 Tokio Contributors |
| try-lock 0.2.5 | hf-xet | Copyright (c) 2018-2023 Sean McArthur; Copyright (c) 2016 Alex Crichton |
| twox-hash 2.1.2 | hf-xet | Copyright (c) 2015 Jake Goulding |
| unit-prefix 0.5.2 | tokenizers | Copyright (c) 2024 Benjamin Sago, Fabio Valentini |
| urlencoding 2.1.3 | hf-xet | © 2016 Bertram Truong; © 2021 Kornel Lesiński |
| want 0.3.1 | hf-xet | Copyright (c) 2018-2019 Sean McArthur |
| zmij 1.0.21 | both | no line in its licence file; written by David Tolnay |

### Others

| Library | In | Licence |
|---|---|---|
| arrayref 0.3.9, git-version 0.3.9, git-version-macro 0.3.9 | hf-xet | BSD-2-Clause |
| aws-lc-rs 1.16.2 | hf-xet | ISC AND (Apache-2.0 OR ISC) |
| aws-lc-sys 0.39.0 | hf-xet | ISC AND (Apache-2.0 OR ISC) AND Apache-2.0 AND MIT AND BSD-3-Clause AND (Apache-2.0 OR ISC OR MIT) AND (Apache-2.0 OR ISC OR MIT-0) |
| colored 3.1.1, option-ext 0.2.0 | hf-xet | MPL-2.0 |
| const_panic 0.2.15, konst 0.4.3, konst_proc_macros 0.4.1, typewit 1.14.2 | hf-xet | Zlib |
| icu_collections 2.1.1, icu_locale_core 2.1.1, icu_normalizer 2.1.1, icu_normalizer_data 2.1.1, icu_properties 2.1.2, icu_properties_data 2.1.2, icu_provider 2.1.1, litemap 0.8.1, potential_utf 0.1.4, tinystr 0.8.2, writeable 0.6.2, yoke 0.8.1, yoke-derive 0.8.1, zerofrom 0.1.6, zerofrom-derive 0.1.6, zerotrie 0.2.3, zerovec 0.11.5, zerovec-derive 0.11.2 | hf-xet | Unicode-3.0 |
| numpy 0.28.0 | tokenizers | BSD-2-Clause |
| ring 0.17.14 | hf-xet | Apache-2.0 AND ISC |
| rustls-webpki 0.103.13, untrusted 0.9.0 | hf-xet | ISC |
| subtle 2.6.1 | hf-xet | BSD-3-Clause |
| unicode-ident 1.0.24 | both | (MIT OR Apache-2.0) AND Unicode-3.0 |

The two under MPL-2.0 are used unmodified. Their source code is at https://crates.io/crates/colored/3.1.1 and https://crates.io/crates/option-ext/0.2.0.

### C and C++ code that comes with them

| Library | In | Licence | Copyright |
|---|---|---|---|
| Oniguruma 6.9.10 (in onig_sys) | tokenizers | BSD-2-Clause | Copyright (c) 2002-2021 K.Kosako |
| esaxx (in esaxx-rs) | tokenizers | MIT | Copyright (c) 2010 Daisuke Okanohara All Rights Reserved. |
| sais-lite (in esaxx-rs) | tokenizers | MIT | Copyright (c) 2008-2009 Yuta Mori All Rights Reserved. |
| AWS-LC (in aws-lc-sys), with code from BoringSSL and OpenSSL | hf-xet | see aws-lc-sys | in its text |
| code from BoringSSL and fiat-crypto (in ring) | hf-xet | see ring | in its text |

### Rust itself

Rust's standard library is compiled into both as well, and the lists in the wheels leave it out. It is offered under MIT or Apache-2.0, Copyright (c) The Rust Project Contributors. It brings addr2line 0.25.1, gimli 0.32.3, hashbrown 0.16.1, object 0.37.3 and rustc-demangle 0.1.27, offered under the same two, and compiler-builtins, which is under MIT and Apache-2.0 with the LLVM exception, Copyright (c) 2009-2016 by the contributors listed in CREDITS.TXT (https://github.com/llvm/llvm-project/blob/main/compiler-rt/CREDITS.TXT). The Unicode tables in it are under Unicode-3.0, Copyright © 1991-2024 Unicode, Inc.

### Files with a licence of their own

Some of the libraries above have files by somebody else in them, with a licence of their own. These were found by looking through every source file of these libraries, scripts and assembler code included, for copyright lines, and by holding each line against the licence file of the library itself. Files that these wheels do not compile in, such as code for browsers, are left out.

| Library | In | File | Licence | Copyright |
|---|---|---|---|---|
| aws-lc-rs 1.16.2 | hf-xet | the files taken from ring, such as `src/aead.rs` | ISC | Copyright 2015-2022 Brian Smith; Copyright 2018 Trent Clarke; Portions Copyright (c) 2016, Google Inc. |
| aws-lc-sys 0.39.0 | hf-xet | `chacha20_poly1305_armv8.pl` and `aesv8-gcm-armv8.pl`, which make assembler code | ISC | Copyright (c) 2020, CloudFlare Ltd.; Copyright (c) 2022, ARM Inc. |
| aws-lc-sys 0.39.0 | hf-xet | `jitterentropy-gcd.c` and `jitterentropy-health.c` | BSD-3-Clause | Copyright (C) 2021 - 2025, Joshua E. Hill; Copyright (C) 2021 - 2025, Stephan Mueller |
| futures-channel 0.3.32 | both | `src/mpsc/queue.rs` | BSD-2-Clause | Copyright (c) 2010-2011 Dmitry Vyukov. All rights reserved. |
| redb 3.1.1 | hf-xet | `src/tree_store/page_store/xxh3.rs` | MIT | Copyright (c) 2022 Christopher Berner |
| regex-syntax 0.8.10 | both | the tables in `src/unicode_tables` | Unicode, Inc. License Agreement | Copyright © 1991-2018 Unicode, Inc. All rights reserved. |
| rustls-webpki 0.103.13 | hf-xet | `src/crl/mod.rs`, `src/subject_name/mod.rs` | ISC | Copyright 2023 Daniel McCarney; Copyright 2022 Rafael Fernández López |
| statrs 0.18.0 | hf-xet | `src/function/beta.rs` | MIT | Copyright 2014–2019 The special Developers |
| tower 0.5.3 | hf-xet | `src/load/peak_ewma.rs`, after Finagle | Apache-2.0 | Copyright 2017, Twitter Inc. |
| tracing-subscriber 0.3.23 | hf-xet | `src/fmt/time/datetime.rs`, from musl | MIT | Copyright © 2005-2020 Rich Felker, et al. |

## ctranslate2 4.8.2

| Library | Licence | Copyright |
|---|---|---|
| spdlog | MIT | Copyright (c) 2016 Gabi Melman. |
| fmt (in spdlog) | MIT, with an exception for compiled code | Copyright (c) 2012 - present, Victor Zverovich |
| ruy | Apache-2.0 | Google LLC |
| cpuinfo (in ruy) | BSD-2-Clause | Copyright (c) 2019 Google LLC and others, see its text |
| clog (in cpuinfo) | BSD-2-Clause | Copyright (C) 2018 Marat Dukhan; Copyright (c) 2017-2018 Facebook Inc.; Copyright (c) 2017 Georgia Institute of Technology |
| JSON for Modern C++ 3.11.2 | MIT | Copyright (c) 2013-2022 Niels Lohmann |
| half 2.2.0 | MIT | Copyright (c) 2012-2021 Christian Rau |
| BS::thread_pool 5.1.0, https://github.com/bshoshany/thread-pool | MIT | Copyright (c) 2021-2026 Barak Shoshany |
| neon_mathfun | Zlib | Copyright (C) 2011 Julien Pommier |
| pybind11 | BSD-3-Clause | Copyright (c) 2016 Wenzel Jakob, All rights reserved. |

## pywhispercpp 1.5.1, llama-cpp-python 0.3.38 and pyyaml 6.0.3

| Library | In | Licence | Copyright |
|---|---|---|---|
| pybind11 | pywhispercpp | BSD-3-Clause | Copyright (c) 2016 Wenzel Jakob, All rights reserved. |
| the matrix code of llamafile (in ggml) | llama-cpp-python | MIT | Copyright 2024 Mozilla Foundation |
| the YaRN code (in ggml) | pywhispercpp and llama-cpp-python | MIT | Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng |
| stb_image | llama-cpp-python | MIT or public domain | Copyright (c) 2017 Sean Barrett |
| miniaudio 0.11.26 | llama-cpp-python | MIT-0 or public domain | Copyright 2026 David Reid |
| subprocess.h | llama-cpp-python | public domain | none |
| SHA-256 by Igor Pavlov | llama-cpp-python | public domain | none |
| rotate-bits (in that SHA-256) | llama-cpp-python | MIT | Copyright (c) 2021 William Casarin |
| LibYAML | pyyaml | MIT | Copyright (c) 2017-2020 Ingy döt Net; Copyright (c) 2006-2016 Kirill Simonov |

onnxruntime and numpy bring the list of the code inside them themselves, and the app carries it: `onnxruntime/ThirdPartyNotices.txt` and `numpy-2.4.6.dist-info/licenses`.
