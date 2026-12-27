# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""The tokenizer of the unit tests' fake engines: the same tokens in every process.

A letter code of one or two letters, with or without its leading space, is one token of its own, so the letter readout
(`decisio.readout.letters.letter_labels`) finds distinct single-token labels for any option count; every other word
is one token by its CRC-32. Not Python's `hash()`, which is salted per process: a tokenizer built on it made two
letter codes share a token in about one process in a thousand, and the registration a 400 (issue #655).
"""

import zlib


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        text = str(text)
        if len(text.strip()) <= 2 and text.strip().isalpha():  # a letter code, with or without its space: one token
            return [1000 + sum(ord(c) * 53**i for i, c in enumerate(text.strip()))]
        return [zlib.crc32(w.encode()) % 50000 for w in text.split()]
