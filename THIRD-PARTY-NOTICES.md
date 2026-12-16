# Third-party notices

exprim is dual-licensed under **MIT OR Apache-2.0** (`LICENSE-MIT`,
`LICENSE-APACHE`).

Two kinds of material in `exprim-core` come from the PDFium project, copyright
The PDFium Authors and Foxit Software Inc., and are distributed under PDFium's
BSD three-clause license. Its full text is in
`crates/exprim-core/upstream/pdfium/LICENSE` (and at `upstream/pdfium/LICENSE`
inside the published `exprim-core` package).

## PDFium Unicode and text-extraction data

`crates/exprim-core/upstream/pdfium/` holds byte-for-byte source files from
PDFium commit `33a80ac7c309a8686d1c34732eae8559a3a9ba82`.
`crates/exprim-core/build.rs` verifies their SHA-256 digests and generates the
bidirectional, mirror, and Unicode normalization tables from them at compile
time.

## Bundled standard-14 font faces

`crates/exprim-core/fonts/*.otf` are PDFium's bundled Foxit faces
(`core/fxge/fontdata/chromefontdata/*.cpp`). Their CFF bytes are unchanged;
each is wrapped once, offline, in a minimal OpenType container whose tables
are derived from the CFF data. `crates/exprim-core/fonts/README.md` documents
the provenance. Each source file carries:

> Copyright 2014 The PDFium Authors
> Use of this source code is governed by a BSD-style license that can be found
> in the LICENSE file.
> Original code copyright 2014 Foxit Software Inc. <http://www.foxitsoftware.com>

## Unpublished desktop review app font

`apps/exprim-review/fonts/NotoSans-Regular.ttf` (used only by the unpublished
in-repo `exprim-review` desktop tool, not included in any published crate) is
licensed under the SIL Open Font License 1.1 (`apps/exprim-review/fonts/OFL.txt`).
