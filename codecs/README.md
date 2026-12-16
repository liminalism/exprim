# lege-codecs

Canonical source for the three codecs Lege maintains. Each crate keeps its own Cargo graph and its own license files. The root workspace does not list them as members. It patches `jbig2enc-rust` and `jp2lam` onto the processor, and `lege` links `djvu_encoder` from `djvulibrust` directly.

Published crates are the right dependency for other Rust projects. A moving git dependency on this tree is not.

| Directory | Crate | License | Role |
|---|---|---|---|
| [jbig2enc-rust](jbig2enc-rust/README.md) | `jbig2enc-rust` | `MIT AND Apache-2.0` | JBIG2 encode and decode. Generic, symbol, and symbol-unify modes. |
| [jp2lam](jp2lam/README.md) | `jp2lam` | `MIT OR Apache-2.0` | JPEG 2000 Part 1 encode, and JP2 decode for document images. |
| [djvulibrust](djvulibrust/README.md) | `djvu_encoder` | `AGPL-3.0-only` | DjVu encode: JB2, IW44, hidden text, multi-page DJVM (opt-in standalone build only; never linked into or built by the MIT/Apache-2.0 `exprim` workspace). |

```sh
cargo jbig2
cargo jp2
cargo djvu
```

`cargo djvu` builds the diagnostic `djvu-encoder` binary (`--features cli`). The processor does not shell out to that binary.

Former standalone GitHub repositories for these codecs are archive pages. Issues and development belong in [github.com/liminalism/lege](https://github.com/liminalism/lege).
