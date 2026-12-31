# Report

Written in [Typst](https://typst.app). See the [installation instructions](https://github.com/typst/typst#installation).

From this directory:

```sh
typst compile main.typ   # build main.pdf
typst watch main.typ     # rebuild on every change
```

The text is in `chapters/`, images are in `assets/`, graphs are in `figures/`.

## Data

The graphs read their data from `data/`, which is not in git. Generate it before
compiling, from the root of the project:

```sh
mkdir -p report/data
make -s train q > report/data/q.csv   # about 20 seconds
```

This also retrains the agent and overwrites `weights/q.bin`. The columns are
described in [guide.md](../docs/guide.md#training-validation-and-test).
