# Report

Written in [Typst](https://typst.app). To build `main.pdf`:

```sh
typst compile main.typ
```

To regenerate the graph data, from the root of the project:

```sh
make bin/train
make -s train q  > report/data/q.csv
make -s train dq > report/data/dq.csv
```
