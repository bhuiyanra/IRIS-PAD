# Metadata format

## Simple format (recommended)

A CSV file with a header and these four columns, in any order. Extra columns are ignored.

| Column | Meaning |
|---|---|
| `database` | Name of the source database |
| `image_path` | Path relative to `--data-root`. Any leading `../` is removed. |
| `type` | `live`, or one of the non-live types below |
| `subject_id` | Subject ID within that database. Leave it empty, or use `-1`, if it is unknown. |

See [examples/metadata_example.csv](../examples/metadata_example.csv).

## Types

| Value | Meaning |
|---|---|
| `live` | Live eye. The only type with label 0. |
| `contacts` | Contact lens |
| `print` | Printed iris |
| `contacts+print` | Printed iris with a contact lens |
| `replay` | Iris shown on a display |
| `artificial` | Artificial eye |
| `synthetic` | Computer-generated iris |
| `postmortem` | Eye of a deceased person |
| `disease` | Diseased eye. This is not an attack, but it is labeled non-live here. |

## Merged format

The original experiments used one merged file without a header. If the four column names above are not found, the code reads these positions, counting from 0:

| Position | Field |
|---|---|
| 4 | database |
| 19 | image path |
| 30 | type |
| 31 | subject ID |

## How the split works

Images are grouped by `database` and `subject_id` together, then split 70/15/15 by group with a fixed seed. This has two limits:

- An image without a subject ID counts as its own subject.
- A person who appears in two databases counts as two subjects.

Run `scripts/check_split.py` to see how many images this affects. The split also depends on the order of the rows, so do not sort the file if you want the same split again.
