# Reference implementation

The audio processing around a BirdNET Edge model in one readable file, and test
vectors to check a port with.

| Path | Content |
|---|---|
| `birdnet_edge_reference.py` | Audio file → chunks → peak normalization → scores → detections, with NumPy, SoundFile and LiteRT only |
| `c/` | The chunking and the peak normalization in portable C99; `make -C reference/c` builds a command that prints each stage in the vectors' format |
| `vectors/` | A 6 s test recording and, per released bundle with the two-exposure frontend, the value of every stage on it |

Usage, the vectors' format, tolerances and common mistakes:
[Port to Another Device](../docs/porting.md). The processing steps are specified in
[Input and Output Contract](../docs/inference.md).
