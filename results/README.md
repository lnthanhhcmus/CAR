# Results

- `accuracy.tsv`: dataset, model, run, number of questions, accuracy (%), and number of answers that could
  not be parsed, for the 163 released runs.
- `predictions.tar.gz`: per-question predictions of these runs. It unpacks to
  `runs/<dataset>/pred/<model>/<run>/part-*.json` and `summary.json`. Each record holds the question id,
  the raw model output, the parsed answer, the gold answer, and the score.
- `retrieval_<dataset>.tar.gz`: the BLIP-2 captions and the retrieved statements of every retrieval
  condition used by the released runs. It unpacks to `runs/<dataset>/captions.json` and
  `runs/<dataset>/retr/<condition>.json`. With these files, inference can be repeated without rebuilding
  the index.

Unpack everything into one work directory:

```bash
mkdir -p work && for f in results/*.tar.gz; do tar xzf "$f" -C work; done
```

Run names are explained in the main README.
