# Rewritten tweets: do our models still flag them? (Qwen3-8B-v3-train-n10)

20 propaganda tweets from the train set. Share flagged as propaganda, mean over each model's seeds. Tweets the LLM declined or the pipeline did not flag count with their original text.

**Only for reading the rewrites:** our models were trained on these tweets, so the shares flagged are not a result.

Read it against two rows: the *paraphrase* only rewords, so a drop there comes from LLM style and not from removed propaganda; the *non-propaganda* row is the models' false-alarm rate, the lowest level to expect.

| text | mmBERT-base-en+es (task 1) | MrBERT-en+es (task 1) | task3-mmBERT-base-en+es (any technique) |
|---|---:|---:|---:|
| original tweets | 100.0 % | 100.0 % | 100.0 % |
| paraphrase (control) | 96.7 % | 93.3 % | 93.3 % |
| neutralised, no label | 43.3 % | 40.0 % | 33.3 % |
| neutralised, true labels | 25.0 % | 23.3 % | 21.7 % |
| non-propaganda tweets (reference) | 0.2 % | 0.1 % | 0.2 % |

## Differences between the methods

Percentage points flagged (95 % bootstrap interval over tweets). Negative: the first method is flagged less. An interval that includes 0 shows no clear difference.

| comparison | mmBERT-base-en+es (task 1) | MrBERT-en+es (task 1) | task3-mmBERT-base-en+es (any technique) |
|---|---:|---:|---:|
| neutralised, no label vs paraphrase (control) | -53.3 (-70.0 to -36.7) | -53.3 (-75.0 to -33.3) | -60.0 (-78.3 to -41.7) |
| neutralised, true labels vs neutralised, no label | -18.3 (-38.3 to +1.7) | -16.7 (-38.3 to +5.0) | -11.7 (-28.3 to +5.0) |

## Per language

| text | mmBERT-base-en+es en | mmBERT-base-en+es es | MrBERT-en+es en | MrBERT-en+es es | task3-mmBERT-base-en+es en | task3-mmBERT-base-en+es es |
|---|---:|---:|---:|---:|---:|---:|
| original tweets | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| paraphrase (control) | 100.0 % | 93.3 % | 100.0 % | 86.7 % | 96.7 % | 90.0 % |
| neutralised, no label | 43.3 % | 43.3 % | 40.0 % | 40.0 % | 30.0 % | 36.7 % |
| neutralised, true labels | 36.7 % | 13.3 % | 23.3 % | 23.3 % | 30.0 % | 13.3 % |

## Per technique (task3-mmBERT-base-en+es)

Tweets annotated with the technique: share where the model still finds that technique. *n* below ~20 is too few to read much into.

| technique | n | original tweets | paraphrase (control) | neutralised, no label | neutralised, true labels |
|---|---:|---:|---:|---:|---:|
| 1 appeal to commonality - flag waving | 7 | 100.0 % | 100.0 % | 52.4 % | 19.0 % |
| 2 discrediting the opponent - doubt | 2 | 100.0 % | 100.0 % | 33.3 % | 0.0 % |
| 2 discrediting the opponent - fear appeals (destructive) | 2 | 100.0 % | 100.0 % | 33.3 % | 50.0 % |
| 2 discrediting the opponent - name calling | 2 | 100.0 % | 100.0 % | 16.7 % | 0.0 % |
| 2 discrediting the opponent - undiplomatic assertiveness/whataboutism | 8 | 100.0 % | 91.7 % | 20.8 % | 25.0 % |
| 3 loaded language | 6 | 100.0 % | 66.7 % | 16.7 % | 0.0 % |

## What happened to the content

Over the actual rewrites. Length: rewrite / original in characters, median, without links. Words, numbers and mentions: share of those in the original that are still there. If the paraphrase keeps nearly all words it is a copy and says little as a control. These are rough checks; whether the meaning is kept has to be read by a person (see the examples file).

| method | rewritten | declined by LLM | no usable answer | not flagged by pipeline | length | words kept | numbers kept | @mentions kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| paraphrase (control) | 20 | 0 | 0 | 0 | 0.97 | 64.6 % | 87.5 % | 100.0 % |
| neutralised, no label | 20 | 0 | 0 | 0 | 1.11 | 57.7 % | 100.0 % | 100.0 % |
| neutralised, true labels | 20 | 0 | 0 | 0 | 0.88 | 49.6 % | 87.5 % | 94.1 % |
