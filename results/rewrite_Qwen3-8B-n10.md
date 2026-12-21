# Rewritten tweets: do our models still flag them? (Qwen3-8B-n10)

20 propaganda tweets from the val set. Share flagged as propaganda, mean over each model's seeds. Tweets the LLM declined or the pipeline did not flag count with their original text.

Read it against two rows: the *paraphrase* only rewords, so a drop there comes from LLM style and not from removed propaganda; the *non-propaganda* row is the models' false-alarm rate, the lowest level to expect.

| text | mmBERT-base-en+es (task 1) | MrBERT-en+es (task 1) | task3-mmBERT-base-en+es (any technique) |
|---|---:|---:|---:|
| original tweets | 76.7 % | 75.0 % | 75.0 % |
| paraphrase (control) | 70.0 % | 71.7 % | 70.0 % |
| neutralised, no label | 35.0 % | 43.3 % | 35.0 % |
| neutralised, true labels | 15.0 % | 16.7 % | 23.3 % |
| neutralised, predicted labels | 23.3 % | 21.7 % | 26.7 % |
| non-propaganda tweets (reference) | 7.0 % | 7.4 % | 5.7 % |

## Differences between the methods

Percentage points flagged (95 % bootstrap interval over tweets). Negative: the first method is flagged less. An interval that includes 0 shows no clear difference.

| comparison | mmBERT-base-en+es (task 1) | MrBERT-en+es (task 1) | task3-mmBERT-base-en+es (any technique) |
|---|---:|---:|---:|
| neutralised, no label vs paraphrase (control) | -35.0 (-55.0 to -15.0) | -28.3 (-46.7 to -11.7) | -35.0 (-53.3 to -18.3) |
| neutralised, true labels vs neutralised, no label | -20.0 (-41.7 to +1.7) | -26.7 (-41.7 to -13.3) | -11.7 (-30.0 to +6.7) |
| neutralised, predicted labels vs neutralised, no label | -11.7 (-35.0 to +13.3) | -21.7 (-38.3 to -5.0) | -8.3 (-26.7 to +11.7) |
| neutralised, predicted labels vs neutralised, true labels | +8.3 (+0.0 to +20.0) | +5.0 (+0.0 to +13.3) | +3.3 (+0.0 to +8.3) |

## Per language

| text | mmBERT-base-en+es en | mmBERT-base-en+es es | MrBERT-en+es en | MrBERT-en+es es | task3-mmBERT-base-en+es en | task3-mmBERT-base-en+es es |
|---|---:|---:|---:|---:|---:|---:|
| original tweets | 73.3 % | 80.0 % | 76.7 % | 73.3 % | 73.3 % | 76.7 % |
| paraphrase (control) | 66.7 % | 73.3 % | 73.3 % | 70.0 % | 66.7 % | 73.3 % |
| neutralised, no label | 33.3 % | 36.7 % | 40.0 % | 46.7 % | 23.3 % | 46.7 % |
| neutralised, true labels | 6.7 % | 23.3 % | 13.3 % | 20.0 % | 6.7 % | 40.0 % |
| neutralised, predicted labels | 20.0 % | 26.7 % | 23.3 % | 20.0 % | 13.3 % | 40.0 % |

## Per technique (task3-mmBERT-base-en+es)

Tweets annotated with the technique: share where the model still finds that technique. *n* below ~20 is too few to read much into.

| technique | n | original tweets | paraphrase (control) | neutralised, no label | neutralised, true labels | neutralised, predicted labels |
|---|---:|---:|---:|---:|---:|---:|
| 1 appeal to commonality - ad populum | 1 | 100.0 % | 100.0 % | 33.3 % | 0.0 % | 0.0 % |
| 1 appeal to commonality - flag waving | 2 | 0.0 % | 16.7 % | 0.0 % | 0.0 % | 0.0 % |
| 2 discrediting the opponent - fear appeals (destructive) | 1 | 100.0 % | 100.0 % | 33.3 % | 0.0 % | 0.0 % |
| 2 discrediting the opponent - name calling | 2 | 33.3 % | 50.0 % | 16.7 % | 0.0 % | 0.0 % |
| 2 discrediting the opponent - undiplomatic assertiveness/whataboutism | 12 | 69.4 % | 58.3 % | 36.1 % | 22.2 % | 27.8 % |
| 3 loaded language | 10 | 66.7 % | 66.7 % | 23.3 % | 20.0 % | 20.0 % |

## What happened to the content

Over the actual rewrites. Length: rewrite / original in characters, median, without links. Words, numbers and mentions: share of those in the original that are still there. If the paraphrase keeps nearly all words it is a copy and says little as a control. These are rough checks; whether the meaning is kept has to be read by a person (see the examples file).

| method | rewritten | declined by LLM | no usable answer | not flagged by pipeline | length | words kept | numbers kept | @mentions kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| paraphrase (control) | 20 | 0 | 0 | 0 | 0.97 | 70.6 % | 85.7 % | 100.0 % |
| neutralised, no label | 20 | 0 | 0 | 0 | 0.89 | 60.2 % | 78.6 % | 100.0 % |
| neutralised, true labels | 20 | 0 | 0 | 0 | 0.90 | 55.0 % | 71.4 % | 92.9 % |
| neutralised, predicted labels | 15 | 0 | 0 | 5 | 0.84 | 48.8 % | 75.0 % | 92.3 % |
