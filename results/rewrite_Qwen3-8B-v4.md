# Rewritten tweets: do our models still flag them? (Qwen3-8B-v4)

474 propaganda tweets from the val set. Share flagged as propaganda, mean over each model's seeds. Tweets the LLM declined or the pipeline did not flag count with their original text.

Read it against two rows: the *paraphrase* only rewords, so a drop there comes from LLM style and not from removed propaganda; the *non-propaganda* row is the models' false-alarm rate, the lowest level to expect.

| text | mmBERT-base-en+es (task 1) | MrBERT-en+es (task 1) | task3-mmBERT-base-en+es (any technique) |
|---|---:|---:|---:|
| original tweets | 75.2 % | 75.4 % | 71.4 % |
| paraphrase (control) | 67.6 % | 69.8 % | 64.8 % |
| neutralised, no label | 26.2 % | 29.2 % | 27.6 % |
| neutralised, true labels | 15.5 % | 17.9 % | 17.2 % |
| neutralised, predicted labels | 23.1 % | 25.5 % | 20.1 % |
| non-propaganda tweets (reference) | 7.0 % | 7.4 % | 5.7 % |

## Differences between the methods

Percentage points flagged (95 % bootstrap interval over tweets). Negative: the first method is flagged less. An interval that includes 0 shows no clear difference.

| comparison | mmBERT-base-en+es (task 1) | MrBERT-en+es (task 1) | task3-mmBERT-base-en+es (any technique) |
|---|---:|---:|---:|
| neutralised, no label vs paraphrase (control) | -41.4 (-45.9 to -36.9) | -40.6 (-44.8 to -36.7) | -37.1 (-41.4 to -33.1) |
| neutralised, true labels vs neutralised, no label | -10.7 (-14.0 to -7.5) | -11.3 (-14.4 to -8.2) | -10.4 (-13.5 to -7.3) |
| neutralised, predicted labels vs neutralised, no label | -3.1 (-7.1 to +0.8) | -3.7 (-7.9 to +0.4) | -7.5 (-10.8 to -4.3) |
| neutralised, predicted labels vs neutralised, true labels | +7.6 (+4.0 to +11.2) | +7.6 (+3.9 to +11.3) | +2.9 (-0.0 to +5.8) |

## Per language

| text | mmBERT-base-en+es en | mmBERT-base-en+es es | MrBERT-en+es en | MrBERT-en+es es | task3-mmBERT-base-en+es en | task3-mmBERT-base-en+es es |
|---|---:|---:|---:|---:|---:|---:|
| original tweets | 76.0 % | 73.9 % | 76.2 % | 74.1 % | 71.6 % | 71.1 % |
| paraphrase (control) | 66.9 % | 68.7 % | 69.3 % | 70.8 % | 62.8 % | 68.0 % |
| neutralised, no label | 16.5 % | 42.3 % | 20.3 % | 43.8 % | 17.7 % | 43.9 % |
| neutralised, true labels | 8.2 % | 27.6 % | 10.1 % | 30.7 % | 9.4 % | 30.2 % |
| neutralised, predicted labels | 18.3 % | 31.1 % | 20.5 % | 33.7 % | 14.0 % | 30.2 % |

## Per technique (task3-mmBERT-base-en+es)

Tweets annotated with the technique: share where the model still finds that technique. *n* below ~20 is too few to read much into.

| technique | n | original tweets | paraphrase (control) | neutralised, no label | neutralised, true labels | neutralised, predicted labels |
|---|---:|---:|---:|---:|---:|---:|
| 1 appeal to commonality - ad populum | 16 | 64.6 % | 50.0 % | 35.4 % | 35.4 % | 37.5 % |
| 1 appeal to commonality - flag waving | 96 | 50.3 % | 50.0 % | 16.7 % | 6.6 % | 10.1 % |
| 2 discrediting the opponent - doubt | 10 | 70.0 % | 76.7 % | 26.7 % | 0.0 % | 0.0 % |
| 2 discrediting the opponent - fear appeals (destructive) | 12 | 66.7 % | 58.3 % | 25.0 % | 16.7 % | 19.4 % |
| 2 discrediting the opponent - name calling | 54 | 67.9 % | 59.3 % | 11.1 % | 3.7 % | 6.2 % |
| 2 discrediting the opponent - undiplomatic assertiveness/whataboutism | 197 | 69.9 % | 67.0 % | 41.1 % | 30.1 % | 31.0 % |
| 3 loaded language | 211 | 60.5 % | 46.0 % | 7.9 % | 1.4 % | 3.9 % |

## What happened to the content

Over the actual rewrites. Length: rewrite / original in characters, median, without links. Words, numbers and mentions: share of those in the original that are still there. If the paraphrase keeps nearly all words it is a copy and says little as a control. These are rough checks; whether the meaning is kept has to be read by a person (see the examples file).

| method | rewritten | declined by LLM | no usable answer | not flagged by pipeline | length | words kept | numbers kept | @mentions kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| paraphrase (control) | 474 | 0 | 0 | 0 | 0.99 | 64.8 % | 88.4 % | 95.3 % |
| neutralised, no label | 473 | 1 | 0 | 0 | 1.02 | 57.8 % | 81.4 % | 86.3 % |
| neutralised, true labels | 474 | 0 | 0 | 0 | 0.98 | 54.6 % | 80.1 % | 83.9 % |
| neutralised, predicted labels | 339 | 0 | 0 | 135 | 0.98 | 52.3 % | 79.5 % | 88.3 % |

## Ratings by hand

English rewrites, rated without knowing the method. They say nothing about the Spanish ones. The predicted labels are only rated on tweets the pipeline flagged, so compare that row with the others with care.

| method | rated | meaning kept | meaning changed | neutral | not neutral | both kept and neutral | neither rated no |
|---|---:|---:|---:|---:|---:|---:|---:|
| neutralised, no label | 50 | 75.0 % | 10.0 % | 52.0 % | 8.0 % | 41.0 % | 84.0 % |
| neutralised, true labels | 50 | 61.0 % | 6.0 % | 63.0 % | 8.0 % | 39.0 % | 86.0 % |
| neutralised, predicted labels | 39 | 55.1 % | 9.0 % | 64.1 % | 5.1 % | 32.1 % | 85.9 % |

### Agreement

On the rewrites both people rated. Kappa corrects for agreeing by chance: roughly, below 0.4 is weak and above 0.6 good. With this few rewrites it is uncertain.

| raters | rewrites | same on meaning | kappa | same on neutral | kappa |
|---|---:|---:|---:|---:|---:|
| ebba and max | 41 | 63.4 % | 0.18 | 34.1 % | -0.01 |

### Only ebba

| method | rated | meaning kept | meaning changed | neutral | not neutral | both kept and neutral | neither rated no |
|---|---:|---:|---:|---:|---:|---:|---:|
| neutralised, no label | 32 | 87.5 % | 9.4 % | 65.6 % | 12.5 % | 59.4 % | 81.2 % |
| neutralised, true labels | 32 | 75.0 % | 6.2 % | 71.9 % | 12.5 % | 53.1 % | 81.2 % |
| neutralised, predicted labels | 26 | 73.1 % | 11.5 % | 73.1 % | 11.5 % | 50.0 % | 76.9 % |

### Only max

| method | rated | meaning kept | meaning changed | neutral | not neutral | both kept and neutral | neither rated no |
|---|---:|---:|---:|---:|---:|---:|---:|
| neutralised, no label | 32 | 62.5 % | 9.4 % | 37.5 % | 0.0 % | 21.9 % | 90.6 % |
| neutralised, true labels | 32 | 50.0 % | 3.1 % | 50.0 % | 3.1 % | 21.9 % | 93.8 % |
| neutralised, predicted labels | 26 | 46.2 % | 3.8 % | 50.0 % | 0.0 % | 19.2 % | 96.2 % |
