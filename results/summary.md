Model qwen: accuracy (%) by strategy and budget (160 logs; overflow counted wrong)

| Strategy | 500 | 1000 | 2000 | Tokens at 1000 | Key line kept at 1000 (%) |
|---|---|---|---|---|---|
| full | 25.6 | | | 7118 | 100 |
| head | 5.0 | 10.6 | 18.8 | 972 | 17 |
| tail | 22.5 | 36.9 | 39.4 | 968 | 23 |
| head_tail | 23.1 | 25.0 | 39.4 | 957 | 7 |
| errors | 88.1 | 88.1 | 83.1 | 354 | 100 |
| grep_q | 96.2 | 99.4 | 98.8 | 749 | 100 |

Model qwen, accuracy (%) at 1000 tokens by log kind

| Strategy | pytest | build | train | server |
|---|---|---|---|---|
| full | 15 | 88 | 0 | 0 |
| head | 0 | 28 | 0 | 15 |
| tail | 82 | 20 | 20 | 25 |
| head_tail | 72 | 28 | 0 | 0 |
| errors | 100 | 92 | 60 | 100 |
| grep_q | 98 | 100 | 100 | 100 |

Model phi: accuracy (%) by strategy and budget (160 logs; overflow counted wrong)

| Strategy | 500 | 1000 | 2000 | Tokens at 1000 | Key line kept at 1000 (%) |
|---|---|---|---|---|---|
| full | 46.2 | | | 7118 | 100 |
| head | 5.0 | 10.0 | 17.5 | 972 | 17 |
| tail | 26.2 | 38.1 | 41.2 | 968 | 23 |
| head_tail | 26.2 | 30.6 | 48.8 | 957 | 7 |
| errors | 81.9 | 81.2 | 81.9 | 354 | 100 |
| grep_q | 100.0 | 99.4 | 98.1 | 749 | 100 |

Model phi, accuracy (%) at 1000 tokens by log kind

| Strategy | pytest | build | train | server |
|---|---|---|---|---|
| full | 78 | 90 | 0 | 18 |
| head | 0 | 25 | 0 | 15 |
| tail | 100 | 18 | 10 | 25 |
| head_tail | 98 | 25 | 0 | 0 |
| errors | 100 | 100 | 25 | 100 |
| grep_q | 100 | 100 | 98 | 100 |

Confirmatory (Holm over 4): strategy against head_tail at 1000 tokens, exact McNemar, threshold +20 pp

| Model | Strategy | Difference (pp) | only strategy right | only head_tail right | p (Holm) | Confirmed? |
|---|---|---|---|---|---|---|
| qwen | errors | +63.1 | 102 | 1 | 4.1e-29 | yes |
| qwen | grep_q | +74.4 | 120 | 1 | 3.67e-34 | yes |
| phi | errors | +50.6 | 81 | 0 | 8.27e-25 | yes |
| phi | grep_q | +68.8 | 110 | 0 | 4.62e-33 | yes |

H1 (all four): **supported**

Exploratory: difference between models at 1000 tokens (Phi minus Qwen, pp)

| Strategy | Difference (pp) |
|---|---|
| full | +20.6 |
| head | -0.6 |
| tail | +1.2 |
| head_tail | +5.6 |
| errors | -6.9 |
| grep_q | +0.0 |
