| Reward | Seeds | Mean | Sample SD | 95% CI | Per seed |
| --- | --- | --- | --- | --- | --- |
| manual: hand-written | 0-9 (n=10) | 67% | 6.8 | 62% to 72% | 72%, 68%, 58%, 68%, 72%, 58%, 80%, 66%, 62%, 64% |
| oneshot_0: Gemini one-shot used by the experiment | 0-9 (n=10) | 79% | 8.9 | 73% to 85% | 78%, 80%, 72%, 70%, 68%, 96%, 88%, 84%, 72%, 82% |
| oneshot_1: Gemini one-shot, resample 1 | 0-4 (n=5) | 78% | 9.6 | 66% to 90% | 66%, 86%, 90%, 74%, 76% |
| oneshot_2: Gemini one-shot, resample 2 | 0-4 (n=5) | 71% | 4.1 | 66% to 76% | 68%, 76%, 66%, 70%, 74% |
| oneshot_3: Gemini one-shot, resample 3 | 0-4 (n=5) | 83% | 5.8 | 76% to 90% | 82%, 92%, 82%, 82%, 76% |
| oneshot_4: Gemini one-shot, resample 4 | 0-4 (n=5) | 73% | 6.4 | 65% to 81% | 64%, 78%, 68%, 78%, 76% |
| video_r1_rev4: video loop, repeat 1, revision 4 (judge-selected) | 0-9 (n=10) | 87% | 4.5 | 84% to 90% | 94%, 82%, 80%, 84%, 88%, 94%, 86%, 88%, 86%, 88% |
| video_r2_rev4: video loop, repeat 2, revision 4 (discarded by the judge) | 0-4 (n=5) | 76% | 4.3 | 70% to 81% | 68%, 78%, 78%, 76%, 78% |
| numbers_r1_rev4: numbers loop, repeat 1, revision 4 (discarded by the judge) | 0-4 (n=5) | 78% | 8.4 | 68% to 89% | 70%, 72%, 90%, 84%, 76% |
| numbers_r2_rev4: numbers loop, repeat 2, revision 4 (discarded by the judge) | 0-4 (n=5) | 76% | 4.8 | 70% to 82% | 72%, 78%, 82%, 76%, 70% |

| Comparison (Welch) | Seeds | Difference | t | df | p |
| --- | --- | --- | --- | --- | --- |
| oneshot_0 vs manual | all (n=10, 10) | +12.2 points | 3.45 | 16.9 | 0.003 |
| video_r1_rev4 vs oneshot_0 | all (n=10, 10) | +8.0 points | 2.54 | 13.4 | 0.024 |
| video_r1_rev4 vs oneshot_3 | 0-4 (n=5, 5) | +2.8 points | 0.78 | 8.0 | 0.456 |
| video_r2_rev4 vs oneshot_0 | 0-4 (n=5, 5) | +2.0 points | 0.66 | 7.8 | 0.527 |
| numbers_r1_rev4 vs oneshot_0 | 0-4 (n=5, 5) | +4.8 points | 1.09 | 6.6 | 0.315 |
| numbers_r2_rev4 vs oneshot_0 | 0-4 (n=5, 5) | +2.0 points | 0.64 | 7.9 | 0.543 |

One-shot rewards on seeds 0-4: oneshot_0 74%, oneshot_1 78%, oneshot_2 71%, oneshot_3 83%, oneshot_4 73%. Between-reward sample SD 4.9 points; one-way ANOVA F = 2.80, p = 0.054.
