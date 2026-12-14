### M1: Poisson ratings

<p class="entry-date">Forecasting since 15 December 2026</p>

M1 gives every club two ratings, attack and defence, learnt from this season's results. A club's expected goals in a match come from its attack, its opponent's defence and home advantage, and the goals scored vary around that expectation as a Poisson distribution. M1 keeps its uncertainty about the ratings: it holds 10,000 plausible sets of them, and each simulated season uses one. [How it works](../how-it-works/index.html) explains the model in full.

M0 knows only the points already won. M1 also knows who has been scoring and conceding, and how strong the opponents were. In the backtest, its match forecasts beat M0's in every season and closed about half the gap to the closing odds. Its final-table forecasts beat M0's in three of the five seasons.

**Before launch: how far apart clubs can be.** M1's prior sets how far a club's ratings can plausibly sit from average. The prior predictive check ruled out neither of two spreads, 0.25 and 0.5, so the backtest chose between them. On the matches of {{ prior_seasons }}, the narrower spread gave the result that happened a {{ chance(prior_choice["0.25"]) }} chance on average and the wider one {{ chance(prior_choice["0.5"]) }}. M1 uses 0.25.

### M0: Every club equal

<p class="entry-date">Forecasting since 15 December 2026</p>

M0 treats every club as equally strong. Every remaining match is played out with the same home and away scoring rates, the league's averages so far this season, so only the points already won separate the clubs. M0 is the baseline: a model that can't beat it has learnt nothing useful from the results. It stays on the forecast page alongside M1.
