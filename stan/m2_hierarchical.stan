// M2: M1 with partial pooling. Goals follow the same Poisson model as M1:
//
//   intercept + home advantage (home side only) + its attack - the opponent's defence
//
// but the spread of the club ratings is no longer fixed. sigma_attack and sigma_defence are
// parameters, learned from the season's results along with the ratings: when the results
// show clubs to be far apart the spread grows and each club's rating follows its own
// results more closely; when clubs look alike, ratings are pulled harder towards average.
//
// The ratings are written non-centred: attack = sigma_attack * attack_raw, with attack_raw a
// sum-to-zero vector of standard normal draws. When a spread is small the ratings it scales
// are squeezed towards zero, a funnel that the sampler struggles to explore if the ratings
// are sampled directly. Sampling the standardised ratings instead removes the funnel.
//
// With no matches (N_matches = 0) the posterior is the prior, which is how the prior
// predictive check draws from it.
data {
  int<lower=2> N_clubs;
  int<lower=0> N_matches;
  array[N_matches] int<lower=1, upper=N_clubs> home_club;
  array[N_matches] int<lower=1, upper=N_clubs> away_club;
  array[N_matches] int<lower=0> home_goals;
  array[N_matches] int<lower=0> away_goals;

  // Normal priors on the log goal-rate scale, as in M1, and half-normal priors on the two
  // spreads: sigma_attack ~ normal(0, sigma_attack_scale) restricted to positive values.
  real intercept_loc;
  real<lower=0> intercept_scale;
  real home_loc;
  real<lower=0> home_scale;
  real<lower=0> sigma_attack_scale;
  real<lower=0> sigma_defence_scale;
}
transformed data {
  // As in M1: this makes each element of a standard normal sum-to-zero vector have
  // standard deviation 1, so sigma_attack is the standard deviation of one club's rating.
  real sum_to_zero_correction = sqrt(N_clubs / (N_clubs - 1.0));
}
parameters {
  real intercept;
  real home;
  real<lower=0> sigma_attack;
  real<lower=0> sigma_defence;
  sum_to_zero_vector[N_clubs] attack_raw;
  sum_to_zero_vector[N_clubs] defence_raw;
}
transformed parameters {
  vector[N_clubs] attack = sigma_attack * attack_raw;
  vector[N_clubs] defence = sigma_defence * defence_raw;
}
model {
  intercept ~ normal(intercept_loc, intercept_scale);
  home ~ normal(home_loc, home_scale);
  sigma_attack ~ normal(0, sigma_attack_scale);
  sigma_defence ~ normal(0, sigma_defence_scale);
  attack_raw ~ normal(0, sum_to_zero_correction);
  defence_raw ~ normal(0, sum_to_zero_correction);

  home_goals ~ poisson_log(intercept + home + attack[home_club] - defence[away_club]);
  away_goals ~ poisson_log(intercept + attack[away_club] - defence[home_club]);
}
