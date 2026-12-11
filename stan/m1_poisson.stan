// M1: each side's goals in a match follow a Poisson distribution, independently of the other
// side's. On the log scale, a side's scoring rate is
//
//   intercept + home advantage (home side only) + its attack - the opponent's defence
//
// so `intercept` is the log of an average club's away scoring rate. Attack and defence are
// sum-to-zero vectors: an average club has rating 0, and a club with attack +0.2 scores
// exp(0.2) = 1.22 times as many goals as an average club would against the same opponent.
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

  // Normal priors, all on the log goal-rate scale. The attack and defence scales are the
  // prior standard deviation of a single club's rating.
  real intercept_loc;
  real<lower=0> intercept_scale;
  real home_loc;
  real<lower=0> home_scale;
  real<lower=0> attack_scale;
  real<lower=0> defence_scale;
}
transformed data {
  // A normal(0, s) prior on a sum-to-zero vector of length N gives each element a standard
  // deviation of s * sqrt((N - 1) / N). Dividing by that factor makes attack_scale and
  // defence_scale the standard deviation of each club's rating, as the data block says.
  real sum_to_zero_correction = sqrt(N_clubs / (N_clubs - 1.0));
}
parameters {
  real intercept;
  real home;
  sum_to_zero_vector[N_clubs] attack;
  sum_to_zero_vector[N_clubs] defence;
}
model {
  intercept ~ normal(intercept_loc, intercept_scale);
  home ~ normal(home_loc, home_scale);
  attack ~ normal(0, attack_scale * sum_to_zero_correction);
  defence ~ normal(0, defence_scale * sum_to_zero_correction);

  home_goals ~ poisson_log(intercept + home + attack[home_club] - defence[away_club]);
  away_goals ~ poisson_log(intercept + attack[away_club] - defence[home_club]);
}
