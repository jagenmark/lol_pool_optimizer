# Selection bias, estimands, and interpretation

## What the aggregate data estimate

For champion `i` and opponent `j`, the observed input estimates
`P(win | champion i was selected against j)` in the provider's recorded scope.
It combines champion performance with the players and draft situations that produced those games.

The recommendation target is different: expected performance when recommending champion `i`
to a specified player population at a specified familiarity level. Aggregate matchup tables do
not identify the difference between these estimands. Player proficiency, one-trick concentration,
pick order, role assignment, team composition, and hidden draft context are not observed.

## What v2 does

V2 evaluates every pool against one fixed enemy-frequency universe, reports selected-policy
direct/imputed/fallback coverage, shrinks noisy aggregate rows with empirical Bayes, validates a
training-locked policy on later patches, reports practically tied epsilon-optimal pools, and finds
uniform downward-adjustment tipping points. A tipping point is the adjustment sufficient to remove
a champion's current optimization advantage. It is not an estimate of actual bias.

The opponent-mix standardization gap and off-meta heuristic are descriptive sensitivity diagnostics.
Neither is subtracted from matchup values in the default ranking. Independent Beta intervals describe
sampling uncertainty under that model; they are not total model uncertainty.

## What v2 does not do

It does not causally correct specialization or draft selection, infer player skill, or create a
player-level adjustment from aggregate data. Rounded source win rates imply fractional inferred wins.

## Future match-level extension

A defensible extension needs anonymized player identifiers, prior champion games, rank, patch, role,
side, team composition, pick-order information where available, and repeated observations. Candidate
models could include player and player-champion random effects, propensity/overlap diagnostics, and
player-clustered future-patch evaluation. Those methods should not be claimed until the required data
and overlap are available.
