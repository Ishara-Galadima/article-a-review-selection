# GNN test: what does the graph neural network add to ATBIF?
Written 30 December 2026, before any insider of this test existed. Asked for by the candidate at 08:52 UTC, for Article A.

## Question
ATBIF joins a recurrent GNN with surprise-based selection (SBS). How much does each part add under the same daily budget of 20 reviews?

## Known beforehand (exploratory, folder exploratory/)
On the 480 opened insiders of the missing-type test the GNN added 12.4 points to the share of malicious days (63.6 v 51.3) and 36 insiders (442 v 406). The criteria below were written after seeing this. A pass is therefore expected, and the new insiders check that it was not chance.

## Data
Four new cohorts on the normal activity of CERT r6.2, with the locked generator of ro3_confirm2 and its settings unchanged except the number of cohorts: 50 insiders each (10 of each of four kinds, 5 of each of two), 40 harmless changes, three confirmed incidents. In total 200 insiders. The 3,096 employees changed in the earlier tests are excluded. Four cohorts, because 708 unused employees remain and each cohort needs about two hours of training. A throwaway draw (number 777) only checked that the generator runs.

## Design (two by two)
- With the GNN: the locked pipeline, unchanged.
- Without the GNN: the 64 learned GNN values are removed. Every other step is repeated in the same way: features of activity, history, colleagues and simple counts of computers, the adaptive score, the autoencoder, the count signal.
- Each with SBS and with equal ranking.

## Criteria, share of each insider's malicious days, two-sided paired tests over insiders
- G1. ATBIF with SBS finds a larger share with the GNN than without it, p < 0.01.
- G2. ATBIF with SBS reaches more insiders with the GNN than without it, exact McNemar p < 0.05.
- G3. Without the GNN, SBS finds a larger share than equal ranking, p < 0.01. This asks whether the rule works without the network.

## Always reported
All four cells; the interaction; each kind of misuse, including kinds where the GNN does not help; the two learned scores alone; reviews of harmless changes; p-values over the four cohort means; insiders reached by SBS and by equal ranking without the GNN, where the exploratory run favoured equal ranking.

## Limits fixed beforehand
The test measures the 64 values the network adds, not the links in the graph. The study on link shuffling found that the links themselves did not explain the gain, and this test cannot contradict that. The insiders are simulated, and Claude does every step, so the test is not independently blinded.

## Conduct
The random number is drawn by the computer and not shown. Selections are locked by SHA-256 before the list of insiders is opened. One run. Every result is reported.
