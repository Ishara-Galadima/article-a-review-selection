# Amendment 1 to the repeat of the Q18 confirmation test

Recorded 2026-12-25 05:49 UTC, before any insider list existed.

The protocol asked for a list keeper outside the analysis. At 05:48 UTC the candidate said that nobody is available and asked Claude to do this step. Claude runs the unchanged v6 package once on its own cloud computer, and records itself as the keeper who takes part in the analysis.

To limit the effect, one script (auto_repeat.sh) does every step without a pause for decisions: create the list with a number the computer picks and does not show, score the eight cohorts, choose the daily reviews, lock them by SHA-256, and only then open the list and run the evaluation once. The script is locked before it starts.

Consequence: the repeat is NOT independently blinded and must not be described as such. If it passes, it shows that the result repeats on a new set of simulated insiders. If it fails, the thesis says that the first result was not replicated. The method, code, size, pass rule and the rule of one run do not change.
