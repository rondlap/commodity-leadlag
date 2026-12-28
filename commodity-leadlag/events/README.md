# Event calendars

## opec_meetings.csv

OPEC / OPEC+ decisions used for the event study (Pair explorer → Events, and the homepage).

Rule for inclusion: every decision that changed production targets or the direction of policy,
plus meetings that failed or collapsed and membership exits. Meetings that only reaffirmed an
earlier decision are left out.

Columns: `date` (the day the decision was announced; a weekend or US holiday date is moved to the
next U.S. trading day by the platform), `note`, `set` (`landmark` = the original 34 decisions chosen
in November 2026; `added` = decisions added on 28 Dec 2026 to apply the rule consistently from 2025
onward, including the UAE's exit), and `source` (a press release or news report confirming the date).

Every date was checked against its source on 28 Dec 2026. Because the original 34 were chosen with
hindsight, the robustness section also tests the result with a placebo: the same number of random
trading days, drawn many times (`python -m leadlag.robustness`).

## wasde_dates.csv

USDA World Agricultural Supply and Demand Estimates release dates, from USDA ESMIS.
