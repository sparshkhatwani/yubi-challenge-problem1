# AI Assistance Log

Real mistakes made by AI tools on this project. Each entry records what was
wrong, how it was found and the fix.

## Step 2: day counts and calendars

All three were found by reviewing the code after the first test run passed.

1. **`day_count` accepted any convention.** A value that was not a `DayCount`,
   such as the string `"30/360 US"`, fell through to the actual-days branch and
   returned a plausible wrong number. Fix: raise `TypeError`; test added.
2. **Weak ACT/ACT ICMA parity test.** It had dead code, and it clipped most
   random end dates to the period end, so partial periods were barely compared
   with QuantLib. Fix: draw both dates from inside the reference period.
3. **Unverified calendar coverage.** The US government bond calendar accepted
   years from 2000 but was only compared with QuantLib from 2004. Fix: coverage
   now starts at 2004.

## Step 3: term sheets and cash flows

1. **Test generated impossible inputs for the oracle.** The schedule parity test
   drew up to 360 coupon periods, so annual bonds reached before 1901, outside
   QuantLib's date range. The first test run failed. Fix: cap tenor at 40 years.
2. **Fixing on a holiday.** With `fixing_lag_days=0`, a floating coupon whose
   period started on a weekend asked for that day's rate, which does not exist.
   Found by review. Fix: roll the fixing date back to a business day; test added.
3. **Unchecked frequency on zero-coupon bonds.** `frequency=7` was accepted.
   Found by review. Fix: validate frequency for every coupon type; test added.

## Step 4: pricing and yield

Both were found by reviewing the code after the first test run passed.

1. **Unjustified loose test tolerance.** The QuantLib comparison allowed a price
   error of 0.05 under 30/360, explained by a comment that was never checked. It
   also never compared yields despite its name. Fix: tolerance is now 1e-8, which
   passes, and yields are compared.
2. **Solver could return an unconverged answer.** When bisection reached the
   limit of floating-point resolution it returned the midpoint without checking
   the price error. Fix: it now raises unless the error is within 1e-8 relative;
   test added.

## Step 5: curve and risk

1. **Vague error for a mistyped data file.** A rate written as text was passed
   through the loader and failed later with `TypeError: must be real number`,
   naming no field. Found by review. Fix: the loader checks numbers; test added.

## Step 6: batch pricing

1. **Quadratic schedule generation** (written in step 3). Each coupon period
   scanned every reference period. All tests passed, so it went unnoticed until
   profiling showed bond preparation at 744 bonds/s. Fix: binary search; the same
   10,000-bond measurement rose to 1,601 bonds/s.

## Step 7: price elasticity of demand

1. **Wrong model-selection rule with an instrument.** The curve shape was chosen
   by errors against the observed price, which rewards the biased fit that
   two-stage least squares is meant to correct. All tests passed because they
   fixed the shape. Found by review. Fix: compare shapes on the price predicted
   by the instrument.
2. **Overflow crash.** A nearly flat demand curve made `price_for_quantity`
   raise `OverflowError`. Fix: raise a clear `ValueError`; test added.
3. **Misleading unit.** Demand sensitivity was reported per 1 percentage point
   of yield (102% on the sample), a linear figure that the model itself puts near
   177% over a move that size. Found by reading the sample output. Fix: report it
   per basis point; test now compares an actual 1bp move.

## Step 8: CLI, API and web UI

1. **Misleading risk figure for floating bonds.** The demo printed a modified
   duration of 2.68 for a floater, computed with its projected coupons frozen,
   with no warning. Found by reading the demo output. Fix: the API, UI and demo
   state the limitation; test added.
2. **Key-rate rows out of order in the UI.** JavaScript lists whole-number keys
   first, so the 0.5-year bucket appeared after 10 years. API tests could not see
   it; found by driving the page in headless Chrome. Fix: sort by tenor.

## Step 9: invariants and edge cases

1. **Adjusted accrual could end a period before it started** (written in step 3).
   A bond issued on a weekend with a very short first period and the "preceding"
   rule failed with an unrelated-looking `start is after end` error. Earlier
   tests never combined these options; a random term-sheet test found it. Fix:
   an error that names the cause; test added.

## First coupon date

1. **Reference library used outside its range.** The new parity test asked
   QuantLib for ACT/ACT ICMA stubs spanning three coupon periods, which it cannot
   infer. The first run failed. Fix: compare up to two periods; check a
   three-period stub against a hand calculation.
